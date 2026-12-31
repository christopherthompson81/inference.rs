//! Image and speech generation as engine operations, free of HTTP.

use base64::Engine as _;
use futures::future::BoxFuture;
use inference_core::{
    AudioInput, Diarization, DiarizationOptions, DiffusionGenerationParams, ImageChoice,
    ImageGenerationResponse, ImageGenerationResponseFormat, InferenceRs, LANGUAGE_ID_MAX_SECONDS,
    LanguageIdentification, MAX_REFERENCE_IMAGES, MAX_SPEECH_RATE, MAX_SPEECH_SECONDS,
    MusicOptions, MusicProgressHook, NormalRequest, ReferenceImages, Request, RequestCancellation,
    RequestMessage, Response, SamplingParams, ScoreMode, SegmentOptions, SpeakerSegment,
    SpeechOptions, SpeechReference, SupportedModality, TimedText, Transcription,
    TranscriptionOptions, VoiceActivity, WordTimestampsRequest, speech_utils,
};

use inference_core::{AlignedWord, TimedSegment, TranscriptText};
use inference_protocol::images::{encode_png, image_generation_response};

use crate::{
    api_error::{ApiError, ApiErrorKind, ModelErrorMessage},
    dispatch::{
        base_process_non_streaming_response, create_response_channel, send_request,
        send_request_with_model,
    },
    files::store_generated_image,
    lora_routing::DEFAULT_MODEL_ID,
    media_source::MediaAttachments,
    openai::{
        AudioResponseFormat, DiarizationOutput, DiarizationRequest, DiarizationResponse,
        DiarizationResponseFormat, DiarizationSegment, ImageEditRequest, ImageGenerationRequest,
        LanguageIdRequest, LanguageIdResponse, LanguageScore, MusicFinishReason,
        MusicGenerationRequest, MusicScoreMode, MusicWithDetails, SpeechGenerationRequest,
        SpeechSegment, SpeechWithTimestamps, SpeechWord, TimestampGranularity, TranscriptionOutput,
        TranscriptionRequest, TranscriptionResponse, TranscriptionResponseFormat,
        TranscriptionSegment, TranscriptionTask, TranscriptionWord, VerboseTranscriptionResponse,
        VoiceActivityRequest, VoiceActivityResponse, diarization_rttm, transcript_srt,
        transcript_vtt,
    },
    operations::TokenizeRequest,
    overlap_pass::{PassContext, noting_windows, overlap_pass},
    types::SharedInferenceRsState,
    util::{parse_image_url, validate_model_name},
};

// a transducer beam search costs a joint evaluation per hypothesis per frame; past this it buys nothing
const MAX_BEAM_SIZE: usize = 16;
// an audio-in decoder's transcript budget: its answer prefix, then tokens per second of audio
const TRANSCRIPT_BASE_TOKENS: usize = 64;
const TRANSCRIPT_TOKENS_PER_SECOND: f64 = 16.0;
// the training schedules count 1000 timesteps, the diffusion crates' `NUM_TRAIN_TIMESTEPS`
const MAX_DIFFUSION_STEPS: usize = 1000;
// OpenAI's own limit on images per request
const MAX_IMAGE_CHOICES: usize = 10;

const TRANSCRIBE_TASK: &str = "transcribe";
const SENTENCE_ENDS: [char; 6] = ['.', '?', '!', '\u{3002}', '\u{ff1f}', '\u{ff01}'];
// a silence this long starts a new subtitle even mid-sentence
const SEGMENT_PAUSE_SECONDS: f64 = 1.5;
// unpunctuated transcripts (the English CTC and RNN-T checkpoints) still break into subtitle-sized segments
const MAX_SEGMENT_SECONDS: f64 = 30.0;

// a language identifier's default list, and the top probability under which its answer is marked ambiguous
const DEFAULT_LANGUAGE_TOP_K: usize = 5;
const AMBIGUOUS_BELOW: f32 = 0.5;

// Speech models emit f32 samples; PCM output is signed 16-bit little-endian.
const PCM_SAMPLE_FORMAT: &str = "s16le";
const JSON_CONTENT_TYPE: &str = "application/json";
const UNEXPECTED_RESPONSE: &str =
    "the engine answered a generation request with another kind of response";

/// Encoded speech audio and its MIME type, which carries the sample rate and channel count.
pub struct SpeechAudio {
    /// The audio, or with `timestamps` the `SpeechWithTimestamps` JSON carrying it.
    pub bytes: Vec<u8>,
    pub content_type: String,
    /// When each input word is spoken, from a model that can tell.
    pub words: Option<Vec<SpeechWord>>,
}

// Generation requests are one-shot and deterministic: no tools, streaming or sampling choices.
fn generation_request(
    state: &SharedInferenceRsState,
    model: &str,
    messages: RequestMessage,
    sampling: SamplingParams,
    tx: tokio::sync::mpsc::Sender<Response>,
    cancellation: Option<RequestCancellation>,
) -> Request {
    let mut request =
        NormalRequest::new_simple(messages, sampling, tx, state.next_request_id(), None, None);
    request.model_id = (model != DEFAULT_MODEL_ID).then(|| model.to_string());
    request.cancellation = cancellation;
    Request::Normal(Box::new(request))
}

// Sends a generation request and waits for its one final response.
pub(crate) async fn run(
    state: &SharedInferenceRsState,
    model: &str,
    repr: String,
    messages: RequestMessage,
) -> Result<Response, ApiError> {
    run_choices(state, model, repr, messages, 1).await
}

// As `run`, for a request the engine answers with `n_choices` results in its one response.
async fn run_choices(
    state: &SharedInferenceRsState,
    model: &str,
    repr: String,
    messages: RequestMessage,
    n_choices: usize,
) -> Result<Response, ApiError> {
    InferenceRs::maybe_log_request(state.clone(), repr);
    let sampling = SamplingParams {
        n_choices,
        ..SamplingParams::deterministic()
    };
    dispatch(state, model, messages, sampling, None).await
}

// As `run`, for a request too frequent to log, as a streamed session's pushes are
pub(crate) async fn run_unlogged(
    state: &SharedInferenceRsState,
    model: &str,
    messages: RequestMessage,
) -> Result<Response, ApiError> {
    let sampling = SamplingParams::deterministic();
    dispatch(state, model, messages, sampling, None).await
}

async fn dispatch(
    state: &SharedInferenceRsState,
    model: &str,
    messages: RequestMessage,
    sampling: SamplingParams,
    cancellation: Option<RequestCancellation>,
) -> Result<Response, ApiError> {
    validate_model_name(model, state.clone())
        .map_err(|error| ApiError::from_error(&error, ApiErrorKind::InvalidRequest))?;
    let (tx, mut rx) = create_response_channel(None);
    send_request(
        state,
        generation_request(state, model, messages, sampling, tx, cancellation),
    )
    .await
    .map_err(|error| {
        InferenceRs::maybe_log_error(state.clone(), &error);
        ApiError::from_error(&error, ApiErrorKind::Internal)
    })?;
    base_process_non_streaming_response(
        &mut rx,
        state.clone(),
        |state, response| match response {
            Response::ValidationError(error) => Err(ApiError::from_error(
                error.as_ref(),
                ApiErrorKind::InvalidRequest,
            )),
            Response::InternalError(error) => {
                InferenceRs::maybe_log_error(state, &*error);
                Err(ApiError::from_error(error.as_ref(), ApiErrorKind::Internal))
            }
            Response::CompletionModelError(message, _) => {
                let error = ApiError::model_failure(&message);
                InferenceRs::maybe_log_error(state, &ModelErrorMessage(message));
                Err(error)
            }
            response => Ok(response),
        },
        |state, error| {
            InferenceRs::maybe_log_error(state, error.as_ref());
            Err(ApiError::internal())
        },
    )
    .await
}

pub(crate) fn unexpected(state: &SharedInferenceRsState) -> ApiError {
    InferenceRs::maybe_log_error(
        state.clone(),
        &ModelErrorMessage(UNEXPECTED_RESPONSE.to_string()),
    );
    ApiError::internal()
}

/// Generates images from a prompt with a diffusion model.
pub(crate) fn generate_image<'a>(
    state: &'a SharedInferenceRsState,
    request: ImageGenerationRequest,
    owner: Option<&'a str>,
) -> BoxFuture<'a, Result<ImageGenerationResponse, ApiError>> {
    Box::pin(generate_image_inner(state, request, owner))
}

async fn generate_image_inner(
    state: &SharedInferenceRsState,
    request: ImageGenerationRequest,
    owner: Option<&str>,
) -> Result<ImageGenerationResponse, ApiError> {
    let options = ImageOptions {
        model: &request.model,
        n_choices: request.n_choices,
        steps: request.steps,
        guidance_scale: request.guidance_scale,
        response_format: request.response_format,
    };
    options.validate()?;
    let repr = serde_json::to_string(&request).map_err(|_| ApiError::internal())?;
    let params = DiffusionGenerationParams {
        height: request.height,
        width: request.width,
        steps: request.steps,
        guidance_scale: request.guidance_scale,
        seed: request.seed,
        ..Default::default()
    };
    run_image_request(state, &options, repr, request.prompt.clone(), params, owner).await
}

/// Edits an image, or places subject references in a new scene, with a diffusion model that takes references.
pub(crate) fn edit_image<'a>(
    state: &'a SharedInferenceRsState,
    request: ImageEditRequest,
    media: MediaAttachments,
    owner: Option<&'a str>,
) -> BoxFuture<'a, Result<ImageGenerationResponse, ApiError>> {
    Box::pin(edit_image_inner(state, request, media, owner))
}

async fn edit_image_inner(
    state: &SharedInferenceRsState,
    request: ImageEditRequest,
    media: MediaAttachments,
    owner: Option<&str>,
) -> Result<ImageGenerationResponse, ApiError> {
    let options = ImageOptions {
        model: &request.model,
        n_choices: request.n_choices,
        steps: request.steps,
        guidance_scale: request.guidance_scale,
        response_format: request.response_format,
    };
    options.validate()?;
    // checked before any image is fetched
    if !(1..=MAX_REFERENCE_IMAGES).contains(&request.images.len()) {
        return Err(ApiError::new(
            ApiErrorKind::InvalidRequest,
            format!("`images` must hold 1 to {MAX_REFERENCE_IMAGES} images"),
            Some("invalid_images"),
            Some("images"),
        ));
    }
    let mut images = Vec::with_capacity(request.images.len());
    for (i, image) in request.images.iter().enumerate() {
        let image = parse_image_url(&image.image_url, &media)
            .await
            .map_err(|e| {
                ApiError::new(
                    ApiErrorKind::InvalidRequest,
                    format!("image {i}: {e}"),
                    Some("invalid_image"),
                    Some("images"),
                )
            })?;
        images.push(image);
    }
    // no size follows the first image: one image keeps its own size, several take its aspect
    let (width, height, match_reference) = match (request.width, request.height) {
        (Some(width), Some(height)) => (width, height, false),
        (None, None) => {
            let first = &images[0];
            (
                first.width() as usize,
                first.height() as usize,
                images.len() == 1,
            )
        }
        _ => {
            return Err(ApiError::new(
                ApiErrorKind::InvalidRequest,
                "give both `width` and `height`, or neither".to_string(),
                Some("invalid_size"),
                Some(if request.width.is_none() {
                    "width"
                } else {
                    "height"
                }),
            ));
        }
    };
    let repr = serde_json::to_string(&request).map_err(|_| ApiError::internal())?;
    let params = DiffusionGenerationParams {
        height,
        width,
        references: ReferenceImages(std::sync::Arc::new(images)),
        match_reference,
        steps: request.steps,
        guidance_scale: request.guidance_scale,
        seed: request.seed,
    };
    run_image_request(state, &options, repr, request.prompt.clone(), params, owner).await
}

/// What generation and edit requests share.
struct ImageOptions<'a> {
    model: &'a str,
    n_choices: usize,
    steps: Option<usize>,
    guidance_scale: Option<f64>,
    response_format: ImageGenerationResponseFormat,
}

impl ImageOptions<'_> {
    fn validate(&self) -> Result<(), ApiError> {
        if !(1..=MAX_IMAGE_CHOICES).contains(&self.n_choices) {
            return Err(ApiError::new(
                ApiErrorKind::InvalidRequest,
                format!("`n` must be 1 to {MAX_IMAGE_CHOICES}"),
                Some("invalid_n"),
                Some("n"),
            ));
        }
        check_steps(self.steps)?;
        if self
            .guidance_scale
            .is_some_and(|g| !g.is_finite() || g < 0.0)
        {
            return Err(ApiError::new(
                ApiErrorKind::InvalidRequest,
                "`guidance_scale` must be a finite number of at least 0".to_string(),
                Some("invalid_guidance_scale"),
                Some("guidance_scale"),
            ));
        }
        Ok(())
    }
}

async fn run_image_request(
    state: &SharedInferenceRsState,
    options: &ImageOptions<'_>,
    repr: String,
    prompt: String,
    generation_params: DiffusionGenerationParams,
    owner: Option<&str>,
) -> Result<ImageGenerationResponse, ApiError> {
    let messages = RequestMessage::ImageGeneration {
        prompt,
        generation_params,
    };
    let Response::ImageGeneration(generated) =
        run_choices(state, options.model, repr, messages, options.n_choices).await?
    else {
        return Err(unexpected(state));
    };
    let encode_error = |e: anyhow::Error| {
        InferenceRs::maybe_log_error(state.clone(), e.as_ref());
        ApiError::from_error(e.as_ref(), ApiErrorKind::Internal)
    };
    let response = match options.response_format {
        ImageGenerationResponseFormat::Url => {
            let model = (options.model != DEFAULT_MODEL_ID).then_some(options.model);
            let data = generated
                .images
                .iter()
                .map(|image| {
                    let url = store_generated_image(
                        state,
                        model,
                        encode_png(image).map_err(encode_error)?,
                        owner,
                    )?;
                    Ok(ImageChoice {
                        url: Some(url),
                        b64_json: None,
                    })
                })
                .collect::<Result<_, ApiError>>()?;
            ImageGenerationResponse {
                created: generated.created,
                data,
            }
        }
        format => image_generation_response(generated.created, &generated.images, format, None)
            .map_err(encode_error)?,
    };
    InferenceRs::maybe_log_response(state.clone(), &response);
    Ok(response)
}

/// A song and what is known of it.
pub struct MusicAudio {
    /// The audio, or with `details` the `MusicWithDetails` JSON carrying it.
    pub bytes: Vec<u8>,
    pub content_type: String,
    /// Seconds of audio.
    pub duration: f64,
    pub finish_reason: MusicFinishReason,
    /// The ABC notation it was sung from.
    pub score: Option<String>,
}

/// Writes a song with a music model, encoded as WAV or 16-bit PCM. Dropping the future or `cancellation` stops it.
pub(crate) fn generate_music<'a>(
    state: &'a SharedInferenceRsState,
    request: MusicGenerationRequest,
    cancellation: Option<RequestCancellation>,
    progress: Option<MusicProgressHook>,
) -> BoxFuture<'a, Result<MusicAudio, ApiError>> {
    Box::pin(generate_music_inner(state, request, cancellation, progress))
}

async fn generate_music_inner(
    state: &SharedInferenceRsState,
    request: MusicGenerationRequest,
    cancellation: Option<RequestCancellation>,
    progress: Option<MusicProgressHook>,
) -> Result<MusicAudio, ApiError> {
    let format = request.response_format;
    check_audio_format(format)?;
    if request.prompt.trim().is_empty() {
        return Err(ApiError::new(
            ApiErrorKind::InvalidRequest,
            "`prompt` must describe the song's style",
            Some("invalid_prompt"),
            Some("prompt"),
        ));
    }
    check_steps(request.steps)?;
    InferenceRs::maybe_log_request(
        state.clone(),
        serde_json::to_string(&request).map_err(|_| ApiError::internal())?,
    );
    let messages = RequestMessage::MusicGeneration {
        style: request.prompt,
        options: MusicOptions {
            lyrics: request.lyrics,
            max_duration: request.max_duration,
            seed: request.seed,
            guidance_scale: request.guidance_scale,
            steps: request.steps,
            score_mode: request.score_mode.map(|mode| match mode {
                MusicScoreMode::Full => ScoreMode::Full,
                MusicScoreMode::Melody => ScoreMode::Melody,
                MusicScoreMode::Off => ScoreMode::Off,
            }),
            score: request.score,
        },
        progress,
    };
    let sampling = SamplingParams::deterministic();
    let Response::Music(song) =
        dispatch(state, &request.model, messages, sampling, cancellation).await?
    else {
        return Err(unexpected(state));
    };
    let (rate, channels) = (song.rate, song.channels);
    let audio = encode_speech(format, &song.pcm, rate, channels)?;
    let content_type = format.audio_content_type(rate, channels, PCM_SAMPLE_FORMAT);
    let duration = song.pcm.len() as f64 / (rate * channels) as f64;
    let finish_reason = if song.cut {
        MusicFinishReason::Length
    } else {
        MusicFinishReason::Stop
    };
    let (bytes, content_type) = if request.details {
        let body = MusicWithDetails {
            audio: base64::engine::general_purpose::STANDARD.encode(&audio),
            content_type,
            duration,
            finish_reason,
            score: song.score.clone(),
        };
        let body = serde_json::to_vec(&body).map_err(|_| ApiError::internal())?;
        (body, JSON_CONTENT_TYPE.to_string())
    } else {
        (audio, content_type)
    };
    Ok(MusicAudio {
        bytes,
        content_type,
        duration,
        finish_reason,
        score: song.score,
    })
}

fn check_steps(steps: Option<usize>) -> Result<(), ApiError> {
    if steps.is_none_or(|s| (1..=MAX_DIFFUSION_STEPS).contains(&s)) {
        return Ok(());
    }
    Err(ApiError::new(
        ApiErrorKind::InvalidRequest,
        format!("`steps` must be 1 to {MAX_DIFFUSION_STEPS}"),
        Some("invalid_steps"),
        Some("steps"),
    ))
}

// the formats audio is encoded in
fn check_audio_format(format: AudioResponseFormat) -> Result<(), ApiError> {
    if matches!(format, AudioResponseFormat::Wav | AudioResponseFormat::Pcm) {
        return Ok(());
    }
    Err(ApiError::new(
        ApiErrorKind::InvalidRequest,
        "Only wav and pcm response formats are supported.",
        Some("invalid_response_format"),
        Some("response_format"),
    ))
}

/// Speaks `input` with a speech model, encoded as WAV or 16-bit PCM.
pub(crate) fn generate_speech<'a>(
    state: &'a SharedInferenceRsState,
    request: SpeechGenerationRequest,
) -> BoxFuture<'a, Result<SpeechAudio, ApiError>> {
    Box::pin(generate_speech_inner(state, request))
}

async fn generate_speech_inner(
    state: &SharedInferenceRsState,
    request: SpeechGenerationRequest,
) -> Result<SpeechAudio, ApiError> {
    let format = request.response_format;
    check_audio_format(format)?;
    let reference = speech_reference(&request)?;
    let repr = serde_json::to_string(&request).map_err(|_| ApiError::internal())?;
    let messages = RequestMessage::SpeechGeneration {
        prompt: request.input,
        options: SpeechOptions {
            voice: request.voice,
            speed: request.speed,
            phonemes: request.phonemes,
            seed: request.seed,
            instructions: request.instructions,
            language: request.language,
            reference,
        },
    };
    match run(state, &request.model, repr, messages).await? {
        Response::Speech {
            pcm,
            rate,
            channels,
            words,
        } => {
            let audio = encode_speech(format, &pcm, rate, channels)?;
            let content_type = format.audio_content_type(rate, channels, PCM_SAMPLE_FORMAT);
            let words = words.map(|words| {
                words
                    .into_iter()
                    .map(|w| SpeechWord {
                        word: w.text,
                        ipa: w.ipa,
                        start: w.start,
                        end: w.end,
                    })
                    .collect::<Vec<_>>()
            });
            if !request.timestamps {
                return Ok(SpeechAudio {
                    bytes: audio,
                    content_type,
                    words,
                });
            }
            let body = SpeechWithTimestamps {
                audio: base64::engine::general_purpose::STANDARD.encode(&audio),
                content_type,
                duration: pcm.len() as f64 / (rate * channels.max(1)) as f64,
                words: words.clone().unwrap_or_default(),
            };
            Ok(SpeechAudio {
                bytes: serde_json::to_vec(&body).map_err(|_| ApiError::internal())?,
                content_type: JSON_CONTENT_TYPE.to_string(),
                words,
            })
        }
        _ => Err(unexpected(state)),
    }
}

/// Transcribes encoded `audio` (WAV, MP3, FLAC, ...) with a speech recognition model, in the request's format.
pub(crate) fn transcribe<'a>(
    state: &'a SharedInferenceRsState,
    request: TranscriptionRequest,
    audio: &'a [u8],
) -> BoxFuture<'a, Result<TranscriptionOutput, ApiError>> {
    Box::pin(transcribe_inner(state, request, audio))
}

async fn transcribe_inner(
    state: &SharedInferenceRsState,
    request: TranscriptionRequest,
    audio: &[u8],
) -> Result<TranscriptionOutput, ApiError> {
    check_beam(&request)?;
    let mut models = vec![request.model.as_str()];
    models.extend(request.diarization_model.as_deref());
    let audio = decode_speech(state, &models, audio).await?;
    let mut request = request;
    let identified = identify_language_of(state, &mut request, &audio).await?;
    let repr = serde_json::to_string(&request).map_err(|_| ApiError::internal())?;
    let model = (request.model != DEFAULT_MODEL_ID).then_some(request.model.as_str());
    let invalid = |error| ApiError::from_error(&error, ApiErrorKind::InvalidRequest);
    state.make_resident(model).await.map_err(invalid)?;
    if request.response_format.speech().is_some() {
        let speaks = state.config(model).map_err(|_| ApiError::internal())?;
        let speaks = speaks.modalities.output.contains(&SupportedModality::Audio);
        if !speaks || request.task != TranscriptionTask::Translate {
            return Err(translation_unspoken());
        }
    }
    let transcriber = state.audio_transcriber(model).map_err(invalid)?;
    if let Some(transcriber) = transcriber {
        // an identified language the decoder's prompt does not take leaves it to identify the language itself
        if identified
            && request
                .language
                .as_deref()
                .is_some_and(|l| (transcriber.prompt)(Some(l), None).is_err())
        {
            request.language = None;
        }
        if request.task == TranscriptionTask::Translate {
            return Err(ApiError::new(
                ApiErrorKind::InvalidRequest,
                "this model transcribes; it does not translate",
                Some("translation_unsupported"),
                Some("model"),
            ));
        }
        let plain = TranscriptPlan {
            prompt: transcriber.prompt,
            parse: transcriber.parse,
            timings: wants_timings(&request),
        };
        let Some(diarizer) = request.diarization_model.clone() else {
            let (transcript, _, segments) =
                decode_transcript(state, &request, repr, audio, plain).await?;
            if !segments.is_empty() {
                return render_own_segments(&request, transcript, &segments, None);
            }
            return render_transcript(&request, transcript, None);
        };
        // named as its own diarizer, a model that writes speaker tags attributes its words itself
        if diarizer == request.model {
            let Some(own) = transcriber.speakers else {
                return Err(ApiError::new(
                    ApiErrorKind::InvalidRequest,
                    "this model does not attribute speakers itself; name a diarization model",
                    Some("diarization_unsupported"),
                    Some("diarization_model"),
                ));
            };
            let plan = TranscriptPlan {
                prompt: own.prompt,
                parse: own.parse,
                timings: true,
            };
            let (transcript, tags, segments) =
                decode_transcript(state, &request, repr, audio, plan).await?;
            // a model that times its own segments names each one's speaker
            if !segments.is_empty() {
                let speakers: Vec<usize> = segments
                    .iter()
                    .map(|s| s.speaker.unwrap_or(0) as usize)
                    .collect();
                return render_own_segments(&request, transcript, &segments, Some(&speakers));
            }
            require_words(&transcript)?;
            let speakers: Vec<usize> = tags.iter().map(|tag| tag.unwrap_or(0) as usize).collect();
            return render_transcript(&request, transcript, Some(&speakers));
        }
        let timed = TranscriptPlan {
            timings: true,
            ..plain
        };
        let (transcript, diarization) = futures::join!(
            decode_transcript(state, &request, repr, audio.clone(), timed),
            speaker_turns(state, &diarizer, audio),
        );
        let (transcript, _, segments) = transcript?;
        if segments.is_empty() {
            require_words(&transcript)?;
        }
        let Response::Diarization(diarization) = diarization? else {
            return Err(unexpected(state));
        };
        if !segments.is_empty() {
            let spans: Vec<TimedText> = segments
                .iter()
                .map(|s| TimedText {
                    text: s.text.clone(),
                    start: s.start,
                    end: s.end,
                })
                .collect();
            let speakers = word_speakers(&spans, &diarization.segments);
            return render_own_segments(&request, transcript, &segments, Some(&speakers));
        }
        let speakers = word_speakers(&transcript.words, &diarization.segments);
        return render_transcript(&request, transcript, Some(&speakers));
    }
    let options = TranscriptionOptions {
        language_identified: identified,
        ..decode_options(&request)
    };
    let speech = |audio, progress| RequestMessage::Transcription {
        audio,
        options: options.clone(),
        progress,
    };
    let Some(diarizer) = request.diarization_model.clone() else {
        return match run(state, &request.model, repr, speech(audio, None)).await? {
            Response::Transcription(transcript) => render_transcript(&request, transcript, None),
            _ => Err(unexpected(state)),
        };
    };
    // named as its own diarizer, a model that writes speaker turns (VibeVoice-ASR Streaming) attributes them
    if diarizer == request.model {
        let Response::Transcription(transcript) =
            run(state, &request.model, repr, speech(audio, None)).await?
        else {
            return Err(unexpected(state));
        };
        if transcript.segments.iter().all(|s| s.speaker.is_none()) {
            return Err(ApiError::new(
                ApiErrorKind::InvalidRequest,
                "this model does not attribute speakers itself; name a diarization model",
                Some("diarization_unsupported"),
                Some("diarization_model"),
            ));
        }
        let segments = transcript.segments.clone();
        let speakers: Vec<usize> = segments
            .iter()
            .map(|s| s.speaker.unwrap_or(0) as usize)
            .collect();
        return render_own_segments(&request, transcript, &segments, Some(&speakers));
    }
    let (hook, windowed) = noting_windows(None);
    // one upload, both models over it at once
    let (transcript, diarization) = futures::join!(
        run(
            state,
            &request.model,
            repr.clone(),
            speech(audio.clone(), Some(hook))
        ),
        speaker_turns(state, &diarizer, audio.clone()),
    );
    let (Response::Transcription(transcript), Response::Diarization(diarization)) =
        (transcript?, diarization?)
    else {
        return Err(unexpected(state));
    };
    // a model's own segments take the diarizer's speakers by overlap, as its words would
    if transcript.words.is_empty() && !transcript.segments.is_empty() {
        let segments = transcript.segments.clone();
        let spans: Vec<TimedText> = segments
            .iter()
            .map(|s| TimedText {
                text: s.text.clone(),
                start: s.start,
                end: s.end,
            })
            .collect();
        let speakers = word_speakers(&spans, &diarization.segments);
        return render_own_segments(&request, transcript, &segments, Some(&speakers));
    }
    let ctx = PassContext {
        state,
        model: &request.model,
        repr,
        options: &options,
        windowed: windowed.load(std::sync::atomic::Ordering::Relaxed),
        canceled: None,
        enabled: request.overlap_pass != Some(false),
    };
    let (transcript, speakers) =
        overlap_pass(ctx, audio, transcript, &diarization.segments).await?;
    render_transcript(&request, transcript, Some(&speakers))
}

pub(crate) fn translation_unspoken() -> ApiError {
    ApiError::new(
        ApiErrorKind::InvalidRequest,
        "`wav` and `pcm` are of a spoken translation, from a model that speaks it (Hibiki)",
        Some("invalid_response_format"),
        Some("response_format"),
    )
}

/// With `language_model` and no `language`, the language identified in `audio`'s first minute becomes the request's;
/// whether it did.
pub(crate) async fn identify_language_of(
    state: &SharedInferenceRsState,
    request: &mut TranscriptionRequest,
    audio: &AudioInput,
) -> Result<bool, ApiError> {
    let (None, Some(model)) = (&request.language, request.language_model.clone()) else {
        return Ok(false);
    };
    let lid_request = LanguageIdRequest {
        model: model.clone(),
        ..LanguageIdRequest::new()
    };
    let repr = serde_json::to_string(&lid_request).map_err(|_| ApiError::internal())?;
    let read =
        LANGUAGE_ID_MAX_SECONDS * audio.sample_rate as usize * usize::from(audio.channels.max(1));
    let head = AudioInput {
        samples: audio.samples[..audio.samples.len().min(read)].to_vec(),
        ..*audio
    };
    let identified = spoken_language(state, &model, repr, head)
        .await
        .map_err(|error| {
            ApiError::new(
                ApiErrorKind::InvalidRequest,
                format!("`language_model` `{model}`: {}", error.message),
                Some("language_id_failed"),
                Some("language_model"),
            )
        })?;
    request.language = identified
        .languages
        .first()
        .map(|top| top.language.code.clone());
    Ok(true)
}

/// The decoding a transcription request asks for, over the whole audio.
pub(crate) fn decode_options(request: &TranscriptionRequest) -> TranscriptionOptions {
    TranscriptionOptions {
        language: request.language.clone(),
        beam_size: request.beam_size,
        patience: request.patience,
        temperature: request.temperature,
        prompt: request.prompt.clone(),
        condition_on_previous_text: request.condition_on_previous_text,
        translate: request.task == TranscriptionTask::Translate,
        speak: request.response_format.speech().is_some(),
        transcript_mode: request.transcript_mode.clone(),
        ..TranscriptionOptions::default()
    }
}

pub(crate) fn check_beam(request: &TranscriptionRequest) -> Result<(), ApiError> {
    let invalid = |message: String, field: &'static str| {
        Err(ApiError::new(
            ApiErrorKind::InvalidRequest,
            message,
            Some("invalid_decoding"),
            Some(field),
        ))
    };
    if request
        .beam_size
        .is_some_and(|b| !(1..=MAX_BEAM_SIZE).contains(&b))
    {
        return invalid(
            format!("`beam_size` must be 1 to {MAX_BEAM_SIZE}"),
            "beam_size",
        );
    }
    if request
        .patience
        .is_some_and(|p| !(p.is_finite() && p > 0.0))
    {
        return invalid("`patience` must be above 0".to_string(), "patience");
    }
    if request
        .temperature
        .is_some_and(|t| !(0.0..=1.0).contains(&t))
    {
        return invalid("`temperature` must be 0 to 1".to_string(), "temperature");
    }
    Ok(())
}

// a diarization model's speaker turns over the clip
pub(crate) async fn speaker_turns(
    state: &SharedInferenceRsState,
    diarizer: &str,
    audio: AudioInput,
) -> Result<Response, ApiError> {
    let diarization_request = DiarizationRequest {
        model: diarizer.to_string(),
        threshold: None,
        response_format: Default::default(),
        return_probabilities: false,
    };
    let repr = serde_json::to_string(&diarization_request).map_err(|_| ApiError::internal())?;
    let turns = RequestMessage::Diarization {
        audio,
        options: DiarizationOptions { threshold: None },
        progress: None,
    };
    run(state, diarizer, repr, turns).await
}

// speakers attach to timed words
fn require_words(transcript: &Transcription) -> Result<(), ApiError> {
    if transcript.words.is_empty() && !transcript.text.is_empty() {
        return Err(ApiError::new(
            ApiErrorKind::InvalidRequest,
            "`diarization_model` needs word timestamps, which this model does not give",
            Some("diarization_unsupported"),
            Some("diarization_model"),
        ));
    }
    Ok(())
}

// how an audio-in decoder is asked for its transcript: the prompt and the parse of its answer, and whether its
// alignment head times the words
struct TranscriptPlan {
    prompt: fn(Option<&str>, Option<&str>) -> anyhow::Result<String>,
    parse: fn(&str) -> TranscriptText,
    timings: bool,
}

// An audio-in decoder's transcript: its transcription prompt around the clip, decoded greedily, the answer parsed;
// with each timed word's speaker tag, when the answer carries them.
async fn decode_transcript(
    state: &SharedInferenceRsState,
    request: &TranscriptionRequest,
    repr: String,
    audio: AudioInput,
    plan: TranscriptPlan,
) -> Result<(Transcription, Vec<Option<u32>>, Vec<TimedSegment>), ApiError> {
    let prompt =
        (plan.prompt)(request.language.as_deref(), request.prompt.as_deref()).map_err(|error| {
            ApiError::new(
                ApiErrorKind::InvalidRequest,
                error.to_string(),
                Some("unsupported_language"),
                Some("language"),
            )
        })?;
    let tokens = crate::operations::tokenize(
        state,
        TokenizeRequest {
            text: prompt,
            add_special_tokens: false,
            model: (request.model != DEFAULT_MODEL_ID).then(|| request.model.clone()),
        },
    )
    .await?
    .tokens;
    let duration = audio.samples.len() as f64
        / (f64::from(audio.sample_rate) * f64::from(audio.channels.max(1)));
    let sampling = SamplingParams {
        max_len: Some(transcript_token_budget(duration)),
        ..SamplingParams::deterministic()
    };
    let aligned = plan.timings.then(|| audio.clone());
    let message = RequestMessage::MultimodalTokens {
        tokens,
        images: Vec::new(),
        audios: vec![audio],
    };
    InferenceRs::maybe_log_request(state.clone(), repr);
    let Response::CompletionDone(done) =
        dispatch(state, &request.model, message, sampling, None).await?
    else {
        return Err(unexpected(state));
    };
    let answer = done
        .choices
        .first()
        .map(|choice| choice.text.as_str())
        .unwrap_or_default();
    let parsed = (plan.parse)(answer);
    let aligned = match (aligned, &request.alignment_model) {
        // a forced aligner reads the transcript alone
        (Some(audio), Some(aligner)) => {
            force_align(state, request, aligner, audio, &parsed.text).await?
        }
        // the answer as written: its speaker tags attribute the words
        (Some(audio), None) => align_transcript(state, request, audio, answer.trim()).await,
        (None, _) => Vec::new(),
    };
    let tags = aligned.iter().map(|word| word.speaker).collect();
    let words = aligned
        .into_iter()
        .map(|word| TimedText {
            text: word.text,
            start: word.start,
            end: word.end,
        })
        .collect();
    let transcript = Transcription {
        segments: Vec::new(),
        text: parsed.text,
        tokens: Vec::new(),
        words,
        duration,
        language: parsed.language,
        spoken: None,
    };
    Ok((transcript, tags, parsed.segments))
}

// whether a response shows when its words were spoken: subtitles, or a verbose response with words or segments
fn wants_timings(request: &TranscriptionRequest) -> bool {
    match request.response_format {
        TranscriptionResponseFormat::Srt | TranscriptionResponseFormat::Vtt => true,
        TranscriptionResponseFormat::VerboseJson => !request.timestamp_granularities.is_empty(),
        TranscriptionResponseFormat::Json
        | TranscriptionResponseFormat::Text
        | TranscriptionResponseFormat::Wav
        | TranscriptionResponseFormat::Pcm => false,
    }
}

// an audio-in decoder's transcript timed by its alignment head; none from a model without one, or that fails to align
// it (the transcript stands as one segment)
async fn align_transcript(
    state: &SharedInferenceRsState,
    request: &TranscriptionRequest,
    audio: AudioInput,
    transcript: &str,
) -> Vec<AlignedWord> {
    let (response, mut words) = tokio::sync::mpsc::channel(1);
    let alignment = Request::WordTimestamps(WordTimestampsRequest {
        audio,
        transcript: transcript.to_string(),
        language: request.language.clone(),
        response,
    });
    let model = (request.model != DEFAULT_MODEL_ID).then_some(request.model.as_str());
    if let Err(error) = send_request_with_model(state, alignment, model).await {
        tracing::warn!("word timestamps: {error}");
        return Vec::new();
    }
    match words.recv().await {
        Some(Ok(words)) => words.unwrap_or_default(),
        Some(Err(error)) => {
            tracing::warn!("word timestamps: {error:#}");
            Vec::new()
        }
        None => Vec::new(),
    }
}

// `transcript` timed by the forced aligner `aligner` names; its failure is the request's, which asked for it
async fn force_align(
    state: &SharedInferenceRsState,
    request: &TranscriptionRequest,
    aligner: &str,
    audio: AudioInput,
    transcript: &str,
) -> Result<Vec<AlignedWord>, ApiError> {
    let invalid = |message: String| {
        ApiError::new(
            ApiErrorKind::InvalidRequest,
            message,
            Some("alignment_failed"),
            Some("alignment_model"),
        )
    };
    let (response, mut words) = tokio::sync::mpsc::channel(1);
    let alignment = Request::WordTimestamps(WordTimestampsRequest {
        audio,
        transcript: transcript.to_string(),
        language: request.language.clone(),
        response,
    });
    send_request_with_model(state, alignment, Some(aligner))
        .await
        .map_err(|error| invalid(format!("`alignment_model`: {error}")))?;
    match words.recv().await {
        Some(Ok(Some(words))) => Ok(words),
        Some(Ok(None)) => Err(invalid(format!(
            "`alignment_model` `{aligner}` does not time transcripts"
        ))),
        Some(Err(error)) => Err(invalid(format!("{error:#}"))),
        None => Err(ApiError::internal()),
    }
}

// generous for speech: a fast speaker's words run under four tokens a second
fn transcript_token_budget(seconds: f64) -> usize {
    TRANSCRIPT_BASE_TOKENS + (seconds.max(0.0) * TRANSCRIPT_TOKENS_PER_SECOND).ceil() as usize
}

// each word's speaker: the turn it overlaps most, else the turn nearest its middle; 0 without any turns
pub(crate) fn word_speakers(words: &[TimedText], turns: &[SpeakerSegment]) -> Vec<usize> {
    words
        .iter()
        .map(|word| {
            let middle = (word.start + word.end) / 2.0;
            let score = |turn: &SpeakerSegment| {
                let overlap = word.end.min(turn.end) - word.start.max(turn.start);
                let gap = (turn.start - middle).max(middle - turn.end).max(0.0);
                if overlap > 0.0 { overlap } else { -gap }
            };
            turns
                .iter()
                .max_by(|a, b| score(a).total_cmp(&score(b)))
                .map_or(0, |turn| turn.speaker)
        })
        .collect()
}

/// `speakers` gives each word's diarized speaker, when the request diarized.
pub(crate) fn render_transcript(
    request: &TranscriptionRequest,
    transcript: Transcription,
    speakers: Option<&[usize]>,
) -> Result<TranscriptionOutput, ApiError> {
    // a model that times its own segments gives them
    if transcript.words.is_empty() && !transcript.segments.is_empty() {
        let own = transcript.segments.clone();
        return render_own_segments(request, transcript, &own, None);
    }
    // a model without word timings gives its whole transcript as one segment
    let segments = if transcript.words.is_empty() && !transcript.text.is_empty() {
        vec![TranscriptionSegment {
            id: 0,
            start: 0.0,
            end: transcript.duration,
            text: transcript.text.clone(),
            speaker: None,
        }]
    } else {
        transcript_segments(&transcript.text, &transcript.words, speakers)
    };
    render_segments(request, transcript, segments, speakers)
}

// the segments a model timed itself, each with its speaker when the request diarized
fn render_own_segments(
    request: &TranscriptionRequest,
    transcript: Transcription,
    own: &[TimedSegment],
    speakers: Option<&[usize]>,
) -> Result<TranscriptionOutput, ApiError> {
    let segments = own
        .iter()
        .enumerate()
        .map(|(id, s)| TranscriptionSegment {
            id,
            start: s.start,
            end: s.end,
            text: s.text.clone(),
            speaker: speakers.map(|speakers| speakers[id]),
        })
        .collect();
    render_segments(request, transcript, segments, None)
}

// the response in the request's format; `speakers` gives each word's speaker
fn render_segments(
    request: &TranscriptionRequest,
    transcript: Transcription,
    segments: Vec<TranscriptionSegment>,
    speakers: Option<&[usize]>,
) -> Result<TranscriptionOutput, ApiError> {
    let format = request.response_format;
    if let Some(speech) = format.speech() {
        let spoken = transcript.spoken.ok_or_else(translation_unspoken)?;
        let rate = spoken.sample_rate as usize;
        return Ok(TranscriptionOutput {
            body: transcript.text,
            audio: Some(encode_speech(speech, &spoken.samples, rate, 1)?),
            content_type: speech.audio_content_type(rate, 1, PCM_SAMPLE_FORMAT),
        });
    }
    let body = match format {
        TranscriptionResponseFormat::Wav | TranscriptionResponseFormat::Pcm => {
            unreachable!("spoken above")
        }
        TranscriptionResponseFormat::Json => serde_json::to_string(&TranscriptionResponse {
            text: transcript.text,
        })
        .map_err(|_| ApiError::internal())?,
        TranscriptionResponseFormat::Text => transcript.text,
        TranscriptionResponseFormat::Srt => transcript_srt(&segments),
        TranscriptionResponseFormat::Vtt => transcript_vtt(&segments),
        TranscriptionResponseFormat::VerboseJson => {
            let words = request
                .timestamp_granularities
                .contains(&TimestampGranularity::Word)
                .then(|| {
                    transcript
                        .words
                        .iter()
                        .enumerate()
                        .map(|(i, w)| TranscriptionWord {
                            word: w.text.clone(),
                            start: w.start,
                            end: w.end,
                            speaker: speakers.map(|speakers| speakers[i]),
                        })
                        .collect()
                });
            serde_json::to_string(&VerboseTranscriptionResponse {
                task: TRANSCRIBE_TASK.to_string(),
                // the model's own, where it identifies one; otherwise a language the client named, echoed
                language: transcript
                    .language
                    .clone()
                    .or_else(|| request.language.clone()),
                duration: transcript.duration,
                text: transcript.text,
                words,
                segments,
            })
            .map_err(|_| ApiError::internal())?
        }
    };
    Ok(TranscriptionOutput {
        body,
        audio: None,
        content_type: format.content_type().to_string(),
    })
}

// a segment ends after a word closing a sentence, before a pause long enough to be one, and where the speaker changes;
// words join as they do in `text`, which Chinese and Japanese write without spaces
fn transcript_segments(
    text: &str,
    words: &[TimedText],
    speakers: Option<&[usize]>,
) -> Vec<TranscriptionSegment> {
    let mut segments: Vec<TranscriptionSegment> = Vec::new();
    let mut open = false;
    let mut rest = text;
    for (i, word) in words.iter().enumerate() {
        let unspaced = rest.strip_prefix(word.text.trim());
        rest = unspaced
            .or_else(|| rest.trim_start().strip_prefix(word.text.trim()))
            .unwrap_or(rest);
        let speaker = speakers.map(|speakers| speakers[i]);
        let pause = segments.last().is_some_and(|s| {
            word.start - s.end >= SEGMENT_PAUSE_SECONDS
                || word.end - s.start > MAX_SEGMENT_SECONDS
                || s.speaker != speaker
        });
        match segments.last_mut() {
            Some(segment) if open && !pause => {
                if unspaced.is_none() {
                    segment.text.push(' ');
                }
                segment.text.push_str(&word.text);
                segment.end = word.end;
            }
            _ => segments.push(TranscriptionSegment {
                id: segments.len(),
                start: word.start,
                end: word.end,
                text: word.text.clone(),
                speaker,
            }),
        }
        open = !word.text.ends_with(SENTENCE_ENDS);
    }
    segments
}

/// Speech segments of encoded `audio` from a voice activity model.
pub(crate) fn detect_voice_activity<'a>(
    state: &'a SharedInferenceRsState,
    request: VoiceActivityRequest,
    audio: &'a [u8],
) -> BoxFuture<'a, Result<VoiceActivityResponse, ApiError>> {
    Box::pin(detect_voice_activity_inner(state, request, audio))
}

async fn detect_voice_activity_inner(
    state: &SharedInferenceRsState,
    request: VoiceActivityRequest,
    audio: &[u8],
) -> Result<VoiceActivityResponse, ApiError> {
    validate_segment_request(&request)?;
    let audio = decode_speech(state, &[request.model.as_str()], audio).await?;
    let defaults = SegmentOptions::default();
    let options = SegmentOptions {
        threshold: request.threshold.unwrap_or(defaults.threshold),
        neg_threshold: request.neg_threshold.or(defaults.neg_threshold),
        min_speech_duration_ms: request
            .min_speech_duration_ms
            .unwrap_or(defaults.min_speech_duration_ms),
        max_speech_duration_s: request
            .max_speech_duration_s
            .or(defaults.max_speech_duration_s),
        min_silence_duration_ms: request
            .min_silence_duration_ms
            .unwrap_or(defaults.min_silence_duration_ms),
        speech_pad_ms: request.speech_pad_ms.unwrap_or(defaults.speech_pad_ms),
        ..defaults
    };
    let repr = serde_json::to_string(&request).map_err(|_| ApiError::internal())?;
    let messages = RequestMessage::VoiceActivity { audio, options };
    match run(state, &request.model, repr, messages).await? {
        Response::VoiceActivity(activity) => Ok(voice_activity_response(
            activity,
            request.return_probabilities,
        )),
        _ => Err(unexpected(state)),
    }
}

// durations and pads are lengths of time; a negative one would invert segments the reference never produces
fn validate_segment_request(request: &VoiceActivityRequest) -> Result<(), ApiError> {
    let lengths = [
        ("min_speech_duration_ms", request.min_speech_duration_ms),
        ("min_silence_duration_ms", request.min_silence_duration_ms),
        ("speech_pad_ms", request.speech_pad_ms),
    ];
    for (param, value) in lengths {
        if value.is_some_and(|v| v < 0.0) {
            return Err(ApiError::new(
                ApiErrorKind::InvalidRequest,
                format!("`{param}` must be zero or more"),
                Some("invalid_segment_option"),
                Some(param),
            ));
        }
    }
    if request.max_speech_duration_s.is_some_and(|v| v <= 0.0) {
        return Err(ApiError::new(
            ApiErrorKind::InvalidRequest,
            "`max_speech_duration_s` must be more than zero",
            Some("invalid_segment_option"),
            Some("max_speech_duration_s"),
        ));
    }
    Ok(())
}

fn voice_activity_response(activity: VoiceActivity, probabilities: bool) -> VoiceActivityResponse {
    VoiceActivityResponse {
        duration: activity.duration,
        segments: activity
            .segments
            .iter()
            .map(|s| SpeechSegment {
                start: s.start,
                end: s.end,
            })
            .collect(),
        chunk_seconds: activity.chunk_seconds,
        probabilities: probabilities.then_some(activity.probabilities),
    }
}

/// The spoken language of encoded `audio`, from a language identification model.
pub(crate) fn identify_language<'a>(
    state: &'a SharedInferenceRsState,
    request: LanguageIdRequest,
    audio: &'a [u8],
) -> BoxFuture<'a, Result<LanguageIdResponse, ApiError>> {
    Box::pin(identify_language_inner(state, request, audio))
}

async fn identify_language_inner(
    state: &SharedInferenceRsState,
    request: LanguageIdRequest,
    audio: &[u8],
) -> Result<LanguageIdResponse, ApiError> {
    let audio = decode_speech(state, &[request.model.as_str()], audio).await?;
    let repr = serde_json::to_string(&request).map_err(|_| ApiError::internal())?;
    let identified = spoken_language(state, &request.model, repr, audio).await?;
    let top_k = match request.top_k.unwrap_or(DEFAULT_LANGUAGE_TOP_K) {
        0 => identified.languages.len(),
        k => k,
    };
    let top = identified
        .languages
        .first()
        .ok_or_else(ApiError::internal)?;
    Ok(LanguageIdResponse {
        language: top.language.code.clone(),
        probability: top.probability,
        ambiguous: top.probability < AMBIGUOUS_BELOW,
        duration: identified.duration,
        languages: identified
            .languages
            .iter()
            .take(top_k)
            .map(|scored| LanguageScore {
                language: scored.language.code.clone(),
                name: scored.language.name.clone(),
                probability: scored.probability,
            })
            .collect(),
        embedding: request.return_embedding.then_some(identified.embedding),
    })
}

// a language identifier's posterior over decoded audio
pub(crate) async fn spoken_language(
    state: &SharedInferenceRsState,
    model: &str,
    repr: String,
    audio: AudioInput,
) -> Result<LanguageIdentification, ApiError> {
    match run(state, model, repr, RequestMessage::LanguageId { audio }).await? {
        Response::LanguageId(identified) => Ok(identified),
        _ => Err(unexpected(state)),
    }
}

/// Who speaks when in encoded `audio`, from a diarization model, as JSON or RTTM.
pub(crate) fn diarize<'a>(
    state: &'a SharedInferenceRsState,
    request: DiarizationRequest,
    audio: &'a [u8],
) -> BoxFuture<'a, Result<DiarizationOutput, ApiError>> {
    Box::pin(diarize_inner(state, request, audio))
}

async fn diarize_inner(
    state: &SharedInferenceRsState,
    request: DiarizationRequest,
    audio: &[u8],
) -> Result<DiarizationOutput, ApiError> {
    if request.threshold.is_some_and(|t| !(0.0..=1.0).contains(&t)) {
        return Err(ApiError::new(
            ApiErrorKind::InvalidRequest,
            "`threshold` must be a probability, from 0 to 1",
            Some("invalid_threshold"),
            Some("threshold"),
        ));
    }
    let audio = decode_speech(state, &[request.model.as_str()], audio).await?;
    let repr = serde_json::to_string(&request).map_err(|_| ApiError::internal())?;
    let messages = RequestMessage::Diarization {
        audio,
        options: DiarizationOptions {
            threshold: request.threshold,
        },
        progress: None,
    };
    match run(state, &request.model, repr, messages).await? {
        Response::Diarization(diarization) => render_diarization(&request, diarization),
        _ => Err(unexpected(state)),
    }
}

pub(crate) fn render_diarization(
    request: &DiarizationRequest,
    diarization: Diarization,
) -> Result<DiarizationOutput, ApiError> {
    let segments: Vec<DiarizationSegment> = diarization
        .segments
        .iter()
        .map(|s| DiarizationSegment {
            speaker: s.speaker,
            start: s.start,
            end: s.end,
        })
        .collect();
    let format = request.response_format;
    let body = match format {
        DiarizationResponseFormat::Rttm => diarization_rttm(&segments),
        DiarizationResponseFormat::Json => {
            let probabilities = request.return_probabilities.then(|| {
                diarization
                    .probabilities
                    .chunks(diarization.num_speakers)
                    .map(<[f32]>::to_vec)
                    .collect()
            });
            serde_json::to_string(&DiarizationResponse {
                duration: diarization.duration,
                num_speakers: diarization.num_speakers,
                segments,
                frame_seconds: diarization.frame_seconds,
                probabilities,
            })
            .map_err(|_| ApiError::internal())?
        }
    };
    Ok(DiarizationOutput {
        body,
        content_type: format.content_type(),
    })
}

// the voice to clone: `reference_audio` decoded to mono, with `reference_text`
fn speech_reference(
    request: &SpeechGenerationRequest,
) -> Result<Option<std::sync::Arc<SpeechReference>>, ApiError> {
    let invalid = |message: String| {
        ApiError::new(
            ApiErrorKind::InvalidRequest,
            message,
            Some("invalid_audio"),
            Some("reference_audio"),
        )
    };
    let Some(encoded) = &request.reference_audio else {
        if request.reference_text.is_some() {
            return Err(invalid(
                "`reference_text` needs the `reference_audio` it transcribes".to_string(),
            ));
        }
        return Ok(None);
    };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded.trim())
        .map_err(|e| invalid(format!("`reference_audio` is not base64: {e}")))?;
    let audio = AudioInput::from_bytes(&bytes)
        .map_err(|e| invalid(format!("The reference audio could not be decoded: {e}")))?;
    Ok(Some(std::sync::Arc::new(SpeechReference {
        pcm: audio.to_mono(),
        sample_rate: audio.sample_rate,
        text: request.reference_text.clone(),
    })))
}

/// Speech audio decoded off the runtime to mono as it reads, at the rate the named speech models take (the highest when
/// they differ, so each resamples at most once and the common case not at all), or for any other model at its own rate
/// up to [`MAX_SPEECH_RATE`].
pub(crate) async fn decode_speech(
    state: &SharedInferenceRsState,
    models: &[&str],
    audio: &[u8],
) -> Result<AudioInput, ApiError> {
    let rate = speech_rate(state, models);
    let bytes = audio.to_vec();
    tokio::task::spawn_blocking(move || decode_audio(bytes, rate))
        .await
        .map_err(|_| ApiError::internal())?
}

/// The rate the named speech models take their audio at, the highest when they differ; `None` when none is one.
pub(crate) fn speech_rate(state: &SharedInferenceRsState, models: &[&str]) -> Option<u32> {
    models
        .iter()
        .filter_map(|&m| {
            let id = (m != DEFAULT_MODEL_ID).then_some(m);
            state.speech_sample_rate(id).ok().flatten()
        })
        .max()
}

pub(crate) fn decode_audio(audio: Vec<u8>, rate: Option<u32>) -> Result<AudioInput, ApiError> {
    match rate {
        Some(rate) => AudioInput::from_bytes_mono_at(audio, rate, MAX_SPEECH_SECONDS),
        None => AudioInput::from_bytes_mono(audio, MAX_SPEECH_RATE, MAX_SPEECH_SECONDS),
    }
    .map_err(audio_error)
}

pub(crate) fn audio_error(error: anyhow::Error) -> ApiError {
    ApiError::new(
        ApiErrorKind::InvalidRequest,
        format!("The audio could not be decoded: {error}"),
        Some("invalid_audio"),
        Some("file"),
    )
}

fn encode_speech(
    format: AudioResponseFormat,
    pcm: &[f32],
    rate: usize,
    channels: usize,
) -> Result<Vec<u8>, ApiError> {
    Ok(match format {
        AudioResponseFormat::Pcm => speech_utils::pcm16_bytes(pcm),
        AudioResponseFormat::Wav => {
            let mut buf = Vec::new();
            speech_utils::write_pcm_as_wav(&mut buf, pcm, rate as u32, channels as u16)
                .map_err(|_| ApiError::internal())?;
            buf
        }
        _ => unreachable!("only wav and pcm pass validation"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm_is_little_endian_i16_and_wav_carries_a_riff_header() {
        let pcm = [0.0_f32, 1.0, -1.0];
        let bytes = encode_speech(AudioResponseFormat::Pcm, &pcm, 24_000, 1).unwrap();
        let samples: Vec<i16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| i16::from_le_bytes(*pair))
            .collect();
        assert_eq!(samples, [0, i16::MAX, -i16::MAX]);

        let wav = encode_speech(AudioResponseFormat::Wav, &pcm, 24_000, 1).unwrap();
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
    }

    fn word(text: &str, start: f64, end: f64) -> TimedText {
        TimedText {
            text: text.into(),
            start,
            end,
        }
    }

    // an audio-in decoder's transcript has no word timings: its subtitles are the whole clip as one cue
    #[test]
    fn a_transcript_without_words_is_one_segment() -> anyhow::Result<()> {
        let request = TranscriptionRequest::new(TranscriptionResponseFormat::Srt);
        let transcript = Transcription {
            segments: Vec::new(),
            text: "The quick brown fox.".to_string(),
            tokens: Vec::new(),
            words: Vec::new(),
            duration: 2.5,
            language: Some("english".to_string()),
            spoken: None,
        };
        let srt =
            render_transcript(&request, transcript, None).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        assert_eq!(
            srt.body.trim(),
            "1\n00:00:00,000 --> 00:00:02,500\nThe quick brown fox."
        );
        Ok(())
    }

    // a model's own segments are the response's, with their speakers only when the request diarized
    #[test]
    fn a_models_own_segments_render_as_it_timed_them() -> anyhow::Result<()> {
        let own = [
            TimedSegment {
                start: 0.0,
                end: 2.5,
                speaker: Some(0),
                text: "Hello there.".to_string(),
            },
            TimedSegment {
                start: 2.7,
                end: 4.0,
                speaker: Some(1),
                text: "Hi.".to_string(),
            },
        ];
        let transcript = Transcription {
            segments: Vec::new(),
            text: "Hello there. Hi.".to_string(),
            tokens: Vec::new(),
            words: Vec::new(),
            duration: 4.0,
            language: None,
            spoken: None,
        };
        let request = TranscriptionRequest::new(TranscriptionResponseFormat::VerboseJson);
        let speakers = [0, 1];
        for diarized in [None, Some(&speakers[..])] {
            let out = render_own_segments(&request, transcript.clone(), &own, diarized)?;
            let parsed: VerboseTranscriptionResponse = serde_json::from_str(&out.body)?;
            let spans: Vec<(f64, f64, Option<usize>)> = parsed
                .segments
                .iter()
                .map(|s| (s.start, s.end, s.speaker))
                .collect();
            let speaker = |i: usize| diarized.map(|_| i);
            assert_eq!(spans, [(0.0, 2.5, speaker(0)), (2.7, 4.0, speaker(1))]);
        }
        let srt = TranscriptionRequest::new(TranscriptionResponseFormat::Srt);
        let out = render_own_segments(&srt, transcript, &own, None)?;
        assert!(
            out.body.contains("00:00:02,700 --> 00:00:04,000"),
            "{}",
            out.body
        );
        Ok(())
    }

    #[test]
    fn segments_join_words_as_the_transcript_does() {
        let joined = |text: &str, words: &[&str]| {
            let words: Vec<TimedText> = words.iter().map(|w| word(w, 0.0, 0.1)).collect();
            let segments = transcript_segments(text, &words, None);
            segments.into_iter().map(|s| s.text).collect::<Vec<_>>()
        };
        let kana = "\u{3053}\u{308c}AI\u{3002}";
        let pieces = ["\u{3053}\u{308c}", "A", "I\u{3002}"];
        assert_eq!(joined(kana, &pieces), [kana]);
        assert_eq!(joined("one two", &["one", "two"]), ["one two"]);
        // words written otherwise than the text keep the space
        assert_eq!(joined("$5 now", &["five", "now"]), ["five now"]);
    }

    // a sentence end closes a segment, and so does a pause of SEGMENT_PAUSE_SECONDS mid-sentence
    #[test]
    fn segments_close_at_sentence_ends_and_long_pauses() {
        let words = [
            word("Well,", 0.32, 0.56),
            word("hello.", 0.64, 1.0),
            word("Then", 1.1, 1.3),
            word("after", 3.0, 3.2),
            word("a", 3.2, 3.3),
            word("pause?", 3.3, 3.6),
        ];
        let segments = transcript_segments("", &words, None);
        let spans: Vec<(&str, f64, f64)> = segments
            .iter()
            .map(|s| (s.text.as_str(), s.start, s.end))
            .collect();
        assert_eq!(
            spans,
            [
                ("Well, hello.", 0.32, 1.0),
                ("Then", 1.1, 1.3),
                ("after a pause?", 3.0, 3.6)
            ]
        );
        assert_eq!(segments.iter().map(|s| s.id).collect::<Vec<_>>(), [0, 1, 2]);
    }

    // a word goes to the turn it overlaps most, a word in no turn to the nearest, and segments break at the change
    #[test]
    fn diarized_words_split_segments_by_speaker() {
        let words = [
            word("Hello", 0.0, 0.4),
            word("there", 0.5, 0.9),
            word("Hi", 1.0, 1.2),
            word("back.", 1.25, 1.6),
            word("Gap", 5.0, 5.2),
        ];
        let turns = [
            SpeakerSegment {
                speaker: 0,
                start: 0.0,
                end: 0.95,
            },
            SpeakerSegment {
                speaker: 1,
                start: 0.85,
                end: 1.7,
            },
            SpeakerSegment {
                speaker: 0,
                start: 6.0,
                end: 7.0,
            },
        ];
        let speakers = word_speakers(&words, &turns);
        assert_eq!(speakers, [0, 0, 1, 1, 0]);
        let segments = transcript_segments("", &words, Some(&speakers));
        let spans: Vec<(&str, Option<usize>)> = segments
            .iter()
            .map(|s| (s.text.as_str(), s.speaker))
            .collect();
        assert_eq!(
            spans,
            [
                ("Hello there", Some(0)),
                ("Hi back.", Some(1)),
                ("Gap", Some(0))
            ]
        );
        assert!(
            inference_protocol::openai::transcript_vtt(&segments).contains("<v Speaker 1>Hi back.")
        );
        assert!(
            inference_protocol::openai::transcript_srt(&segments)
                .contains("Speaker 0: Hello there")
        );
    }

    // unpunctuated speech with no pause still breaks into segments of at most MAX_SEGMENT_SECONDS
    #[test]
    fn unpunctuated_speech_is_cut_into_bounded_segments() {
        let words: Vec<TimedText> = (0..100)
            .map(|i| word("word", i as f64, i as f64 + 0.9))
            .collect();
        let segments = transcript_segments("", &words, None);
        assert!(segments.len() > 1);
        assert!(
            segments
                .iter()
                .all(|s| s.end - s.start <= MAX_SEGMENT_SECONDS)
        );
    }
}
