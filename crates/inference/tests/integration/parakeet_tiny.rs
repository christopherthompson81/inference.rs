//! Parakeet and the streaming Nemotron ASR through the engine on tiny random-weight checkpoints: each head, each
//! response format, the language prompt, request errors.

use inference::{
    ApiErrorKind, ModelDType, TimestampGranularity, TranscriptionModelBuilder,
    TranscriptionRequest, TranscriptionResponse, TranscriptionResponseFormat,
    TranscriptionSessionRequest, VerboseTranscriptionResponse,
};

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../support/audiocpp_package.rs"]
mod package;
#[path = "../support/parakeet_tiny.rs"]
mod support;
use support::{
    HEADS, LANGUAGES, MULTI_LANGUAGES, PROMPTED, SHARED_PIECE, language_pieces,
    tiny_multisoftmax_nemo, tiny_parakeet_checkpoint, tiny_parakeet_gguf, tiny_parakeet_nemo,
};

// off the model's 16 kHz, so the request is resampled
const RATE: u32 = 22_050;
const SECONDS: f64 = 1.5;
const CHIRP_START_HZ: f64 = 200.0;
const CHIRP_RISE_HZ: f64 = 600.0;
const AMPLITUDE: f64 = 0.4;
// past the encoder's 512-frame attention block, 41 s at 80 ms a frame
const LONG_SECONDS: f64 = 45.0;
const REPEATS: usize = 1;
// under the two 10 ms feature frames the model needs
const SHORT_SECONDS: f64 = 0.01;
// the resampler's filter shortens the audio by a few samples
const DURATION_TOLERANCE: f64 = 0.01;

fn chirp_wav() -> Vec<u8> {
    chirp_wav_of(SECONDS)
}

fn chirp_wav_of(seconds: f64) -> Vec<u8> {
    let n = (seconds * f64::from(RATE)) as usize;
    let pcm: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / f64::from(RATE);
            let phase =
                2.0 * std::f64::consts::PI * (CHIRP_START_HZ * t + CHIRP_RISE_HZ * t * t / 2.0);
            (AMPLITUDE * phase.sin()) as f32
        })
        .collect();
    let mut wav = Vec::new();
    inference_models_speech::utils::write_pcm_as_wav(&mut wav, &pcm, RATE, 1).unwrap();
    wav
}

fn request(format: TranscriptionResponseFormat) -> TranscriptionRequest {
    let mut request = TranscriptionRequest::new(format);
    request.timestamp_granularities =
        vec![TimestampGranularity::Word, TimestampGranularity::Segment];
    request
}

async fn each_head_transcribes_into_each_format() -> anyhow::Result<()> {
    let wav = chirp_wav();
    for head in HEADS {
        let checkpoint = tiny_parakeet_checkpoint(head)?;
        let model = TranscriptionModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await?;

        let verbose = model
            .transcription(request(TranscriptionResponseFormat::VerboseJson), &wav)
            .await?;
        assert_eq!(verbose.content_type, "application/json", "{head}");
        let parsed: VerboseTranscriptionResponse = serde_json::from_str(&verbose.body)?;
        assert!(
            (parsed.duration - SECONDS).abs() < DURATION_TOLERANCE,
            "{head}: {}",
            parsed.duration
        );
        let words = parsed.words.as_deref().unwrap_or_default();
        // the seeded weights emit words under every head, so the timing checks below have something to check
        assert!(!words.is_empty(), "{head}");
        assert!(words.windows(2).all(|w| w[0].start <= w[1].start), "{head}");
        assert!(
            words
                .iter()
                .all(|w| w.start <= w.end && w.end <= parsed.duration + DURATION_TOLERANCE),
            "{head}"
        );
        let joined = words
            .iter()
            .map(|w| w.word.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(joined, parsed.text, "{head}");
        let segmented = parsed
            .segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(segmented, parsed.text, "{head}");

        let again = model
            .transcription(request(TranscriptionResponseFormat::VerboseJson), &wav)
            .await?;
        assert_eq!(
            again.body, verbose.body,
            "{head}: a repeat transcribes differently"
        );

        let text = model
            .transcription(request(TranscriptionResponseFormat::Text), &wav)
            .await?;
        assert_eq!(text.body, parsed.text, "{head}");
        let json = model
            .transcription(request(TranscriptionResponseFormat::Json), &wav)
            .await?;
        let json: TranscriptionResponse = serde_json::from_str(&json.body)?;
        assert_eq!(json.text, parsed.text, "{head}");
        let vtt = model
            .transcription(request(TranscriptionResponseFormat::Vtt), &wav)
            .await?;
        assert!(vtt.body.starts_with("WEBVTT"), "{head}");
        let srt = model
            .transcription(request(TranscriptionResponseFormat::Srt), &wav)
            .await?;
        assert_eq!(
            srt.content_type, "application/x-subrip; charset=utf-8",
            "{head}"
        );
        assert_eq!(
            srt.body.matches(" --> ").count(),
            parsed.segments.len(),
            "{head}"
        );
    }
    Ok(())
}

// On the default device (CUDA under `--features cuda`), past one attention block, the head repeats exactly. One test
// per head, so they run side by side: the transducer heads' greedy loops take seconds each on the GPU.
// a head added to HEADS needs its own test below
const _: () = assert!(HEADS.len() == 5);

async fn repeats_exactly_on_the_default_device(head: &str) -> anyhow::Result<()> {
    let wav = chirp_wav_of(LONG_SECONDS);
    let checkpoint = tiny_parakeet_checkpoint(head)?;
    let model = TranscriptionModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .build()
        .await?;
    let first = model
        .transcription(request(TranscriptionResponseFormat::VerboseJson), &wav)
        .await?
        .body;
    for _ in 0..REPEATS {
        let again = model
            .transcription(request(TranscriptionResponseFormat::VerboseJson), &wav)
            .await?;
        assert_eq!(again.body, first, "{head}");
    }
    Ok(())
}

async fn tdt_repeats_exactly_on_the_default_device() -> anyhow::Result<()> {
    repeats_exactly_on_the_default_device(HEADS[0]).await
}

async fn rnnt_repeats_exactly_on_the_default_device() -> anyhow::Result<()> {
    repeats_exactly_on_the_default_device(HEADS[1]).await
}

async fn ctc_repeats_exactly_on_the_default_device() -> anyhow::Result<()> {
    repeats_exactly_on_the_default_device(HEADS[2]).await
}

async fn streaming_repeats_exactly_on_the_default_device() -> anyhow::Result<()> {
    repeats_exactly_on_the_default_device(HEADS[3]).await
}

async fn prompted_streaming_repeats_exactly_on_the_default_device() -> anyhow::Result<()> {
    repeats_exactly_on_the_default_device(HEADS[4]).await
}

// clips of different lengths encoded together give each clip's frames as encoding it alone does: the padding never
// reaches attention or the depthwise convs (on the default device: CUDA under `--features cuda`)
async fn a_batch_encodes_each_clip_as_alone() -> anyhow::Result<()> {
    const BATCH_TOLERANCE: f32 = 1e-4;
    const CLIP_SECONDS: [f64; 3] = [2.0, 0.7, 3.3];
    let checkpoint = tiny_parakeet_checkpoint(HEADS[0])?;
    let dir = checkpoint.path();
    let files = inference_models_speech::parakeet::ParakeetFiles {
        config: dir.join("config.json"),
        processor_config: dir.join("processor_config.json"),
        tokenizer: dir.join("tokenizer.json"),
        weights: vec![dir.join("model.safetensors")],
    };
    let device = inference_tensor::Device::cuda_if_available(0)?;
    let model = inference_models_speech::parakeet::Parakeet::load(
        &files,
        &device,
        inference_tensor::DType::F32,
    )?;
    let rate = f64::from(model.sample_rate());
    let clips: Vec<Vec<f32>> = CLIP_SECONDS
        .iter()
        .enumerate()
        .map(|(c, seconds)| {
            (0..(seconds * rate) as usize)
                .map(|i| (0.3 * (i as f64 * (0.01 + 0.004 * c as f64)).sin()) as f32)
                .collect()
        })
        .collect();
    let pieces: Vec<&[f32]> = clips.iter().map(Vec::as_slice).collect();
    let batched = model.encode_batch(&pieces, None)?;
    for (clip, together) in pieces.iter().zip(&batched) {
        let alone = model.encode(clip, None)?;
        assert_eq!(together.dims(), alone.dims());
        let off = (together - &alone)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(off < BATCH_TOLERANCE, "{off}");
    }
    Ok(())
}

async fn undecodable_audio_is_an_invalid_request() -> anyhow::Result<()> {
    let checkpoint = tiny_parakeet_checkpoint(HEADS[0])?;
    let model = TranscriptionModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let err = model
        .transcription(
            request(TranscriptionResponseFormat::Json),
            b"not audio at all",
        )
        .await
        .expect_err("garbage bytes decoded");
    assert_eq!(err.kind, ApiErrorKind::InvalidRequest, "{err}");
    Ok(())
}

// requests that land in one engine step answer each on its own: a clip the model refuses fails only itself
async fn too_short_audio_fails_only_its_own_request() -> anyhow::Result<()> {
    let checkpoint = tiny_parakeet_checkpoint(HEADS[0])?;
    let model = TranscriptionModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let good = chirp_wav();
    let short = chirp_wav_of(SHORT_SECONDS);
    let (a, b, c) = tokio::join!(
        model.transcription(request(TranscriptionResponseFormat::Text), &good),
        model.transcription(request(TranscriptionResponseFormat::Text), &short),
        model.transcription(request(TranscriptionResponseFormat::Text), &good),
    );
    assert_eq!(a?.body, c?.body);
    let err = b.expect_err("a clip shorter than two feature frames transcribed");
    assert_eq!(err.kind, ApiErrorKind::InvalidRequest, "{err}");
    assert!(err.message.contains("too short"), "{err}");
    Ok(())
}

// Nemotron-3.5 takes the request's language as its prompt: it is reported back, it conditions the encoder, and a
// language outside the checkpoint's dictionary is refused for its own request alone
async fn a_prompted_model_takes_the_requested_language() -> anyhow::Result<()> {
    let checkpoint = tiny_parakeet_checkpoint(PROMPTED)?;
    let model = TranscriptionModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let wav = chirp_wav();
    let mut transcribed = Vec::new();
    for (language, _) in &LANGUAGES[..2] {
        let mut asked = request(TranscriptionResponseFormat::VerboseJson);
        asked.language = Some(language.to_string());
        let out = model.transcription(asked, &wav).await?;
        let parsed: VerboseTranscriptionResponse = serde_json::from_str(&out.body)?;
        assert_eq!(parsed.language.as_deref(), Some(*language));
        transcribed.push(parsed.text);
    }
    assert_ne!(
        transcribed[0], transcribed[1],
        "the prompt does not reach the encoder"
    );

    let mut unknown = request(TranscriptionResponseFormat::Text);
    unknown.language = Some("tlh".to_string());
    let err = model
        .transcription(unknown, &wav)
        .await
        .expect_err("a language outside the dictionary transcribed");
    assert_eq!(err.kind, ApiErrorKind::InvalidRequest, "{err}");
    assert!(err.message.contains("de-DE"), "{err}");
    Ok(())
}

// a multisoftmax model (IndicConformer's layout) decodes through the named language's joint and writes only that
// language's pieces, though the languages share one; it must be told a language it has
async fn a_multisoftmax_model_writes_only_the_named_language() -> anyhow::Result<()> {
    let (_dir, nemo) = tiny_multisoftmax_nemo()?;
    let model = TranscriptionModelBuilder::new(nemo.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let wav = chirp_wav_of(LONG_SECONDS / 4.0);
    let mut transcribed = Vec::new();
    for (index, language) in MULTI_LANGUAGES.iter().enumerate() {
        let mut asked = request(TranscriptionResponseFormat::VerboseJson);
        asked.language = Some(format!("{language}-IN"));
        let out = model.transcription(asked, &wav).await?;
        let parsed: VerboseTranscriptionResponse = serde_json::from_str(&out.body)?;
        let own = language_pieces(index);
        let shared = SHARED_PIECE.trim_start_matches('\u{2581}');
        for word in parsed.text.split_whitespace() {
            let mut rest = word;
            // each word is a run of the language's own pieces and the shared one, spaces stripped
            while !rest.is_empty() {
                let piece = own
                    .iter()
                    .map(|p| p.trim_start_matches('\u{2581}'))
                    .chain([shared])
                    .filter(|p| !p.is_empty() && *p != "<unk>")
                    .find(|p| rest.starts_with(p))
                    .unwrap_or_else(|| {
                        panic!("`{word}` in {language} has another language's piece")
                    });
                rest = &rest[piece.len()..];
            }
        }
        transcribed.push(parsed.text);
    }
    assert_ne!(
        transcribed[0], transcribed[1],
        "the language does not pick the joint"
    );

    for language in [None, Some("bn")] {
        let mut asked = request(TranscriptionResponseFormat::Text);
        asked.language = language.map(str::to_string);
        let err = model.transcription(asked, &wav).await.unwrap_err();
        assert_eq!(err.kind, ApiErrorKind::InvalidRequest, "{err}");
        assert!(err.message.contains("hi, ta"), "{err}");
    }
    Ok(())
}

// a `.nemo` of the same weights transcribes as the transformers layout does, for every head it carries
async fn a_nemo_checkpoint_transcribes_as_its_transformers_layout() -> anyhow::Result<()> {
    let wav = chirp_wav();
    for head in HEADS.iter().filter(|h| **h != PROMPTED) {
        let (dir, nemo) = tiny_parakeet_nemo(head)?;
        let mut bodies = Vec::new();
        for model_id in [dir.path().to_path_buf(), nemo] {
            let model = TranscriptionModelBuilder::new(model_id.to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_force_cpu()
                .build()
                .await?;
            let out = model
                .transcription(request(TranscriptionResponseFormat::VerboseJson), &wav)
                .await?;
            bodies.push(out.body);
        }
        assert_eq!(bodies[0], bodies[1], "{head}");
    }
    Ok(())
}

// NVIDIA's `asr` GGUF of the same weights (here in F32) transcribes as the transformers layout does
async fn an_asr_gguf_transcribes_as_its_transformers_layout() -> anyhow::Result<()> {
    let wav = chirp_wav();
    for head in ["parakeet_tdt", "parakeet_rnnt", "nemotron_asr_streaming"] {
        let (dir, gguf) = tiny_parakeet_gguf(head)?;
        let mut bodies = Vec::new();
        for model_id in [dir.path().to_path_buf(), gguf] {
            let model = TranscriptionModelBuilder::new(model_id.to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_force_cpu()
                .build()
                .await?;
            let out = model
                .transcription(request(TranscriptionResponseFormat::VerboseJson), &wav)
                .await?;
            bodies.push(out.body);
        }
        assert_eq!(bodies[0], bodies[1], "{head}");
    }
    Ok(())
}

// the transformers layout repacked as an audio.cpp GGUF transcribes as its safetensors, named by file or directory
async fn an_audiocpp_package_transcribes_as_its_transformers_layout() -> anyhow::Result<()> {
    let wav = chirp_wav();
    for head in ["parakeet_tdt", PROMPTED] {
        let checkpoint = tiny_parakeet_checkpoint(head)?;
        let dir = tempfile::tempdir()?;
        let gguf = package::repack_all(
            checkpoint.path(),
            head,
            &[("", "model.safetensors")],
            &dir.path().join("tiny-f32.gguf"),
        )?;
        let mut bodies = Vec::new();
        for model_id in [checkpoint.path(), &gguf, dir.path()] {
            let model = TranscriptionModelBuilder::new(model_id.to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_force_cpu()
                .build()
                .await?;
            let out = model
                .transcription(request(TranscriptionResponseFormat::VerboseJson), &wav)
                .await?;
            bodies.push(out.body);
        }
        assert_eq!(bodies[1], bodies[0], "{head}");
        assert_eq!(bodies[2], bodies[0], "{head}");
    }
    Ok(())
}

// a `.nemo` written as an `asr` GGUF with full-precision matrices loads and transcribes as the `.nemo` does
async fn a_written_asr_gguf_transcribes_as_its_nemo() -> anyhow::Result<()> {
    use inference_api::{asr_gguf, engine::TokenSource};
    use inference_models_speech::parakeet::{QuantPolicy, write_asr_gguf};
    use inference_tensor::quantized::GgmlDType;
    let wav = chirp_wav();
    for head in ["parakeet_tdt", "parakeet_rnnt", "nemotron_asr_streaming"] {
        let (dir, nemo) = tiny_parakeet_nemo(head)?;
        let gguf = dir.path().join("written.gguf");
        write_asr_gguf(&nemo, &gguf, &QuantPolicy::uniform(GgmlDType::F32))?;
        let mut bodies = Vec::new();
        for model_id in [nemo.clone(), gguf] {
            let model = TranscriptionModelBuilder::new(model_id.to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_force_cpu()
                .build()
                .await?;
            let out = model
                .transcription(request(TranscriptionResponseFormat::VerboseJson), &wav)
                .await?;
            bodies.push(out.body);
        }
        assert_eq!(bodies[0], bodies[1], "{head}");
        // a mixed policy's file, written from the `.nemo`'s directory, loads too: K-quant rows fall back
        let mixed = dir.path().join("mixed.gguf");
        let policy = asr_gguf::QuantPolicy::parse("q6_k-mix", &["joint.=q8_0".to_string()])?;
        let summary = asr_gguf::write_asr_gguf(
            &dir.path().to_string_lossy(),
            None,
            &TokenSource::None,
            &mixed,
            &policy,
        )?;
        assert_eq!(summary.bytes, std::fs::metadata(&mixed)?.len());
        assert!(
            summary.types.iter().any(|(name, _)| name == "q8_0"),
            "{head}"
        );
        TranscriptionModelBuilder::new(mixed.to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await?
            .transcription(request(TranscriptionResponseFormat::Text), &wav)
            .await?;
    }
    Ok(())
}

// a beam decodes each transducer head, repeating exactly; a CTC head and a beam out of range are refused
async fn beam_search_decodes_transducers_and_refuses_the_rest() -> anyhow::Result<()> {
    let wav = chirp_wav();
    let beamed = |beam: usize| {
        let mut r = request(TranscriptionResponseFormat::VerboseJson);
        r.beam_size = Some(beam);
        r
    };
    for head in ["parakeet_tdt", "parakeet_rnnt", "nemotron_asr_streaming"] {
        let checkpoint = tiny_parakeet_checkpoint(head)?;
        let model = TranscriptionModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await?;
        let first = model.transcription(beamed(4), &wav).await?.body;
        let parsed: VerboseTranscriptionResponse = serde_json::from_str(&first)?;
        assert!(
            parsed
                .words
                .as_deref()
                .unwrap_or_default()
                .windows(2)
                .all(|w| w[0].start <= w[1].start),
            "{head}"
        );
        assert_eq!(
            model.transcription(beamed(4), &wav).await?.body,
            first,
            "{head}"
        );
        let err = model
            .transcription(beamed(17), &wav)
            .await
            .expect_err("a beam past the limit decoded");
        assert_eq!(err.kind, ApiErrorKind::InvalidRequest, "{err}");
    }
    let ctc = tiny_parakeet_checkpoint("parakeet_ctc")?;
    let model = TranscriptionModelBuilder::new(ctc.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let err = model
        .transcription(beamed(4), &wav)
        .await
        .expect_err("a CTC head beam-searched");
    assert_eq!(err.kind, ApiErrorKind::InvalidRequest, "{err}");
    assert!(err.message.contains("CTC"), "{err}");
    Ok(())
}

// pieces off and on the 160-sample hop and the 2-frame chunk, up to the whole clip at once
const STREAM_PIECES: [usize; 5] = [13, 997, 1280, 16_000, usize::MAX];
const STREAM_RATE: u32 = 16_000;
// 50 encoder frames: 25 of the tiny model's chunks
const STREAM_SECONDS: f64 = 4.0;

fn tiny_parakeet(
    dir: &std::path::Path,
) -> anyhow::Result<inference_models_speech::parakeet::Parakeet> {
    let files = inference_models_speech::parakeet::ParakeetFiles {
        config: dir.join("config.json"),
        processor_config: dir.join("processor_config.json"),
        tokenizer: dir.join("tokenizer.json"),
        weights: vec![dir.join("model.safetensors")],
    };
    Ok(inference_models_speech::parakeet::Parakeet::load(
        &files,
        &inference_tensor::Device::Cpu,
        inference_tensor::DType::F32,
    )?)
}

// a streamed transcription, fed in any pieces, emits the offline pass's tokens at its frames, its deltas add up to its
// text, and too little audio fails as offline
#[test]
fn a_streamed_transcription_equals_the_offline_one() -> anyhow::Result<()> {
    let n = (STREAM_SECONDS * f64::from(STREAM_RATE)) as usize;
    let pcm: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / f64::from(STREAM_RATE);
            let phase =
                2.0 * std::f64::consts::PI * (CHIRP_START_HZ * t + CHIRP_RISE_HZ * t * t / 2.0);
            (AMPLITUDE * phase.sin() * (1.0 + (3.0 * t).sin()) / 2.0) as f32
        })
        .collect();
    // the 3.5 checkpoint also streams with no lookahead: one-frame chunks, shorter than the subsampling's drop
    for (head, lookahead) in [
        ("nemotron_asr_streaming", None),
        (PROMPTED, None),
        (PROMPTED, Some(0)),
    ] {
        let dir = tiny_parakeet_checkpoint(head)?;
        if let Some(lookahead) = lookahead {
            let path = dir.path().join("config.json");
            let mut config: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&path)?)?;
            config["encoder_config"]["default_num_lookahead_tokens"] = lookahead.into();
            std::fs::write(&path, config.to_string())?;
        }
        let model = tiny_parakeet(dir.path())?;
        assert!(model.can_stream());
        let options = inference_models_speech::TranscriptionOptions::default();
        let offline = model.transcribe(&pcm, STREAM_RATE, &options)?;
        assert!(
            !offline.tokens.is_empty(),
            "{head}: the tiny model emits tokens"
        );
        for piece in STREAM_PIECES {
            let mut stream = model.stream(&options)?;
            let mut deltas = String::new();
            for chunk in pcm.chunks(piece.min(pcm.len())) {
                deltas.push_str(&model.stream_push(&mut stream, chunk)?);
            }
            let (last, streamed) = model.stream_finish(stream)?;
            deltas.push_str(&last);
            assert_eq!(streamed, offline, "{head}, pieces of {piece}");
            assert_eq!(deltas.trim_end(), offline.text, "{head}, pieces of {piece}");
        }
    }
    let dir = tiny_parakeet_checkpoint("nemotron_asr_streaming")?;
    let model = tiny_parakeet(dir.path())?;
    let options = inference_models_speech::TranscriptionOptions::default();
    let mut short = model.stream(&options)?;
    model.stream_push(&mut short, &pcm[..100])?;
    assert!(
        model
            .transcribe(&pcm[..100], STREAM_RATE, &options)
            .is_err()
    );
    assert!(model.stream_finish(short).is_err());
    let dir = tiny_parakeet_checkpoint("parakeet_tdt")?;
    let offline_only = tiny_parakeet(dir.path())?;
    assert!(!offline_only.can_stream());
    assert!(
        offline_only
            .stream(&inference_models_speech::TranscriptionOptions::default())
            .is_err()
    );
    Ok(())
}

// an open session holds caches, so a model caps them; drop releases a slot, finish another
const MAX_OPEN_SESSIONS: usize = 64;
const SESSIONS_PAST_THE_CAP: usize = 70;

fn pcm16(pcm: &[f32]) -> Vec<u8> {
    pcm.iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16).to_le_bytes())
        .collect()
}

// through the engine: a session at the model's rate transcribes as the upload does, one at another rate resamples,
// and sessions are refused or released as the model and the client decide
async fn a_transcription_session_streams_through_the_engine() -> anyhow::Result<()> {
    let checkpoint = tiny_parakeet_checkpoint("nemotron_asr_streaming")?;
    let model = TranscriptionModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let n = (STREAM_SECONDS * f64::from(STREAM_RATE)) as usize;
    let pcm: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / f64::from(STREAM_RATE);
            let phase =
                2.0 * std::f64::consts::PI * (CHIRP_START_HZ * t + CHIRP_RISE_HZ * t * t / 2.0);
            (AMPLITUDE * phase.sin()) as f32
        })
        .collect();
    let mut wav = Vec::new();
    inference_models_speech::utils::write_pcm_as_wav(&mut wav, &pcm, STREAM_RATE, 1)?;
    let whole = model
        .transcription(request(TranscriptionResponseFormat::VerboseJson), &wav)
        .await?;

    let mut session = model
        .transcription_session(TranscriptionSessionRequest {
            response_format: TranscriptionResponseFormat::VerboseJson,
            timestamp_granularities: vec![
                TimestampGranularity::Word,
                TimestampGranularity::Segment,
            ],
            ..TranscriptionSessionRequest::new(STREAM_RATE)
        })
        .await?;
    let mut deltas = String::new();
    for chunk in pcm16(&pcm).chunks(STREAM_PIECES[2]) {
        deltas.push_str(&session.push_pcm16(chunk).await?);
    }
    let (last, streamed) = session.finish().await?;
    deltas.push_str(&last);
    assert_eq!(streamed.body, whole.body);
    let text: VerboseTranscriptionResponse = serde_json::from_str(&streamed.body)?;
    assert_eq!(deltas.trim_end(), text.text);

    let mut resampled = model
        .transcription_session(TranscriptionSessionRequest::new(RATE))
        .await?;
    let other_rate = inference_audio::mel::resample(&pcm, STREAM_RATE, RATE)?;
    resampled.push(&other_rate).await?;
    let (_, output) = resampled.finish().await?;
    assert_eq!(output.content_type, "application/json");

    let empty = model
        .transcription_session(TranscriptionSessionRequest::new(STREAM_RATE))
        .await?;
    let err = empty.finish().await.expect_err("an empty session finished");
    assert_eq!(err.kind, ApiErrorKind::InvalidRequest, "{err}");
    let spoken = TranscriptionSessionRequest {
        response_format: TranscriptionResponseFormat::Wav,
        ..TranscriptionSessionRequest::new(STREAM_RATE)
    };
    let refused = model.transcription_session(spoken).await;
    assert!(refused.is_err_and(|e| e.message.contains("spoken translation")));
    let err = model
        .transcription_session(TranscriptionSessionRequest::new(1))
        .await
        .err()
        .expect("a 1 Hz session opened");
    assert_eq!(err.kind, ApiErrorKind::InvalidRequest, "{err}");
    let mut held = Vec::new();
    for _ in 0..MAX_OPEN_SESSIONS {
        held.push(
            model
                .transcription_session(TranscriptionSessionRequest::new(STREAM_RATE))
                .await?,
        );
    }
    let err = model
        .transcription_session(TranscriptionSessionRequest::new(STREAM_RATE))
        .await
        .err()
        .expect("a session past the cap opened");
    assert_eq!(err.kind, ApiErrorKind::InvalidRequest, "{err}");
    drop(held);
    tokio::task::yield_now().await;
    let mut odd = model
        .transcription_session(TranscriptionSessionRequest::new(STREAM_RATE))
        .await?;
    let err = odd
        .push_pcm16(&[0])
        .await
        .expect_err("an odd byte count pushed");
    assert_eq!(err.kind, ApiErrorKind::InvalidRequest, "{err}");
    drop(odd);
    for _ in 0..SESSIONS_PAST_THE_CAP {
        let mut session = model
            .transcription_session(TranscriptionSessionRequest::new(STREAM_RATE))
            .await?;
        session.push(&pcm[..1600]).await?;
        drop(session);
        // the close runs on the runtime after the drop
        tokio::task::yield_now().await;
    }

    let offline = tiny_parakeet_checkpoint("parakeet_tdt")?;
    let model = TranscriptionModelBuilder::new(offline.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let err = model
        .transcription_session(TranscriptionSessionRequest::new(STREAM_RATE))
        .await
        .err()
        .expect("a whole-recording model opened a session");
    assert_eq!(err.kind, ApiErrorKind::InvalidRequest, "{err}");
    assert!(err.message.contains("streaming"), "{err}");
    Ok(())
}

concurrent_cases!(
    concurrent_cases,
    [
        each_head_transcribes_into_each_format: 0,
        tdt_repeats_exactly_on_the_default_device: 348,
        rnnt_repeats_exactly_on_the_default_device: 348,
        ctc_repeats_exactly_on_the_default_device: 348,
        streaming_repeats_exactly_on_the_default_device: 348,
        prompted_streaming_repeats_exactly_on_the_default_device: 348,
        a_batch_encodes_each_clip_as_alone: 0,
        undecodable_audio_is_an_invalid_request: 0,
        too_short_audio_fails_only_its_own_request: 0,
        a_prompted_model_takes_the_requested_language: 0,
        a_multisoftmax_model_writes_only_the_named_language: 0,
        a_nemo_checkpoint_transcribes_as_its_transformers_layout: 0,
        an_asr_gguf_transcribes_as_its_transformers_layout: 0,
        an_audiocpp_package_transcribes_as_its_transformers_layout: 0,
        a_written_asr_gguf_transcribes_as_its_nemo: 0,
        beam_search_decodes_transducers_and_refuses_the_rest: 0,
        a_transcription_session_streams_through_the_engine: 0,
    ]
);
