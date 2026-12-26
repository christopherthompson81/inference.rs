//! A tiny random-weight Qwen3-ASR: a clip expands to its encoder tokens between its start and end markers, the
//! encoder runs a full attention window and a shorter one, and a repeat served from the prefix cache decodes the same.

use inference::{
    AudioInput, Model, ModelDType, MultimodalMessages, MultimodalModelBuilder, RequestBuilder,
    TextMessageRole, TranscriptionRequest, TranscriptionResponseFormat,
};

use crate::audio_clips::wav;

#[path = "../support/qwen3_asr_tiny.rs"]
mod support;
use support::{tiny_aligner_checkpoint, tiny_checkpoint, tiny_transformers_checkpoint};

const PROMPT: &str = "Transcribe it.";
const MAX_LEN: usize = 6;
const SAMPLE_RATE: u32 = 16_000;
// 3 s: 300 mel frames, 3 chunks of 13 tokens; the fixture's 2-chunk window splits them 26 + 13
const SAMPLES: usize = 48_000;
const AUDIO_TOKENS: usize = 39;
// the clip's start and end markers
const MARKERS: usize = 2;
const TONE_HZ: f32 = 440.0;
const DURATION_TOLERANCE: f64 = 1e-6;
// cached KV comes from a different prefill than a full recompute, so logprobs match only to rounding
const LOGPROB_TOLERANCE: f32 = 1e-3;

async fn build(dir: &std::path::Path) -> anyhow::Result<Model> {
    Ok(MultimodalModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_prefix_cache_n(Some(16))
        .build()
        .await?)
}

fn clip() -> AudioInput {
    AudioInput {
        samples: (0..SAMPLES)
            .map(|i| {
                0.3 * (2.0 * std::f32::consts::PI * TONE_HZ * i as f32 / SAMPLE_RATE as f32).sin()
            })
            .collect(),
        sample_rate: SAMPLE_RATE,
        channels: 1,
    }
}

fn request() -> RequestBuilder {
    RequestBuilder::from(MultimodalMessages::new().add_audio_message(
        TextMessageRole::User,
        PROMPT,
        vec![clip()],
    ))
    .set_sampler_max_len(MAX_LEN)
    .set_sampler_topk(1)
    .return_logprobs(true)
    .set_sampler_topn_logprobs(1)
}

fn trace(resp: &inference::ChatCompletionResponse) -> Vec<(u32, f32)> {
    resp.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .map(|toks| {
            toks.iter()
                .map(|t| (t.top_logprobs[0].token_id, t.top_logprobs[0].logprob))
                .collect()
        })
        .unwrap_or_default()
}

#[tokio::test]
async fn a_clip_expands_to_its_tokens_and_a_cached_repeat_decodes_the_same() -> anyhow::Result<()> {
    let checkpoint = tiny_checkpoint()?;
    let model = build(checkpoint.path()).await?;
    let text_only = model
        .send_chat_request(
            RequestBuilder::new()
                .add_message(TextMessageRole::User, PROMPT)
                .set_sampler_max_len(MAX_LEN),
        )
        .await?;
    let first = model.send_chat_request(request()).await?;
    assert_eq!(
        first.usage.prompt_tokens - text_only.usage.prompt_tokens,
        AUDIO_TOKENS + MARKERS
    );
    let first = trace(&first);
    assert!(!first.is_empty(), "the audio request generated nothing");
    let second = trace(&model.send_chat_request(request()).await?);
    assert_eq!(first.len(), second.len());
    for ((a, la), (b, lb)) in first.iter().zip(&second) {
        assert_eq!(a, b);
        assert!((la - lb).abs() < LOGPROB_TOLERANCE, "{la} vs {lb}");
    }
    Ok(())
}

fn transcription(language: Option<&str>) -> TranscriptionRequest {
    TranscriptionRequest {
        model: "default".to_string(),
        language: language.map(str::to_string),
        prompt: None,
        response_format: TranscriptionResponseFormat::VerboseJson,
        temperature: None,
        timestamp_granularities: Vec::new(),
        beam_size: None,
        patience: None,
        condition_on_previous_text: None,
        diarization_model: None,
        overlap_pass: None,
        alignment_model: None,
        language_model: None,
        transcript_mode: None,
        task: Default::default(),
    }
}

// a transcription request decodes from the model's transcription prompt; a language it was not trained on is refused
#[tokio::test]
async fn a_transcription_request_decodes_the_clip() -> anyhow::Result<()> {
    let checkpoint = tiny_checkpoint()?;
    let model = build(checkpoint.path()).await?;
    let audio = wav(&clip());
    let output = model
        .transcription(transcription(Some("en")), &audio)
        .await
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let body: serde_json::Value = serde_json::from_str(&output.body)?;
    let duration = body["duration"].as_f64().unwrap_or_default();
    assert!((duration - SAMPLES as f64 / f64::from(SAMPLE_RATE)).abs() < DURATION_TOLERANCE);
    assert_eq!(body["language"], "en");
    assert!(
        model
            .transcription(transcription(Some("xx")), &audio)
            .await
            .is_err()
    );
    // it transcribes only; the translate task is Whisper's
    let mut translate = transcription(None);
    translate.task = inference::TranscriptionTask::Translate;
    assert!(model.transcription(translate, &audio).await.is_err());
    Ok(())
}

// transformers' `-hf` layout loads from its flat config and `model.` names, and transcribes as the original does
#[tokio::test]
async fn the_transformers_layout_transcribes_as_the_original() -> anyhow::Result<()> {
    let original = tiny_checkpoint()?;
    let transformers = tiny_transformers_checkpoint()?;
    let audio = wav(&clip());
    let mut bodies = Vec::new();
    for checkpoint in [&original, &transformers] {
        let model = build(checkpoint.path()).await?;
        let output = model
            .transcription(transcription(None), &audio)
            .await
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        bodies.push(output.body);
    }
    assert_eq!(bodies[0], bodies[1]);
    Ok(())
}

// as the `-hf` repos' template does: each audio part writes its placeholder, the user's text is dropped
const PARTS_TEMPLATE: &str = "{%- for m in messages -%}{%- if m.role == 'user' -%}<|im_start|>user\n{%- for c in m.content -%}{%- if c.type == 'audio' -%}<|audio_start|><|audio_pad|><|audio_end|>{%- endif -%}{%- endfor -%}<|im_end|>\n{%- endif -%}{%- endfor -%}{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";

// a template that writes the audio placeholder itself gets the content parts, not the flattened text
#[tokio::test]
async fn a_template_writing_audio_placeholders_gets_the_parts() -> anyhow::Result<()> {
    let checkpoint = tiny_transformers_checkpoint()?;
    std::fs::write(
        checkpoint.path().join("chat_template.jinja"),
        PARTS_TEMPLATE,
    )?;
    let model = build(checkpoint.path()).await?;
    let response = model.send_chat_request(request()).await?;
    // flattened text would hold no placeholder for the template to keep, and the request would fail on the count
    assert!(response.usage.prompt_tokens > AUDIO_TOKENS + MARKERS);
    Ok(())
}

fn chat_json(part: serde_json::Value) -> Vec<u8> {
    serde_json::json!({
        "model": "default",
        "max_tokens": MAX_LEN,
        "messages": [{"role": "user", "content": [part, {"type": "text", "text": PROMPT}]}],
    })
    .to_string()
    .into_bytes()
}

// OpenAI's `input_audio` part reads as the same clip an `audio_url` data URL gives
#[tokio::test]
async fn an_input_audio_part_is_the_clip_an_audio_url_gives() -> anyhow::Result<()> {
    use base64::Engine as _;
    let checkpoint = tiny_checkpoint()?;
    let model = build(checkpoint.path()).await?;
    let data = base64::engine::general_purpose::STANDARD.encode(wav(&clip()));
    let mut usages = Vec::new();
    for part in [
        serde_json::json!({"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}),
        serde_json::json!({"type": "audio_url", "audio_url": {"url": format!("data:audio/wav;base64,{data}")}}),
    ] {
        let body = model
            .chat_json(&chat_json(part), Default::default())
            .await
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let body: serde_json::Value = serde_json::from_str(&body)?;
        usages.push(body["usage"]["prompt_tokens"].clone());
    }
    assert_eq!(usages[0], usages[1]);
    Ok(())
}

// a forced aligner beside the transcriber times its transcript: words in order, within the clip, as written, and
// subtitles; a language the aligner lacks, or a model that does not align, is the request's error
#[tokio::test]
async fn an_aligner_times_the_transcript() -> anyhow::Result<()> {
    let transcriber = tiny_checkpoint()?;
    let aligner = tiny_aligner_checkpoint()?;
    let builder = |dir: &std::path::Path| {
        MultimodalModelBuilder::new(dir.to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
    };
    let model = inference::MultiModelBuilder::new()
        .add_model_with_alias("asr", builder(transcriber.path()))
        .add_model_with_alias("aligner", builder(aligner.path()))
        .with_default_model("asr")
        .build()
        .await?;
    let audio = wav(&clip());
    let timed = |language: Option<&str>, aligner: &str| {
        let mut request = transcription(language);
        request.timestamp_granularities = vec![inference::TimestampGranularity::Word];
        request.alignment_model = Some(aligner.to_string());
        request
    };
    let output = model
        .transcription(timed(Some("en"), "aligner"), &audio)
        .await
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let body: serde_json::Value = serde_json::from_str(&output.body)?;
    let words = body["words"].as_array().cloned().unwrap_or_default();
    let text = body["text"].as_str().unwrap_or_default();
    let seconds = SAMPLES as f64 / f64::from(SAMPLE_RATE);
    let mut previous = 0.0;
    for word in &words {
        let (start, end) = (
            word["start"].as_f64().unwrap(),
            word["end"].as_f64().unwrap(),
        );
        assert!(
            previous <= start && start <= end && end <= seconds + 1e-9,
            "{word} in {body}"
        );
        assert!(
            text.contains(word["word"].as_str().unwrap()),
            "{word} not in {text:?}"
        );
        previous = end;
    }
    let mut subtitles = transcription(Some("en"));
    subtitles.response_format = TranscriptionResponseFormat::Srt;
    subtitles.alignment_model = Some("aligner".to_string());
    model
        .transcription(subtitles, &audio)
        .await
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    for (language, aligner) in [(Some("ar"), "aligner"), (Some("en"), "asr")] {
        let error = model
            .transcription(timed(language, aligner), &audio)
            .await
            .unwrap_err();
        assert_eq!(error.param.as_deref(), Some("alignment_model"), "{error:?}");
    }
    Ok(())
}
