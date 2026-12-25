//! The tiny LFM2-Audio of `lfm2_audio_tiny` answering chats in text and audio as LiquidAI's `liquid_audio` generates them,
//! interleaved and sequential (scripts/lfm2_audio_reply_reference.py regenerates the fixture).

use std::path::Path;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use inference::{
    AudioInput, AudioReplyFormat, ChatAudioParams, ChatCompletionRequest, ChatCompletionResponse,
    ChatStreamEvent, MemoryGpuConfig, Model, ModelDType, MultimodalModelBuilder,
    PagedAttentionMetaBuilder, ReplyAudioOrder, RequestBuilder, TextMessageRole,
};
use inference_models_ssm::lfm2_audio::{reply::FRAME_TOKEN, speech::Frames};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::{DType, Device, Tensor, safetensors};

#[path = "../support/decode_graphs.rs"]
mod decode_graphs;
#[path = "../support/traces.rs"]
mod traces;

use crate::{
    lfm2_audio_tiny::{
        CPU_SPEECH_TOL, CPU_TOL, CUDA_SPEECH_TOL, CUDA_TOL, Chat, FIXTURES, PCM_PEAK,
        SPEECH_VISIBLE, difference, speaking_checkpoint, speech,
    },
    speech_drawn::samples_off_by,
};
use decode_graphs::Counters;

const TEXT_END: &str = "<|text_end|>";
// the tiny tokenizer's first free ids, as the script gives them
const ADDED: [(u32, &str); 2] = [(267, TEXT_END), (268, FRAME_TOKEN)];
pub const SAMPLES_PER_FRAME: usize = 1920;
const RATE: u32 = 24_000;
/// Frames a stream turns into samples at a time.
const STREAMED_FRAMES: usize = 12;
/// Positions of paged cache asked for; the least there is, a MiB, holds six of these replies.
const CROWDED_CONTEXT: usize = 320;
const CROWD: u64 = 10;
const CROWDING_STEPS: usize = 120;
/// Its runs of frames fill whole blocks of cache.
const CROWDING: usize = 0;
const PREEMPTIONS: &str = "inference_paged_preemptions_total";
const CROWDED_BLOCK: usize = 16;

#[derive(serde::Deserialize)]
pub struct Row {
    tensor: String,
    row: usize,
    values: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Turn {
    role: String,
    /// samples of the clip it says
    clip: usize,
    text: String,
}

#[derive(serde::Deserialize)]
pub struct Reply {
    order: String,
    turns: Vec<Turn>,
    prompt_tokens: usize,
    /// a letter for each token, frame and frame that ends the audio
    steps: String,
    frames: Frames,
    transcript: String,
    stride: usize,
    pub samples: Vec<f32>,
}

impl Reply {
    /// `tol` and what rounding to 16 bits adds, of the largest sample.
    fn tolerance(&self, tol: f32) -> f32 {
        let largest = self.samples.iter().fold(0f32, |max, x| max.max(x.abs()));
        tol + 2.0 / PCM_PEAK / largest
    }
}

#[derive(serde::Deserialize)]
pub struct Replies {
    pub rows: Vec<Row>,
    pub replies: Vec<Reply>,
    /// a chat that only writes
    pub written: Chat,
    wrong: std::collections::BTreeMap<String, f32>,
}

pub fn replies() -> anyhow::Result<Replies> {
    let path = Path::new(FIXTURES).join("replies.json");
    let replies: Replies = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    for (mistake, by) in &replies.wrong {
        anyhow::ensure!(*by > SPEECH_VISIBLE, "the fixture hides {mistake}: {by}");
    }
    Ok(replies)
}

/// The speaking checkpoint with the tokens a reply needs and the rows that end its parts.
pub fn replying_checkpoint(rows: &[Row]) -> anyhow::Result<tempfile::TempDir> {
    let dir = speaking_checkpoint(&speech()?)?;
    let tokenizer = dir.path().join("tokenizer.json");
    let mut json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&tokenizer)?)?;
    let added = json["added_tokens"].as_array_mut().expect("a list");
    let like = added.last().expect("the tiny tokenizer has some").clone();
    for (id, content) in ADDED {
        let mut token = like.clone();
        token["id"] = id.into();
        token["content"] = content.into();
        added.push(token);
    }
    std::fs::write(&tokenizer, json.to_string())?;
    let weights = dir.path().join("model.safetensors");
    let mut tensors = safetensors::load(&weights, &Device::Cpu)?;
    for Row {
        tensor,
        row,
        values,
    } in rows
    {
        let table = tensors[tensor].to_dtype(DType::F32)?;
        let values = Tensor::new(values.as_slice(), &Device::Cpu)?.unsqueeze(0)?;
        let table = table.slice_assign(&[*row..row + 1, 0..table.dim(1)?], &values)?;
        tensors.insert(tensor.clone(), table);
    }
    safetensors::save(&tensors, &weights)?;
    Ok(dir)
}

pub fn clip(path: &Path) -> anyhow::Result<AudioInput> {
    AudioInput::from_bytes(&std::fs::read(path)?)
}

/// The chat of `reply`, answered greedily.
pub fn request(reply: &Reply, clip: &AudioInput) -> RequestBuilder {
    let request = reply
        .turns
        .iter()
        .fold(RequestBuilder::new(), |request, turn| {
            let role = match turn.role.as_str() {
                "system" => TextMessageRole::System,
                "user" => TextMessageRole::User,
                _ => TextMessageRole::Assistant,
            };
            match turn.clip {
                0 => request.add_message(role, &turn.text),
                samples => {
                    let clip = AudioInput {
                        samples: clip.samples[..samples].to_vec(),
                        ..clip.clone()
                    };
                    request.add_audio_message(role, &turn.text, vec![clip])
                }
            }
        });
    request
        .set_sampler_max_len(reply.steps.len())
        .with_audio_reply(ChatAudioParams {
            format: Some(AudioReplyFormat::Pcm16),
            order: Some(match reply.order.as_str() {
                "sequential" => ReplyAudioOrder::Sequential,
                _ => ReplyAudioOrder::Interleaved,
            }),
            temperature: Some(0.0),
            ..ChatAudioParams::default()
        })
}

fn samples(pcm: &[u8]) -> Vec<f32> {
    let (samples, rest) = pcm.as_chunks::<2>();
    assert!(rest.is_empty(), "half a sample");
    samples
        .iter()
        .map(|sample| f32::from(i16::from_le_bytes(*sample)) / PCM_PEAK)
        .collect()
}

/// The transcript and audio of a reply.
fn pcm(response: &ChatCompletionResponse) -> anyhow::Result<(String, Vec<u8>)> {
    let audio = response.choices[0].message.audio.as_ref();
    let audio = audio.ok_or_else(|| anyhow::anyhow!("no audio"))?;
    Ok((audio.transcript.clone(), STANDARD.decode(&audio.data)?))
}

/// How far a reply's samples are from the reference's, the rest being equal, and its audio.
pub async fn off_by(
    model: &Model,
    reply: &Reply,
    clip: &AudioInput,
) -> anyhow::Result<(f32, Vec<u8>)> {
    let response = model.send_chat_request(request(reply, clip)).await?;
    let message = &response.choices[0].message;
    anyhow::ensure!(message.content.is_none(), "{:?}", message.content);
    let (transcript, pcm) = pcm(&response)?;
    anyhow::ensure!(
        transcript == reply.transcript,
        "{transcript:?} for {:?}",
        reply.transcript
    );
    let made = (
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
    );
    anyhow::ensure!(
        made == (reply.prompt_tokens, reply.steps.len()),
        "{made:?} tokens for {:?}",
        (reply.prompt_tokens, reply.steps.len())
    );
    let ours = samples(&pcm);
    anyhow::ensure!(
        ours.len() == reply.frames.len() * SAMPLES_PER_FRAME,
        "{} samples for {} frames",
        ours.len(),
        reply.frames.len()
    );
    Ok((samples_off_by(&ours, reply.stride, &reply.samples)?, pcm))
}

/// The transcript and audio of a streamed reply, whose deltas must be shaped as OpenAI's.
pub async fn streamed(
    model: &Model,
    reply: &Reply,
    clip: &AudioInput,
) -> anyhow::Result<(String, Vec<u8>, usize)> {
    let mut stream = model.stream_chat_request(request(reply, clip)).await?;
    let (mut ids, mut transcript, mut pcm) = (Vec::new(), String::new(), Vec::new());
    let (mut parts, mut expired, mut finished) = (0, false, false);
    while let Some(event) = stream.next().await {
        let chunk = match event {
            ChatStreamEvent::Chunk(chunk) => chunk,
            ChatStreamEvent::Error(error) => anyhow::bail!("{error:?}"),
            _ => continue,
        };
        for choice in &chunk.choices {
            anyhow::ensure!(!finished, "a delta after the last");
            anyhow::ensure!(
                choice.delta.content.is_none(),
                "text outside the transcript"
            );
            finished = choice.finish_reason.is_some();
            let Some(audio) = &choice.delta.audio else {
                anyhow::ensure!(finished, "a delta with nothing in it");
                continue;
            };
            anyhow::ensure!(!expired && !finished, "audio after its end");
            ids.extend(audio.id.clone().map(|id| (id, parts)));
            transcript.push_str(audio.transcript.as_deref().unwrap_or_default());
            if let Some(data) = &audio.data {
                pcm.extend(STANDARD.decode(data)?);
                parts += 1;
            }
            expired = audio.expires_at.is_some();
        }
    }
    anyhow::ensure!(expired && finished, "cut short");
    anyhow::ensure!(matches!(ids.as_slice(), [(_, 0)]), "ids {ids:?}");
    Ok((transcript, pcm, parts))
}

pub async fn load(dir: &Path, cuda: bool, paged: Option<Option<usize>>) -> anyhow::Result<Model> {
    let mut builder =
        MultimodalModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32);
    builder = match cuda {
        true => builder.with_device("cuda:0"),
        false => builder.with_force_cpu(),
    };
    if let Some(context) = paged {
        let mut cache = PagedAttentionMetaBuilder::default();
        if let Some(context) = context {
            cache = cache
                .with_block_size(CROWDED_BLOCK)
                .with_gpu_memory(MemoryGpuConfig::ContextSize(context));
        }
        builder = builder
            .with_paged_attn(cache.build()?)
            .with_max_num_seqs(CROWD as usize);
    }
    Ok(builder.build().await?)
}

#[tokio::test]
async fn replies_are_what_the_published_code_says() -> anyhow::Result<()> {
    let replies = replies()?;
    let checkpoint = replying_checkpoint(&replies.rows)?;
    assert_replies(checkpoint.path(), &replies).await
}

/// Answers every chat alone, streamed, and all at once, on each device and cache.
pub async fn assert_replies(checkpoint: &Path, expected: &Replies) -> anyhow::Result<()> {
    // the default f16 cache rounds by more than the text's tolerance
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let Replies {
        replies,
        written: chat,
        ..
    } = expected;
    let clip = clip(&Path::new(FIXTURES).join("clip.wav"))?;
    let has_cuda = cfg!(feature = "cuda") && Device::new_cuda(0).is_ok();
    let mut failures = Vec::new();
    for (cuda, paged) in [
        (false, None),
        (false, Some(None)),
        (true, None),
        (true, Some(None)),
    ] {
        if cuda && !has_cuda {
            continue;
        }
        let tol = match cuda {
            true => CUDA_SPEECH_TOL,
            false => CPU_SPEECH_TOL,
        };
        let model = load(checkpoint, cuda, paged).await?;
        let label = format!("cuda={cuda} paged={}", paged.is_some());
        for (i, reply) in replies.iter().enumerate() {
            let tol = reply.tolerance(tol);
            let alone = off_by(&model, reply, &clip).await;
            eprintln!(
                "{label} reply {i} alone: {:?}",
                alone.as_ref().map(|(off, _)| off)
            );
            let (transcript, pcm, parts) = streamed(&model, reply, &clip).await?;
            match alone {
                Ok((off, whole)) if off < tol => {
                    if whole != pcm || transcript != reply.transcript {
                        failures.push(format!("{label} reply {i} streams something else"));
                    }
                    if parts < 2 && reply.frames.len() > STREAMED_FRAMES {
                        failures.push(format!("{label} reply {i} streamed in {parts} part"));
                    }
                }
                other => failures.push(format!("{label} reply {i}: {other:?}")),
            }
        }
        // every reply at once, beside chats that only write
        let spoken = futures::future::join_all(replies.iter().map(|r| off_by(&model, r, &clip)));
        let text_tol = if cuda { CUDA_TOL } else { CPU_TOL };
        let (spoken, written) = futures::future::join(spoken, difference(&model, chat)).await;
        for (i, result) in spoken.into_iter().enumerate() {
            match result {
                Ok((off, _)) if off < replies[i].tolerance(tol) => {}
                other => failures.push(format!(
                    "{label} reply {i} together: {:?}",
                    other.map(|r| r.0)
                )),
            }
        }
        match written {
            Ok((off, _)) if off < text_tol => {}
            other => failures.push(format!("{label} text beside replies: {other:?}")),
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

// more replies than the cache holds, so some are dropped partway and read again: each its own frames, which the shared
// placeholder tokens do not tell apart
#[tokio::test]
async fn a_reply_read_again_keeps_its_frames() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    // a build with CUDA has no paged cache on the CPU
    let cuda = cfg!(feature = "cuda");
    if cuda && Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let tol = if cuda {
        CUDA_SPEECH_TOL
    } else {
        CPU_SPEECH_TOL
    };
    let snapshotter = decode_graphs::recorder();
    let Replies { rows, replies, .. } = replies()?;
    let checkpoint = replying_checkpoint(&rows)?;
    let clip = clip(&Path::new(FIXTURES).join("clip.wav"))?;
    let model = load(checkpoint.path(), cuda, Some(Some(CROWDED_CONTEXT))).await?;
    let drawn = |seed: u64| {
        let mut request = request(&replies[CROWDING], &clip)
            .set_sampler_seed(seed)
            .set_sampler_max_len(CROWDING_STEPS);
        let audio = request.request_mut().audio.as_mut().expect("spoken");
        (audio.temperature, audio.top_k) = (None, None);
        async { pcm(&model.send_chat_request(request).await?) }
    };
    let mut alone = Vec::new();
    for seed in 0..CROWD {
        alone.push(drawn(seed).await?);
    }
    anyhow::ensure!(alone[0].1 != alone[1].1, "seeds change nothing");
    let preempted = || Counters::take(&snapshotter).total(PREEMPTIONS, &[]);
    anyhow::ensure!(preempted() == 0, "one reply does not fit");
    let together = futures::future::try_join_all((0..CROWD).map(drawn)).await?;
    anyhow::ensure!(preempted() > 0, "the cache holds every reply");
    for (seed, (alone, together)) in alone.iter().zip(&together).enumerate() {
        anyhow::ensure!(alone.0 == together.0, "seed {seed} says something else");
        let (alone, together) = (samples(&alone.1), samples(&together.1));
        let off = samples_off_by(&together, 1, &alone)?;
        anyhow::ensure!(off < tol, "seed {seed} off by {off}");
    }
    Ok(())
}

#[tokio::test]
async fn what_cannot_be_spoken_is_refused() -> anyhow::Result<()> {
    let Replies { rows, replies, .. } = replies()?;
    let checkpoint = replying_checkpoint(&rows)?;
    let model = load(checkpoint.path(), false, None).await?;
    let chat = |extra: serde_json::Value| -> ChatCompletionRequest {
        let mut json = serde_json::json!({
            "messages": [{"role": "user", "content": "Hello there"}],
            "max_tokens": 8,
            "modalities": ["text", "audio"],
        });
        json.as_object_mut()
            .expect("an object")
            .extend(extra.as_object().expect("an object").clone());
        serde_json::from_value(json).expect("a chat request")
    };
    let tool = serde_json::json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}});
    for (extra, reason) in [
        (serde_json::json!({"audio": {"voice": "alloy"}}), "`alloy`"),
        (
            serde_json::json!({"modalities": ["audio"]}),
            "[\"text\", \"audio\"]",
        ),
        (serde_json::json!({"tools": [tool]}), "tools"),
        (
            serde_json::json!({"response_format": {"type": "json_object"}}),
            "a grammar",
        ),
        (serde_json::json!({"logprobs": true}), "logprobs"),
        (serde_json::json!({"n": 2}), "n above 1"),
        (
            serde_json::json!({"messages": [
                {"role": "assistant", "audio": {"id": "audio_1"}},
                {"role": "user", "content": "And then?"},
            ]}),
            "transcript",
        ),
    ] {
        let refused = model.send_chat_request(chat(extra)).await;
        let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
        assert!(refused.contains(reason), "{refused:?} for {reason}");
    }
    let wav = chat(serde_json::json!({"stream": true, "audio": {"format": "wav"}}));
    let refused = match model.stream_chat_request(wav).await {
        Err(error) => error.to_string(),
        Ok(mut stream) => format!(
            "{:?}",
            stream.next().await.map(|event| match event {
                ChatStreamEvent::Error(error) => format!("{error:?}"),
                _ => String::new(),
            })
        ),
    };
    assert!(refused.contains("pcm16"), "{refused}");

    let said = model
        .send_chat_request(chat(serde_json::json!({"seed": 7})))
        .await?;
    let audio = said.choices[0].message.audio.as_ref().expect("spoken");
    let wav = AudioInput::from_bytes(&STANDARD.decode(&audio.data)?)?;
    assert_eq!(wav.sample_rate, RATE);
    let written = model
        .send_chat_request(chat(
            serde_json::json!({"modalities": ["text"], "audio": {"voice": "x"}}),
        ))
        .await?;
    assert!(written.choices[0].message.audio.is_none());
    assert!(written.choices[0].message.content.is_some());

    // the same weights without what turns frames into samples only write
    std::fs::remove_dir_all(checkpoint.path().join("audio_detokenizer"))?;
    let silent = load(checkpoint.path(), false, None).await?;
    let refused = silent
        .send_chat_request(request(
            &replies[0],
            &AudioInput::from_bytes(&std::fs::read(Path::new(FIXTURES).join("clip.wav"))?)?,
        ))
        .await;
    let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
    assert!(
        refused.contains(&*checkpoint.path().to_string_lossy()) && refused.contains("text only"),
        "{refused}"
    );
    Ok(())
}
