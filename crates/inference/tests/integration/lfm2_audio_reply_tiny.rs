//! The tiny LFM2-Audio of `lfm2_audio_tiny` answering chats in text and audio as LiquidAI's `liquid_audio` generates them,
//! interleaved and sequential (scripts/lfm2_audio_reply_reference.py regenerates the fixture).

use std::path::Path;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use inference::{
    AudioInput, AudioReplyFormat, ChatAudioParams, ChatCompletionRequest, ChatCompletionResponse,
    ChatStreamEvent, GgufModelBuilder, IsqType, MemoryGpuConfig, Model, ModelDType,
    MultimodalModelBuilder, PagedAttentionMetaBuilder, ReplyAudioOrder, RequestBuilder,
    TextMessageRole,
};
use inference_models_ssm::lfm2_audio::{reply::FRAME_TOKEN, speech::Frames};
use inference_nn::{kv_cache::CPU_KV_F32_ENV, loaders::AUDIO_DETOKENIZER_FILES};
use inference_tensor::{
    DType, Device, Tensor,
    quantized::{
        GgmlDType, QTensor,
        gguf_file::{Content, Value as GgufValue},
    },
    safetensors,
};

#[path = "../support/decode_graphs.rs"]
mod decode_graphs;
#[path = "../support/traces.rs"]
mod traces;

use crate::{
    lfm2_audio_tiny::{
        CPU_SPEECH_TOL, CPU_TOL, CUDA_SPEECH_TOL, CUDA_TOL, Chat, FIXTURES, PCM_PEAK,
        SPEECH_VISIBLE, VULKAN_TOL, difference, speaking_checkpoint, speech,
    },
    lfm2_bidirectional_tiny::device_name,
    speech_drawn::samples_off_by,
    tiny_harness::write_mmproj_gguf,
};
use decode_graphs::Counters;

const TEXT_END: &str = "<|text_end|>";
// the tiny tokenizer's first free ids, as the script gives them
const ADDED: [(u32, &str); 2] = [(267, TEXT_END), (268, FRAME_TOKEN)];
pub const SAMPLES_PER_FRAME: usize = 1920;
const RATE: u32 = 24_000;
/// What the checkpoint has beside LFM2 and the encoder for a reply to be spoken.
pub const SPEECH_TENSORS: [&str; 4] = [
    "audio_embedding.embedding.",
    "depth_linear.",
    "depthformer.",
    "depth_embeddings.",
];
/// Frames a stream turns into samples at a time.
const STREAMED_FRAMES: usize = 12;
/// Positions of paged cache asked for: enough for one reply (plus its prompt), not all `CROWD` at once.
const CROWDED_CONTEXT: usize = 320;
const CROWD: u64 = 4;
// distinct replies cycled across the crowd so preempted requests must keep their own frames
const CROWD_SEEDS: u64 = 2;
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
    seed: Option<u64>,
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
    with_rows(&dir.path().join("model.safetensors"), rows)?;
    Ok(dir)
}

/// Sets `rows` of the tables in the file of `weights`.
pub fn with_rows(weights: &Path, rows: &[Row]) -> anyhow::Result<()> {
    let mut tensors = safetensors::load(weights, &Device::Cpu)?;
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
    safetensors::save(&tensors, weights)?;
    Ok(())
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
    let request = match reply.seed {
        Some(seed) => request.set_sampler_seed(seed),
        None => request,
    };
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

pub async fn load(dir: &Path, device: &str, paged: Option<Option<usize>>) -> anyhow::Result<Model> {
    let mut builder = MultimodalModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device(device);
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
    let mut devs = vec![Device::Cpu];
    if cfg!(feature = "vulkan") {
        devs.extend(Device::new_vulkan(0).ok());
    }
    assert_replies(
        checkpoint.path(),
        &replies.replies,
        Some(&replies.written),
        &devs,
    )
    .await
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn replies_are_what_the_published_code_says_on_cuda() -> anyhow::Result<()> {
    let Ok(cuda) = Device::new_cuda(0) else {
        return Ok(());
    };
    let replies = replies()?;
    let checkpoint = replying_checkpoint(&replies.rows)?;
    assert_replies(
        checkpoint.path(),
        &replies.replies,
        Some(&replies.written),
        &[cuda],
    )
    .await
}

/// Answers every chat alone, streamed, and all at once, on each device and cache.
pub async fn assert_replies(
    checkpoint: &Path,
    replies: &[Reply],
    written: Option<&Chat>,
    devs: &[Device],
) -> anyhow::Result<()> {
    // the default f16 cache rounds by more than the text's tolerance
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let clip = clip(&Path::new(FIXTURES).join("clip.wav"))?;
    let mut failures = Vec::new();
    let runs = devs
        .iter()
        .cloned()
        .flat_map(|device| [(device.clone(), None), (device, Some(None))]);
    for (device, paged) in runs {
        let (tol, text_tol) = match (device.is_cpu(), device.is_vulkan()) {
            (true, _) => (CPU_SPEECH_TOL, CPU_TOL),
            (_, true) => (CUDA_SPEECH_TOL, VULKAN_TOL),
            _ => (CUDA_SPEECH_TOL, CUDA_TOL),
        };
        let device = device_name(&device);
        let model = load(checkpoint, device, paged).await?;
        let label = format!("{device} paged={}", paged.is_some());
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
        let written = async {
            match written {
                Some(chat) => Some(difference(&model, chat).await),
                None => None,
            }
        };
        let (spoken, written) = futures::future::join(spoken, written).await;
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
            None => {}
            Some(Ok((off, _))) if off < text_tol => {}
            other => failures.push(format!("{label} text beside replies: {other:?}")),
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// An ISQ load of `checkpoint` that writes a UQFF, and a load of the UQFF alone, answer `reply` in the same sound; `codec`
/// are the files that turn frames into samples, and `speaks` how the names of the tensors that make frames begin.
pub async fn assert_a_uqff_speaks(
    checkpoint: &Path,
    reply: &Reply,
    codec: &[&str],
    speaks: &[&str],
) -> anyhow::Result<()> {
    let clip = clip(&Path::new(FIXTURES).join("clip.wav"))?;
    let uqff = tempfile::tempdir()?;
    let builder = |dir: &Path| {
        MultimodalModelBuilder::new(dir.to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
    };
    let model = builder(checkpoint)
        .with_isq(IsqType::Q8_0)
        .write_uqff(uqff.path().join("model.uqff"))
        .build()
        .await?;
    let written = pcm(&model.send_chat_request(request(reply, &clip)).await?)?;
    drop(model);
    for file in codec {
        anyhow::ensure!(
            std::fs::read(uqff.path().join(file))? == std::fs::read(checkpoint.join(file))?,
            "`{file}` is another"
        );
    }
    let stored = safetensors::load(checkpoint.join("model.safetensors"), &Device::Cpu)?;
    let kept = safetensors::load(uqff.path().join("residual.safetensors"), &Device::Cpu)?;
    for (name, tensor) in &stored {
        // LFM3-Audio stores each codebook's head again beside the table it is tied to
        let again = name.ends_with(".to_logits.weight");
        if !again && speaks.iter().any(|part| name.starts_with(part)) {
            let kept = kept
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("no `{name}` in the UQFF"))?;
            anyhow::ensure!(kept.dims() == tensor.dims(), "{name}");
            let bits = |t: &Tensor| t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
            anyhow::ensure!(bits(kept)? == bits(tensor)?, "`{name}` moved");
        }
    }
    let files = traces::uqff_files(uqff.path())?;
    let model = builder(uqff.path())
        .from_uqff(vec![files[0].clone()])
        .build()
        .await?;
    let read = pcm(&model.send_chat_request(request(reply, &clip)).await?)?;
    anyhow::ensure!(!written.1.is_empty(), "silent");
    anyhow::ensure!(written == read, "the UQFF says something else");
    Ok(())
}

#[tokio::test]
async fn a_uqff_keeps_what_speaks() -> anyhow::Result<()> {
    let Replies { rows, replies, .. } = replies()?;
    let checkpoint = replying_checkpoint(&rows)?;
    assert_a_uqff_speaks(
        checkpoint.path(),
        &replies[0],
        &AUDIO_DETOKENIZER_FILES,
        &SPEECH_TENSORS,
    )
    .await
}

// the names of LiquidAI's `tokenizer` GGUF for its detokenizer's modules
const DETOKENIZER_NAMES: [(&str, &str); 18] = [
    ("lfm.layers.", "blk."),
    ("operator_norm.", "attn_norm."),
    ("feed_forward.w1.", "ffn_gate."),
    ("feed_forward.w2.", "ffn_down."),
    ("feed_forward.w3.", "ffn_up."),
    ("conv.conv.", "shortconv.conv."),
    ("conv.in_proj.", "shortconv.in_proj."),
    (".conv.out_proj.", ".shortconv.out_proj."),
    ("self_attn.q_proj.", "attn_q."),
    ("self_attn.k_proj.", "attn_k."),
    ("self_attn.v_proj.", "attn_v."),
    ("self_attn.out_proj.", "attn_output."),
    ("self_attn.q_layernorm.", "attn_q_norm."),
    ("self_attn.k_layernorm.", "attn_k_norm."),
    ("lfm.embedding_norm.", "token_embd_norm."),
    ("lin.", "dense_2."),
    ("emb.emb.", "emb.emb."),
    ("ffn_norm.", "ffn_norm."),
];
const GGUF: &str = "tiny-F32.gguf";
const PROJECTOR: &str = "mmproj-tiny-F32.gguf";
const VOCODER: &str = "vocoder-tiny-F32.gguf";
const DETOKENIZER: &str = "tokenizer-tiny-F32.gguf";

/// `checkpoint` as LiquidAI publishes LFM2.5-Audio's GGUFs: the text model, the projector, a `vocoder` file with the
/// depthformer and every embedding of codes, and a `tokenizer` file with the detokenizer as an LFM2 of llama.cpp's.
fn published_ggufs(checkpoint: &Path) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let stored = safetensors::load(checkpoint.join("model.safetensors"), &Device::Cpu)?;
    let f32s = |tensor: &Tensor| QTensor::quantize(&tensor.contiguous()?, GgmlDType::F32);
    std::fs::copy(
        Path::new(FIXTURES).join("mmproj.gguf"),
        dir.path().join(PROJECTOR),
    )?;
    let mut text = std::fs::File::open(Path::new(FIXTURES).join("model.gguf"))?;
    let content = Content::read(&mut text)?;
    let tensors = content
        .tensor_infos
        .keys()
        .map(|name| {
            let tensor = match name.as_str() {
                "token_embd.weight" => f32s(&stored["lfm.embed_tokens.weight"])?,
                _ => content.tensor(&mut text, name, &Device::Cpu)?,
            };
            Ok((name.clone(), tensor))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let mut metadata = content.metadata.clone();
    if let Some(GgufValue::Array(names)) = metadata.get_mut("tokenizer.ggml.tokens") {
        for (id, name) in ADDED {
            names[id as usize] = GgufValue::String(name.to_string());
        }
    }
    let metadata = metadata
        .iter()
        .map(|(key, value)| (key.as_str(), value.clone()))
        .collect::<Vec<_>>();
    write_mmproj_gguf(&dir.path().join(GGUF), &metadata, &tensors)?;

    let mut vocoder = Vec::new();
    for (name, tensor) in &stored {
        if SPEECH_TENSORS.iter().any(|part| name.starts_with(part)) {
            let name = name.replace("bounded_attention", "attention");
            vocoder.push((name, f32s(tensor)?));
        }
    }
    let folder = checkpoint.join("audio_detokenizer");
    let mut detokenizer = Vec::new();
    for (name, tensor) in safetensors::load(folder.join("model.safetensors"), &Device::Cpu)? {
        let gguf = DETOKENIZER_NAMES
            .iter()
            .fold(name.clone(), |name, (hf, gguf)| name.replace(hf, gguf));
        if name.starts_with("emb.") {
            vocoder.push((gguf, f32s(&tensor)?));
        } else if gguf.contains("shortconv.conv.") {
            detokenizer.push((gguf, f32s(&tensor.squeeze(1)?)?));
        } else {
            detokenizer.push((gguf, f32s(&tensor)?));
        }
    }
    let config = |path: &Path| -> anyhow::Result<serde_json::Value> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    };
    let of = |config: &serde_json::Value, key: &str| {
        let value = config[key].as_u64().unwrap_or_else(|| panic!("no {key}"));
        GgufValue::U32(value.try_into().expect("a size"))
    };
    let architecture = |name: &str| GgufValue::String(name.to_string());
    let depthformer = &config(&checkpoint.join("config.json"))?["depthformer"];
    write_mmproj_gguf(
        &dir.path().join(VOCODER),
        &[
            ("general.architecture", architecture("this is the llm")),
            ("depthformer_n_layer", of(depthformer, "layers")),
            ("depthformer_n_embd", of(depthformer, "dim")),
        ],
        &vocoder,
    )?;
    let lfm = config(&folder.join("config.json"))?;
    // the text embedding it has no use for
    let side = |key: &str| lfm[key].as_u64().map_or(0, |side| side as usize);
    let unused = (side("vocab_size"), side("hidden_size"));
    let unused = Tensor::zeros(unused, DType::F32, &Device::Cpu)?;
    detokenizer.push(("token_embd.weight".to_string(), f32s(&unused)?));
    let heads = lfm["layer_types"]
        .as_array()
        .expect("a list")
        .iter()
        .map(|layer| match layer.as_str() {
            Some("conv") => GgufValue::U32(0),
            _ => of(&lfm, "num_key_value_heads"),
        })
        .collect();
    // the config's size goes through LFM2's adjustment, which the published file has applied
    let gate = detokenizer
        .iter()
        .find(|(name, _)| name == "blk.0.ffn_gate.weight")
        .expect("a feed-forward");
    let feed_forward = GgufValue::U32(gate.1.shape().dims()[0].try_into()?);
    write_mmproj_gguf(
        &dir.path().join(DETOKENIZER),
        &[
            ("general.architecture", architecture("lfm2")),
            ("lfm2.block_count", of(&lfm, "num_hidden_layers")),
            ("lfm2.context_length", of(&lfm, "max_position_embeddings")),
            ("lfm2.embedding_length", of(&lfm, "hidden_size")),
            ("lfm2.feed_forward_length", feed_forward),
            ("lfm2.attention.head_count", of(&lfm, "num_attention_heads")),
            ("lfm2.attention.head_count_kv", GgufValue::Array(heads)),
            ("lfm2.rope.freq_base", GgufValue::F32(1e6)),
            (
                "lfm2.attention.layer_norm_rms_epsilon",
                GgufValue::F32(1e-5),
            ),
            ("lfm2.vocab_size", of(&lfm, "vocab_size")),
            ("lfm2.shortconv.l_cache", of(&lfm, "conv_L_cache")),
            ("lfm2.attention.sliding_window", of(&lfm, "sliding_window")),
        ],
        &detokenizer,
    )?;
    Ok(dir)
}

#[tokio::test]
async fn the_published_ggufs_speak() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let Replies { rows, replies, .. } = replies()?;
    let checkpoint = replying_checkpoint(&rows)?;
    let clip = clip(&Path::new(FIXTURES).join("clip.wav"))?;
    let ggufs = published_ggufs(checkpoint.path())?;
    let uqff = tempfile::tempdir()?;
    let load = || {
        GgufModelBuilder::new(ggufs.path().to_string_lossy(), vec![GGUF])
            .with_mmproj_files(vec![PROJECTOR])
            .with_tokenizer_json(checkpoint.path().join("tokenizer.json").to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
    };
    let model = load().build().await?;
    for reply in &replies {
        let (off, _) = off_by(&model, reply, &clip).await?;
        anyhow::ensure!(off < reply.tolerance(CPU_SPEECH_TOL), "off by {off}");
    }
    drop(model);
    // the detokenizer is among the model's own tensors here, and has no files to copy
    let written = load()
        .with_isq(IsqType::Q8_0)
        .write_uqff(uqff.path().join("model.uqff"))
        .build()
        .await?;
    let expected = pcm(&written
        .send_chat_request(request(&replies[0], &clip))
        .await?)?;
    drop(written);
    let files = traces::uqff_files(uqff.path())?;
    let model = MultimodalModelBuilder::new(uqff.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .from_uqff(vec![files[0].clone()])
        .build()
        .await?;
    let read = pcm(&model.send_chat_request(request(&replies[0], &clip)).await?)?;
    anyhow::ensure!(!read.1.is_empty() && read == expected, "the UQFF differs");
    drop(model);

    std::fs::remove_file(ggufs.path().join(VOCODER))?;
    let silent = load().build().await?;
    let refused = silent.send_chat_request(request(&replies[0], &clip)).await;
    let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
    anyhow::ensure!(refused.contains("`vocoder-*.gguf`"), "{refused}");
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
    let (device, tol) = match cuda {
        true => ("cuda:0", CUDA_SPEECH_TOL),
        false => ("cpu", CPU_SPEECH_TOL),
    };
    let snapshotter = decode_graphs::recorder();
    let Replies { rows, replies, .. } = replies()?;
    let checkpoint = replying_checkpoint(&rows)?;
    let clip = clip(&Path::new(FIXTURES).join("clip.wav"))?;
    let model = load(checkpoint.path(), device, Some(Some(CROWDED_CONTEXT))).await?;
    let drawn = |seed: u64| {
        let mut request = request(&replies[CROWDING], &clip)
            .set_sampler_seed(seed)
            .set_sampler_max_len(CROWDING_STEPS);
        let audio = request.request_mut().audio.as_mut().expect("spoken");
        (audio.temperature, audio.top_k) = (None, None);
        async { pcm(&model.send_chat_request(request).await?) }
    };
    let mut alone = Vec::new();
    for seed in 0..CROWD_SEEDS {
        alone.push(drawn(seed).await?);
    }
    anyhow::ensure!(alone[0].1 != alone[1].1, "seeds change nothing");
    let preempted = || Counters::take(&snapshotter).total(PREEMPTIONS, &[]);
    anyhow::ensure!(preempted() == 0, "one reply does not fit");
    let together =
        futures::future::try_join_all((0..CROWD).map(|i| drawn(i % CROWD_SEEDS))).await?;
    anyhow::ensure!(preempted() > 0, "the cache holds every reply");
    for (i, together) in together.iter().enumerate() {
        let seed = i % CROWD_SEEDS as usize;
        let alone = &alone[seed];
        anyhow::ensure!(
            alone.0 == together.0,
            "request {i} (seed {seed}) says something else"
        );
        let (alone, together) = (samples(&alone.1), samples(&together.1));
        let off = samples_off_by(&together, 1, &alone)?;
        anyhow::ensure!(off < tol, "request {i} (seed {seed}) off by {off}");
    }
    Ok(())
}

#[tokio::test]
async fn what_cannot_be_spoken_is_refused() -> anyhow::Result<()> {
    let Replies { rows, replies, .. } = replies()?;
    let checkpoint = replying_checkpoint(&rows)?;
    let model = load(checkpoint.path(), "cpu", None).await?;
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
    let silent = load(checkpoint.path(), "cpu", None).await?;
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
