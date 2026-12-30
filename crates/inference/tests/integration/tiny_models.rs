//! The tiny generative checkpoints the sweeps go over, one row a model, and what the sweeps share: requests, the
//! comparison of answers, and lists of known gaps.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures::StreamExt;
use inference::{
    AudioInput, IsqType, LogitsOutput, Model, ModelDType, MultimodalMessages,
    MultimodalModelBuilder, PagedCacheSpec, PromptInput, PromptLogitsRequest, RequestBuilder,
    TextMessageRole, TextModelBuilder, UqffWriteConfig,
};
use serde_json::{Value, json};
use tokio::sync::{Semaphore, oneshot};
use tokio::task::JoinSet;
use tracing::{Instrument, instrument::Instrumented};

use crate::small_vlm_tiny::{self, picture};
use crate::{hf_convert_tiny as converted, mamba_tiny, published_tiny, rwkv_tiny};

#[path = "../support/audio_flamingo3_tiny.rs"]
mod audio_flamingo3;
#[path = "../support/fish_realtime_tiny.rs"]
mod fish_realtime;
#[path = "../support/glm_asr_tiny.rs"]
mod glm_asr;
#[path = "../support/granite_speech_tiny.rs"]
mod granite_speech;
#[path = "../support/higgs_audio_tiny.rs"]
mod higgs_audio;
#[path = "../support/llama_tiny.rs"]
mod llama;
#[path = "../support/meralion2_tiny.rs"]
mod meralion2;
#[path = "../support/nemotron_transcribe_tiny.rs"]
mod nemotron_transcribe;
#[path = "../support/qwen2_audio_tiny.rs"]
mod qwen2_audio;
#[path = "../support/qwen3_asr_tiny.rs"]
mod qwen3_asr;
#[path = "../support/qwen_vl_tiny.rs"]
mod qwen_vl;
#[path = "../support/ultravox_tiny.rs"]
mod ultravox;
#[path = "../support/voxtral_chat_tiny.rs"]
mod voxtral_chat;

#[cfg(feature = "cuda")]
pub(crate) const CUDA: &str = "cuda:0";
#[cfg(feature = "metal")]
pub(crate) const METAL: &str = "metal:0";
#[cfg(feature = "vulkan")]
pub(crate) const VULKAN: &str = "vulkan:0";
#[cfg(feature = "cuda")]
pub(crate) const AT_ONCE_ON_CUDA: usize = 4;
#[cfg(feature = "vulkan")]
const AT_ONCE_ON_VULKAN: usize = 8;
// an integrated GPU times a compute ring out under many streams
#[cfg(feature = "vulkan")]
const AT_ONCE_ON_AN_IGPU: usize = 1;

type Build = Box<dyn Fn() -> anyhow::Result<tempfile::TempDir> + Send + Sync>;

/// The models that round by more than the others, by how much.
#[cfg(any(feature = "cuda", feature = "vulkan"))]
pub(crate) type Tolerances = &'static [(f32, &'static [&'static str])];

/// The most likely tokens of each step, best first.
pub(crate) type Steps = Vec<Vec<(u32, f32)>>;

// tokens the paged cache holds, enough for a sweep's requests together
const PAGED_CONTEXT: usize = 1024;
// each step's tokens asked for, and how many of them have to be in the other answer too
const TOP: usize = 16;
const COMPARED: usize = 8;
// a token that cannot come is given about this or less
const LOWEST_LOGPROB: f32 = -80.0;
const PICTURE: (u32, u32) = (56, 56);
const SAMPLE_RATE: u32 = 16_000;
const CLIP_SAMPLES: usize = 16_000;
const TONE_HZ: f32 = 440.0;
// below every tiny vocabulary and its media tokens
const TOKEN_SPAN: usize = 47;
const FIRST_TOKEN: usize = 10;
const SPARSE_TOPK: usize = 6;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Medium {
    Nothing,
    /// A multimodal model whose checkpoint has no tower.
    Left,
    Picture,
    Clip,
}

impl Medium {
    pub(crate) fn is_read(self) -> bool {
        matches!(self, Self::Picture | Self::Clip)
    }
}

pub(crate) struct TinyModel {
    pub(crate) name: String,
    pub(crate) medium: Medium,
    pub(crate) build: Build,
}

impl TinyModel {
    pub(crate) async fn load(&self, dir: &tempfile::TempDir, how: Load) -> anyhow::Result<Model> {
        load(dir.path(), self.medium, how).await
    }
}

/// The models whose checkpoints are built in code; those of the fixture directories need no row.
type Row = (
    &'static str,
    Medium,
    fn() -> anyhow::Result<tempfile::TempDir>,
);

fn rows() -> Vec<Row> {
    use Medium::{Clip, Left, Nothing, Picture};
    vec![
        ("llama", Nothing, llama::tiny_llama_checkpoint),
        ("llama3", Nothing, converted::llama3),
        ("qwen1", Nothing, converted::qwen1),
        ("gemma2", Nothing, converted::gemma2),
        ("phi3", Nothing, converted::phi3),
        ("starcoder2", Nothing, converted::starcoder2),
        ("granite", Nothing, converted::granite),
        ("ernie4_5", Nothing, converted::ernie45),
        ("lfm2", Nothing, converted::lfm2),
        ("glm4", Nothing, converted::glm4),
        ("deepseek_v3", Nothing, converted::deepseek2),
        ("hunyuan_dense", Nothing, converted::hunyuan_dense),
        ("mamba", Nothing, converted::mamba),
        (
            "qwen3",
            Nothing,
            crate::qwen3_sliding_window_tiny::tiny_qwen3,
        ),
        (
            "qwen3_moe",
            Nothing,
            crate::qwen3_sliding_window_tiny::tiny_qwen3_moe,
        ),
        ("exaone3", Nothing, crate::exaone_tiny::tiny_exaone3),
        ("exaone4", Nothing, crate::exaone_tiny::tiny_exaone4),
        ("k_exaone", Nothing, crate::exaone_tiny::tiny_k_exaone),
        ("seed_oss", Nothing, crate::seed_oss_tiny::tiny_seed_oss),
        ("olmo", Nothing, crate::olmo_tiny::tiny_olmo),
        ("olmo2", Nothing, crate::olmo_tiny::tiny_olmo2),
        ("olmo3", Nothing, crate::olmo_tiny::tiny_olmo3),
        ("olmoe", Nothing, crate::olmo_tiny::tiny_olmoe),
        (
            "granite_moe",
            Nothing,
            crate::granite_tiny::tiny_granite_moe_shared,
        ),
        (
            "ernie4_5_moe",
            Nothing,
            crate::ernie4_5_tiny::tiny_ernie4_5_moe,
        ),
        ("mistral4", Nothing, || {
            crate::mistral4_tiny::tiny_mistral4(None)
        }),
        ("gpt_oss", Nothing, || {
            crate::local_attention_tiny::tiny_gpt_oss(crate::local_attention_tiny::GPT_OSS_LAYERS)
        }),
        ("llama4", Left, crate::local_attention_tiny::tiny_llama4),
        ("gemma4", Left, crate::local_attention_tiny::tiny_gemma4),
        ("deepseek_v32", Nothing, || {
            crate::deepseek_v32_tiny::build_tiny_v32(SPARSE_TOPK, false)
        }),
        ("deepseek_v4", Nothing, || {
            crate::deepseek_v4_tiny::build_tiny_deepseek_v4(SPARSE_TOPK)
        }),
        ("glm_moe_dsa", Nothing, || {
            crate::glm_moe_dsa_tiny::build_tiny_glm_dsa(SPARSE_TOPK, true)
        }),
        (
            "glm_moe_dsa_fp8",
            Nothing,
            crate::glm_moe_dsa_tiny::build_tiny_glm_dsa_fp8,
        ),
        ("glm5_next", Nothing, || {
            crate::glm5_next_tiny::build_tiny_glm5_next(false)
        }),
        ("nemochonk", Nothing, crate::nemochonk_tiny::text_checkpoint),
        ("minimax_01", Nothing, || {
            use crate::minimax_01_tiny::{M1_ALPHA, PARTIAL_ROTARY_DIM, build_tiny_minimax_01};
            build_tiny_minimax_01(0, true, PARTIAL_ROTARY_DIM, M1_ALPHA)
        }),
        ("minimax_m2", Nothing, || {
            crate::minimax_m2_tiny::build_tiny_minimax_m2(0)
        }),
        (
            "minimax_m2_fp8",
            Nothing,
            crate::minimax_m2_tiny::build_tiny_minimax_m2_fp8,
        ),
        ("minimax_m3", Nothing, || {
            crate::minimax_m3_tiny::build_tiny_minimax_m3(0)
        }),
        ("kimi_linear", Nothing, || {
            crate::kimi_linear_tiny::checkpoint(crate::kimi_linear_tiny::KIND)
        }),
        ("kimi_k3_text", Nothing, || {
            crate::kimi_k3_tiny::build_tiny_kimi_k3(2, None)
        }),
        ("mamba2", Nothing, || {
            mamba_tiny::checkpoint(mamba_tiny::Kind::Mamba2)
        }),
        ("falcon_mamba", Nothing, || {
            mamba_tiny::checkpoint(mamba_tiny::Kind::FalconMamba)
        }),
        ("jamba", Nothing, || {
            mamba_tiny::checkpoint(mamba_tiny::Kind::Jamba)
        }),
        ("falcon_h1", Nothing, || {
            use crate::falcon_h1_tiny::{checkpoint, config, weights};
            checkpoint(config(false, false), &weights(false)?)
        }),
        ("nemotron_h", Nothing, crate::nemotron_h_tiny::checkpoint),
        (
            "nemotron_h_puzzle",
            Nothing,
            crate::nemotron_h_tiny::puzzle_checkpoint,
        ),
        ("rwkv7", Nothing, || {
            rwkv_tiny::checkpoint(rwkv_tiny::Kind::Rwkv7)
        }),
        ("rwkv6", Nothing, || {
            rwkv_tiny::checkpoint(rwkv_tiny::Kind::Rwkv6)
        }),
        ("arwkv", Nothing, || {
            rwkv_tiny::checkpoint(rwkv_tiny::Kind::Arwkv)
        }),
        ("qrwkv6", Nothing, || {
            rwkv_tiny::checkpoint(rwkv_tiny::Kind::Qrwkv6)
        }),
        ("inkling2_text", Nothing, crate::inkling2_tiny::checkpoint),
        ("qwen3_5_text", Nothing, || {
            crate::qwen3_5_text_tiny::tiny_qwen3_5_text(crate::qwen3_5_text_tiny::HEAD_DIM, false)
        }),
        ("flash_next", Nothing, || {
            crate::qwen4exp_text_tiny::tiny_flash_next(crate::qwen4exp_text_tiny::DENSE_BUDGET)
        }),
        ("flash_next_vl", Picture, qwen_vl::tiny_flash_next_vl),
        ("audio_flamingo3", Clip, audio_flamingo3::tiny_checkpoint),
        ("fish_realtime", Clip, fish_realtime::tiny_checkpoint),
        ("glm_asr", Clip, glm_asr::tiny_checkpoint),
        ("higgs_audio", Clip, higgs_audio::tiny_checkpoint),
        ("granite_speech", Clip, granite_speech::tiny_checkpoint),
        ("meralion2", Clip, meralion2::tiny_checkpoint),
        (
            "nemotron_transcribe",
            Clip,
            nemotron_transcribe::tiny_checkpoint,
        ),
        ("qwen2_audio", Clip, qwen2_audio::tiny_checkpoint),
        ("qwen3_asr", Clip, qwen3_asr::tiny_checkpoint),
        ("ultravox", Clip, ultravox::tiny_checkpoint),
        ("voxtral_chat", Clip, voxtral_chat::tiny_checkpoint),
    ]
}

fn directories(path: &str) -> anyhow::Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            names.push(entry.file_name().to_string_lossy().to_string());
        }
    }
    names.sort();
    Ok(names)
}

pub(crate) fn tiny_models() -> anyhow::Result<Vec<TinyModel>> {
    let images = crate::image_sizes_tiny::built().into_iter();
    let images = images.map(|(name, build)| (name, Medium::Picture, build));
    let mut models: Vec<TinyModel> = rows()
        .into_iter()
        .chain(images)
        .map(|(name, medium, build)| TinyModel {
            name: name.to_string(),
            medium,
            build: Box::new(build),
        })
        .collect();
    for name in directories(published_tiny::FIXTURES)? {
        let checkpoint = name.clone();
        models.push(TinyModel {
            name,
            medium: Medium::Nothing,
            build: Box::new(move || published_tiny::checkpoint(&checkpoint, None)),
        });
    }
    for name in directories(small_vlm_tiny::FIXTURES)? {
        let fixture = Path::new(small_vlm_tiny::FIXTURES).join(&name);
        models.push(TinyModel {
            medium: match small_vlm_tiny::HEARS_ONLY.contains(&name.as_str()) {
                true => Medium::Clip,
                false => Medium::Picture,
            },
            name: format!("small_vlm/{name}"),
            build: Box::new(move || small_vlm_tiny::copied(&fixture, false)),
        });
    }
    Ok(models)
}

/// How a checkpoint is loaded: in F32, and by default each answer from its own prefill, whole.
#[derive(Clone, Default)]
pub(crate) struct Load {
    /// The CPU where none is named.
    pub(crate) device: Option<&'static str>,
    pub(crate) paged: bool,
    pub(crate) kept_prefixes: Option<usize>,
    pub(crate) chunks: Option<Chunks>,
    pub(crate) write_uqff: Option<UqffWriteConfig>,
    pub(crate) from_uqff: Option<Vec<PathBuf>>,
    pub(crate) isq: Option<IsqType>,
    pub(crate) split: Option<Split>,
}

impl Load {
    pub(crate) fn paged(device: Option<&'static str>) -> Self {
        Self {
            device,
            paged: true,
            ..Self::default()
        }
    }
}

/// The most prompt tokens a paged step reads: of one prompt beside others, and of all together.
#[derive(Clone, Copy)]
pub(crate) struct Chunks {
    pub(crate) prompt: usize,
    pub(crate) step: usize,
}

/// The first so many layers on one device and the rest on the other, beside a head on `Load::device`.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) enum Split {
    /// As `--device-layers` maps a model that does not fit.
    GpuFirst(usize),
    /// As a topology file may.
    CpuFirst(usize),
}

#[cfg(feature = "cuda")]
const LAYER_COUNTS: [&str; 7] = [
    "num_hidden_layers",
    "num_transformer_layers",
    "n_layer",
    "n_layers",
    "num_layers",
    "num_decoder_layers",
    "decoder_layers",
];
// a token a model rules out has the lowest logit of its dtype, or none
#[cfg(feature = "cuda")]
const MASKED_LOGIT: f32 = 1e30;

const TOPOLOGY_FILE: &str = "topology.yml";

// past any tiny model's, so placement plans no memory for full-size pictures, gigabytes a busy machine may lack
const ALL_LAYERS: usize = 64;

/// Every layer on the first device, placed without sizing the model.
pub(crate) fn one_device() -> Vec<String> {
    vec![format!("0:{ALL_LAYERS}")]
}

pub(crate) async fn load(dir: &Path, medium: Medium, how: Load) -> anyhow::Result<Model> {
    // one body for the two builders, which share no trait
    macro_rules! load {
        ($builder:ident) => {{
            let mut builder = $builder::new(dir.to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_load_recipes(false)
                .with_prefix_cache_n(how.kept_prefixes);
            builder = match how.device {
                Some(device) => builder.with_device(device),
                None => builder.with_force_cpu(),
            };
            if how.paged {
                builder = builder.with_paged_attn(PagedCacheSpec {
                    context_len: Some(PAGED_CONTEXT),
                    ..PagedCacheSpec::default()
                });
            }
            if let Some(chunks) = how.chunks {
                builder = builder
                    .with_max_prefill_chunk_tokens(chunks.prompt)
                    .with_max_num_batched_tokens(chunks.step);
            }
            if let Some(config) = how.write_uqff {
                builder = builder.write_uqff(config);
            }
            if let Some(files) = how.from_uqff {
                builder = builder.from_uqff(files);
            }
            if let Some(isq) = how.isq {
                builder = builder.with_isq(isq);
            }
            match how.split {
                Some(Split::GpuFirst(layers)) => {
                    builder = builder.with_device_layers(vec![format!("0:{layers}")]);
                }
                Some(Split::CpuFirst(layers)) => {
                    let topology = dir.join(TOPOLOGY_FILE);
                    std::fs::write(&topology, format!("0-{layers}:\n  device: cpu\n"))?;
                    builder = builder.with_topology_from_path(topology);
                }
                None if how.device.is_none() => {
                    builder = builder.with_device_layers(one_device());
                }
                None => {}
            }
            Ok(builder.build().await?)
        }};
    }
    match medium {
        Medium::Nothing => load!(TextModelBuilder),
        _ => load!(MultimodalModelBuilder),
    }
}

pub(crate) fn prompt(first: usize, len: usize) -> Vec<u32> {
    let ids = (first..first + len).map(|i| FIRST_TOKEN + i * i * 7 % TOKEN_SPAN);
    ids.map(|id| id as u32).collect()
}

fn completion(prompt: &[u32], steps: usize) -> Vec<u8> {
    let request = json!({
        "model": "default",
        "prompt": prompt,
        "max_tokens": steps,
        "temperature": 0.0,
        "logprobs": TOP,
        "ignore_eos": true,
    });
    request.to_string().into_bytes()
}

fn most_likely(step: &Value) -> Option<Vec<(u32, f32)>> {
    let top = step["top_logprobs"].as_array()?.iter();
    let top = top.filter_map(|top| {
        let logprob = top["logprob"].as_f64()? as f32;
        Some((top["token_id"].as_u64()? as u32, logprob))
    });
    Some(top.collect()).filter(|top: &Vec<_>| !top.is_empty())
}

fn steps_of(response: &Value) -> Steps {
    let content = &response["choices"][0]["logprobs"]["content"];
    let steps = content.as_array().into_iter().flatten();
    steps.filter_map(most_likely).collect()
}

/// The greedy answer to a prompt of token ids.
pub(crate) async fn answer(model: &Model, prompt: &[u32], steps: usize) -> anyhow::Result<Steps> {
    let response = model.completion_json(&completion(prompt, steps)).await?;
    Ok(steps_of(&serde_json::from_str(&response)?))
}

/// The greedy answer to a prompt as a stream, which tells `decoding` once its first token is out.
pub(crate) async fn streamed(
    model: &Model,
    prompt: &[u32],
    steps: usize,
    decoding: oneshot::Sender<()>,
) -> anyhow::Result<Steps> {
    let request = completion(prompt, steps);
    let mut stream = model.completion_stream_json(&request).await?;
    let mut decoding = Some(decoding);
    let mut said = Vec::new();
    while let Some(event) = stream.next().await {
        let event = event.to_json();
        anyhow::ensure!(!event.contains(r#""event":"error""#), event);
        let event: Value = serde_json::from_str(&event)?;
        let step = &event["data"]["choices"][0]["logprobs"];
        said.extend(most_likely(step));
        if let Some(decoding) = decoding.take() {
            let _ = decoding.send(());
        }
    }
    Ok(said)
}

/// The greedy answer to a chat turn with a picture or a clip.
pub(crate) async fn media_answer(
    model: &Model,
    medium: Medium,
    steps: usize,
) -> anyhow::Result<Steps> {
    let messages = MultimodalMessages::new();
    let messages = match medium {
        Medium::Clip => {
            let tone = |i: usize| i as f32 * TONE_HZ * std::f32::consts::TAU / SAMPLE_RATE as f32;
            let sound = AudioInput {
                samples: (0..CLIP_SAMPLES).map(|i| 0.3 * tone(i).sin()).collect(),
                sample_rate: SAMPLE_RATE,
                channels: 1,
            };
            messages.add_audio_message(TextMessageRole::User, "Hear.", vec![sound])
        }
        _ => messages.add_image_message(TextMessageRole::User, "Look.", vec![picture(PICTURE)]),
    };
    let request = RequestBuilder::from(messages)
        .set_sampler_max_len(steps)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(TOP);
    let response = model.send_chat_request(request).await?;
    Ok(steps_of(&serde_json::to_value(response)?))
}

/// The decoder's layers, which a multimodal config has beside its towers'.
#[cfg(feature = "cuda")]
pub(crate) fn layers(dir: &Path) -> anyhow::Result<usize> {
    if let Ok(params) = std::fs::read_to_string(dir.join("params.json")) {
        let params: Value = serde_json::from_str(&params)?;
        let pattern = params["hybrid_layer_pattern"].as_str().unwrap_or_default();
        return Ok(pattern.matches(['M', '*']).count());
    }
    let config = std::fs::read_to_string(dir.join("config.json"))?;
    let config: Value = serde_json::from_str(&config.replace("Infinity", "0"))?;
    let named = |config: &Value| {
        let counts = LAYER_COUNTS.iter().filter_map(|key| config[*key].as_u64());
        let kinds = config["layers_block_type"].as_array().map(Vec::len);
        counts.map(|count| count as usize).next().or(kinds)
    };
    let text = [
        "text_config",
        "llm_config",
        "language_config",
        "thinker_config",
        "lfm",
    ];
    let text = text.iter().filter_map(|key| match &config[*key] {
        Value::Null => None,
        text => named(text).or_else(|| named(&text["text_config"])),
    });
    let mut text = text.chain(named(&config));
    text.next()
        .ok_or_else(|| anyhow::anyhow!("no layer count in {config}"))
}

/// A prompt's logits at every position.
pub(crate) async fn prompt_scores(model: &Model, prompt: Vec<u32>) -> anyhow::Result<Vec<f32>> {
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(prompt),
            output: LogitsOutput::Logits,
            audio: Vec::new(),
        })
        .await?;
    scored
        .logits
        .ok_or_else(|| anyhow::anyhow!("no logits for a request that asked for them"))
}

/// The largest difference of two prompts' logits.
pub(crate) fn scores_apart(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }
    let apart = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    // a NaN is the largest
    apart.max_by(f32::total_cmp).unwrap_or(f32::INFINITY)
}

/// How far each of `tokens` positions' logits are from another load's, as a share of their own spread.
#[cfg(feature = "cuda")]
pub(crate) fn positions_apart(a: &[f32], b: &[f32], tokens: usize) -> Vec<f32> {
    if a.len() != b.len() || a.is_empty() {
        return vec![f32::INFINITY; tokens];
    }
    let of_position = |(a, b): (&[f32], &[f32])| {
        let both = || std::iter::zip(a, b).filter(|(a, b)| a.abs() < MASKED_LOGIT || a != b);
        let count = both().count() as f32;
        let mean = both().map(|(a, _)| a).sum::<f32>() / count;
        let spread = both().map(|(a, _)| (a - mean).powi(2)).sum::<f32>();
        let apart = both().map(|(a, b)| (a - b).powi(2)).sum::<f32>();
        let share = (apart / spread).sqrt();
        if share.is_nan() { f32::INFINITY } else { share }
    };
    let width = a.len() / tokens;
    std::iter::zip(a.chunks(width), b.chunks(width))
        .map(of_position)
        .collect()
}

/// The largest difference of two answers' log-probabilities, up to where a tie sends them apart.
pub(crate) fn apart(a: &Steps, b: &Steps) -> f32 {
    if a.is_empty() || b.is_empty() {
        return f32::INFINITY;
    }
    let mut worst = 0f32;
    for (a, b) in a.iter().zip(b) {
        for (id, logprob) in a.iter().take(COMPARED) {
            let other = b.iter().find(|(other, _)| other == id);
            let other = other.map_or(f32::INFINITY, |(_, logprob)| logprob.max(LOWEST_LOGPROB));
            let difference = (logprob.max(LOWEST_LOGPROB) - other).abs();
            // a NaN is no agreement
            worst = worst.max(if difference.is_nan() {
                f32::INFINITY
            } else {
                difference
            });
        }
        if a[0].0 != b[0].0 {
            return worst;
        }
    }
    if a.len() == b.len() {
        worst
    } else {
        f32::INFINITY
    }
}

#[cfg(any(feature = "cuda", feature = "vulkan"))]
pub(crate) fn tolerance(of_models: Tolerances, name: &str, others: f32) -> f32 {
    let own = of_models.iter().find(|(_, models)| models.contains(&name));
    own.map_or(others, |(tolerance, _)| *tolerance)
}

/// How many models the first Vulkan device takes side by side, if there is one. Without its matrix cores, whose f16
/// operands round by more than the sweeps' tolerances.
#[cfg(feature = "vulkan")]
pub(crate) fn vulkan_at_once() -> Option<usize> {
    unsafe { std::env::set_var(inference_tensor::vulkan::NO_MATRIX_CORES_ENV, "1") };
    let Ok(device) = inference_tensor::Device::new_vulkan(0) else {
        eprintln!("SKIP: no Vulkan device");
        return None;
    };
    Some(
        if inference_nn::utils::memory_usage::has_dedicated_memory(&device) {
            AT_ONCE_ON_VULKAN
        } else {
            AT_ONCE_ON_AN_IGPU
        },
    )
}

/// A fault: the case it is of, as the gap list names it, and what was seen.
pub(crate) type Fault = (String, String);

/// What `answer` has otherwise than `expected`, which has to be one.
pub(crate) fn differing(
    expected: &anyhow::Result<Steps>,
    answer: &anyhow::Result<Steps>,
    tolerance: f32,
) -> Option<String> {
    let (expected, answer) = match (expected, answer) {
        (Ok(expected), Ok(answer)) => (expected, answer),
        (expected, answer) => {
            let failure =
                |answer: &anyhow::Result<Steps>| answer.as_ref().err().map(|e| format!("{e:#}"));
            let (expected, answer) = (failure(expected), failure(answer));
            return Some(format!(
                "failed: {answer:?}, the one expected: {expected:?}"
            ));
        }
    };
    let apart = apart(expected, answer);
    if apart < tolerance {
        return None;
    }
    let tokens = |steps: &Steps| steps.iter().map(|top| top[0]).collect::<Vec<_>>();
    let (expected, answer) = (tokens(expected), tokens(answer));
    Some(format!("off by {apart:.1e}, {answer:?} for {expected:?}"))
}

// the tiny checkpoints ship no chat template, which every load warns of
const LOGGED: &str =
    "warn,inference_core::pipeline::paths=error,inference_core::pipeline::loading=error";

/// A model's sweep that prints what its engines log of a failure, since a client is told only that there was one. The
/// request's line names the model; the engine's own lines, from its thread, do not.
pub(crate) fn logged<F: Future>(name: &str, sweep: F) -> Instrumented<F> {
    let failures = tracing_subscriber::fmt()
        .with_env_filter(LOGGED)
        .with_ansi(false)
        .with_thread_ids(true)
        .with_writer(std::io::stderr);
    // every sweep of a process shares the first one's
    let _ = failures.try_init();
    sweep.instrument(tracing::error_span!("model", name))
}

/// Runs `faults` over every model, `at_once` of them side by side, and holds what it finds to `gaps` (case, reason).
pub(crate) async fn assert_no_new_faults<F>(
    at_once: usize,
    gaps: &[(&str, &str)],
    faults: fn(TinyModel) -> F,
) -> anyhow::Result<()>
where
    F: Future<Output = Vec<Fault>> + Send + 'static,
{
    assert_no_new_faults_shard(0, 1, at_once, gaps, faults).await
}

pub(crate) async fn assert_no_new_faults_shard<F>(
    shard: usize,
    shards: usize,
    at_once: usize,
    gaps: &[(&str, &str)],
    faults: fn(TinyModel) -> F,
) -> anyhow::Result<()>
where
    F: Future<Output = Vec<Fault>> + Send + 'static,
{
    let permits = Arc::new(Semaphore::new(at_once));
    let mut running = JoinSet::new();
    let mut names = std::collections::HashMap::new();
    let mut included = std::collections::HashSet::new();
    let only = std::env::var("INFERENCE_TEST_CASE").ok();
    for (idx, model) in tiny_models()?.into_iter().enumerate() {
        if idx % shards != shard {
            continue;
        }
        if only.as_ref().is_some_and(|only| !model.name.contains(only)) {
            continue;
        }
        let name = model.name.clone();
        included.insert(name.clone());
        let permits = Arc::clone(&permits);
        let task = async move {
            let _permit = permits.acquire_owned().await;
            let start = std::time::Instant::now();
            let name = model.name.clone();
            let found = faults(model).await;
            eprintln!("{name}: {} faults in {:.2?}", found.len(), start.elapsed());
            found
        };
        let task = running.spawn(logged(&name, task));
        names.insert(task.id(), name);
    }
    let mut found = Vec::new();
    while let Some(done) = running.join_next_with_id().await {
        match done {
            Ok((_, faults)) => found.extend(faults),
            Err(e) => found.push((names[&e.id()].clone(), format!("panicked: {e}"))),
        }
    }
    let new = found
        .iter()
        .filter(|(case, _)| gaps.iter().all(|(gap, _)| gap != case));
    let mut wrong: Vec<String> = new.map(|(case, what)| format!("{case}: {what}")).collect();
    for (gap, reason) in gaps {
        let model_name = gap.split_whitespace().next().unwrap_or("");
        if only.is_none()
            && included.contains(model_name)
            && found.iter().all(|(case, _)| case != gap)
        {
            wrong.push(format!(
                "{gap}: no longer a gap ({reason}), take it off the list"
            ));
        }
    }
    wrong.sort();
    anyhow::ensure!(
        wrong.is_empty(),
        "{} faults\n{}",
        wrong.len(),
        wrong.join("\n")
    );
    Ok(())
}
