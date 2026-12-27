//! Tiny gpt-oss (sliding window, sinks) and Llama 4 (chunked) checkpoints whose GPU decode must match the CPU.

use std::collections::HashMap;
use std::path::Path;

use inference::{
    Model, ModelDType, MultimodalModelBuilder, RequestBuilder, TextMessageRole, TextModelBuilder,
};
use inference_models_gemma::gemma4::{Gemma4Model, config::Gemma4Config};
use inference_models_llama::llama4::{Llama4Config, Llama4Model};
use inference_models_other::gpt_oss;
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};

#[path = "../support/recording.rs"]
mod recording;
#[path = "../support/tiny_eagle3.rs"]
mod tiny_eagle3;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
// Byte-level, so every character is a token: the prompt alone is several windows long.
const PROMPTS: [&str; 6] = [
    "the quick brown fox jumps over the lazy dog",
    "pack my box with five dozen liquor jugs",
    "how vexingly quick daft zebras jump",
    "sphinx of black quartz, judge my vow",
    "the five boxing wizards jump quickly",
    "jackdaws love my big sphinx of quartz",
];
const MAX_LEN: usize = 24;
// Head dim 64 is the smallest every CUDA attention backend serves.
const HEAD_DIM: usize = 64;
const VOCAB: usize = 266;
const WINDOW: usize = 8;
pub(crate) const GPT_OSS_LAYERS: usize = 2;
// enough layers for an EAGLE-3 drafter's three distinct taps
const GPT_OSS_EAGLE3_LAYERS: usize = 4;
const EAGLE3_N_PREDICT: usize = 2;
// sliding, sliding, sliding, global: the 31B's pattern cut to four layers
const GEMMA4_LAYERS: usize = 4;
const GEMMA4_HIDDEN: usize = 64;
const ASSISTANT_HIDDEN: usize = 32;
const ASSISTANT_WEIGHT_STD: f32 = 0.1;
const GPT_OSS_HIDDEN: usize = 64;
const GPT_OSS_EXPERT_INTER: usize = 64;
const GPT_OSS_EXPERTS: usize = 2;
// Near the top attention scores of these random weights, so a backend that drops the sinks moves the output.
const SINK_LOGIT: f64 = 8.0;
const LLAMA4_LAYERS: usize = 4;
// Not a divisor of the 32-row blocks, so a window's tables start mid-chunk, as with real Llama 4's 8192.
const LLAMA4_CHUNK: usize = 12;
const LLAMA4_HIDDEN: usize = 2 * HEAD_DIM;
const LLAMA4_EXPERT_INTER: usize = 64;
const LLAMA4_EXPERTS: usize = 2;
const LLAMA4_MOE_STEP: usize = 2;
// The image token is last, as image_token_index expects.
const LLAMA4_IMAGE_TOKENS: [&str; 6] = [
    "<|image_start|>",
    "<|image_end|>",
    "<|patch|>",
    "<|tile_x_separator|>",
    "<|tile_y_separator|>",
    "<|image|>",
];
const LLAMA4_VOCAB: usize = VOCAB + LLAMA4_IMAGE_TOKENS.len();
const ON_GPU: bool = cfg!(any(feature = "cuda", feature = "metal"));
// f16 rounds finer than bf16, so another kernel's rounding flips fewer of the random weights' near ties
const DTYPE: ModelDType = ModelDType::F16;
const LOGPROB_TOLERANCE: f32 = 0.5;
// A gap the rounding drift above could close.
const TIE_MARGIN: f32 = LOGPROB_TOLERANCE;
// Metal's f32 drifts 0.034 from the CPU's, whose KV cache is f16; losing Llama 4's temperature tuning moves it 0.15
#[cfg(feature = "metal")]
const F32_LOGPROB_TOLERANCE: f32 = 0.1;
// Decode steps matched across the prompts: several windows and chunk edges.
const MIN_AGREED: usize = 3 * WINDOW;

fn tokenizer() -> anyhow::Result<serde_json::Value> {
    Ok(serde_json::from_str(&std::fs::read_to_string(format!(
        "{FIXTURES}/paddleocr_vl/tiny/tokenizer.json"
    ))?)?)
}

// The input processor looks its image tokens up even for a text-only prompt.
fn llama4_tokenizer() -> anyhow::Result<serde_json::Value> {
    let mut tokenizer = tokenizer()?;
    let added = tokenizer["added_tokens"].as_array_mut().unwrap();
    for (offset, content) in LLAMA4_IMAGE_TOKENS.iter().enumerate() {
        added.push(serde_json::json!({
            "id": VOCAB + offset,
            "content": content,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    }
    Ok(tokenizer)
}

fn record(
    config: &serde_json::Value,
    tokenizer: &serde_json::Value,
    num_layers: usize,
    absent: &[&str],
    shapes: HashMap<String, Vec<usize>>,
    build: impl FnOnce(
        inference_quant::ShardedVarBuilder,
        inference_nn::model::NormalLoadingMetadata,
    ) -> inference_tensor::Result<()>,
) -> anyhow::Result<tempfile::TempDir> {
    let scratch = tempfile::tempdir()?;
    let config_path = scratch.path().join("config.json");
    std::fs::write(&config_path, config.to_string())?;
    let tokenizer_path = scratch.path().join("tokenizer.json");
    std::fs::write(&tokenizer_path, tokenizer.to_string())?;
    let files = [
        config_path,
        tokenizer_path,
        format!("{FIXTURES}/llama_tiny/tokenizer_config.json").into(),
        format!("{FIXTURES}/llama_tiny/chat_template.jinja").into(),
    ];
    let files = files.iter().map(|path| path.as_path()).collect::<Vec<_>>();
    recording::record_checkpoint_with_shapes(&files, num_layers, absent, shapes, build)
}

pub(crate) fn tiny_gpt_oss(layers: usize) -> anyhow::Result<tempfile::TempDir> {
    // Alternating from a sliding layer, as the released checkpoints do.
    let layer_types = (0..layers)
        .map(|layer| ["sliding_attention", "full_attention"][layer % 2])
        .collect::<Vec<_>>();
    let config = serde_json::json!({
        "architectures": ["GptOssForCausalLM"],
        "model_type": "gpt_oss",
        "vocab_size": VOCAB,
        "hidden_size": GPT_OSS_HIDDEN,
        "intermediate_size": GPT_OSS_EXPERT_INTER,
        "num_hidden_layers": layers,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "rope_theta": 150000.0,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 128,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "truncate": false
        },
        "sliding_window": WINDOW,
        "layer_types": layer_types,
        "num_local_experts": GPT_OSS_EXPERTS,
        // every expert per token, so a rounding change cannot flip the routing
        "num_experts_per_tok": GPT_OSS_EXPERTS,
        "attention_bias": true,
        "tie_word_embeddings": false
    });
    let cfg: gpt_oss::Config = serde_json::from_value(config.clone())?;
    // Reported absent so the experts load as split dense projections rather than packed MXFP4 blocks.
    let packed = (0..layers)
        .map(|layer| format!("model.layers.{layer}.mlp.experts.gate_up_proj_blocks"))
        .collect::<Vec<_>>();
    let packed = packed.iter().map(String::as_str).collect::<Vec<_>>();
    let checkpoint = record(
        &config,
        &tokenizer()?,
        layers,
        &packed,
        HashMap::new(),
        |vb, metadata| {
            gpt_oss::Model::new(&cfg, vb, true, metadata, AttentionImplementation::Eager)
                .map(|_| ())
        },
    )?;
    let weights = checkpoint.path().join("model.safetensors");
    let mut tensors =
        inference_tensor::safetensors::load(&weights, &inference_tensor::Device::Cpu)?;
    for (name, tensor) in tensors.iter_mut() {
        if name.ends_with(".self_attn.sinks") {
            *tensor = tensor.ones_like()?.affine(SINK_LOGIT, 0.0)?;
        }
    }
    inference_tensor::safetensors::save(&tensors, &weights)?;
    Ok(checkpoint)
}

// Llama 4 stacks each layer's experts transposed, [E, in, out]; the layout detection reads these shapes first.
fn llama4_expert_shapes() -> HashMap<String, Vec<usize>> {
    (LLAMA4_MOE_STEP - 1..LLAMA4_LAYERS)
        .step_by(LLAMA4_MOE_STEP)
        .flat_map(|layer| {
            let p = format!("language_model.model.layers.{layer}.feed_forward.experts");
            [
                (
                    format!("{p}.gate_up_proj"),
                    vec![LLAMA4_EXPERTS, LLAMA4_HIDDEN, 2 * LLAMA4_EXPERT_INTER],
                ),
                (
                    format!("{p}.down_proj"),
                    vec![LLAMA4_EXPERTS, LLAMA4_EXPERT_INTER, LLAMA4_HIDDEN],
                ),
            ]
        })
        .collect()
}

pub(crate) fn tiny_llama4() -> anyhow::Result<tempfile::TempDir> {
    let config = serde_json::json!({
        "architectures": ["Llama4ForConditionalGeneration"],
        "model_type": "llama4",
        "image_token_index": LLAMA4_VOCAB - 1,
        "text_config": {
            "hidden_act": "silu",
            "hidden_size": LLAMA4_HIDDEN,
            "intermediate_size": LLAMA4_EXPERT_INTER,
            "intermediate_size_mlp": 128,
            "vocab_size": LLAMA4_VOCAB,
            "num_hidden_layers": LLAMA4_LAYERS,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "max_position_embeddings": 512,
            "use_qk_norm": true,
            "interleave_moe_layer_step": LLAMA4_MOE_STEP,
            "num_local_experts": LLAMA4_EXPERTS,
            "num_experts_per_tok": LLAMA4_EXPERTS,
            "attention_chunk_size": LLAMA4_CHUNK,
            // Every fourth layer is the global NoPE one; a small floor scale makes its temperature tuning act.
            "floor_scale": 4.0,
            "tie_word_embeddings": false
        },
        "vision_config": {
            "hidden_size": 32,
            "hidden_act": "gelu",
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_channels": 3,
            "intermediate_size": 64,
            "vision_output_dim": 32,
            "image_size": 28,
            "patch_size": 14,
            "norm_eps": 1e-5,
            "pixel_shuffle_ratio": 0.5,
            "projector_input_dim": 32,
            "projector_output_dim": 32,
            "vision_feature_layer": -1,
            "rope_theta": 10000.0
        }
    });
    let cfg: Llama4Config = serde_json::from_value(config.clone())?;
    record(
        &config,
        &llama4_tokenizer()?,
        LLAMA4_LAYERS,
        &[],
        llama4_expert_shapes(),
        |vb, metadata| {
            Llama4Model::new(&cfg, vb, true, metadata, AttentionImplementation::Eager).map(|_| ())
        },
    )
}

#[derive(Debug, PartialEq)]
struct Step {
    token: u32,
    logprob: f32,
    runner_up: u32,
    runner_up_logprob: f32,
}

async fn trace(model: &Model, prompt: &str) -> anyhow::Result<Vec<Step>> {
    let request = RequestBuilder::new()
        .add_message(TextMessageRole::User, prompt)
        .set_sampler_max_len(MAX_LEN)
        // random weights may pick the end token, and every step past it still checks attention
        .set_sampler_ignore_eos(true)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(2);
    let response = model.send_chat_request(request).await?;
    let steps = response.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .ok_or_else(|| anyhow::anyhow!("no logprobs"))?;
    let trace = steps
        .iter()
        .map(|step| match step.top_logprobs.as_slice() {
            [top, runner_up, ..] => Ok(Step {
                token: top.token_id,
                logprob: top.logprob,
                runner_up: runner_up.token_id,
                runner_up_logprob: runner_up.logprob,
            }),
            other => anyhow::bail!("expected two top logprobs, got {other:?}"),
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(trace.len() == MAX_LEN, "decode stopped early: {trace:?}");
    Ok(trace)
}

fn paged_cache() -> inference::PagedCacheSpec {
    inference::PagedAttentionMetaBuilder::default()
        .build()
        .unwrap()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Run {
    Cpu,
    // the model's own KV cache, no paged attention
    Eager,
    Paged,
    // the prompts again, all at once, in short chunks: a repeat hits the prefix cache and prefills its tail over the
    // paged cache, padded beside the others (Llama 4 neither splits prompts nor caches prefixes, so runs them fresh)
    PagedRepeat,
}

const GPU_RUNS: [Run; 3] = [Run::Eager, Run::Paged, Run::PagedRepeat];
const PREFILL_CHUNK_TOKENS: usize = 16;

macro_rules! configure {
    ($builder:expr, $run:expr) => {
        match $run {
            Run::Cpu => $builder.with_force_cpu(),
            Run::Eager => $builder,
            Run::Paged => $builder.with_paged_attn(paged_cache()),
            Run::PagedRepeat => $builder
                .with_paged_attn(paged_cache())
                .with_max_prefill_chunk_tokens(PREFILL_CHUNK_TOKENS),
        }
    };
}

async fn gpt_oss(dir: &Path, run: Run) -> anyhow::Result<Model> {
    gpt_oss_on(dir, run, None).await
}

async fn gpt_oss_on(dir: &Path, run: Run, device: Option<&str>) -> anyhow::Result<Model> {
    let mut builder = TextModelBuilder::new(dir.to_string_lossy()).with_dtype(DTYPE);
    if let Some(device) = device {
        builder = builder.with_device(device);
    }
    Ok(configure!(builder, run).build().await?)
}

async fn llama4(dir: &Path, run: Run, dtype: ModelDType) -> anyhow::Result<Model> {
    let builder = MultimodalModelBuilder::new(dir.to_string_lossy()).with_dtype(dtype);
    Ok(configure!(builder, run).build().await?)
}

async fn traces(model: &Model, run: Run) -> anyhow::Result<Vec<Vec<Step>>> {
    if run == Run::PagedRepeat {
        for prompt in PROMPTS {
            trace(model, prompt).await?;
        }
        return futures::future::try_join_all(PROMPTS.map(|prompt| trace(model, prompt))).await;
    }
    let mut traces = Vec::with_capacity(PROMPTS.len());
    for prompt in PROMPTS {
        traces.push(trace(model, prompt).await?);
    }
    Ok(traces)
}

// Random weights leave near ties that rounding may flip, so a trace need only match up to one, where the GPU
// must take the CPU's runner-up.
fn ensure_close(gpu: &[Vec<Step>], cpu: &[Vec<Step>]) -> anyhow::Result<()> {
    let mut agreed = 0;
    for (gpu, cpu) in gpu.iter().zip(cpu) {
        let matched = gpu
            .iter()
            .zip(cpu)
            .take_while(|(g, c)| g.token == c.token)
            .count();
        let close = gpu[..matched].iter().zip(cpu).all(|(g, c)| {
            (g.logprob - c.logprob).abs() < LOGPROB_TOLERANCE
                && (g.runner_up_logprob - c.runner_up_logprob).abs() < LOGPROB_TOLERANCE
        });
        let split_at_a_tie = gpu.get(matched).zip(cpu.get(matched)).is_none_or(|(g, c)| {
            g.token == c.runner_up && c.logprob - c.runner_up_logprob < TIE_MARGIN
        });
        anyhow::ensure!(
            close && split_at_a_tie,
            "GPU decode {gpu:?} differs from CPU {cpu:?}"
        );
        agreed += matched;
    }
    anyhow::ensure!(
        agreed >= MIN_AGREED,
        "only {agreed} steps agreed before near ties; GPU {gpu:?}, CPU {cpu:?}"
    );
    Ok(())
}

#[tokio::test]
async fn gpt_oss_decodes_alike_on_cpu_and_gpu() -> anyhow::Result<()> {
    let checkpoint = tiny_gpt_oss(GPT_OSS_LAYERS)?;
    let cpu = traces(&gpt_oss(checkpoint.path(), Run::Cpu).await?, Run::Cpu).await?;
    let again = traces(&gpt_oss(checkpoint.path(), Run::Cpu).await?, Run::Cpu).await?;
    assert_eq!(cpu, again);
    if ON_GPU {
        for run in GPU_RUNS {
            let gpu = traces(&gpt_oss(checkpoint.path(), run).await?, run).await?;
            ensure_close(&gpu, &cpu).map_err(|e| e.context(format!("{run:?}")))?;
        }
    }
    Ok(())
}

// sinks through Vulkan's eager softmax and its paged decode
#[tokio::test]
async fn gpt_oss_decodes_alike_on_cpu_and_vulkan() -> anyhow::Result<()> {
    if !cfg!(feature = "vulkan") || inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let checkpoint = tiny_gpt_oss(GPT_OSS_LAYERS)?;
    let cpu = traces(&gpt_oss(checkpoint.path(), Run::Cpu).await?, Run::Cpu).await?;
    for run in GPU_RUNS {
        let model = gpt_oss_on(checkpoint.path(), run, Some("vulkan:0")).await?;
        let vulkan = traces(&model, run).await?;
        ensure_close(&vulkan, &cpu).map_err(|e| e.context(format!("{run:?}")))?;
    }
    Ok(())
}

// An EAGLE-3 drafter over three of the target's layers drafts, and paged decode with it matches decode without it.
#[tokio::test]
async fn a_gpt_oss_eagle3_drafter_keeps_paged_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_gpt_oss(GPT_OSS_EAGLE3_LAYERS)?;
    let drafter = tiny_eagle3::tiny_eagle3(&tiny_eagle3::Eagle3Shape {
        hidden: GPT_OSS_HIDDEN,
        heads: 2,
        kv_heads: 1,
        head_dim: HEAD_DIM,
        intermediate: 2 * GPT_OSS_HIDDEN,
        vocab: VOCAB,
        draft_vocab: 64,
        tap_layer_ids: [1, 2, 4],
        eagle31: false,
    })?;
    let plain = traces(&gpt_oss(checkpoint.path(), Run::Paged).await?, Run::Paged).await?;
    let drafting = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F16)
        .with_paged_attn(paged_cache())
        .with_mtp_model(drafter.path().to_string_lossy(), Some(EAGLE3_N_PREDICT))
        .build()
        .await?;
    let actual = traces(&drafting, Run::Paged).await?;
    let drafts: usize = drafting
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    anyhow::ensure!(drafts > 0, "the EAGLE-3 drafter never drafted");
    ensure_close(&actual, &plain)
}

// Gemma 4's 31B layout in miniature: sliding layers beside a global one with K as V and a proportional partial RoPE
pub(crate) fn tiny_gemma4() -> anyhow::Result<tempfile::TempDir> {
    let layer_types = (0..GEMMA4_LAYERS)
        .map(|layer| {
            if layer + 1 == GEMMA4_LAYERS {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect::<Vec<_>>();
    let config = serde_json::json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "tie_word_embeddings": true,
        "text_config": {
            "attention_bias": false,
            "attention_k_eq_v": true,
            "enable_moe_block": false,
            "final_logit_softcapping": 30.0,
            "global_head_dim": HEAD_DIM,
            "head_dim": HEAD_DIM,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": GEMMA4_HIDDEN,
            "hidden_size_per_layer_input": 0,
            "intermediate_size": 128,
            "layer_types": layer_types,
            "max_position_embeddings": 512,
            "num_attention_heads": 2,
            "num_global_key_value_heads": 1,
            "num_hidden_layers": GEMMA4_LAYERS,
            "num_key_value_heads": 1,
            "num_kv_shared_layers": 0,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
            },
            "sliding_window": WINDOW,
            "tie_word_embeddings": true,
            "use_double_wide_mlp": false,
            "vocab_size": VOCAB,
            "vocab_size_per_layer_input": VOCAB
        }
    });
    let cfg: Gemma4Config = serde_json::from_value(config.clone())?;
    record(
        &config,
        &tokenizer()?,
        GEMMA4_LAYERS,
        &[],
        HashMap::new(),
        |vb, metadata| {
            Gemma4Model::new(&cfg, vb, true, metadata, AttentionImplementation::Eager).map(|_| ())
        },
    )
}

// An EAGLE-3 drafter over three of Gemma 4's layers drafts, and paged decode with it matches decode without it.
#[tokio::test]
async fn a_gemma4_eagle3_drafter_keeps_paged_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_gemma4()?;
    let drafter = tiny_eagle3::tiny_eagle3(&tiny_eagle3::Eagle3Shape {
        hidden: GEMMA4_HIDDEN,
        heads: 2,
        kv_heads: 1,
        head_dim: HEAD_DIM,
        intermediate: 2 * GEMMA4_HIDDEN,
        vocab: VOCAB,
        draft_vocab: 64,
        tap_layer_ids: [1, 2, 4],
        eagle31: false,
    })?;
    let build = |mtp: bool| {
        let builder = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_paged_attn(paged_cache());
        let builder = if mtp {
            builder.with_mtp_model(drafter.path().to_string_lossy(), Some(EAGLE3_N_PREDICT))
        } else {
            builder
        };
        builder.build()
    };
    let plain = traces(&build(false).await?, Run::Paged).await?;
    let drafting = build(true).await?;
    let actual = traces(&drafting, Run::Paged).await?;
    let drafts: usize = drafting
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    anyhow::ensure!(drafts > 0, "the EAGLE-3 drafter never drafted");
    ensure_close(&actual, &plain)
}

// A Gemma 4 assistant drafter (gemma4_assistant: its layers read the target's last sliding and global caches) in
// miniature, its logits from the whole tied head (`use_ordered_embeddings` off, as the 26B-A4B's and 31B's are)
fn tiny_gemma4_assistant() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let config = serde_json::json!({
        "architectures": ["Gemma4AssistantForCausalLM"],
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": GEMMA4_HIDDEN,
        "num_centroids": 2,
        "centroid_intermediate_top_k": 1,
        "use_ordered_embeddings": false,
        "tie_word_embeddings": true,
        "dtype": "bfloat16",
        "text_config": {
            "attention_bias": false,
            "attention_k_eq_v": true,
            "enable_moe_block": false,
            "global_head_dim": HEAD_DIM,
            "head_dim": HEAD_DIM,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": ASSISTANT_HIDDEN,
            "hidden_size_per_layer_input": 0,
            "intermediate_size": 2 * ASSISTANT_HIDDEN,
            "layer_types": ["sliding_attention", "full_attention"],
            "max_position_embeddings": 512,
            "num_attention_heads": 2,
            "num_global_key_value_heads": 1,
            "num_hidden_layers": 2,
            "num_key_value_heads": 1,
            "num_kv_shared_layers": 2,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
            },
            "sliding_window": WINDOW,
            "tie_word_embeddings": true,
            "use_double_wide_mlp": false,
            "vocab_size": VOCAB,
            "vocab_size_per_layer_input": 0
        }
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let random = |dims: &[usize]| -> anyhow::Result<Tensor> {
        Ok(Tensor::randn(0f32, ASSISTANT_WEIGHT_STD, dims, &Device::Cpu)?.to_dtype(DType::BF16)?)
    };
    let ones = |dims: &[usize]| Tensor::ones(dims, DType::BF16, &Device::Cpu);
    let (hidden, inter, q) = (ASSISTANT_HIDDEN, 2 * ASSISTANT_HIDDEN, 2 * HEAD_DIM);
    let mut tensors = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(&[VOCAB, hidden])?,
        ),
        ("model.norm.weight".to_string(), ones(&[hidden])?),
        (
            "pre_projection.weight".to_string(),
            random(&[hidden, 2 * GEMMA4_HIDDEN])?,
        ),
        (
            "post_projection.weight".to_string(),
            random(&[GEMMA4_HIDDEN, hidden])?,
        ),
    ]);
    for layer in 0..2 {
        let at = |name: &str| format!("model.layers.{layer}.{name}");
        for (name, dims) in [
            ("self_attn.q_proj.weight", vec![q, hidden]),
            ("self_attn.o_proj.weight", vec![hidden, q]),
            ("mlp.gate_proj.weight", vec![inter, hidden]),
            ("mlp.up_proj.weight", vec![inter, hidden]),
            ("mlp.down_proj.weight", vec![hidden, inter]),
        ] {
            tensors.insert(at(name), random(&dims)?);
        }
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            tensors.insert(at(&format!("{norm}.weight")), ones(&[hidden])?);
        }
        tensors.insert(at("self_attn.q_norm.weight"), ones(&[HEAD_DIM])?);
        tensors.insert(at("layer_scalar"), ones(&[1])?);
    }
    inference_tensor::safetensors::save(&tensors, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

// A Gemma 4 assistant drafts, and paged decode with it matches decode without it.
#[tokio::test]
async fn a_gemma4_assistant_drafter_keeps_paged_output() -> anyhow::Result<()> {
    let checkpoint = tiny_gemma4()?;
    let drafter = tiny_gemma4_assistant()?;
    let build = |mtp: bool| {
        let builder = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_paged_attn(paged_cache());
        let builder = if mtp {
            builder.with_mtp_model(drafter.path().to_string_lossy(), Some(EAGLE3_N_PREDICT))
        } else {
            builder
        };
        builder.build()
    };
    let plain = traces(&build(false).await?, Run::Paged).await?;
    let drafting = build(true).await?;
    let actual = traces(&drafting, Run::Paged).await?;
    let drafts: usize = drafting
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    anyhow::ensure!(drafts > 0, "the Gemma 4 assistant never drafted");
    ensure_close(&actual, &plain)
}

#[tokio::test]
async fn llama4_decodes_alike_on_cpu_and_gpu() -> anyhow::Result<()> {
    let checkpoint = tiny_llama4()?;
    let cpu = traces(&llama4(checkpoint.path(), Run::Cpu, DTYPE).await?, Run::Cpu).await?;
    let again = traces(&llama4(checkpoint.path(), Run::Cpu, DTYPE).await?, Run::Cpu).await?;
    assert_eq!(cpu, again);
    if ON_GPU {
        for run in GPU_RUNS {
            let gpu = traces(&llama4(checkpoint.path(), run, DTYPE).await?, run).await?;
            ensure_close(&gpu, &cpu).map_err(|e| e.context(format!("{run:?}")))?;
        }
    }
    Ok(())
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn llama4_decodes_the_same_tokens_on_cpu_and_metal_in_f32() -> anyhow::Result<()> {
    let checkpoint = tiny_llama4()?;
    let build = |run| llama4(checkpoint.path(), run, ModelDType::F32);
    let cpu = traces(&build(Run::Cpu).await?, Run::Cpu).await?;
    for run in GPU_RUNS {
        let metal = traces(&build(run).await?, run).await?;
        for (m, c) in metal.iter().flatten().zip(cpu.iter().flatten()) {
            anyhow::ensure!(
                m.token == c.token && (m.logprob - c.logprob).abs() < F32_LOGPROB_TOLERANCE,
                "{run:?}: Metal {m:?} differs from CPU {c:?}"
            );
        }
    }
    Ok(())
}
