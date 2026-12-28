//! Tiny synthetic tests for Clover 35B (`CloverMoeModelLM` / `clover_moe`):
//! hybrid GatedDeltaNet + gated full attention + MoE (with optional gated shared expert),
//! 1D partial RoPE without `mrope_section`, ignored block-diffusion weights, and CUDA parity.

#[cfg(feature = "cuda")]
use inference::{MemoryGpuConfig, PagedAttentionMetaBuilder, PagedCacheType};
use inference::{ModelDType, RequestBuilder, TextMessageRole, TextMessages, TextModelBuilder};
use inference_models_qwen::qwen3_5::{Qwen3_5TextModel, TextConfig};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};

#[cfg(feature = "cuda")]
use crate::tiny_harness::assert_max_diff;
use crate::tiny_harness::last_token_logits;

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../support/recording.rs"]
mod recording;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const NUM_LAYERS: usize = 4;
const VOCAB: usize = 266;
const HIDDEN: usize = 64;
const HEAD_DIM: usize = 32;
const PARTIAL_ROTARY_FACTOR: f64 = 0.25;
const PROMPT_IDS: [u32; 6] = [1, 11, 42, 57, 9, 101];
#[cfg(feature = "cuda")]
const CUDA_PARITY_TOL: f32 = 1e-2;

fn tiny_clover_moe(num_shared_experts: usize) -> anyhow::Result<tempfile::TempDir> {
    let config = serde_json::json!({
        "architectures": ["CloverMoeModelLM"],
        "model_type": "clover_moe",
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "num_hidden_layers": NUM_LAYERS,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "hidden_act": "silu",
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": PARTIAL_ROTARY_FACTOR
        },
        "full_attention_interval": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention"
        ],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "mamba_ssm_dtype": "float32",
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": if num_shared_experts > 0 { 32 } else { 0 },
        "num_shared_experts": num_shared_experts,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "attn_output_gate": true,
        "tie_word_embeddings": false
    });
    let scratch = tempfile::tempdir()?;
    let config_path = scratch.path().join("config.json");
    std::fs::write(&config_path, config.to_string())?;
    let files = [
        config_path,
        format!("{FIXTURES}/paddleocr_vl/tiny/tokenizer.json").into(),
        format!("{FIXTURES}/llama_tiny/tokenizer_config.json").into(),
        format!("{FIXTURES}/llama_tiny/chat_template.jinja").into(),
    ];
    let files = files.iter().map(|path| path.as_path()).collect::<Vec<_>>();
    let cfg: TextConfig = serde_json::from_value(config)?;
    let shapes = (0..NUM_LAYERS)
        .map(|layer| format!("language_model.model.layers.{layer}.mlp.experts"))
        .flat_map(|p| {
            [
                (format!("{p}.gate_up_proj"), vec![4, 2 * 32, HIDDEN]),
                (format!("{p}.down_proj"), vec![4, HIDDEN, 32]),
            ]
        })
        .collect();
    let checkpoint = recording::record_checkpoint_seeded_with_shapes(
        &files,
        NUM_LAYERS,
        &[],
        shapes,
        |vb, metadata| {
            Qwen3_5TextModel::new(
                &cfg,
                vb,
                false,
                false,
                None,
                metadata,
                AttentionImplementation::Eager,
            )
            .map(|_| ())
        },
    )?;

    // Rename recorded `language_model.model.*` tensors to `model.*` (matching HF Clover) and
    // append Clover's block-diffusion-only weights to verify the loader ignores them cleanly.
    let weights_path = checkpoint.path().join("model.safetensors");
    let raw = inference_tensor::safetensors::load(&weights_path, &Device::Cpu)?;
    let mut tensors = std::collections::HashMap::with_capacity(raw.len() + 4);
    for (name, tensor) in raw {
        let name = name
            .strip_prefix("language_model.")
            .map(str::to_string)
            .unwrap_or(name);
        tensors.insert(name, tensor);
    }
    let channels = 2 * 2 * 16 + 4 * 16;
    tensors.insert(
        "model.layers.0.linear_attn.conv_right_weight".to_string(),
        Tensor::zeros((channels, 1, 3), DType::F32, &Device::Cpu)?,
    );
    tensors.insert(
        "model.layers.0.linear_attn.bd_softmax_logit_scale".to_string(),
        Tensor::zeros(4, DType::F32, &Device::Cpu)?,
    );
    tensors.insert(
        "model.layers.0.linear_attn.bd_softmax_history_bias".to_string(),
        Tensor::zeros(4, DType::F32, &Device::Cpu)?,
    );
    tensors.insert(
        "model.layers.0.linear_attn.bd_softmax_history_c".to_string(),
        Tensor::zeros(4, DType::F32, &Device::Cpu)?,
    );
    inference_tensor::safetensors::save(&tensors, &weights_path)?;

    Ok(checkpoint)
}

async fn clover_moe_cpu_forward_and_generate() -> anyhow::Result<()> {
    let checkpoint = tiny_clover_moe(1)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_force_cpu()
        .with_dtype(ModelDType::F32)
        .build()
        .await?;

    let logits = last_token_logits(&model, &PROMPT_IDS, VOCAB).await?;
    assert_eq!(logits.len(), VOCAB);
    assert!(logits.iter().all(|v| v.is_finite()));

    let messages = TextMessages::new().add_message(TextMessageRole::User, "Hello");
    let req = RequestBuilder::from(messages).set_sampler_max_len(4);
    let response = model.send_chat_request(req).await?;
    assert!(!response.choices.is_empty());
    Ok(())
}

async fn clover_moe_without_shared_expert_runs() -> anyhow::Result<()> {
    let checkpoint = tiny_clover_moe(0)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_force_cpu()
        .with_dtype(ModelDType::F32)
        .build()
        .await?;

    let logits = last_token_logits(&model, &PROMPT_IDS, VOCAB).await?;
    assert_eq!(logits.len(), VOCAB);
    assert!(logits.iter().all(|v| v.is_finite()));
    Ok(())
}

#[cfg(feature = "cuda")]
async fn clover_moe_cuda_matches_cpu() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("skipping: no CUDA device");
        return Ok(());
    }
    let checkpoint = tiny_clover_moe(1)?;

    let cpu_model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_force_cpu()
        .with_dtype(ModelDType::F32)
        .build()
        .await?;
    let cpu_logits = last_token_logits(&cpu_model, &PROMPT_IDS, VOCAB).await?;

    let paged = PagedAttentionMetaBuilder::default()
        .with_block_size(32)
        .with_gpu_memory(MemoryGpuConfig::ContextSize(256))
        .with_paged_cache_type(PagedCacheType::Auto)
        .build()?;
    let gpu_model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(paged)
        .build()
        .await?;
    let gpu_logits = last_token_logits(&gpu_model, &PROMPT_IDS, VOCAB).await?;

    assert_max_diff(
        "clover_moe CPU vs CUDA paged prefill",
        &cpu_logits,
        &gpu_logits,
        CUDA_PARITY_TOL,
    )?;
    Ok(())
}

concurrent_cases!(
    concurrent_cases,
    [
        clover_moe_cpu_forward_and_generate: 0,
        clover_moe_without_shared_expert_runs: 0,
    ]
);

#[cfg(feature = "cuda")]
#[tokio::test]
async fn clover_moe_cuda_parity() -> anyhow::Result<()> {
    clover_moe_cuda_matches_cpu().await
}
