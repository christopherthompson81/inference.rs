//! Tiny synthetic tests for Apertus v1.5 (`Apertus1p5ForConditionalGeneration`):
//! `output_vocab_size < vocab_size` (image/audio discrete input tokens excluded from text `lm_head`
//! and padded with the minimum finite value), xIELU MLP, q/k norms, and CUDA paged parity.

use std::collections::HashMap;

#[cfg(feature = "cuda")]
use inference::{MemoryGpuConfig, PagedAttentionMetaBuilder, PagedCacheType};
use inference::{ModelDType, RequestBuilder, TextMessageRole, TextMessages, TextModelBuilder};
use inference_tensor::{Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

#[cfg(feature = "cuda")]
use crate::tiny_harness::assert_max_diff;
use crate::tiny_harness::{last_token_logits, rand_tensor};

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/llama_tiny");
const TOKENIZER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/paddleocr_vl/tiny/tokenizer.json"
);
const FIXTURE_FILES: [&str; 3] = [
    "chat_template.jinja",
    "generation_config.json",
    "tokenizer_config.json",
];

const VOCAB: usize = 266;
const OUT_VOCAB: usize = 200;
const HIDDEN: usize = 64;
const INTER: usize = 128;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 16;
const WEIGHT_STD: f32 = 0.06;
const WEIGHT_SEED: u64 = 0x4170_3135;
const PROMPT_IDS: [u32; 6] = [1, 11, 42, 57, 9, 101];
#[cfg(feature = "cuda")]
const CUDA_PARITY_TOL: f32 = 1e-2;

fn ones_plus_noise(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    Ok((rand_tensor(rng, shape, 0.05)? + 1.0)?)
}

fn build_tiny_apertus1p5(seed: u64) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut tensors: HashMap<String, Tensor> = HashMap::new();

    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.norm.weight".to_string(),
        ones_plus_noise(&mut rng, &[HIDDEN])?,
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        rand_tensor(&mut rng, &[OUT_VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    for il in 0..LAYERS {
        let p = format!("model.layers.{il}");
        tensors.insert(
            format!("{p}.attention_layernorm.weight"),
            ones_plus_noise(&mut rng, &[HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.feedforward_layernorm.weight"),
            ones_plus_noise(&mut rng, &[HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.self_attn.q_proj.weight"),
            rand_tensor(&mut rng, &[HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.k_proj.weight"),
            rand_tensor(&mut rng, &[KV_HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.v_proj.weight"),
            rand_tensor(&mut rng, &[KV_HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, HEADS * HEAD_DIM], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.q_norm.weight"),
            ones_plus_noise(&mut rng, &[HEAD_DIM])?,
        );
        tensors.insert(
            format!("{p}.self_attn.k_norm.weight"),
            ones_plus_noise(&mut rng, &[HEAD_DIM])?,
        );
        tensors.insert(
            format!("{p}.mlp.up_proj.weight"),
            rand_tensor(&mut rng, &[INTER, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.down_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, INTER], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.act_fn.alpha_p"),
            Tensor::new(0.8f32, &Device::Cpu)?,
        );
        tensors.insert(
            format!("{p}.mlp.act_fn.alpha_n"),
            Tensor::new(0.8f32, &Device::Cpu)?,
        );
        tensors.insert(
            format!("{p}.mlp.act_fn.beta"),
            Tensor::new(0.5f32, &Device::Cpu)?,
        );
        tensors.insert(
            format!("{p}.mlp.act_fn.eps"),
            Tensor::new(-1e-6f32, &Device::Cpu)?,
        );
    }

    let config = serde_json::json!({
        "architectures": ["Apertus1p5ForConditionalGeneration"],
        "model_type": "apertus1p5",
        "vocab_size": VOCAB,
        "output_vocab_size": OUT_VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "rope_theta": 12000000.0,
        "qk_norm": true,
        "hidden_act": "xielu",
        "tie_word_embeddings": false
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    inference_tensor::safetensors::save(&tensors, dir.path().join("model.safetensors"))?;
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    Ok(dir)
}

async fn apertus1p5_cpu_pads_tail_logits_and_generates() -> anyhow::Result<()> {
    let dir = build_tiny_apertus1p5(WEIGHT_SEED)?;
    let model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_force_cpu()
        .with_dtype(ModelDType::F32)
        .build()
        .await?;

    let logits = last_token_logits(&model, &PROMPT_IDS, VOCAB).await?;
    assert_eq!(logits.len(), VOCAB);
    assert!(
        logits[..OUT_VOCAB]
            .iter()
            .all(|v| v.is_finite() && *v > -1e30)
    );
    assert!(logits[OUT_VOCAB..].iter().all(|v| *v == f32::MIN));

    let messages = TextMessages::new().add_message(TextMessageRole::User, "Hello");
    let req = RequestBuilder::from(messages).set_sampler_max_len(4);
    let response = model.send_chat_request(req).await?;
    assert!(!response.choices.is_empty());
    Ok(())
}

#[cfg(feature = "cuda")]
async fn apertus1p5_cuda_matches_cpu() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("skipping: no CUDA device");
        return Ok(());
    }
    let dir = build_tiny_apertus1p5(WEIGHT_SEED + 1)?;
    let cpu_model = TextModelBuilder::new(dir.path().to_string_lossy())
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
    let gpu_model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(paged)
        .build()
        .await?;
    let gpu_logits = last_token_logits(&gpu_model, &PROMPT_IDS, VOCAB).await?;

    assert_max_diff(
        "apertus1p5 CPU vs CUDA paged prefill",
        &cpu_logits[..OUT_VOCAB],
        &gpu_logits[..OUT_VOCAB],
        CUDA_PARITY_TOL,
    )?;
    assert!(gpu_logits[OUT_VOCAB..].iter().all(|v| *v == f32::MIN));
    Ok(())
}

concurrent_cases!(
    concurrent_cases,
    [apertus1p5_cpu_pads_tail_logits_and_generates: 0]
);

#[cfg(feature = "cuda")]
#[tokio::test]
async fn apertus1p5_cuda_parity() -> anyhow::Result<()> {
    apertus1p5_cuda_matches_cpu().await
}
