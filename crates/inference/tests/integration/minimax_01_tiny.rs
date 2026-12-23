//! Tiny synthetic tests for MiniMax-Text-01 and MiniMax-M1 (`MiniMaxForCausalLM`,
//! `MiniMaxText01ForCausalLM`, `MiniMaxM1ForCausalLM`): lightning linear attention across
//! multiple blocks and decode steps, softmax GQA with partial RoPE, scaled post-norm residuals,
//! native `minimax-01` GGUF round-trip without a base config JSON, official `transformers` F32
//! parity, CUDA paged, and Vulkan paged.

use std::collections::HashMap;
use std::path::Path;

use inference::{
    GgufModelBuilder, ModelDType, PagedAttentionMetaBuilder, PromptInput, PromptLogitsRequest,
    TextModelBuilder,
};
use inference_tensor::{Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::{
    assert_max_diff, assert_trace_matches, convert_hf_to_gguf_tempdir, rand_tensor,
    run_transformers_reference, trace, transformers_golden,
};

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
const CONVERTED_GGUF: &str = "converted.gguf";

const VOCAB: usize = 266;
const HIDDEN: usize = 64;
const INTERMEDIATE: usize = 48;
const LAYERS: usize = 4;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const FULL_ROTARY_DIM: usize = 32;
pub(crate) const PARTIAL_ROTARY_DIM: usize = 16;
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const MAX_POS: usize = 512;
const BLOCK_SIZE: usize = 4;
const RMS_EPS: f64 = 1e-5;
const ROPE_THETA: f64 = 1_000_000.0;
const HF_ALPHA: f64 = 2.5;
pub(crate) const M1_ALPHA: f64 = 3.5565588200778455;

const WEIGHT_STD: f32 = 0.08;
const WEIGHT_SEED: u64 = 0x4d31_2026;
const MAX_LEN: usize = 4;
const PARITY_TOL: f32 = 3e-3;
const LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 1e-2;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;

fn copy_tokenizer_files(dir: &Path) -> anyhow::Result<()> {
    for file in FIXTURE_FILES {
        std::fs::copy(Path::new(FIXTURE).join(file), dir.join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.join("tokenizer.json"))?;
    Ok(())
}

pub(crate) fn build_tiny_minimax_01(
    seed: u64,
    m1_style: bool,
    rotary_dim: usize,
    alpha: f64,
) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    copy_tokenizer_files(dir.path())?;

    let mut cfg = serde_json::json!({
        "architectures": [if m1_style { "MiniMaxM1ForCausalLM" } else { "MiniMaxForCausalLM" }],
        "model_type": if m1_style { "minimax_m1" } else { "minimax" },
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "hidden_act": "silu",
        "max_position_embeddings": MAX_POS,
        "rms_norm_eps": RMS_EPS,
        "rope_theta": ROPE_THETA,
        "rotary_dim": rotary_dim,
        "num_local_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "block_size": BLOCK_SIZE,
        "postnorm": true,
        "tie_word_embeddings": false,
        "bos_token_id": 1,
        "eos_token_id": 2,
    });
    let map = cfg.as_object_mut().expect("json object");
    if m1_style {
        map.insert("attn_type_list".into(), serde_json::json!([0, 0, 0, 1]));
        map.insert("layernorm_full_attention_alpha".into(), alpha.into());
        map.insert("layernorm_full_attention_beta".into(), 1.0.into());
        map.insert("layernorm_linear_attention_alpha".into(), alpha.into());
        map.insert("layernorm_linear_attention_beta".into(), 1.0.into());
        map.insert("layernorm_mlp_alpha".into(), alpha.into());
        map.insert("layernorm_mlp_beta".into(), 1.0.into());
    } else {
        map.insert(
            "layer_types".into(),
            serde_json::json!([
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention"
            ]),
        );
        map.insert("full_attn_alpha_factor".into(), alpha.into());
        map.insert("full_attn_beta_factor".into(), 1.0.into());
        map.insert("linear_attn_alpha_factor".into(), alpha.into());
        map.insert("linear_attn_beta_factor".into(), 1.0.into());
        map.insert("mlp_alpha_factor".into(), alpha.into());
        map.insert("mlp_beta_factor".into(), 1.0.into());
    }
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec_pretty(&cfg)?,
    )?;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    let q_dim = HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    tensors.insert(
        "model.embed_tokens.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "lm_head.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.norm.weight".into(),
        Tensor::ones(HIDDEN, inference_tensor::DType::F32, &Device::Cpu)?,
    );

    for layer in 0..LAYERS {
        let p = format!("model.layers.{layer}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            Tensor::ones(HIDDEN, inference_tensor::DType::F32, &Device::Cpu)?,
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            Tensor::ones(HIDDEN, inference_tensor::DType::F32, &Device::Cpu)?,
        );
        if layer == LAYERS - 1 {
            tensors.insert(
                format!("{p}.self_attn.q_proj.weight"),
                rand_tensor(&mut rng, &[q_dim, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.k_proj.weight"),
                rand_tensor(&mut rng, &[kv_dim, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.v_proj.weight"),
                rand_tensor(&mut rng, &[kv_dim, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.o_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, q_dim], WEIGHT_STD)?,
            );
        } else {
            tensors.insert(
                format!("{p}.self_attn.qkv_proj.weight"),
                rand_tensor(&mut rng, &[3 * q_dim, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.output_gate.weight"),
                rand_tensor(&mut rng, &[q_dim, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.out_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, q_dim], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.norm.weight"),
                Tensor::ones(q_dim, inference_tensor::DType::F32, &Device::Cpu)?,
            );
        }
        tensors.insert(
            format!("{p}.block_sparse_moe.gate.weight"),
            rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
        );
        for e in 0..EXPERTS {
            tensors.insert(
                format!("{p}.block_sparse_moe.experts.{e}.w1.weight"),
                rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.block_sparse_moe.experts.{e}.w3.weight"),
                rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.block_sparse_moe.experts.{e}.w2.weight"),
                rand_tensor(&mut rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
            );
        }
    }

    inference_tensor::safetensors::save(&tensors, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

fn export_minimax_01_gguf(hf_dir: &Path) -> anyhow::Result<tempfile::TempDir> {
    convert_hf_to_gguf_tempdir(hf_dir, CONVERTED_GGUF, "default")
}

fn chat_request(prompt: &str) -> inference::RequestBuilder {
    crate::tiny_harness::chat_request(prompt, MAX_LEN)
}

async fn last_token_logits(
    model: &inference::Model,
    prompt_ids: &[u32],
) -> anyhow::Result<Vec<f32>> {
    crate::tiny_harness::last_token_logits(model, prompt_ids, VOCAB).await
}

#[tokio::test]
async fn minimax_01_matches_transformers() -> anyhow::Result<()> {
    let dir = build_tiny_minimax_01(WEIGHT_SEED, false, FULL_ROTARY_DIM, HF_ALPHA)?;
    // 8 tokens = 2 full lightning attention blocks (block_size = 4)
    let prompt_ids: Vec<u32> = vec![1, 11, 42, 57, 9, 101, 203, 4];
    let (py_logits, py_trace): (Vec<f32>, Vec<(u32, f32)>) =
        transformers_golden("minimax_01", || {
            run_transformers_reference(
                "minimax_01",
                &serde_json::json!({
                    "ckpt_dir": dir.path().to_string_lossy(),
                    "prompt_ids": prompt_ids,
                    "decode_steps": MAX_LEN,
                }),
            )
        })?;

    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let rs_logits = last_token_logits(&cpu, &prompt_ids).await?;
    let diff = assert_max_diff(
        "minimax_01 transformers prompt parity",
        &rs_logits,
        &py_logits,
        PARITY_TOL,
    )?;
    let mut full_tokens = prompt_ids.clone();
    full_tokens.extend(py_trace.iter().map(|(tok, _)| *tok));
    let decoded = cpu
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: Some(prompt_ids.len()),
            model: None,
            prompt: PromptInput::Tokens(full_tokens),
            output: inference::LogitsOutput::Logprobs,
            audio: Vec::new(),
        })
        .await?;
    let rs_trace: Vec<(u32, f32)> = py_trace[1..]
        .iter()
        .enumerate()
        .map(|(i, (tok, _))| {
            let lp = decoded.token_logprobs[prompt_ids.len() + 1 + i]
                .expect("decode token logprob present");
            (*tok, lp)
        })
        .collect();
    assert_trace_matches(
        "minimax_01 transformers decode parity",
        &rs_trace,
        &py_trace[1..],
        LOGPROB_TOL,
    );
    eprintln!("minimax_01 parity ok: max_diff={diff:.3e}");
    Ok(())
}

#[tokio::test]
async fn minimax_01_cpu_eager_paged_and_gguf_roundtrip() -> anyhow::Result<()> {
    let dir = build_tiny_minimax_01(WEIGHT_SEED + 1, true, PARTIAL_ROTARY_DIM, M1_ALPHA)?;
    let prompt_ids: Vec<u32> = vec![1, 19, 31, 44, 65, 88, 120, 145];

    let eager = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let paged = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;

    let hf_logits = last_token_logits(&eager, &prompt_ids).await?;
    let e_trace = trace(
        &eager
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    let p_trace = trace(
        &paged
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    assert_trace_matches("minimax_01 eager vs paged", &e_trace, &p_trace, LOGPROB_TOL);

    let gguf_dir = export_minimax_01_gguf(dir.path())?;
    let gguf = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tokenizer_json(dir.path().join("tokenizer.json").to_string_lossy())
    .with_jinja_explicit(dir.path().join("chat_template.jinja").to_string_lossy())
    .with_dtype(ModelDType::F32)
    .with_force_cpu()
    .build()
    .await?;

    let g_logits = last_token_logits(&gguf, &prompt_ids).await?;
    assert_max_diff(
        "minimax_01 gguf vs hf logits",
        &g_logits,
        &hf_logits,
        PARITY_TOL,
    )?;
    let g_trace = trace(
        &gguf
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    assert_trace_matches(
        "minimax_01 gguf vs hf trace",
        &e_trace,
        &g_trace,
        LOGPROB_TOL,
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn minimax_01_cuda_paged_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_minimax_01(WEIGHT_SEED + 2, true, PARTIAL_ROTARY_DIM, M1_ALPHA)?;
    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let cuda = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let c_trace = trace(&cpu.send_chat_request(chat_request("Hello MiniMax")).await?);
    let g_trace = trace(
        &cuda
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    assert_trace_matches(
        "minimax_01 cuda vs cpu",
        &c_trace,
        &g_trace,
        CUDA_LOGPROB_TOL,
    );
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn minimax_01_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_minimax_01(WEIGHT_SEED + 3, true, PARTIAL_ROTARY_DIM, M1_ALPHA)?;
    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let vk = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let c_trace = trace(&cpu.send_chat_request(chat_request("Hello MiniMax")).await?);
    let v_trace = trace(&vk.send_chat_request(chat_request("Hello MiniMax")).await?);
    assert_trace_matches(
        "minimax_01 vulkan vs cpu",
        &c_trace,
        &v_trace,
        VULKAN_LOGPROB_TOL,
    );
    Ok(())
}
