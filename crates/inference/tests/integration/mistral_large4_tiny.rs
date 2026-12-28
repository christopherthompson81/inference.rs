//! Tiny synthetic tests for Mistral Large 4 (`MistralLarge4ForConditionalGeneration` / `mistral-large4`):
//! MLA (no `q_lora_rank`), DSA lightning indexer (`full`/`shared` with `q_input_norm` and `k_norm`
//! LayerNorms), SSMax scaling on attention and indexer, LeRoPE (`lerope.alpha` -> `rope_freqs`),
//! per-layer NoPE (widened `qk_nope_head_dim`), KV sharing (`kv_source_map`), softmax-routed SwiGLU
//! MoE + shared expert, final logit softcapping (`softmax_tanh_gating`), native `mistral-large4`
//! GGUF round-trip, CPU PagedAttention, and CUDA MLA PagedAttention parity.

use std::collections::HashMap;
use std::path::Path;

use inference::{GgufModelBuilder, ModelDType, PagedAttentionMetaBuilder, TextModelBuilder};
#[cfg(feature = "cuda")]
use inference::{MemoryGpuConfig, PagedCacheType};
#[cfg(feature = "cuda")]
use inference_tensor::Device;
use inference_tensor::Tensor;
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::{
    assert_decode_close, assert_max_diff, convert_hf_to_gguf_tempdir, greedy_decode,
    near_one as near_one_std, rand_tensor,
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
const CONVERTED_GGUF: &str = "mistral_large4_tiny.gguf";

const VOCAB: usize = 266;
const HIDDEN: usize = 64;
const INTERMEDIATE: usize = 96;
const MOE_INTERMEDIATE: usize = 48;
const LAYERS: usize = 4;
const HEADS: usize = 4;
const KV_LORA: usize = 32;
const QK_NOPE: usize = 16;
const QK_ROPE: usize = 16;
const V_HEAD: usize = 16;
const INDEX_HEADS: usize = 4;
const INDEX_HEAD_DIM: usize = 32;
const SPARSE_TOPK: usize = 6;
const EXPERTS: usize = 4;
const SHARED_EXPERTS: usize = 1;
const TOP_K_EXPERTS: usize = 2;
const MAX_POS: usize = 128;

const WEIGHT_STD: f32 = 0.08;
const WEIGHT_SEED: u64 = 0x4d4c_3401;
const MAX_LEN: usize = 4;
// 14 tokens exceed SPARSE_TOPK (6) so sparse top-k selection fires on both prefill and decode.
const PROMPT_IDS: [u32; 14] = [11, 57, 203, 4, 98, 140, 33, 77, 19, 64, 222, 5, 180, 91];
const PARITY_TOL: f32 = 1e-3;
const LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_PARITY_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 1e-2;

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    near_one_std(rng, shape, 0.08)
}

fn build_tiny_mistral_large4(seed: u64) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let has_rope = [true, true, false, false];
    let indexer_full = [true, false, true, false];
    let kv_source = [0usize, 0, 2, 2];

    let config = serde_json::json!({
        "architectures": ["MistralLarge4ForConditionalGeneration"],
        "model_type": "mistral_large4",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "max_position_embeddings": MAX_POS,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": false,
        "rope_theta": 1_000_000.0,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
        "nope": "rope,rope,nope,nope",
        "dsa": {
            "n_heads": INDEX_HEADS,
            "head_dim": INDEX_HEAD_DIM,
            "topk": SPARSE_TOPK,
            "sharing": "full,shared,full,shared",
            "norm_eps": 1e-6,
            "rope_head_dim": QK_ROPE,
            "match_nope": true,
            "ssmax_scaling": true
        },
        "kv_sharing": {
            "source_layers_str": "0,0,2,2"
        },
        "first_k_dense_replace": 1,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": TOP_K_EXPERTS,
        "n_shared_experts": SHARED_EXPERTS,
        "routed_scaling_factor": 1.5,
        "norm_topk_prob": true,
        "softmax_tanh_gating": 20.0
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config)?,
    )?;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut weights: HashMap<String, Tensor> = HashMap::new();
    let q_head_dim = QK_NOPE + QK_ROPE;

    weights.insert(
        "tok_embeddings.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert("norm.weight".into(), near_one(&mut rng, &[HIDDEN])?);
    weights.insert(
        "output.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        "lerope.alpha".into(),
        rand_tensor(&mut rng, &[QK_ROPE / 2], 0.1)?,
    );

    for layer in 0..LAYERS {
        let p = format!("layers.{layer}");
        let use_rope = has_rope[layer];
        let n_rot_l = if use_rope { QK_ROPE } else { 0 };
        let qk_nope_l = q_head_dim - n_rot_l;

        weights.insert(
            format!("{p}.attention_norm.weight"),
            near_one(&mut rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.ffn_norm.weight"),
            near_one(&mut rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.attention.wq.weight"),
            rand_tensor(&mut rng, &[HEADS * q_head_dim, HIDDEN], WEIGHT_STD)?,
        );
        if kv_source[layer] == layer {
            weights.insert(
                format!("{p}.attention.wkv_a_with_mqa.weight"),
                rand_tensor(&mut rng, &[KV_LORA + n_rot_l, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.attention.kv_a_layernorm.weight"),
                near_one(&mut rng, &[KV_LORA])?,
            );
        }
        weights.insert(
            format!("{p}.attention.wkv_b.weight"),
            rand_tensor(
                &mut rng,
                &[HEADS * (qk_nope_l + V_HEAD), KV_LORA],
                WEIGHT_STD,
            )?,
        );
        weights.insert(
            format!("{p}.attention.wo.weight"),
            rand_tensor(&mut rng, &[HIDDEN, HEADS * V_HEAD], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.attention.ssmax_scaling.s"),
            rand_tensor(&mut rng, &[HEADS], 0.1)?,
        );
        weights.insert(
            format!("{p}.attention.ssmax_scaling.b"),
            near_one(&mut rng, &[HEADS])?,
        );

        if indexer_full[layer] {
            let ip = format!("{p}.attention.indexer");
            weights.insert(
                format!("{ip}.q_input_norm.weight"),
                near_one(&mut rng, &[HIDDEN])?,
            );
            weights.insert(
                format!("{ip}.q_input_norm.bias"),
                rand_tensor(&mut rng, &[HIDDEN], 0.05)?,
            );
            weights.insert(
                format!("{ip}.wq_b.weight"),
                rand_tensor(
                    &mut rng,
                    &[INDEX_HEADS * INDEX_HEAD_DIM, HIDDEN],
                    WEIGHT_STD,
                )?,
            );
            weights.insert(
                format!("{ip}.wk.weight"),
                rand_tensor(&mut rng, &[INDEX_HEAD_DIM, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{ip}.k_norm.weight"),
                near_one(&mut rng, &[INDEX_HEAD_DIM])?,
            );
            weights.insert(
                format!("{ip}.k_norm.bias"),
                rand_tensor(&mut rng, &[INDEX_HEAD_DIM], 0.05)?,
            );
            weights.insert(
                format!("{ip}.weights_proj.weight"),
                rand_tensor(&mut rng, &[INDEX_HEADS, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{ip}.ssmax_scaling.s"),
                rand_tensor(&mut rng, &[INDEX_HEADS], 0.1)?,
            );
            weights.insert(
                format!("{ip}.ssmax_scaling.b"),
                near_one(&mut rng, &[INDEX_HEADS])?,
            );
        }

        if layer == 0 {
            weights.insert(
                format!("{p}.feed_forward.w1.weight"),
                rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.feed_forward.w2.weight"),
                rand_tensor(&mut rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.feed_forward.w3.weight"),
                rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
        } else {
            weights.insert(
                format!("{p}.feed_forward.gate.weight"),
                rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
            );
            for e in 0..EXPERTS {
                weights.insert(
                    format!("{p}.feed_forward.experts.{e}.w1.weight"),
                    rand_tensor(&mut rng, &[MOE_INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{p}.feed_forward.experts.{e}.w2.weight"),
                    rand_tensor(&mut rng, &[HIDDEN, MOE_INTERMEDIATE], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{p}.feed_forward.experts.{e}.w3.weight"),
                    rand_tensor(&mut rng, &[MOE_INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
                );
            }
            let shared_inter = MOE_INTERMEDIATE * SHARED_EXPERTS;
            weights.insert(
                format!("{p}.feed_forward.shared_experts.w1.weight"),
                rand_tensor(&mut rng, &[shared_inter, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.feed_forward.shared_experts.w2.weight"),
                rand_tensor(&mut rng, &[HIDDEN, shared_inter], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.feed_forward.shared_experts.w3.weight"),
                rand_tensor(&mut rng, &[shared_inter, HIDDEN], WEIGHT_STD)?,
            );
        }
    }

    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

fn export_mistral_large4_gguf(hf_dir: &Path) -> anyhow::Result<tempfile::TempDir> {
    convert_hf_to_gguf_tempdir(hf_dir, CONVERTED_GGUF, "llama-bpe")
}

async fn last_token_logits(
    model: &inference::Model,
    prompt_ids: &[u32],
) -> anyhow::Result<Vec<f32>> {
    crate::tiny_harness::last_token_logits(model, prompt_ids, VOCAB).await
}

#[tokio::test]
async fn mistral_large4_hf_gguf_and_cpu_paged_parity() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let hf_dir = build_tiny_mistral_large4(WEIGHT_SEED)?;
    let gguf_dir = export_mistral_large4_gguf(hf_dir.path())?;

    let hf_eager = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let gguf_eager = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tok_model_id(hf_dir.path().to_string_lossy())
    .with_dtype(ModelDType::F32)
    .with_force_cpu()
    .build()
    .await?;
    let hf_paged = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;

    let eager_logits = last_token_logits(&hf_eager, &PROMPT_IDS).await?;
    let gguf_logits = last_token_logits(&gguf_eager, &PROMPT_IDS).await?;
    let paged_logits = last_token_logits(&hf_paged, &PROMPT_IDS).await?;
    let gguf_diff = assert_max_diff(
        "mistral_large4 HF vs GGUF prefill",
        &eager_logits,
        &gguf_logits,
        PARITY_TOL,
    )?;
    let paged_diff = assert_max_diff(
        "mistral_large4 CPU eager vs paged prefill",
        &eager_logits,
        &paged_logits,
        PARITY_TOL,
    )?;

    let eager_trace = greedy_decode(&hf_eager, &PROMPT_IDS, MAX_LEN).await?;
    let gguf_trace = greedy_decode(&gguf_eager, &PROMPT_IDS, MAX_LEN).await?;
    let paged_trace = greedy_decode(&hf_paged, &PROMPT_IDS, MAX_LEN).await?;
    assert_decode_close(
        "mistral_large4 HF vs GGUF decode",
        &eager_trace,
        &gguf_trace,
        LOGPROB_TOL,
    )?;
    assert_decode_close(
        "mistral_large4 CPU eager vs paged decode",
        &eager_trace,
        &paged_trace,
        LOGPROB_TOL,
    )?;
    eprintln!(
        "mistral_large4 CPU parity ok: gguf_diff={gguf_diff:.3e}, paged_diff={paged_diff:.3e}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn mistral_large4_cuda_paged_parity() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let hf_dir = build_tiny_mistral_large4(WEIGHT_SEED + 1)?;
    let gguf_dir = export_mistral_large4_gguf(hf_dir.path())?;

    let cpu_eager = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let cuda_hf = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(
            PagedAttentionMetaBuilder::default()
                .with_gpu_memory(MemoryGpuConfig::ContextSize(256))
                .with_paged_cache_type(PagedCacheType::Auto)
                .build()?,
        )
        .build()
        .await?;
    let cuda_gguf = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tok_model_id(hf_dir.path().to_string_lossy())
    .with_dtype(ModelDType::F32)
    .with_device("cuda:0")
    .with_paged_attn(
        PagedAttentionMetaBuilder::default()
            .with_gpu_memory(MemoryGpuConfig::ContextSize(256))
            .with_paged_cache_type(PagedCacheType::Auto)
            .build()?,
    )
    .build()
    .await?;

    let cpu_logits = last_token_logits(&cpu_eager, &PROMPT_IDS).await?;
    let cuda_hf_logits = last_token_logits(&cuda_hf, &PROMPT_IDS).await?;
    let cuda_gguf_logits = last_token_logits(&cuda_gguf, &PROMPT_IDS).await?;
    assert_max_diff(
        "mistral_large4 CPU vs CUDA HF paged prefill",
        &cpu_logits,
        &cuda_hf_logits,
        CUDA_PARITY_TOL,
    )?;
    assert_max_diff(
        "mistral_large4 CPU vs CUDA GGUF paged prefill",
        &cpu_logits,
        &cuda_gguf_logits,
        CUDA_PARITY_TOL,
    )?;

    let cpu_trace = greedy_decode(&cpu_eager, &PROMPT_IDS, MAX_LEN).await?;
    let cuda_hf_trace = greedy_decode(&cuda_hf, &PROMPT_IDS, MAX_LEN).await?;
    let cuda_gguf_trace = greedy_decode(&cuda_gguf, &PROMPT_IDS, MAX_LEN).await?;
    assert_decode_close(
        "mistral_large4 CPU vs CUDA HF paged decode",
        &cpu_trace,
        &cuda_hf_trace,
        CUDA_LOGPROB_TOL,
    )?;
    assert_decode_close(
        "mistral_large4 CPU vs CUDA GGUF paged decode",
        &cpu_trace,
        &cuda_gguf_trace,
        CUDA_LOGPROB_TOL,
    )?;
    Ok(())
}
