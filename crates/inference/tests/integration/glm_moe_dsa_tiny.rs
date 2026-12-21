//! Tiny random-weight GLM-5 / GLM-5.2 (`GlmMoeDsaForCausalLM`) end-to-end tests:
//! interleaved DSA indexer RoPE, per-layer `"full"`/`"shared"` indexer reuse, YaRN scaling,
//! native HF-to-GGUF `glm-dsa` round-trip, CUDA paged MLA, and Vulkan paged cache.

use std::collections::HashMap;
use std::path::Path;

use inference::{
    GgufModelBuilder, Model, ModelDType, PagedAttentionMetaBuilder, PromptInput,
    PromptLogitsRequest, TextModelBuilder,
};
use inference_gguf::hf_convert::{ConvertOptions, FloatType, HfGgufSource};
use inference_quant::requantize::{
    DEFAULT_GPTQ_DAMP, Quantizer, RequantizePlan, requantize_source,
};
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};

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
const CONVERTED_GGUF: &str = "glm_moe_dsa_tiny.gguf";

const VOCAB: usize = 266;
const HIDDEN: usize = 128;
const INTERMEDIATE: usize = 128;
const MOE_INTERMEDIATE: usize = 64;
const LAYERS: usize = 4;
const HEADS: usize = 4;
const Q_LORA: usize = 64;
const KV_LORA: usize = 32;
const QK_NOPE: usize = 16;
const QK_ROPE: usize = 16;
const V_HEAD: usize = 16;
const INDEX_HEADS: usize = 16;
const INDEX_HEAD_DIM: usize = 32;
const SPARSE_TOPK: usize = 6;
const DENSE_TOPK: usize = 64;
const EXPERTS: usize = 4;
const SHARED_EXPERTS: usize = 1;
const TOP_K_EXPERTS: usize = 2;
const MAX_POS: usize = 64;

const WEIGHT_STD: f32 = 0.15;
const WEIGHT_SEED: u64 = 0x6150_D5A1;
const LOGPROB_TOL: f32 = 1e-4;
const F16_KV_TOL: f32 = 5e-3;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;

const SPARSE_PROMPT: [u32; 14] = [11, 57, 203, 4, 98, 140, 33, 77, 19, 64, 222, 5, 180, 91];
const CROSSING_PROMPT: [u32; 4] = [11, 57, 203, 4];

fn float_plan() -> RequantizePlan {
    RequantizePlan {
        rules: Vec::new(),
        imatrix: None,
        quantizer: Quantizer::LlamaCpp,
        reuse: Vec::new(),
        only: None,
        gpu: None,
        hessians: None,
        hessian_weights_only: false,
        gptq_damp: DEFAULT_GPTQ_DAMP,
        report_hessians: None,
        checkpoint: None,
    }
}

fn rand_tensor(rng: &mut StdRng, shape: &[usize], std_dev: f32) -> anyhow::Result<Tensor> {
    let normal = Normal::new(0f32, std_dev)?;
    let count = shape.iter().product::<usize>();
    let data = (0..count).map(|_| normal.sample(rng)).collect::<Vec<_>>();
    Ok(Tensor::from_vec(data, shape, &Device::Cpu)?)
}

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    Ok((rand_tensor(rng, shape, 0.1)? + 1.0)?)
}

fn build_tiny_glm_dsa(index_topk: usize, shared: bool) -> anyhow::Result<tempfile::TempDir> {
    build_tiny_glm_dsa_with_mtp(index_topk, shared, false)
}

fn build_tiny_glm_dsa_with_mtp(
    index_topk: usize,
    shared: bool,
    with_mtp: bool,
) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let indexer_types: [&str; LAYERS] = if shared {
        ["full", "shared", "full", "shared"]
    } else {
        ["full", "full", "full", "full"]
    };
    let rope_parameters = if shared {
        serde_json::json!({
            "rope_type": "yarn",
            "rope_theta": 1000000.0,
            "factor": 4.0,
            "original_max_position_embeddings": 16,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0
        })
    } else {
        serde_json::json!({
            "rope_type": "default",
            "rope_theta": 1000000.0
        })
    };

    let mut config = serde_json::json!({
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "n_shared_experts": SHARED_EXPERTS,
        "n_routed_experts": EXPERTS,
        "routed_scaling_factor": 2.5,
        "kv_lora_rank": KV_LORA,
        "q_lora_rank": Q_LORA,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
        "qk_nope_head_dim": QK_NOPE,
        "n_group": 1,
        "topk_group": 1,
        "num_experts_per_tok": TOP_K_EXPERTS,
        "norm_topk_prob": true,
        "hidden_act": "silu",
        "max_position_embeddings": MAX_POS,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": false,
        "rope_parameters": rope_parameters,
        "attention_bias": false,
        "index_topk": index_topk,
        "index_head_dim": INDEX_HEAD_DIM,
        "index_n_heads": INDEX_HEADS,
        "first_k_dense_replace": 1,
        "indexer_types": indexer_types
    });
    if with_mtp {
        config["num_nextn_predict_layers"] = serde_json::json!(1);
    }
    std::fs::write(dir.path().join("config.json"), config.to_string())?;

    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        (
            "lm_head.weight".to_string(),
            rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        ),
    ]);

    for (l, &idx_type) in indexer_types.iter().enumerate() {
        let p = format!("model.layers.{l}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_a_proj.weight"),
            rand_tensor(rng, &[Q_LORA, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.q_a_layernorm.weight"),
            near_one(rng, &[Q_LORA])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_b_proj.weight"),
            rand_tensor(rng, &[HEADS * (QK_NOPE + QK_ROPE), Q_LORA], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            rand_tensor(rng, &[KV_LORA + QK_ROPE, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.kv_a_layernorm.weight"),
            near_one(rng, &[KV_LORA])?,
        );
        weights.insert(
            format!("{p}.self_attn.kv_b_proj.weight"),
            rand_tensor(rng, &[HEADS * (QK_NOPE + V_HEAD), KV_LORA], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            rand_tensor(rng, &[HIDDEN, HEADS * V_HEAD], WEIGHT_STD)?,
        );
        if idx_type == "full" {
            weights.insert(
                format!("{p}.self_attn.indexer.wq_b.weight"),
                rand_tensor(rng, &[INDEX_HEADS * INDEX_HEAD_DIM, Q_LORA], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.self_attn.indexer.wk.weight"),
                rand_tensor(rng, &[INDEX_HEAD_DIM, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.self_attn.indexer.k_norm.weight"),
                near_one(rng, &[INDEX_HEAD_DIM])?,
            );
            weights.insert(
                format!("{p}.self_attn.indexer.k_norm.bias"),
                rand_tensor(rng, &[INDEX_HEAD_DIM], 0.1)?,
            );
            weights.insert(
                format!("{p}.self_attn.indexer.weights_proj.weight"),
                rand_tensor(rng, &[INDEX_HEADS, HIDDEN], WEIGHT_STD)?,
            );
        }

        if l == 0 {
            weights.insert(
                format!("{p}.mlp.gate_proj.weight"),
                rand_tensor(rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.up_proj.weight"),
                rand_tensor(rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.down_proj.weight"),
                rand_tensor(rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
            );
        } else {
            weights.insert(
                format!("{p}.mlp.gate.weight"),
                rand_tensor(rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.gate.e_score_correction_bias"),
                rand_tensor(rng, &[EXPERTS], 0.2)?,
            );
            weights.insert(
                format!("{p}.mlp.shared_experts.gate_proj.weight"),
                rand_tensor(
                    rng,
                    &[MOE_INTERMEDIATE * SHARED_EXPERTS, HIDDEN],
                    WEIGHT_STD,
                )?,
            );
            weights.insert(
                format!("{p}.mlp.shared_experts.up_proj.weight"),
                rand_tensor(
                    rng,
                    &[MOE_INTERMEDIATE * SHARED_EXPERTS, HIDDEN],
                    WEIGHT_STD,
                )?,
            );
            weights.insert(
                format!("{p}.mlp.shared_experts.down_proj.weight"),
                rand_tensor(
                    rng,
                    &[HIDDEN, MOE_INTERMEDIATE * SHARED_EXPERTS],
                    WEIGHT_STD,
                )?,
            );
            weights.insert(
                format!("{p}.mlp.experts.gate_up_proj"),
                rand_tensor(rng, &[EXPERTS, 2 * MOE_INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.experts.down_proj"),
                rand_tensor(rng, &[EXPERTS, HIDDEN, MOE_INTERMEDIATE], WEIGHT_STD)?,
            );
        }
    }

    if with_mtp {
        let p = format!("model.layers.{LAYERS}");
        weights.insert(format!("{p}.enorm.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.hnorm.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(
            format!("{p}.eh_proj.weight"),
            rand_tensor(rng, &[HIDDEN, 2 * HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.shared_head.norm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_a_proj.weight"),
            rand_tensor(rng, &[Q_LORA, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.q_a_layernorm.weight"),
            near_one(rng, &[Q_LORA])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_b_proj.weight"),
            rand_tensor(rng, &[HEADS * (QK_NOPE + QK_ROPE), Q_LORA], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            rand_tensor(rng, &[KV_LORA + QK_ROPE, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.kv_a_layernorm.weight"),
            near_one(rng, &[KV_LORA])?,
        );
        weights.insert(
            format!("{p}.self_attn.kv_b_proj.weight"),
            rand_tensor(rng, &[HEADS * (QK_NOPE + V_HEAD), KV_LORA], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            rand_tensor(rng, &[HIDDEN, HEADS * V_HEAD], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.gate.weight"),
            rand_tensor(rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.gate.e_score_correction_bias"),
            rand_tensor(rng, &[EXPERTS], 0.2)?,
        );
        weights.insert(
            format!("{p}.mlp.shared_experts.gate_proj.weight"),
            rand_tensor(
                rng,
                &[MOE_INTERMEDIATE * SHARED_EXPERTS, HIDDEN],
                WEIGHT_STD,
            )?,
        );
        weights.insert(
            format!("{p}.mlp.shared_experts.up_proj.weight"),
            rand_tensor(
                rng,
                &[MOE_INTERMEDIATE * SHARED_EXPERTS, HIDDEN],
                WEIGHT_STD,
            )?,
        );
        weights.insert(
            format!("{p}.mlp.shared_experts.down_proj.weight"),
            rand_tensor(
                rng,
                &[HIDDEN, MOE_INTERMEDIATE * SHARED_EXPERTS],
                WEIGHT_STD,
            )?,
        );
        weights.insert(
            format!("{p}.mlp.experts.gate_up_proj"),
            rand_tensor(rng, &[EXPERTS, 2 * MOE_INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.experts.down_proj"),
            rand_tensor(rng, &[EXPERTS, HIDDEN, MOE_INTERMEDIATE], WEIGHT_STD)?,
        );
    }

    let f32_weights = weights
        .into_iter()
        .map(|(name, tensor)| Ok((name, tensor.to_dtype(DType::F32)?)))
        .collect::<anyhow::Result<HashMap<_, _>>>()?;
    inference_tensor::safetensors::save(&f32_weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

async fn prompt_logprobs(model: &Model, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
    let request = PromptLogitsRequest {
        reference: None,
        record_from: None,
        decode_from: None,
        model: None,
        prompt: PromptInput::Tokens(tokens.to_vec()),
        output: Default::default(),
        audio: Vec::new(),
    };
    Ok(model
        .prompt_logits(request)
        .await?
        .token_logprobs
        .into_iter()
        .skip(1)
        .map(|v| v.unwrap_or(f32::NAN))
        .collect())
}

async fn greedy_decode(
    model: &Model,
    prompt: &[u32],
    max_tokens: usize,
) -> anyhow::Result<Vec<(u32, f32)>> {
    let request = serde_json::json!({
        "model": "default",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": 1,
        "ignore_eos": true,
    });
    let response: serde_json::Value = serde_json::from_str(
        &model
            .completion_json(request.to_string().as_bytes())
            .await?,
    )?;
    let steps = response["choices"][0]["logprobs"]["content"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing logprobs in {response}"))?;
    Ok(steps
        .iter()
        .map(|step| {
            let top = &step["top_logprobs"][0];
            (
                top["token"].as_u64().unwrap_or_default() as u32,
                top["logprob"].as_f64().unwrap_or_default() as f32,
            )
        })
        .collect())
}

fn assert_logprobs_close(label: &str, a: &[f32], b: &[f32], tol: f32) -> anyhow::Result<()> {
    anyhow::ensure!(
        a.len() == b.len(),
        "{label}: len {} != {}",
        a.len(),
        b.len()
    );
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        anyhow::ensure!(
            (x - y).abs() < tol,
            "{label}[{i}]: {x} vs {y} (diff {}, tol {tol})",
            (x - y).abs()
        );
    }
    Ok(())
}

fn assert_decode_close(
    label: &str,
    a: &[(u32, f32)],
    b: &[(u32, f32)],
    tol: f32,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        a.len() == b.len(),
        "{label}: len {} != {}",
        a.len(),
        b.len()
    );
    for (i, (&(ta, la), &(tb, lb))) in a.iter().zip(b).enumerate() {
        anyhow::ensure!(ta == tb, "{label} step {i}: token {ta} != {tb}");
        anyhow::ensure!(
            (la - lb).abs() < tol,
            "{label} step {i}: logprob {la} vs {lb} (diff {}, tol {tol})",
            (la - lb).abs()
        );
    }
    Ok(())
}

async fn convert_to_gguf(dir: &Path) -> anyhow::Result<tempfile::TempDir> {
    let source = HfGgufSource::open(
        dir,
        &ConvertOptions {
            outtype: Some(FloatType::F32),
            tokenizer_pre: Some("default".to_string()),
        },
    )?;
    let out = tempfile::tempdir()?;
    requantize_source(
        &source,
        &out.path().join(CONVERTED_GGUF),
        &float_plan(),
        |_, _, _| {},
    )?;
    Ok(out)
}

#[tokio::test]
async fn glm_moe_dsa_tiny_cpu_full_and_shared_indexers() -> anyhow::Result<()> {
    for shared in [false, true] {
        let dir = build_tiny_glm_dsa(SPARSE_TOPK, shared)?;
        let non_paged = TextModelBuilder::new(dir.path().to_string_lossy())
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

        let np_lp = prompt_logprobs(&non_paged, &SPARSE_PROMPT).await?;
        let pg_lp = prompt_logprobs(&paged, &SPARSE_PROMPT).await?;
        assert_logprobs_close(
            &format!("cpu shared={shared} sparse prefill"),
            &np_lp,
            &pg_lp,
            F16_KV_TOL,
        )?;

        let np_dec = greedy_decode(&non_paged, &SPARSE_PROMPT, 4).await?;
        let pg_dec = greedy_decode(&paged, &SPARSE_PROMPT, 4).await?;
        assert_decode_close(
            &format!("cpu shared={shared} sparse decode"),
            &np_dec,
            &pg_dec,
            F16_KV_TOL,
        )?;

        let np_cross = greedy_decode(&non_paged, &CROSSING_PROMPT, 6).await?;
        let pg_cross = greedy_decode(&paged, &CROSSING_PROMPT, 6).await?;
        assert_decode_close(
            &format!("cpu shared={shared} crossing decode"),
            &np_cross,
            &pg_cross,
            F16_KV_TOL,
        )?;

        if shared {
            let dense_dir = build_tiny_glm_dsa(DENSE_TOPK, true)?;
            let dense = TextModelBuilder::new(dense_dir.path().to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_force_cpu()
                .build()
                .await?;
            let dense_lp = prompt_logprobs(&dense, &SPARSE_PROMPT).await?;
            assert_logprobs_close(
                "early dense prefix",
                &np_lp[..SPARSE_TOPK - 1],
                &dense_lp[..SPARSE_TOPK - 1],
                LOGPROB_TOL,
            )?;
            let max_late_diff = np_lp[SPARSE_TOPK..]
                .iter()
                .zip(&dense_lp[SPARSE_TOPK..])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            anyhow::ensure!(
                max_late_diff > 1e-3,
                "expected shared DSA sparsity to alter logits past topk={SPARSE_TOPK}, max diff {max_late_diff}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn glm_moe_dsa_tiny_hf_to_gguf_roundtrip() -> anyhow::Result<()> {
    for shared in [false, true] {
        let dir = build_tiny_glm_dsa(SPARSE_TOPK, shared)?;
        let gguf_dir = convert_to_gguf(dir.path()).await?;

        let hf = TextModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await?;
        let gguf = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![CONVERTED_GGUF])
            .with_tok_model_id(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await?;

        let hf_lp = prompt_logprobs(&hf, &SPARSE_PROMPT).await?;
        let gguf_lp = prompt_logprobs(&gguf, &SPARSE_PROMPT).await?;
        assert_logprobs_close(
            &format!("gguf shared={shared} sparse prefill"),
            &hf_lp,
            &gguf_lp,
            LOGPROB_TOL,
        )?;

        let hf_dec = greedy_decode(&hf, &SPARSE_PROMPT, 4).await?;
        let gguf_dec = greedy_decode(&gguf, &SPARSE_PROMPT, 4).await?;
        assert_decode_close(
            &format!("gguf shared={shared} sparse decode"),
            &hf_dec,
            &gguf_dec,
            LOGPROB_TOL,
        )?;

        let hf_cross = greedy_decode(&hf, &CROSSING_PROMPT, 6).await?;
        let gguf_cross = greedy_decode(&gguf, &CROSSING_PROMPT, 6).await?;
        assert_decode_close(
            &format!("gguf shared={shared} crossing decode"),
            &hf_cross,
            &gguf_cross,
            LOGPROB_TOL,
        )?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn glm_moe_dsa_tiny_cuda_paged_mla_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm_dsa(SPARSE_TOPK, true)?;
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

    let cpu_lp = prompt_logprobs(&cpu, &SPARSE_PROMPT).await?;
    let cuda_lp = prompt_logprobs(&cuda, &SPARSE_PROMPT).await?;
    assert_logprobs_close(
        "cuda paged MLA shared DSA sparse prefill",
        &cpu_lp,
        &cuda_lp,
        F16_KV_TOL,
    )?;

    let cpu_dec = greedy_decode(&cpu, &SPARSE_PROMPT, 4).await?;
    let cuda_dec = greedy_decode(&cuda, &SPARSE_PROMPT, 4).await?;
    assert_decode_close(
        "cuda paged MLA shared DSA sparse decode",
        &cpu_dec,
        &cuda_dec,
        F16_KV_TOL,
    )?;

    let cpu_cross = greedy_decode(&cpu, &CROSSING_PROMPT, 6).await?;
    let cuda_cross = greedy_decode(&cuda, &CROSSING_PROMPT, 6).await?;
    assert_decode_close(
        "cuda paged MLA shared DSA crossing decode",
        &cpu_cross,
        &cuda_cross,
        F16_KV_TOL,
    )?;
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn glm_moe_dsa_tiny_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm_dsa(SPARSE_TOPK, true)?;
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

    let cpu_lp = prompt_logprobs(&cpu, &SPARSE_PROMPT).await?;
    let vk_lp = prompt_logprobs(&vk, &SPARSE_PROMPT).await?;
    assert_logprobs_close(
        "vulkan paged shared DSA sparse prefill",
        &cpu_lp,
        &vk_lp,
        VULKAN_LOGPROB_TOL,
    )?;

    let cpu_dec = greedy_decode(&cpu, &SPARSE_PROMPT, 4).await?;
    let vk_dec = greedy_decode(&vk, &SPARSE_PROMPT, 4).await?;
    assert_decode_close(
        "vulkan paged shared DSA sparse decode",
        &cpu_dec,
        &vk_dec,
        VULKAN_LOGPROB_TOL,
    )?;

    let cpu_cross = greedy_decode(&cpu, &CROSSING_PROMPT, 6).await?;
    let vk_cross = greedy_decode(&vk, &CROSSING_PROMPT, 6).await?;
    assert_decode_close(
        "vulkan paged shared DSA crossing decode",
        &cpu_cross,
        &vk_cross,
        VULKAN_LOGPROB_TOL,
    )?;
    Ok(())
}

#[cfg(any(not(feature = "metal"), feature = "cuda", feature = "vulkan"))]
const MTP_N_PREDICT: usize = 2;

#[cfg(any(not(feature = "metal"), feature = "cuda", feature = "vulkan"))]
fn total_drafts(model: &Model) -> anyhow::Result<usize> {
    Ok(model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum())
}

// GPU builds disable CPU PagedAttention, which MTP requires.
#[cfg(not(any(all(feature = "cuda", target_family = "unix"), feature = "metal")))]
#[tokio::test]
async fn glm_moe_dsa_tiny_mtp_cpu_hf_and_gguf() -> anyhow::Result<()> {
    let dir = build_tiny_glm_dsa_with_mtp(SPARSE_TOPK, true, true)?;
    let gguf_dir = convert_to_gguf(dir.path()).await?;

    let hf_plain = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let hf_mtp = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let plain_dec = greedy_decode(&hf_plain, &CROSSING_PROMPT, 6).await?;
    let mtp_dec = greedy_decode(&hf_mtp, &CROSSING_PROMPT, 6).await?;
    anyhow::ensure!(total_drafts(&hf_mtp)? > 0, "HF MTP head never drafted");
    assert_decode_close("cpu hf mtp vs target", &plain_dec, &mtp_dec, F16_KV_TOL)?;

    let gguf_plain = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![CONVERTED_GGUF])
        .with_tok_model_id(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let gguf_mtp = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![CONVERTED_GGUF])
        .with_tok_model_id(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let gguf_plain_dec = greedy_decode(&gguf_plain, &CROSSING_PROMPT, 6).await?;
    let gguf_mtp_dec = greedy_decode(&gguf_mtp, &CROSSING_PROMPT, 6).await?;
    anyhow::ensure!(total_drafts(&gguf_mtp)? > 0, "GGUF MTP head never drafted");
    assert_decode_close(
        "cpu gguf mtp vs target",
        &gguf_plain_dec,
        &gguf_mtp_dec,
        F16_KV_TOL,
    )?;
    assert_decode_close("cpu gguf mtp vs hf", &plain_dec, &gguf_mtp_dec, F16_KV_TOL)?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn glm_moe_dsa_tiny_mtp_cuda_paged_matches_target() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm_dsa_with_mtp(SPARSE_TOPK, true, true)?;
    let gguf_dir = convert_to_gguf(dir.path()).await?;

    let hf_plain = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let hf_mtp = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let plain_dec = greedy_decode(&hf_plain, &CROSSING_PROMPT, 6).await?;
    let mtp_dec = greedy_decode(&hf_mtp, &CROSSING_PROMPT, 6).await?;
    anyhow::ensure!(total_drafts(&hf_mtp)? > 0, "CUDA HF MTP head never drafted");
    assert_decode_close("cuda hf mtp vs target", &plain_dec, &mtp_dec, F16_KV_TOL)?;

    let gguf_mtp = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![CONVERTED_GGUF])
        .with_tok_model_id(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let gguf_mtp_dec = greedy_decode(&gguf_mtp, &CROSSING_PROMPT, 6).await?;
    anyhow::ensure!(
        total_drafts(&gguf_mtp)? > 0,
        "CUDA GGUF MTP head never drafted"
    );
    assert_decode_close(
        "cuda gguf mtp vs target",
        &plain_dec,
        &gguf_mtp_dec,
        F16_KV_TOL,
    )?;
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn glm_moe_dsa_tiny_mtp_vulkan_paged_matches_target() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm_dsa_with_mtp(SPARSE_TOPK, true, true)?;
    let vk_plain = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let vk_mtp = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let plain_dec = greedy_decode(&vk_plain, &CROSSING_PROMPT, 6).await?;
    let mtp_dec = greedy_decode(&vk_mtp, &CROSSING_PROMPT, 6).await?;
    anyhow::ensure!(
        total_drafts(&vk_mtp)? > 0,
        "Vulkan HF MTP head never drafted"
    );
    assert_decode_close(
        "vulkan hf mtp vs target",
        &plain_dec,
        &mtp_dec,
        VULKAN_LOGPROB_TOL,
    )?;
    Ok(())
}
