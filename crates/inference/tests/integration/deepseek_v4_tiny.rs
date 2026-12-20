//! Tiny random-weight DeepSeek-V4 (`DeepseekV4ForCausalLM`) end-to-end tests:
//! sliding window + HCA + CSA overlapping compressors and Lightning Indexer, mHC hyper-connections,
//! Hash-MoE `tid2eid` + `sqrtsoftplus` routed MoE with clamped SwiGLU, native HF-to-GGUF `deepseek4`
//! round-trip, CUDA paged, and Vulkan paged.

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
use inference_tensor::{Device, Tensor};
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
const CONVERTED_GGUF: &str = "deepseek_v4_tiny.gguf";

const VOCAB: usize = 266;
const HIDDEN: usize = 32;
const MOE_INTERMEDIATE: usize = 16;
const LAYERS: usize = 4;
const HEADS: usize = 4;
const HEAD_DIM: usize = 32;
const Q_LORA: usize = 16;
const QK_ROPE: usize = 8;
const O_GROUPS: usize = 2;
const O_LORA: usize = 16;
const HC_MULT: usize = 4;
const EXPERTS: usize = 6;
const SHARED_EXPERTS: usize = 1;
const TOP_K_EXPERTS: usize = 2;
const SLIDING_WINDOW: usize = 8;
const INDEX_HEADS: usize = 16;
const INDEX_HEAD_DIM: usize = 16;
const SPARSE_TOPK: usize = 4;
const DENSE_TOPK: usize = 64;
const MAX_POS: usize = 512;

const WEIGHT_STD: f32 = 0.15;
const WEIGHT_SEED: u64 = 0xD504_F1A5;
const LOGPROB_TOL: f32 = 1e-4;
const F16_KV_TOL: f32 = 5e-3;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;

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

fn make_prompt(len: usize, stride: usize, bias: usize) -> Vec<u32> {
    (0..len)
        .map(|i| (((i * stride + bias) % (VOCAB - 2)) + 2) as u32)
        .collect()
}

fn build_tiny_deepseek_v4(index_topk: usize) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let layer_types = [
        "sliding_attention",
        "heavily_compressed_attention",
        "compressed_sparse_attention",
        "compressed_sparse_attention",
    ];
    let mlp_layer_types = ["hash_moe", "hash_moe", "moe", "moe"];

    let config = serde_json::json!({
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": 1,
        "head_dim": HEAD_DIM,
        "q_lora_rank": Q_LORA,
        "partial_rotary_factor": (QK_ROPE as f64) / (HEAD_DIM as f64),
        "num_experts_per_tok": TOP_K_EXPERTS,
        "n_routed_experts": EXPERTS,
        "n_shared_experts": SHARED_EXPERTS,
        "scoring_func": "sqrtsoftplus",
        "norm_topk_prob": true,
        "routed_scaling_factor": 1.5,
        "max_position_embeddings": MAX_POS,
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
        "rope_parameters": {
            "main": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": (QK_ROPE as f64) / (HEAD_DIM as f64)
            },
            "compress": {
                "rope_type": "yarn",
                "rope_theta": 160000.0,
                "partial_rotary_factor": (QK_ROPE as f64) / (HEAD_DIM as f64),
                "factor": 4.0,
                "original_max_position_embeddings": 128,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "attention_factor": 1.0
            }
        },
        "layer_types": layer_types,
        "mlp_layer_types": mlp_layer_types,
        "hc_mult": HC_MULT,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "swiglu_limit": 2.0,
        "sliding_window": SLIDING_WINDOW,
        "o_groups": O_GROUPS,
        "o_lora_rank": O_LORA,
        "index_n_heads": INDEX_HEADS,
        "index_head_dim": INDEX_HEAD_DIM,
        "index_topk": index_topk,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "tie_word_embeddings": false
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;

    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED);
    let hc_dim = HC_MULT * HIDDEN;
    let hc_mix = (2 + HC_MULT) * HC_MULT;
    let in_per_group = HEADS * HEAD_DIM / O_GROUPS;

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
        (
            "model.hc_head.hc_fn".to_string(),
            rand_tensor(rng, &[HC_MULT, hc_dim], WEIGHT_STD)?,
        ),
        (
            "model.hc_head.hc_base".to_string(),
            rand_tensor(rng, &[HC_MULT], 0.2)?,
        ),
        (
            "model.hc_head.hc_scale".to_string(),
            (rand_tensor(rng, &[1], 0.2)? + 0.5)?,
        ),
    ]);

    for (l, &ltype) in layer_types.iter().enumerate() {
        let p = format!("model.layers.{l}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        for hc_name in ["attn_hc", "ffn_hc"] {
            weights.insert(
                format!("{p}.{hc_name}.fn"),
                rand_tensor(rng, &[hc_mix, hc_dim], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.{hc_name}.base"),
                rand_tensor(rng, &[hc_mix], 0.2)?,
            );
            weights.insert(
                format!("{p}.{hc_name}.scale"),
                (rand_tensor(rng, &[3], 0.2)? + 0.5)?,
            );
        }

        let a = format!("{p}.self_attn");
        weights.insert(
            format!("{a}.q_a_proj.weight"),
            rand_tensor(rng, &[Q_LORA, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(format!("{a}.q_a_norm.weight"), near_one(rng, &[Q_LORA])?);
        weights.insert(
            format!("{a}.q_b_proj.weight"),
            rand_tensor(rng, &[HEADS * HEAD_DIM, Q_LORA], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{a}.kv_proj.weight"),
            rand_tensor(rng, &[HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(format!("{a}.kv_norm.weight"), near_one(rng, &[HEAD_DIM])?);
        weights.insert(
            format!("{a}.o_a_proj.weight"),
            rand_tensor(rng, &[O_GROUPS * O_LORA, in_per_group], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{a}.o_b_proj.weight"),
            rand_tensor(rng, &[HIDDEN, O_GROUPS * O_LORA], WEIGHT_STD)?,
        );
        weights.insert(format!("{a}.sinks"), rand_tensor(rng, &[HEADS], 0.2)?);

        match ltype {
            "heavily_compressed_attention" => {
                let c = format!("{a}.compressor");
                weights.insert(
                    format!("{c}.kv_proj.weight"),
                    rand_tensor(rng, &[HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{c}.gate_proj.weight"),
                    rand_tensor(rng, &[HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{c}.position_bias"),
                    rand_tensor(rng, &[128, HEAD_DIM], 0.2)?,
                );
                weights.insert(format!("{c}.kv_norm.weight"), near_one(rng, &[HEAD_DIM])?);
            }
            "compressed_sparse_attention" => {
                let c = format!("{a}.compressor");
                weights.insert(
                    format!("{c}.kv_proj.weight"),
                    rand_tensor(rng, &[2 * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{c}.gate_proj.weight"),
                    rand_tensor(rng, &[2 * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{c}.position_bias"),
                    rand_tensor(rng, &[4, 2 * HEAD_DIM], 0.2)?,
                );
                weights.insert(format!("{c}.kv_norm.weight"), near_one(rng, &[HEAD_DIM])?);
                let idx = format!("{c}.indexer");
                weights.insert(
                    format!("{idx}.kv_proj.weight"),
                    rand_tensor(rng, &[2 * INDEX_HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{idx}.gate_proj.weight"),
                    rand_tensor(rng, &[2 * INDEX_HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{idx}.position_bias"),
                    rand_tensor(rng, &[4, 2 * INDEX_HEAD_DIM], 0.2)?,
                );
                weights.insert(
                    format!("{idx}.kv_norm.weight"),
                    near_one(rng, &[INDEX_HEAD_DIM])?,
                );
                weights.insert(
                    format!("{idx}.q_b_proj.weight"),
                    rand_tensor(rng, &[INDEX_HEADS * INDEX_HEAD_DIM, Q_LORA], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{idx}.scorer.weights_proj.weight"),
                    rand_tensor(rng, &[INDEX_HEADS, HIDDEN], WEIGHT_STD)?,
                );
            }
            _ => {}
        }

        let m = format!("{p}.mlp");
        weights.insert(
            format!("{m}.gate.weight"),
            rand_tensor(rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
        );
        if mlp_layer_types[l] == "hash_moe" {
            let mut tid = Vec::with_capacity(VOCAB * TOP_K_EXPERTS);
            for tok in 0..VOCAB {
                let e0 = (tok + l) % EXPERTS;
                let mut e1 = (tok * 3 + l + 1) % EXPERTS;
                if e1 == e0 {
                    e1 = (e0 + 1) % EXPERTS;
                }
                tid.push(e0 as i64);
                tid.push(e1 as i64);
            }
            weights.insert(
                format!("{m}.gate.tid2eid"),
                Tensor::from_vec(tid, (VOCAB, TOP_K_EXPERTS), &Device::Cpu)?,
            );
        } else {
            weights.insert(
                format!("{m}.gate.e_score_correction_bias"),
                rand_tensor(rng, &[EXPERTS], 0.3)?,
            );
        }
        weights.insert(
            format!("{m}.experts.gate_up_proj"),
            rand_tensor(rng, &[EXPERTS, 2 * MOE_INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{m}.experts.down_proj"),
            rand_tensor(rng, &[EXPERTS, HIDDEN, MOE_INTERMEDIATE], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{m}.shared_experts.gate_proj.weight"),
            rand_tensor(
                rng,
                &[MOE_INTERMEDIATE * SHARED_EXPERTS, HIDDEN],
                WEIGHT_STD,
            )?,
        );
        weights.insert(
            format!("{m}.shared_experts.up_proj.weight"),
            rand_tensor(
                rng,
                &[MOE_INTERMEDIATE * SHARED_EXPERTS, HIDDEN],
                WEIGHT_STD,
            )?,
        );
        weights.insert(
            format!("{m}.shared_experts.down_proj.weight"),
            rand_tensor(
                rng,
                &[HIDDEN, MOE_INTERMEDIATE * SHARED_EXPERTS],
                WEIGHT_STD,
            )?,
        );
    }

    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

fn convert_to_gguf(hf_dir: &Path, gguf_dir: &Path) -> anyhow::Result<()> {
    let source = HfGgufSource::open(
        hf_dir,
        &ConvertOptions {
            outtype: Some(FloatType::F32),
            tokenizer_pre: Some("deepseek-v3".to_string()),
        },
    )?;
    requantize_source(
        &source,
        &gguf_dir.join(CONVERTED_GGUF),
        &float_plan(),
        |_, _, _| {},
    )?;
    Ok(())
}

async fn load_hf_cpu(dir: &Path, paged: bool) -> anyhow::Result<Model> {
    let mut b = TextModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu();
    if paged {
        b = b.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
    }
    Ok(b.build().await?)
}

async fn load_gguf_cpu(gguf_dir: &Path, tok_dir: &Path, paged: bool) -> anyhow::Result<Model> {
    let mut b = GgufModelBuilder::new(gguf_dir.to_string_lossy(), vec![CONVERTED_GGUF.to_string()])
        .with_tok_model_id(tok_dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu();
    if paged {
        b = b.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
    }
    Ok(b.build().await?)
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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn assert_logprobs_close(label: &str, a: &[f32], b: &[f32], tol: f32) -> anyhow::Result<()> {
    anyhow::ensure!(
        a.len() == b.len(),
        "{label}: len {} != {}",
        a.len(),
        b.len()
    );
    let d = max_abs_diff(a, b);
    anyhow::ensure!(d < tol, "{label}: max diff {d} >= tol {tol}");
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

#[tokio::test]
async fn deepseek_v4_tiny_cpu_and_gguf_roundtrip() -> anyhow::Result<()> {
    // Keep CPU non-paged KV in f32 so discrete CSA top-k ties do not flip against f32 paged KV.
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let sparse_dir = build_tiny_deepseek_v4(SPARSE_TOPK)?;
    let dense_dir = build_tiny_deepseek_v4(DENSE_TOPK)?;
    let gguf_dir = tempfile::tempdir()?;
    convert_to_gguf(sparse_dir.path(), gguf_dir.path())?;

    let cpu_non_paged = load_hf_cpu(sparse_dir.path(), false).await?;
    let cpu_paged = load_hf_cpu(sparse_dir.path(), true).await?;
    let cpu_dense = load_hf_cpu(dense_dir.path(), false).await?;
    let gguf_non_paged = load_gguf_cpu(gguf_dir.path(), sparse_dir.path(), false).await?;
    let gguf_paged = load_gguf_cpu(gguf_dir.path(), sparse_dir.path(), true).await?;

    for prompt in [make_prompt(134, 7, 3), make_prompt(127, 11, 5)] {
        let np_lp = prompt_logprobs(&cpu_non_paged, &prompt).await?;
        let pg_lp = prompt_logprobs(&cpu_paged, &prompt).await?;
        let dn_lp = prompt_logprobs(&cpu_dense, &prompt).await?;
        let gn_lp = prompt_logprobs(&gguf_non_paged, &prompt).await?;
        let gp_lp = prompt_logprobs(&gguf_paged, &prompt).await?;

        let sparse_delta = max_abs_diff(&np_lp, &dn_lp);
        assert!(
            sparse_delta > 1e-3,
            "CSA indexer top-k did not alter logprobs (max diff {sparse_delta})"
        );
        assert_logprobs_close("CPU paged vs non-paged", &np_lp, &pg_lp, F16_KV_TOL)?;
        assert_logprobs_close("GGUF non-paged vs HF", &np_lp, &gn_lp, LOGPROB_TOL)?;
        assert_logprobs_close("GGUF paged vs HF paged", &pg_lp, &gp_lp, LOGPROB_TOL)?;

        let np_dec = greedy_decode(&cpu_non_paged, &prompt, 5).await?;
        let pg_dec = greedy_decode(&cpu_paged, &prompt, 5).await?;
        let gn_dec = greedy_decode(&gguf_non_paged, &prompt, 5).await?;
        let gp_dec = greedy_decode(&gguf_paged, &prompt, 5).await?;

        assert_decode_close("CPU paged decode", &np_dec, &pg_dec, F16_KV_TOL)?;
        assert_decode_close("GGUF non-paged decode", &np_dec, &gn_dec, LOGPROB_TOL)?;
        assert_decode_close("GGUF paged decode", &pg_dec, &gp_dec, LOGPROB_TOL)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn deepseek_v4_tiny_cuda_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("SKIP deepseek_v4_tiny_cuda_paged_matches_cpu: no CUDA device");
        return Ok(());
    }
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = build_tiny_deepseek_v4(SPARSE_TOPK)?;
    let gguf_dir = tempfile::tempdir()?;
    convert_to_gguf(dir.path(), gguf_dir.path())?;

    let cpu = load_hf_cpu(dir.path(), true).await?;
    let cuda_hf = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let cuda_gguf = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tok_model_id(dir.path().to_string_lossy())
    .with_dtype(ModelDType::F32)
    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
    .build()
    .await?;

    for prompt in [make_prompt(134, 7, 3), make_prompt(127, 11, 5)] {
        let c_lp = prompt_logprobs(&cpu, &prompt).await?;
        let c_dec = greedy_decode(&cpu, &prompt, 5).await?;
        for (label, model) in [("CUDA HF", &cuda_hf), ("CUDA GGUF", &cuda_gguf)] {
            let g_lp = prompt_logprobs(model, &prompt).await?;
            let g_dec = greedy_decode(model, &prompt, 5).await?;
            assert_logprobs_close(label, &c_lp, &g_lp, 5e-4)?;
            assert_decode_close(label, &c_dec, &g_dec, 5e-4)?;
        }
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn deepseek_v4_tiny_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        eprintln!("SKIP deepseek_v4_tiny_vulkan_paged_matches_cpu: no Vulkan device");
        return Ok(());
    }
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = build_tiny_deepseek_v4(SPARSE_TOPK)?;
    let cpu = load_hf_cpu(dir.path(), true).await?;
    let vk = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;

    for prompt in [make_prompt(134, 7, 3), make_prompt(127, 11, 5)] {
        let c_lp = prompt_logprobs(&cpu, &prompt).await?;
        let c_dec = greedy_decode(&cpu, &prompt, 5).await?;
        let v_lp = prompt_logprobs(&vk, &prompt).await?;
        let v_dec = greedy_decode(&vk, &prompt, 5).await?;
        assert_logprobs_close("Vulkan prefill", &c_lp, &v_lp, VULKAN_LOGPROB_TOL)?;
        assert_decode_close("Vulkan decode", &c_dec, &v_dec, VULKAN_LOGPROB_TOL)?;
    }
    Ok(())
}
