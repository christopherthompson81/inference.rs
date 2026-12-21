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

fn build_tiny_deepseek_v4_with_mtp(index_topk: usize) -> anyhow::Result<tempfile::TempDir> {
    let dir = build_tiny_deepseek_v4(index_topk)?;
    let cfg_path = dir.path().join("config.json");
    let mut cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
    cfg["num_nextn_predict_layers"] = serde_json::json!(1);
    std::fs::write(&cfg_path, cfg.to_string())?;

    let mut weights =
        inference_tensor::safetensors::load(dir.path().join("model.safetensors"), &Device::Cpu)?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 0xA5A5_5A5A);
    let hc_dim = HC_MULT * HIDDEN;
    let hc_mix = (2 + HC_MULT) * HC_MULT;
    let in_per_group = HEADS * HEAD_DIM / O_GROUPS;

    let p = "mtp.0";
    weights.insert(format!("{p}.enorm.weight"), near_one(rng, &[HIDDEN])?);
    weights.insert(format!("{p}.hnorm.weight"), near_one(rng, &[HIDDEN])?);
    weights.insert(
        format!("{p}.e_proj.weight"),
        rand_tensor(rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{p}.h_proj.weight"),
        rand_tensor(rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(format!("{p}.attn_norm.weight"), near_one(rng, &[HIDDEN])?);
    weights.insert(format!("{p}.ffn_norm.weight"), near_one(rng, &[HIDDEN])?);
    for hn in ["hc_attn", "hc_ffn"] {
        weights.insert(
            format!("{p}.{hn}_fn"),
            rand_tensor(rng, &[hc_mix, hc_dim], WEIGHT_STD)?,
        );
        weights.insert(format!("{p}.{hn}_base"), rand_tensor(rng, &[hc_mix], 0.2)?);
        weights.insert(
            format!("{p}.{hn}_scale"),
            (rand_tensor(rng, &[3], 0.2)? + 0.5)?,
        );
    }
    let a = format!("{p}.attn");
    weights.insert(
        format!("{a}.wq_a.weight"),
        rand_tensor(rng, &[Q_LORA, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(format!("{a}.q_norm.weight"), near_one(rng, &[Q_LORA])?);
    weights.insert(
        format!("{a}.wq_b.weight"),
        rand_tensor(rng, &[HEADS * HEAD_DIM, Q_LORA], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{a}.wkv.weight"),
        rand_tensor(rng, &[HEAD_DIM, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(format!("{a}.kv_norm.weight"), near_one(rng, &[HEAD_DIM])?);
    weights.insert(
        format!("{a}.wo_a.weight"),
        rand_tensor(rng, &[O_GROUPS * O_LORA, in_per_group], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{a}.wo_b.weight"),
        rand_tensor(rng, &[HIDDEN, O_GROUPS * O_LORA], WEIGHT_STD)?,
    );
    weights.insert(format!("{a}.attn_sink"), rand_tensor(rng, &[HEADS], 0.2)?);

    let m = format!("{p}.ffn");
    weights.insert(
        format!("{m}.gate.weight"),
        rand_tensor(rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(format!("{m}.gate.bias"), rand_tensor(rng, &[EXPERTS], 0.3)?);
    for e in 0..EXPERTS {
        weights.insert(
            format!("{m}.experts.{e}.w1.weight"),
            rand_tensor(rng, &[MOE_INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{m}.experts.{e}.w3.weight"),
            rand_tensor(rng, &[MOE_INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{m}.experts.{e}.w2.weight"),
            rand_tensor(rng, &[HIDDEN, MOE_INTERMEDIATE], WEIGHT_STD)?,
        );
    }
    weights.insert(
        format!("{m}.shared_experts.w1.weight"),
        rand_tensor(
            rng,
            &[MOE_INTERMEDIATE * SHARED_EXPERTS, HIDDEN],
            WEIGHT_STD,
        )?,
    );
    weights.insert(
        format!("{m}.shared_experts.w3.weight"),
        rand_tensor(
            rng,
            &[MOE_INTERMEDIATE * SHARED_EXPERTS, HIDDEN],
            WEIGHT_STD,
        )?,
    );
    weights.insert(
        format!("{m}.shared_experts.w2.weight"),
        rand_tensor(
            rng,
            &[HIDDEN, MOE_INTERMEDIATE * SHARED_EXPERTS],
            WEIGHT_STD,
        )?,
    );

    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

#[cfg(not(any(feature = "cuda", feature = "metal", feature = "vulkan")))]
#[tokio::test]
async fn deepseek_v4_tiny_mtp_hf_and_gguf_match_non_mtp() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let hf_dir = build_tiny_deepseek_v4_with_mtp(SPARSE_TOPK)?;
    let gguf_dir = tempfile::tempdir()?;
    convert_to_gguf(hf_dir.path(), gguf_dir.path())?;

    let non_mtp = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let hf_mtp = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(2))
        .build()
        .await?;
    let gguf_mtp = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tok_model_id(hf_dir.path().to_string_lossy())
    .with_dtype(ModelDType::F32)
    .with_force_cpu()
    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
    .with_builtin_mtp(Some(2))
    .build()
    .await?;

    // Prompt length 125 + 10 decoded tokens crosses both HCA(128) and CSA(4) boundaries.
    let prompt = make_prompt(125, 7, 3);
    let base = greedy_decode(&non_mtp, &prompt, 10).await?;
    let hf_out = greedy_decode(&hf_mtp, &prompt, 10).await?;
    let gguf_out = greedy_decode(&gguf_mtp, &prompt, 10).await?;

    assert_decode_close("HF MTP vs non-MTP", &base, &hf_out, 1e-4)?;
    assert_decode_close("GGUF MTP vs non-MTP", &base, &gguf_out, 1e-4)?;
    Ok(())
}

#[test]
fn deepseek_v4_verify_rollback_matches_clean_prefix() -> anyhow::Result<()> {
    use inference_models_deepseek::deepseek_v4::{DeepseekV4, DeepseekV4Config};
    use inference_nn::{
        attention::FlashParams,
        device_map::DummyDeviceMapper,
        model::{ModelForwardContext, NormalLoadingMetadata, NormalModel},
        paged_attention::AttentionImplementation,
        speculative::{SpeculativeCommitRow, SpeculativeConfig, SpeculativeTargetMixin},
        utils::varbuilder_utils::from_mmaped_safetensors,
    };
    use std::sync::Arc;

    let hf_dir = build_tiny_deepseek_v4_with_mtp(SPARSE_TOPK)?;
    let cfg_str = std::fs::read_to_string(hf_dir.path().join("config.json"))?;
    let mut cfg = DeepseekV4Config::from_json(&cfg_str)?;
    cfg.mtp = true;

    let load_model = || -> anyhow::Result<DeepseekV4> {
        let vb = from_mmaped_safetensors(
            vec![hf_dir.path().join("model.safetensors")],
            Some(inference_tensor::DType::F32),
            &Device::Cpu,
            Vec::new(),
            true,
            None,
            |_| true,
            Arc::new(|_| inference_nn::utils::varbuilder_utils::DeviceForLoadTensor::Base),
        )?;
        let meta = NormalLoadingMetadata {
            mapper: Box::new(DummyDeviceMapper {
                nm_device: Device::Cpu,
            }),
            loading_isq: false,
            real_device: Device::Cpu,
            multi_progress: Arc::new(indicatif::MultiProgress::new()),
            matformer_slicing_config: None,
            rope_pairing: None,
            paged_kv: None,
        };
        Ok(DeepseekV4::new(
            &cfg,
            vb,
            meta,
            AttentionImplementation::Eager,
        )?)
    };

    let mut verify_model = load_model()?;
    let clean_model = load_model()?;
    verify_model.attach_speculative(SpeculativeConfig::Mtp(
        inference_nn::speculative::MtpConfig::builtin(Some(2)),
    ))?;

    let prompt = make_prompt(126, 7, 3);
    let flash = FlashParams::empty(false);
    let run_step = |model: &DeepseekV4, toks: &[u32], offset: usize| -> anyhow::Result<Tensor> {
        let ids = Tensor::from_vec(toks.to_vec(), (1, toks.len()), &Device::Cpu)?;
        let offsets = [offset];
        let ctx_lens = [(0usize, toks.len())];
        let pos_ids: Vec<usize> = (offset..offset + toks.len()).collect();
        let mut ctx = ModelForwardContext::new(&offsets, &ctx_lens, &pos_ids, None, &flash);
        Ok(model.forward(&ids, &mut ctx)?)
    };

    // Prefill 126 tokens on both models.
    run_step(&verify_model, &prompt, 0)?;
    run_step(&clean_model, &prompt, 0)?;

    // Feed 4 verify tokens (crossing HCA 128 and CSA 128), then roll back to keep_rows = 2.
    let verify_toks = [10u32, 11, 12, 13];
    run_step(&verify_model, &verify_toks, 126)?;
    verify_model.speculative_commit(&[SpeculativeCommitRow {
        seq_id: 0,
        batch_idx: 0,
        keep_rows: 2,
        accepted_all: false,
        terminal: false,
    }])?;

    // Clean model receives only the 2 accepted tokens.
    run_step(&clean_model, &verify_toks[..2], 126)?;

    // Compare compressor states across HCA (layer 1) and CSA (layers 2, 3).
    let mut vc = verify_model.cache().hybrid();
    let mut cc = clean_model.cache().hybrid();
    let vp = vc.dsv4_compressor_mut().expect("dsv4 pool");
    let cp = cc.dsv4_compressor_mut().expect("dsv4 pool");
    let check_opt = |label: &str, a: &Option<Tensor>, b: &Option<Tensor>| -> anyhow::Result<()> {
        match (a, b) {
            (None, None) => Ok(()),
            (Some(ta), Some(tb)) => {
                let va = ta.flatten_all()?.to_vec1::<f32>()?;
                let vb = tb.flatten_all()?.to_vec1::<f32>()?;
                let d = max_abs_diff(&va, &vb);
                anyhow::ensure!(d < 1e-6, "{label}: diff {d}");
                Ok(())
            }
            _ => anyhow::bail!("{label}: presence mismatch"),
        }
    };
    for layer in [1usize, 2, 3] {
        match (vp.layer_state_mut(0, layer)?, cp.layer_state_mut(0, layer)?) {
            (
                inference_nn::kv_cache::Dsv4LayerState::Hca(sa),
                inference_nn::kv_cache::Dsv4LayerState::Hca(sb),
            ) => {
                assert_eq!(sa.entry_count, sb.entry_count);
                check_opt("hca buffer_kv", &sa.buffer_kv, &sb.buffer_kv)?;
                check_opt("hca compressed_kv", &sa.compressed_kv, &sb.compressed_kv)?;
            }
            (
                inference_nn::kv_cache::Dsv4LayerState::Csa {
                    main: ma,
                    indexer: ia,
                },
                inference_nn::kv_cache::Dsv4LayerState::Csa {
                    main: mb,
                    indexer: ib,
                },
            ) => {
                assert_eq!(ma.base.entry_count, mb.base.entry_count);
                assert_eq!(ia.base.entry_count, ib.base.entry_count);
                check_opt("csa main buf", &ma.base.buffer_kv, &mb.base.buffer_kv)?;
                check_opt(
                    "csa main comp",
                    &ma.base.compressed_kv,
                    &mb.base.compressed_kv,
                )?;
                check_opt("csa main overlap", &ma.overlap_kv, &mb.overlap_kv)?;
                check_opt(
                    "csa idx comp",
                    &ia.base.compressed_kv,
                    &ib.base.compressed_kv,
                )?;
                check_opt("csa idx overlap", &ia.overlap_kv, &ib.overlap_kv)?;
            }
            _ => anyhow::bail!("layer {layer} state kind mismatch"),
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn deepseek_v4_tiny_mtp_cuda_paged_matches_non_mtp() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("SKIP deepseek_v4_tiny_mtp_cuda_paged_matches_non_mtp: no CUDA device");
        return Ok(());
    }
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let hf_dir = build_tiny_deepseek_v4_with_mtp(SPARSE_TOPK)?;
    let gguf_dir = tempfile::tempdir()?;
    convert_to_gguf(hf_dir.path(), gguf_dir.path())?;
    let base_model = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let mtp_model = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(2))
        .build()
        .await?;
    let gguf_mtp = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tok_model_id(hf_dir.path().to_string_lossy())
    .with_dtype(ModelDType::F32)
    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
    .with_builtin_mtp(Some(2))
    .build()
    .await?;
    let prompt = make_prompt(125, 7, 3);
    let base = greedy_decode(&base_model, &prompt, 10).await?;
    let mtp = greedy_decode(&mtp_model, &prompt, 10).await?;
    let gguf = greedy_decode(&gguf_mtp, &prompt, 10).await?;
    assert_decode_close("CUDA HF MTP vs non-MTP", &base, &mtp, 5e-4)?;
    assert_decode_close("CUDA GGUF MTP vs non-MTP", &base, &gguf, 5e-4)?;
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn deepseek_v4_tiny_mtp_vulkan_paged_matches_non_mtp() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        eprintln!("SKIP deepseek_v4_tiny_mtp_vulkan_paged_matches_non_mtp: no Vulkan device");
        return Ok(());
    }
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let hf_dir = build_tiny_deepseek_v4_with_mtp(SPARSE_TOPK)?;
    let gguf_dir = tempfile::tempdir()?;
    convert_to_gguf(hf_dir.path(), gguf_dir.path())?;
    let base_model = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let mtp_model = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(2))
        .build()
        .await?;
    let gguf_mtp = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tok_model_id(hf_dir.path().to_string_lossy())
    .with_dtype(ModelDType::F32)
    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
    .with_builtin_mtp(Some(2))
    .build()
    .await?;
    let prompt = make_prompt(125, 7, 3);
    let base = greedy_decode(&base_model, &prompt, 10).await?;
    let mtp = greedy_decode(&mtp_model, &prompt, 10).await?;
    let gguf = greedy_decode(&gguf_mtp, &prompt, 10).await?;
    assert_decode_close("Vulkan MTP vs non-MTP", &base, &mtp, VULKAN_LOGPROB_TOL)?;
    assert_decode_close(
        "Vulkan GGUF MTP vs non-MTP",
        &base,
        &gguf,
        VULKAN_LOGPROB_TOL,
    )?;
    Ok(())
}
