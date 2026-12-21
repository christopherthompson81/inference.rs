//! Tiny random-weight GLM-5.3-Flash (`Glm5Next`) end-to-end tests:
//! hybrid KDA (low-rank gate, `gate_lower_bound = -5.0`) + nope-MLA with k-pool DSA compression,
//! mHC residual streams with unweighted mean head, clamped-SwiGLU MoE, official `transformers`
//! F32 parity, HF-to-`glm5-next` GGUF round-trip, NextN/MTP with KDA replay rollback, CUDA paged,
//! and Vulkan paged.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

#[cfg(any(not(feature = "metal"), feature = "cuda", feature = "vulkan"))]
use inference::PagedAttentionMetaBuilder;
use inference::{
    GgufModelBuilder, Model, ModelDType, PromptInput, PromptLogitsRequest, TextModelBuilder,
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
const CONVERTED_GGUF: &str = "glm5_next_tiny.gguf";

const VOCAB: usize = 266;
const HIDDEN: usize = 64;
const INTERMEDIATE: usize = 64;
const MOE_INTERMEDIATE: usize = 32;
const LAYERS: usize = 4;
const DSA_LAYER: usize = 3;
const HEADS: usize = 2;
const KDA_HEADS: usize = 2;
const KDA_HEAD_DIM: usize = 64;
const KDA_WIDTH: usize = KDA_HEADS * KDA_HEAD_DIM;
const CONV: usize = 4;
const GATE_LOWER_BOUND: f64 = -5.0;
const Q_LORA: usize = 32;
const KV_LORA: usize = 16;
const QK_NOPE: usize = 16;
const QK_ROPE: usize = 0;
const V_HEAD: usize = 16;
const INDEX_HEADS: usize = 2;
const INDEX_HEAD_DIM: usize = 8;
const INDEX_TOPK: usize = 8;
const INDEX_KPOOL: usize = 4;
const HC_MULT: usize = 4;
const HC_SINKHORN_ITERS: usize = 20;
const HC_EPS: f64 = 1e-6;
const EXPERTS: usize = 4;
const SHARED_EXPERTS: usize = 1;
const TOP_K_EXPERTS: usize = 2;
const FIRST_K_DENSE: usize = 1;
const SWIGLU_LIMIT: f64 = 10.0;
const MAX_POS: usize = 64;

const WEIGHT_STD: f32 = 0.08;
const WEIGHT_SEED: u64 = 0x6153_F1A5;
// Default CPU KV cache is f16; INFERENCE_RS_CPU_KV_F32=1 achieves ~3.4e-6.
const PARITY_TOL: f32 = 5e-4;
const LOGPROB_TOL: f32 = 5e-3;
#[cfg(any(not(feature = "metal"), feature = "cuda", feature = "vulkan"))]
const F16_KV_TOL: f32 = 5e-3;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;
#[cfg(any(not(feature = "metal"), feature = "cuda", feature = "vulkan"))]
const MTP_N_PREDICT: usize = 2;

// 15 tokens crosses sparse_threshold = index_topk + index_kpool - 1 = 11 with a 3-token tail.
const SPARSE_PROMPT: [u32; 15] = [11, 57, 203, 4, 98, 140, 33, 77, 19, 64, 222, 5, 180, 91, 42];
const CROSSING_PROMPT: [u32; 6] = [11, 57, 203, 4, 98, 140];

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

fn insert_hc(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    p: &str,
    kind: &str,
) -> anyhow::Result<()> {
    let mix_dim = (2 + HC_MULT) * HC_MULT;
    weights.insert(
        format!("{p}.hc_{kind}_fn"),
        rand_tensor(rng, &[mix_dim, HC_MULT * HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{p}.hc_{kind}_base"),
        rand_tensor(rng, &[mix_dim], 0.1)?,
    );
    weights.insert(format!("{p}.hc_{kind}_scale"), rand_tensor(rng, &[3], 0.1)?);
    Ok(())
}

fn insert_mla(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    p: &str,
    with_kpool_indexer: bool,
) -> anyhow::Result<()> {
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
    if with_kpool_indexer {
        let idx = format!("{p}.self_attn.indexer");
        weights.insert(
            format!("{idx}.wq_b.weight"),
            rand_tensor(rng, &[INDEX_HEADS * INDEX_HEAD_DIM, Q_LORA], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{idx}.wk.weight"),
            rand_tensor(rng, &[INDEX_HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{idx}.k_norm.weight"),
            near_one(rng, &[INDEX_HEAD_DIM])?,
        );
        weights.insert(
            format!("{idx}.k_norm.bias"),
            rand_tensor(rng, &[INDEX_HEAD_DIM], 0.05)?,
        );
        weights.insert(
            format!("{idx}.weights_proj.weight"),
            rand_tensor(rng, &[INDEX_HEADS, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{idx}.index_kpool_compress_gate"),
            rand_tensor(rng, &[INDEX_HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{idx}.index_kpool_compress_ape"),
            rand_tensor(rng, &[INDEX_KPOOL, INDEX_HEAD_DIM], 0.2)?,
        );
    }
    Ok(())
}

fn insert_moe(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    p: &str,
) -> anyhow::Result<()> {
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
    Ok(())
}

fn build_tiny_glm5_next(with_mtp: bool) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let mut text_config = serde_json::json!({
        "model_type": "glm5_next_text",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "n_shared_experts": SHARED_EXPERTS,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": TOP_K_EXPERTS,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "first_k_dense_replace": FIRST_K_DENSE,
        "swiglu_limit": SWIGLU_LIMIT,
        "hidden_act": "silu",
        "max_position_embeddings": MAX_POS,
        "rms_norm_eps": 1e-5,
        "attention_bias": false,
    });
    let text_extra = serde_json::json!({
        "mla_use_nope": true,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
        "index_n_heads": INDEX_HEADS,
        "index_head_dim": INDEX_HEAD_DIM,
        "index_topk": INDEX_TOPK,
        "index_kpool": INDEX_KPOOL,
        "index_kpool_always_select_tail": true,
        "indexer_types": vec!["full"; LAYERS],
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "deepseek_sparse_attention"
        ],
        "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
        "hc_mult": HC_MULT,
        "hc_sinkhorn_iters": HC_SINKHORN_ITERS,
        "hc_eps": HC_EPS,
        "linear_attn_config": {
            "num_heads": KDA_HEADS,
            "head_dim": KDA_HEAD_DIM,
            "short_conv_kernel_size": CONV,
            "gate_lower_bound": GATE_LOWER_BOUND,
            "full_attn_layers": [DSA_LAYER]
        }
    });
    if let (Some(dst), Some(src)) = (text_config.as_object_mut(), text_extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    if with_mtp {
        text_config["num_nextn_predict_layers"] = serde_json::json!(1);
    }
    let config = serde_json::json!({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "tie_word_embeddings": false,
        "text_config": text_config,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;

    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED);
    let mut weights = HashMap::from([
        (
            "model.language_model.embed_tokens.weight".to_string(),
            rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        ),
        (
            "model.language_model.norm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        (
            "lm_head.weight".to_string(),
            rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        ),
    ]);

    for l in 0..LAYERS {
        let p = format!("model.language_model.layers.{l}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        insert_hc(rng, &mut weights, &p, "attn")?;
        insert_hc(rng, &mut weights, &p, "ffn")?;

        if l == DSA_LAYER {
            insert_mla(rng, &mut weights, &p, true)?;
        } else {
            let a = format!("{p}.self_attn");
            for name in ["q_proj", "k_proj", "v_proj"] {
                weights.insert(
                    format!("{a}.{name}.weight"),
                    rand_tensor(rng, &[KDA_WIDTH, HIDDEN], WEIGHT_STD)?,
                );
            }
            for name in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                weights.insert(
                    format!("{a}.{name}.weight"),
                    rand_tensor(rng, &[KDA_WIDTH, 1, CONV], WEIGHT_STD)?,
                );
            }
            for name in ["f_a_proj", "g_a_proj"] {
                weights.insert(
                    format!("{a}.{name}.weight"),
                    rand_tensor(rng, &[KDA_HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
            }
            for name in ["f_b_proj", "g_b_proj"] {
                weights.insert(
                    format!("{a}.{name}.weight"),
                    rand_tensor(rng, &[KDA_WIDTH, KDA_HEAD_DIM], WEIGHT_STD)?,
                );
            }
            weights.insert(
                format!("{a}.b_proj.weight"),
                rand_tensor(rng, &[KDA_HEADS, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(format!("{a}.dt_bias"), rand_tensor(rng, &[KDA_WIDTH], 0.2)?);
            weights.insert(format!("{a}.A_log"), rand_tensor(rng, &[KDA_HEADS], 0.3)?);
            weights.insert(
                format!("{a}.o_norm.weight"),
                near_one(rng, &[KDA_HEAD_DIM])?,
            );
            weights.insert(
                format!("{a}.o_proj.weight"),
                rand_tensor(rng, &[HIDDEN, KDA_WIDTH], WEIGHT_STD)?,
            );
        }

        if l < FIRST_K_DENSE {
            for (name, shape) in [
                ("gate_proj", [INTERMEDIATE, HIDDEN]),
                ("up_proj", [INTERMEDIATE, HIDDEN]),
                ("down_proj", [HIDDEN, INTERMEDIATE]),
            ] {
                weights.insert(
                    format!("{p}.mlp.{name}.weight"),
                    rand_tensor(rng, &shape, WEIGHT_STD)?,
                );
            }
        } else {
            insert_moe(rng, &mut weights, &p)?;
        }
    }

    if with_mtp {
        let p = format!("model.language_model.layers.{LAYERS}");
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
        insert_mla(rng, &mut weights, &p, false)?;
        insert_moe(rng, &mut weights, &p)?;
    }

    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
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

#[cfg(any(not(feature = "metal"), feature = "cuda", feature = "vulkan"))]
fn total_drafts(model: &Model) -> anyhow::Result<usize> {
    Ok(model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum())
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

fn python_reference_logits(
    dir: &Path,
    prompt: &[u32],
) -> anyhow::Result<(Vec<Vec<f32>>, Vec<f32>)> {
    let script = r#"
import json, sys, torch
from safetensors.torch import load_file
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel

ckpt_dir = sys.argv[1]
prompt = json.loads(sys.argv[2])
cfg_json = json.load(open(f"{ckpt_dir}/config.json"))["text_config"]
cfg_json["layer_types"] = [
    "indexed_attention" if t != "linear_attention" else t
    for t in cfg_json["layer_types"]
]
cfg_json["_attn_implementation"] = "eager"
cfg_json["pad_token_id"] = None
cfg = Glm5NextTextConfig(**cfg_json)
model = Glm5NextTextModel(cfg).float().eval()

raw = load_file(f"{ckpt_dir}/model.safetensors")
mapped = {}
num_layers = cfg.num_hidden_layers
for k, v in raw.items():
    if k == "lm_head.weight":
        continue
    if k.startswith("model.language_model.layers."):
        rest = k[len("model.language_model.layers."):]
        lid_str, suffix = rest.split(".", 1)
        if int(lid_str) >= num_layers:
            continue
        if suffix in ("self_attn.q_conv1d.weight", "self_attn.k_conv1d.weight", "self_attn.v_conv1d.weight"):
            continue
        if suffix.startswith("hc_attn_"):
            suffix = "attn_hc." + suffix[len("hc_attn_"):]
        elif suffix.startswith("hc_ffn_"):
            suffix = "ffn_hc." + suffix[len("hc_ffn_"):]
        elif suffix in ("self_attn.f_a_proj.weight", "self_attn.f_b_proj.weight", "self_attn.dt_bias", "self_attn.A_log"):
            suffix = "self_attn.forget_gate." + suffix[len("self_attn."):]
        mapped[f"layers.{lid_str}.{suffix}"] = v.float()
    elif k.startswith("model.language_model."):
        mapped[k[len("model.language_model."):]] = v.float()

for l in range(num_layers):
    q_key = f"model.language_model.layers.{l}.self_attn.q_conv1d.weight"
    if q_key in raw:
        conv = torch.cat([
            raw[q_key],
            raw[f"model.language_model.layers.{l}.self_attn.k_conv1d.weight"],
            raw[f"model.language_model.layers.{l}.self_attn.v_conv1d.weight"],
        ], dim=0).float()
        mapped[f"layers.{l}.self_attn.conv1d.weight"] = conv

missing, unexpected = model.load_state_dict(mapped, strict=True)
assert not missing and not unexpected, (missing, unexpected)

lm_head = raw["lm_head.weight"].float()
ids = torch.tensor([prompt], dtype=torch.long)
with torch.no_grad():
    out = model(input_ids=ids, use_cache=True)
    prefill_logits = (out.last_hidden_state @ lm_head.t())[0]
    next_tok = int(prefill_logits[-1].argmax().item())
    next_out = model(
        input_ids=torch.tensor([[next_tok]], dtype=torch.long),
        past_key_values=out.past_key_values,
        use_cache=True,
    )
    decode_logits = (next_out.last_hidden_state @ lm_head.t())[0, 0]

print(json.dumps({
    "prefill": prefill_logits.tolist(),
    "decode": decode_logits.tolist(),
    "next_tok": next_tok,
}))
"#;
    let output = Command::new("python3")
        .args([
            "-c",
            script,
            &dir.to_string_lossy(),
            &serde_json::to_string(prompt)?,
        ])
        .output()?;
    anyhow::ensure!(
        output.status.success(),
        "python reference failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    let prefill = serde_json::from_value(parsed["prefill"].clone())?;
    let decode = serde_json::from_value(parsed["decode"].clone())?;
    Ok((prefill, decode))
}

#[tokio::test]
async fn glm5_next_tiny_matches_official_transformers_f32() -> anyhow::Result<()> {
    let dir = build_tiny_glm5_next(false)?;
    let (py_prefill, py_decode) = python_reference_logits(dir.path(), &SPARSE_PROMPT)?;

    let model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let req = PromptLogitsRequest {
        reference: None,
        record_from: None,
        decode_from: None,
        model: None,
        prompt: PromptInput::Tokens(SPARSE_PROMPT.to_vec()),
        output: inference::LogitsOutput::Logits,
        audio: Vec::new(),
    };
    let res = model.prompt_logits(req).await?;
    let logits = res
        .logits
        .ok_or_else(|| anyhow::anyhow!("missing raw logits in response"))?;
    anyhow::ensure!(
        logits.len() == py_prefill.len() * VOCAB,
        "prefill len mismatch: {} vs {}",
        logits.len(),
        py_prefill.len() * VOCAB
    );
    let mut max_diff = 0.0f32;
    for (pos, py_row) in py_prefill.iter().enumerate() {
        let rs_row = &logits[pos * VOCAB..(pos + 1) * VOCAB];
        for (v, (&r, &p)) in rs_row.iter().zip(py_row).enumerate() {
            let d = (r - p).abs();
            if d > max_diff {
                max_diff = d;
            }
            anyhow::ensure!(
                d < PARITY_TOL,
                "prefill pos={pos} vocab={v}: rust={r} py={p} diff={d} (tol {PARITY_TOL})"
            );
        }
    }

    let next_tok = py_prefill[py_prefill.len() - 1]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap();
    let mut ext = SPARSE_PROMPT.to_vec();
    ext.push(next_tok);
    let ext_req = PromptLogitsRequest {
        reference: None,
        record_from: None,
        decode_from: None,
        model: None,
        prompt: PromptInput::Tokens(ext),
        output: inference::LogitsOutput::Logits,
        audio: Vec::new(),
    };
    let ext_res = model.prompt_logits(ext_req).await?;
    let ext_logits = ext_res
        .logits
        .ok_or_else(|| anyhow::anyhow!("missing decode raw logits"))?;
    let last_row = &ext_logits[SPARSE_PROMPT.len() * VOCAB..(SPARSE_PROMPT.len() + 1) * VOCAB];
    for (v, (&r, &p)) in last_row.iter().zip(&py_decode).enumerate() {
        let d = (r - p).abs();
        if d > max_diff {
            max_diff = d;
        }
        anyhow::ensure!(
            d < PARITY_TOL,
            "decode vocab={v}: rust={r} py={p} diff={d} (tol {PARITY_TOL})"
        );
    }
    eprintln!("glm5_next_tiny F32 parity max_diff={max_diff:.3e}");
    Ok(())
}

#[tokio::test]
async fn glm5_next_tiny_cpu_sparse_and_gguf_roundtrip() -> anyhow::Result<()> {
    let dir = build_tiny_glm5_next(false)?;
    let gguf_dir = convert_to_gguf(dir.path()).await?;

    let non_paged = TextModelBuilder::new(dir.path().to_string_lossy())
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

    let hf_lp = prompt_logprobs(&non_paged, &SPARSE_PROMPT).await?;
    let gguf_lp = prompt_logprobs(&gguf, &SPARSE_PROMPT).await?;
    assert_logprobs_close("cpu gguf sparse prefill", &hf_lp, &gguf_lp, LOGPROB_TOL)?;

    let hf_dec = greedy_decode(&non_paged, &CROSSING_PROMPT, 8).await?;
    let gguf_dec = greedy_decode(&gguf, &CROSSING_PROMPT, 8).await?;
    assert_decode_close("cpu gguf crossing decode", &hf_dec, &gguf_dec, LOGPROB_TOL)?;
    Ok(())
}

// GPU builds disable CPU PagedAttention, which MTP requires.
#[cfg(not(any(all(feature = "cuda", target_family = "unix"), feature = "metal")))]
#[tokio::test]
async fn glm5_next_tiny_mtp_cpu_hf_and_gguf() -> anyhow::Result<()> {
    let dir = build_tiny_glm5_next(true)?;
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
    let plain_dec = greedy_decode(&hf_plain, &CROSSING_PROMPT, 8).await?;
    let mtp_dec = greedy_decode(&hf_mtp, &CROSSING_PROMPT, 8).await?;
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
    let gguf_plain_dec = greedy_decode(&gguf_plain, &CROSSING_PROMPT, 8).await?;
    let gguf_mtp_dec = greedy_decode(&gguf_mtp, &CROSSING_PROMPT, 8).await?;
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
async fn glm5_next_tiny_cuda_paged_and_mtp_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm5_next(true)?;
    let gguf_dir = convert_to_gguf(dir.path()).await?;

    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let cuda_plain = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let cuda_mtp = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;

    let cpu_lp = prompt_logprobs(&cpu, &SPARSE_PROMPT).await?;
    let cuda_lp = prompt_logprobs(&cuda_plain, &SPARSE_PROMPT).await?;
    assert_logprobs_close("cuda paged sparse prefill", &cpu_lp, &cuda_lp, F16_KV_TOL)?;

    let cpu_dec = greedy_decode(&cpu, &CROSSING_PROMPT, 8).await?;
    let cuda_dec = greedy_decode(&cuda_plain, &CROSSING_PROMPT, 8).await?;
    let cuda_mtp_dec = greedy_decode(&cuda_mtp, &CROSSING_PROMPT, 8).await?;
    anyhow::ensure!(
        total_drafts(&cuda_mtp)? > 0,
        "CUDA HF MTP head never drafted"
    );
    assert_decode_close("cuda paged vs cpu", &cpu_dec, &cuda_dec, F16_KV_TOL)?;
    assert_decode_close("cuda mtp vs target", &cuda_dec, &cuda_mtp_dec, F16_KV_TOL)?;

    let gguf_mtp = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![CONVERTED_GGUF])
        .with_tok_model_id(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let gguf_mtp_dec = greedy_decode(&gguf_mtp, &CROSSING_PROMPT, 8).await?;
    anyhow::ensure!(
        total_drafts(&gguf_mtp)? > 0,
        "CUDA GGUF MTP head never drafted"
    );
    assert_decode_close("cuda gguf mtp vs cpu", &cpu_dec, &gguf_mtp_dec, F16_KV_TOL)?;
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn glm5_next_tiny_vulkan_paged_and_mtp_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm5_next(true)?;
    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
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

    let cpu_lp = prompt_logprobs(&cpu, &SPARSE_PROMPT).await?;
    let vk_lp = prompt_logprobs(&vk_plain, &SPARSE_PROMPT).await?;
    assert_logprobs_close(
        "vulkan paged sparse prefill",
        &cpu_lp,
        &vk_lp,
        VULKAN_LOGPROB_TOL,
    )?;

    let cpu_dec = greedy_decode(&cpu, &CROSSING_PROMPT, 8).await?;
    let vk_dec = greedy_decode(&vk_plain, &CROSSING_PROMPT, 8).await?;
    let vk_mtp_dec = greedy_decode(&vk_mtp, &CROSSING_PROMPT, 8).await?;
    anyhow::ensure!(
        total_drafts(&vk_mtp)? > 0,
        "Vulkan HF MTP head never drafted"
    );
    assert_decode_close("vulkan paged vs cpu", &cpu_dec, &vk_dec, VULKAN_LOGPROB_TOL)?;
    assert_decode_close(
        "vulkan mtp vs target",
        &vk_dec,
        &vk_mtp_dec,
        VULKAN_LOGPROB_TOL,
    )?;
    Ok(())
}
