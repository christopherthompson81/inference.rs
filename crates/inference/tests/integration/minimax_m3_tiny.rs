//! Tiny synthetic tests for MiniMax-M3 text backbone (`MiniMaxM3SparseForCausalLM`,
//! `MiniMaxM3VLForCausalLM`): Gemma-style per-head QK RMSNorm, partial RoPE, SwiGLU-OAI,
//! block-sparse lightning indexer attention (prefill mask and decode gather), sigmoid
//! bias-routed Mixtral-named MoE with shared expert, native `minimax-m3` GGUF round-trip
//! without a base config JSON, official `transformers` F32 parity, CUDA paged, and Vulkan paged.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

use inference::{
    GgufModelBuilder, ModelDType, PagedAttentionMetaBuilder, PromptInput, PromptLogitsRequest,
    RequestBuilder, TextMessageRole, TextMessages, TextModelBuilder,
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
const CONVERTED_GGUF: &str = "converted.gguf";

const VOCAB: usize = 266;
const HIDDEN: usize = 64;
const DENSE_INTER: usize = 96;
const MOE_INTER: usize = 48;
const SHARED_INTER: usize = 48;
const LAYERS: usize = 4;
const MOE_LAYER_FREQ: [u8; LAYERS] = [0, 1, 1, 1];
const SPARSE_ATTENTION_FREQ: [u8; LAYERS] = [0, 1, 1, 1];
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const ROTARY_DIM: usize = 16;
const INDEX_HEADS: usize = 2;
const INDEX_DIM: usize = 32;
const BLOCK_SIZE: usize = 4;
const TOPK_BLOCKS: usize = 2;
const LOCAL_BLOCKS: usize = 1;
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const N_SHARED_EXPERTS: usize = 1;
const ROUTED_SCALING: f64 = 2.0;
const SWIGLU_ALPHA: f64 = 1.702;
const SWIGLU_LIMIT: f64 = 7.0;
const MAX_POS: usize = 512;
const RMS_EPS: f64 = 1e-6;
const ROPE_THETA: f64 = 5_000_000.0;

const WEIGHT_STD: f32 = 0.08;
const WEIGHT_SEED: u64 = 0x4d33_2026;
const MAX_LEN: usize = 4;
// 16 tokens span 4 indexer blocks (> TOPK_BLOCKS = 2) so block dropping fires on prefill and decode.
const PROMPT_IDS: [u32; 16] = [
    1, 11, 42, 57, 9, 101, 203, 4, 15, 77, 88, 120, 31, 65, 19, 145,
];
const PARITY_TOL: f32 = 2e-3;
const LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 1e-2;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;

type ReferenceOutput = (Vec<f32>, Vec<(u32, f32)>);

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
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|_| normal.sample(rng)).collect();
    Ok(Tensor::from_vec(data, shape, &Device::Cpu)?)
}

fn near_zero(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    rand_tensor(rng, shape, 0.05)
}

fn build_tiny_minimax_m3(seed: u64) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let config = serde_json::json!({
        "architectures": ["MiniMaxM3VLForCausalLM"],
        "model_type": "minimax_m3_vl_text",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": MOE_INTER,
        "dense_intermediate_size": DENSE_INTER,
        "shared_intermediate_size": SHARED_INTER,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "hidden_act": "swigluoai",
        "swiglu_alpha": SWIGLU_ALPHA,
        "swiglu_limit": SWIGLU_LIMIT,
        "max_position_embeddings": MAX_POS,
        "rms_norm_eps": RMS_EPS,
        "use_gemma_norm": true,
        "rope_theta": ROPE_THETA,
        "rotary_dim": ROTARY_DIM,
        "num_local_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "n_shared_experts": N_SHARED_EXPERTS,
        "routed_scaling_factor": ROUTED_SCALING,
        "moe_layer_freq": MOE_LAYER_FREQ,
        "sparse_attention_config": {
            "use_sparse_attention": true,
            "sparse_num_index_heads": INDEX_HEADS,
            "sparse_index_dim": INDEX_DIM,
            "sparse_block_size": BLOCK_SIZE,
            "sparse_topk_blocks": TOPK_BLOCKS,
            "sparse_local_block": LOCAL_BLOCKS,
            "sparse_init_block": 0,
            "sparse_attention_freq": SPARSE_ATTENTION_FREQ,
        },
        "tie_word_embeddings": false
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config)?,
    )?;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut weights: HashMap<String, Tensor> = HashMap::new();
    let q_width = HEADS * HEAD_DIM;
    let kv_width = KV_HEADS * HEAD_DIM;

    weights.insert(
        "language_model.model.embed_tokens.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        "language_model.model.norm.weight".into(),
        near_zero(&mut rng, &[HIDDEN])?,
    );
    weights.insert(
        "language_model.lm_head.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    for layer in 0..LAYERS {
        let p = format!("language_model.model.layers.{layer}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_zero(&mut rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_zero(&mut rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            rand_tensor(&mut rng, &[q_width, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            rand_tensor(&mut rng, &[kv_width, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            rand_tensor(&mut rng, &[kv_width, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, q_width], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.q_norm.weight"),
            near_zero(&mut rng, &[HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_norm.weight"),
            near_zero(&mut rng, &[HEAD_DIM])?,
        );

        if SPARSE_ATTENTION_FREQ[layer] != 0 {
            weights.insert(
                format!("{p}.self_attn.index_q_proj.weight"),
                rand_tensor(&mut rng, &[INDEX_HEADS * INDEX_DIM, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.self_attn.index_k_proj.weight"),
                rand_tensor(&mut rng, &[INDEX_DIM, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.self_attn.index_q_norm.weight"),
                near_zero(&mut rng, &[INDEX_DIM])?,
            );
            weights.insert(
                format!("{p}.self_attn.index_k_norm.weight"),
                near_zero(&mut rng, &[INDEX_DIM])?,
            );
        }

        if MOE_LAYER_FREQ[layer] == 0 {
            weights.insert(
                format!("{p}.mlp.gate_proj.weight"),
                rand_tensor(&mut rng, &[DENSE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.up_proj.weight"),
                rand_tensor(&mut rng, &[DENSE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.down_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, DENSE_INTER], WEIGHT_STD)?,
            );
        } else {
            weights.insert(
                format!("{p}.block_sparse_moe.gate.weight"),
                rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.block_sparse_moe.e_score_correction_bias"),
                rand_tensor(&mut rng, &[EXPERTS], 0.2)?,
            );
            for e in 0..EXPERTS {
                let ep = format!("{p}.block_sparse_moe.experts.{e}");
                weights.insert(
                    format!("{ep}.w1.weight"),
                    rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{ep}.w2.weight"),
                    rand_tensor(&mut rng, &[HIDDEN, MOE_INTER], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{ep}.w3.weight"),
                    rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                );
            }
            let sp = format!("{p}.block_sparse_moe.shared_experts");
            weights.insert(
                format!("{sp}.gate_proj.weight"),
                rand_tensor(&mut rng, &[SHARED_INTER, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{sp}.up_proj.weight"),
                rand_tensor(&mut rng, &[SHARED_INTER, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{sp}.down_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, SHARED_INTER], WEIGHT_STD)?,
            );
        }
    }
    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

fn export_minimax_m3_gguf(hf_dir: &Path) -> anyhow::Result<tempfile::TempDir> {
    let gguf_dir = tempfile::tempdir()?;
    let source = HfGgufSource::open(
        hf_dir,
        &ConvertOptions {
            outtype: Some(FloatType::F32),
            tokenizer_pre: Some("default".to_string()),
        },
    )?;
    requantize_source(
        &source,
        &gguf_dir.path().join(CONVERTED_GGUF),
        &float_plan(),
        |_, _, _| {},
    )?;
    Ok(gguf_dir)
}

fn python_reference(
    dir: &Path,
    prompt_ids: &[u32],
    decode_steps: usize,
) -> anyhow::Result<ReferenceOutput> {
    let script = r#"
import json, sys, torch
from safetensors.torch import load_file
from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import MiniMaxM3VLTextConfig
from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import MiniMaxM3VLForCausalLM

ckpt_dir = sys.argv[1]
decode_steps = int(sys.argv[2])
prompt_ids = json.loads(sys.stdin.read())
raw_cfg = json.load(open(f"{ckpt_dir}/config.json"))
cfg = MiniMaxM3VLTextConfig(
    vocab_size=raw_cfg["vocab_size"],
    hidden_size=raw_cfg["hidden_size"],
    intermediate_size=raw_cfg["intermediate_size"],
    dense_intermediate_size=raw_cfg["dense_intermediate_size"],
    shared_intermediate_size=raw_cfg["shared_intermediate_size"],
    num_hidden_layers=raw_cfg["num_hidden_layers"],
    num_attention_heads=raw_cfg["num_attention_heads"],
    num_key_value_heads=raw_cfg["num_key_value_heads"],
    head_dim=raw_cfg["head_dim"],
    max_position_embeddings=raw_cfg["max_position_embeddings"],
    rms_norm_eps=raw_cfg["rms_norm_eps"],
    num_local_experts=raw_cfg["num_local_experts"],
    num_experts_per_tok=raw_cfg["num_experts_per_tok"],
    routed_scaling_factor=raw_cfg["routed_scaling_factor"],
    rotary_dim=raw_cfg["rotary_dim"],
    swiglu_alpha=raw_cfg["swiglu_alpha"],
    swiglu_limit=raw_cfg["swiglu_limit"],
    tie_word_embeddings=raw_cfg["tie_word_embeddings"],
    moe_layer_freq=raw_cfg["moe_layer_freq"],
    sparse_attention_config=raw_cfg["sparse_attention_config"],
    rope_parameters={
        "rope_type": "default",
        "rope_theta": raw_cfg["rope_theta"],
        "partial_rotary_factor": raw_cfg["rotary_dim"] / raw_cfg["head_dim"],
    },
    _attn_implementation="eager",
)
model = MiniMaxM3VLForCausalLM(cfg).float().eval()

raw = load_file(f"{ckpt_dir}/model.safetensors")
mapped = {}
for k, v in raw.items():
    sk = k.removeprefix("language_model.")
    if ".block_sparse_moe.experts." in sk:
        continue
    if ".mlp.gate_proj.weight" in sk or ".mlp.up_proj.weight" in sk:
        continue
    if ".block_sparse_moe.shared_experts.gate_proj.weight" in sk or ".block_sparse_moe.shared_experts.up_proj.weight" in sk:
        continue
    if ".self_attn.index_" in sk:
        sk = sk.replace(".self_attn.index_", ".self_attn.indexer.")
    elif ".block_sparse_moe.gate.weight" in sk:
        sk = sk.replace(".block_sparse_moe.gate.weight", ".mlp.gate.weight")
    elif ".block_sparse_moe.e_score_correction_bias" in sk:
        sk = sk.replace(".block_sparse_moe.e_score_correction_bias", ".mlp.gate.e_score_correction_bias")
    elif ".block_sparse_moe.shared_experts.down_proj.weight" in sk:
        sk = sk.replace(".block_sparse_moe.shared_experts.", ".mlp.shared_experts.")
    mapped[sk] = v.float()

n_exp = raw_cfg["num_local_experts"]
moe_freq = raw_cfg["moe_layer_freq"]
for lid in range(raw_cfg["num_hidden_layers"]):
    p = f"language_model.model.layers.{lid}"
    dp = f"model.layers.{lid}"
    if moe_freq[lid] == 0:
        mapped[f"{dp}.mlp.gate_up_proj.weight"] = torch.cat([
            raw[f"{p}.mlp.gate_proj.weight"],
            raw[f"{p}.mlp.up_proj.weight"],
        ], dim=0).float()
    else:
        sp = f"{p}.block_sparse_moe.experts"
        mapped[f"{dp}.mlp.experts.gate_up_proj"] = torch.stack([
            torch.cat([raw[f"{sp}.{e}.w1.weight"], raw[f"{sp}.{e}.w3.weight"]], dim=0)
            for e in range(n_exp)
        ], dim=0).float()
        mapped[f"{dp}.mlp.experts.down_proj"] = torch.stack(
            [raw[f"{sp}.{e}.w2.weight"] for e in range(n_exp)], dim=0
        ).float()
        shp = f"{p}.block_sparse_moe.shared_experts"
        mapped[f"{dp}.mlp.shared_experts.gate_up_proj.weight"] = torch.cat([
            raw[f"{shp}.gate_proj.weight"],
            raw[f"{shp}.up_proj.weight"],
        ], dim=0).float()

missing, unexpected = model.load_state_dict(mapped, strict=True)
assert not missing and not unexpected, (missing, unexpected)

ids = torch.tensor([prompt_ids], dtype=torch.long)
with torch.no_grad():
    out = model(input_ids=ids, use_cache=True)
    logits = out.logits[0, -1].float()
    prefill_logits = logits.tolist()
    past = out.past_key_values
    trace = []
    cur_logits = logits
    for step in range(decode_steps):
        lp = torch.log_softmax(cur_logits, dim=-1)
        tok = int(cur_logits.argmax().item())
        trace.append([tok, float(lp[tok].item())])
        if step + 1 < decode_steps:
            nxt = torch.tensor([[tok]], dtype=torch.long)
            pos = torch.tensor([[len(prompt_ids) + step]], dtype=torch.long)
            out = model(input_ids=nxt, position_ids=pos, past_key_values=past, use_cache=True)
            past = out.past_key_values
            cur_logits = out.logits[0, -1].float()
print(json.dumps([prefill_logits, trace]))
"#;
    use std::io::Write;
    let mut child = Command::new("python3")
        .args([
            "-c",
            script,
            &dir.to_string_lossy(),
            &decode_steps.to_string(),
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()?;
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(serde_json::to_string(prompt_ids)?.as_bytes())?;
    let output = child.wait_with_output()?;
    anyhow::ensure!(
        output.status.success(),
        "python reference (minimax_m3) failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn chat_request(prompt: &str) -> RequestBuilder {
    let msgs = TextMessages::new().add_message(TextMessageRole::User, prompt);
    RequestBuilder::from(msgs)
        .set_sampler_max_len(MAX_LEN)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(1)
}

fn trace(resp: &inference::ChatCompletionResponse) -> Vec<(u32, f32)> {
    resp.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .map(|toks| {
            toks.iter()
                .map(|t| (t.top_logprobs[0].token, t.top_logprobs[0].logprob))
                .collect()
        })
        .unwrap_or_default()
}

fn assert_trace_matches(label: &str, a: &[(u32, f32)], b: &[(u32, f32)], tol: f32) {
    assert_eq!(a.len(), b.len(), "{label}: trace len mismatch");
    for (i, ((ta, la), (tb, lb))) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(ta, tb, "{label} step {i}: token {ta} != {tb}");
        assert!(
            (la - lb).abs() < tol,
            "{label} step {i}: logprob {la} vs {lb} (diff {}, tol {tol})",
            (la - lb).abs()
        );
    }
}

fn assert_max_diff(label: &str, a: &[f32], b: &[f32], tol: f32) -> anyhow::Result<f32> {
    anyhow::ensure!(
        a.len() == b.len(),
        "{label}: len {} != {}",
        a.len(),
        b.len()
    );
    let max_diff = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    anyhow::ensure!(
        max_diff < tol,
        "{label}: max_diff {max_diff} exceeds tol {tol}"
    );
    Ok(max_diff)
}

async fn last_token_logits(
    model: &inference::Model,
    prompt_ids: &[u32],
) -> anyhow::Result<Vec<f32>> {
    let out = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(prompt_ids.to_vec()),
            output: inference::LogitsOutput::Logits,
            audio: Vec::new(),
        })
        .await?;
    let flat = out.logits.expect("the request asked for logits");
    anyhow::ensure!(
        flat.len() >= VOCAB && flat.len() % VOCAB == 0,
        "unexpected logits len {}",
        flat.len()
    );
    Ok(flat[flat.len() - VOCAB..].to_vec())
}

#[tokio::test]
async fn minimax_m3_matches_transformers() -> anyhow::Result<()> {
    let dir = build_tiny_minimax_m3(WEIGHT_SEED)?;
    let (py_logits, py_trace) = python_reference(dir.path(), &PROMPT_IDS, MAX_LEN)?;

    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let rs_logits = last_token_logits(&cpu, &PROMPT_IDS).await?;
    let diff = assert_max_diff(
        "minimax_m3 transformers prefill parity",
        &rs_logits,
        &py_logits,
        PARITY_TOL,
    )?;

    // Teacher-forced multi-step decode parity past the indexer block-sparse threshold.
    let from = PROMPT_IDS.len();
    let mut full_ids = PROMPT_IDS.to_vec();
    full_ids.extend(py_trace.iter().map(|(tok, _)| *tok));
    let out = cpu
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: Some(from),
            model: None,
            prompt: PromptInput::Tokens(full_ids),
            output: Default::default(),
            audio: Vec::new(),
        })
        .await?;
    for (i, (_, py_lp)) in py_trace.iter().enumerate().skip(1) {
        let rs_lp = out.token_logprobs[from + i].expect("decode step logprob missing");
        anyhow::ensure!(
            (rs_lp - py_lp).abs() < LOGPROB_TOL,
            "minimax_m3 decode step {i}: logprob {rs_lp} vs {py_lp} (diff {})",
            (rs_lp - py_lp).abs()
        );
    }
    eprintln!("minimax_m3 parity ok: prefill max_diff={diff:.3e}");
    Ok(())
}

#[tokio::test]
async fn minimax_m3_cpu_eager_paged_and_gguf_roundtrip() -> anyhow::Result<()> {
    let dir = build_tiny_minimax_m3(WEIGHT_SEED + 1)?;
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

    let hf_logits = last_token_logits(&eager, &PROMPT_IDS).await?;
    let p_logits = last_token_logits(&paged, &PROMPT_IDS).await?;
    assert_max_diff(
        "minimax_m3 cpu paged vs eager logits",
        &p_logits,
        &hf_logits,
        PARITY_TOL,
    )?;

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
    assert_trace_matches("minimax_m3 eager vs paged", &e_trace, &p_trace, LOGPROB_TOL);

    let gguf_dir = export_minimax_m3_gguf(dir.path())?;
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

    let g_logits = last_token_logits(&gguf, &PROMPT_IDS).await?;
    assert_max_diff(
        "minimax_m3 gguf vs hf logits",
        &g_logits,
        &hf_logits,
        PARITY_TOL,
    )?;
    let g_trace = trace(
        &gguf
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    assert_trace_matches("minimax_m3 gguf vs eager", &g_trace, &e_trace, LOGPROB_TOL);
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn minimax_m3_cuda_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_minimax_m3(WEIGHT_SEED + 2)?;
    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let cuda_eager = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .build()
        .await?;
    let cuda = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;

    let cpu_logits = last_token_logits(&cpu, &PROMPT_IDS).await?;
    let cuda_eager_logits = last_token_logits(&cuda_eager, &PROMPT_IDS).await?;
    let cuda_logits = last_token_logits(&cuda, &PROMPT_IDS).await?;
    let gpu_diff = assert_max_diff(
        "minimax_m3 cuda paged vs eager logits",
        &cuda_logits,
        &cuda_eager_logits,
        1e-4,
    )?;
    let cpu_diff = assert_max_diff(
        "minimax_m3 cuda paged vs cpu logits",
        &cuda_logits,
        &cpu_logits,
        CUDA_LOGPROB_TOL,
    )?;
    eprintln!(
        "minimax_m3 cuda prompt logits: paged_vs_eager={gpu_diff:.3e}, paged_vs_cpu={cpu_diff:.3e}"
    );

    let cpu_trace = trace(&cpu.send_chat_request(chat_request("Hello MiniMax")).await?);
    let cuda_eager_trace = trace(
        &cuda_eager
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    let cuda_trace = trace(
        &cuda
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    assert_trace_matches(
        "minimax_m3 cuda paged vs eager",
        &cuda_trace,
        &cuda_eager_trace,
        1e-3,
    );
    assert_trace_matches(
        "minimax_m3 cuda paged vs cpu",
        &cuda_trace,
        &cpu_trace,
        CUDA_LOGPROB_TOL,
    );
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn minimax_m3_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_minimax_m3(WEIGHT_SEED + 3)?;
    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let vk = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;

    let cpu_logits = last_token_logits(&cpu, &PROMPT_IDS).await?;
    let vk_logits = last_token_logits(&vk, &PROMPT_IDS).await?;
    assert_max_diff(
        "minimax_m3 vulkan paged vs cpu logits",
        &vk_logits,
        &cpu_logits,
        VULKAN_LOGPROB_TOL,
    )?;

    let cpu_trace = trace(&cpu.send_chat_request(chat_request("Hello MiniMax")).await?);
    let vk_trace = trace(&vk.send_chat_request(chat_request("Hello MiniMax")).await?);
    assert_trace_matches(
        "minimax_m3 vulkan paged vs cpu",
        &vk_trace,
        &cpu_trace,
        VULKAN_LOGPROB_TOL,
    );
    Ok(())
}
