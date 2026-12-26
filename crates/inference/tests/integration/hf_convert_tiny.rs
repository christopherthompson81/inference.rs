//! Native HF-to-GGUF conversion for text decoders: converting tiny Llama 3, Qwen3, Qwen3MoE, and Gemma 2 checkpoints
//! through `HfGgufSource` + `requantize_source` produces GGUFs whose CPU prompt logprobs match the original safetensors
//! checkpoints.

use std::collections::HashMap;
use std::path::Path;

use inference::{
    GgufModelBuilder, Model, ModelDType, PromptInput, PromptLogitsRequest, TextModelBuilder,
};
use inference_gguf::hf_convert::{ConvertOptions, FloatType, HfGgufSource};
use inference_quant::requantize::{
    DEFAULT_GPTQ_DAMP, Quantizer, RequantizePlan, requantize_gguf, requantize_source, writable_type,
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
const CONVERTED_GGUF: &str = "converted.gguf";
const DEFAULT_PRE_TOKENIZER: &str = "default";
const VOCAB: usize = 266;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 48;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 8;
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const MOE_INTERMEDIATE: usize = 32;
const WEIGHT_STD: f32 = 0.15;
const WEIGHT_SEED: u64 = 0x6866_636f;
const PROMPT_TOKENS: usize = 16;
const LOGPROB_TOLERANCE: f32 = 1e-4;
const HESSIAN_SAMPLES: usize = 48;
const HESSIAN_SEED: u64 = 0x6865_7373;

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

fn random(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    let normal = Normal::new(0f32, WEIGHT_STD)?;
    let count = shape.iter().product::<usize>();
    let data = (0..count).map(|_| normal.sample(rng)).collect::<Vec<_>>();
    Ok(Tensor::from_vec(data, shape, &Device::Cpu)?)
}

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    Ok((random(rng, shape)? + 1.0)?)
}

fn write_common_files(dir: &Path) -> anyhow::Result<()> {
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.join("tokenizer.json"))?;
    Ok(())
}

// Minimal SentencePiece ModelProto with `vocab` pieces so Gemma 2 exercises the SPM tokenizer writer.
fn write_synthetic_spm(dir: &Path, vocab: usize) -> anyhow::Result<()> {
    let pieces = (0..vocab).map(|i| match i {
        0 => "<unk>".to_string(),
        1 => "<s>".to_string(),
        2 => "</s>".to_string(),
        _ => format!("p{i}"),
    });
    write_spm(dir, pieces)
}

pub(crate) fn write_spm(dir: &Path, pieces: impl Iterator<Item = String>) -> anyhow::Result<()> {
    fn encode_varint(mut n: u64, out: &mut Vec<u8>) {
        loop {
            let mut b = (n & 0x7f) as u8;
            n >>= 7;
            if n != 0 {
                b |= 0x80;
            }
            out.push(b);
            if n == 0 {
                break;
            }
        }
    }
    let mut model = Vec::new();
    for text in pieces {
        let mut msg = Vec::new();
        msg.push((1 << 3) | 2);
        encode_varint(text.len() as u64, &mut msg);
        msg.extend_from_slice(text.as_bytes());
        msg.push((2 << 3) | 5);
        msg.extend_from_slice(&(0.0f32).to_le_bytes());
        model.push((1 << 3) | 2);
        encode_varint(msg.len() as u64, &mut model);
        model.extend_from_slice(&msg);
    }
    std::fs::write(dir.join("tokenizer.model"), model)?;
    Ok(())
}

fn save_weights(dir: &Path, weights: HashMap<String, Tensor>) -> anyhow::Result<()> {
    let f32_weights = weights
        .into_iter()
        .map(|(name, tensor)| Ok((name, tensor.to_dtype(DType::F32)?)))
        .collect::<anyhow::Result<HashMap<_, _>>>()?;
    inference_tensor::safetensors::save(&f32_weights, dir.join("model.safetensors"))?;
    Ok(())
}

async fn scores(model: &Model, tokens: Vec<u32>) -> anyhow::Result<Vec<Option<f32>>> {
    let request = PromptLogitsRequest {
        reference: None,
        record_from: None,
        decode_from: None,
        model: None,
        prompt: PromptInput::Tokens(tokens),
        output: Default::default(),
        audio: Vec::new(),
    };
    Ok(model.prompt_logits(request).await?.token_logprobs)
}

async fn assert_converted_matches_checkpoint(
    dir: &Path,
    tokenizer_pre: Option<&str>,
) -> anyhow::Result<()> {
    let source = HfGgufSource::open(
        dir,
        &ConvertOptions {
            outtype: Some(FloatType::F32),
            tokenizer_pre: tokenizer_pre.map(str::to_string),
        },
    )?;
    let out = tempfile::tempdir()?;
    requantize_source(
        &source,
        &out.path().join(CONVERTED_GGUF),
        &float_plan(),
        |_, _, _| {},
    )?;
    let tokens = (0..PROMPT_TOKENS)
        .map(|t| (t * 7 % VOCAB) as u32)
        .collect::<Vec<_>>();
    let checkpoint = TextModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let expected = scores(&checkpoint, tokens.clone()).await?;
    drop(checkpoint);
    let gguf = GgufModelBuilder::new(out.path().to_string_lossy(), vec![CONVERTED_GGUF])
        .with_tok_model_id(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let converted = scores(&gguf, tokens).await?;
    for (i, (a, b)) in expected.iter().zip(&converted).enumerate().skip(1) {
        let (a, b) = (a.unwrap_or(f32::NAN), b.unwrap_or(f32::NAN));
        anyhow::ensure!(
            (a - b).abs() < LOGPROB_TOLERANCE,
            "token {i}: checkpoint {a}, converted GGUF {b}"
        );
    }
    Ok(())
}

// an input Hessian for every matrix of the checkpoint but the embedding, as `quantize hessians` names and packs them
fn write_hessians(checkpoint: &Path, out: &Path) -> anyhow::Result<()> {
    let weights =
        inference_tensor::safetensors::load(checkpoint.join("model.safetensors"), &Device::Cpu)?;
    let mut keys = weights
        .iter()
        .filter(|(name, w)| w.rank() == 2 && !name.ends_with("embed_tokens.weight"))
        .filter_map(|(name, w)| Some((name.strip_suffix(".weight")?, w.dim(1).ok()?)))
        .collect::<Vec<_>>();
    keys.sort();
    let rng = &mut StdRng::seed_from_u64(HESSIAN_SEED);
    for &(key, cols) in &keys {
        let x = random(rng, &[HESSIAN_SAMPLES, cols])?;
        let rows = x.t()?.matmul(&x)?.to_vec2::<f32>()?;
        let upper = rows
            .iter()
            .enumerate()
            .flat_map(|(i, row)| row[i..].iter().copied())
            .collect::<Vec<_>>();
        let upper = Tensor::new(upper, &Device::Cpu)?;
        inference_tensor::safetensors::save(
            &HashMap::from([("hin_upper", upper)]),
            out.join(format!("{key}.safetensors")),
        )?;
    }
    Ok(())
}

// a checkpoint quantized with Hessians writes the bytes its float GGUF does, where the conversion permutes rows,
// reorders a projection's columns and stacks experts
#[test]
fn hessians_bind_to_a_checkpoint_as_to_its_float_gguf() -> anyhow::Result<()> {
    use inference_api::gguf_requantize::{hessians_for_checkpoint, hessians_for_gguf};
    // the dense feed-forwards' 48 outputs are not whole blocks for `ffn_down`, which stays float
    let rule =
        regex::Regex::new(r"(attn_\w+|ssm_out|ssm_in|ffn_(gate|up)(_exps)?|output)\.weight$")?;
    for (name, checkpoint) in [
        ("llama3", llama3()?),
        ("qwen35", qwen35()?),
        ("qwen3moe", qwen3moe()?),
    ] {
        let dir = checkpoint.path();
        let hessians = tempfile::tempdir()?;
        write_hessians(dir, hessians.path())?;
        let options = ConvertOptions {
            outtype: Some(FloatType::F32),
            tokenizer_pre: Some(DEFAULT_PRE_TOKENIZER.to_string()),
        };
        let source = HfGgufSource::open(dir, &options)?;
        let out = tempfile::tempdir()?;
        let float = out.path().join(CONVERTED_GGUF);
        requantize_source(&source, &float, &float_plan(), |_, _, _| {})?;
        let ty = writable_type("q4_0")?;
        let plan = |hessians| RequantizePlan {
            rules: vec![(rule.clone(), ty)],
            hessians: Some(Box::new(hessians)),
            ..float_plan()
        };
        let bound = hessians_for_checkpoint(hessians.path(), &source)?;
        anyhow::ensure!(bound.unmatched.is_empty(), "{name}: {:?}", bound.unmatched);
        let direct = out.path().join("direct.gguf");
        let summary = requantize_source(&source, &direct, &plan(bound), |_, _, _| {})?;
        anyhow::ensure!(
            summary.gptq > 0 && summary.gptq == summary.quantized,
            "{name}: {summary:?}"
        );
        let through = out.path().join("through.gguf");
        let bound = hessians_for_gguf(hessians.path(), &float)?;
        requantize_gguf(&float, &through, &plan(bound), |_, _, _| {})?;
        anyhow::ensure!(
            std::fs::read(&direct)? == std::fs::read(&through)?,
            "{name}: the checkpoint's bytes differ from its float GGUF's"
        );
        let plain = out.path().join("plain.gguf");
        let without = RequantizePlan {
            hessians: None,
            ..plan(hessians_for_gguf(hessians.path(), &float)?)
        };
        requantize_gguf(&float, &plain, &without, |_, _, _| {})?;
        anyhow::ensure!(
            std::fs::read(&direct)? != std::fs::read(&plain)?,
            "{name}: the Hessians changed nothing"
        );
    }
    Ok(())
}

// Exercises rotary permute on Q/K projections, generated `rope_freqs.weight`, and `general.sampling.*`.
pub(crate) fn llama3() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "hidden_act": "silu",
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500_000.0,
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 256
        },
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.mlp.gate_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_llama3_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(llama3()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises Qwen3 metadata and Q/K RMSNorms without rotary permutation.
pub(crate) fn qwen3() -> anyhow::Result<tempfile::TempDir> {
    qwen3_with(INTERMEDIATE)
}

pub(crate) fn qwen3_with(intermediate: usize) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let config = serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": intermediate,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "hidden_act": "silu",
        "max_position_embeddings": 1024,
        "max_window_layers": LAYERS,
        "use_sliding_window": false,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 1);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_norm.weight"),
            near_one(rng, &[HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_norm.weight"),
            near_one(rng, &[HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.mlp.gate_proj.weight"),
            random(rng, &[intermediate, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.weight"),
            random(rng, &[intermediate, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            random(rng, &[HIDDEN, intermediate])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_qwen3_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(qwen3()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Qwen3-0.6B ties its head and stores a copy of it, which llama.cpp's converter writes as `output.weight`.
#[tokio::test]
async fn a_tied_qwen3_that_stores_its_head_scores_as_its_checkpoint() -> anyhow::Result<()> {
    let dir = qwen3()?;
    let config_file = dir.path().join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(&config_file)?)?;
    config["tie_word_embeddings"] = true.into();
    std::fs::write(&config_file, config.to_string())?;
    let mut weights =
        inference_tensor::safetensors::load(dir.path().join("model.safetensors"), &Device::Cpu)?;
    let head = weights["model.embed_tokens.weight"].clone();
    weights.insert("lm_head.weight".to_string(), head);
    save_weights(dir.path(), weights)?;
    assert_converted_matches_checkpoint(dir.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises per-expert 3D stacking (`gate_proj`/`up_proj`/`down_proj`) and F32 router gate weights.
pub(crate) fn qwen3moe() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let config = serde_json::json!({
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "num_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": true,
        "hidden_act": "silu",
        "max_position_embeddings": 1024,
        "max_window_layers": LAYERS,
        "use_sliding_window": false,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 2);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_norm.weight"),
            near_one(rng, &[HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_norm.weight"),
            near_one(rng, &[HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.mlp.gate.weight"),
            random(rng, &[EXPERTS, HIDDEN])?,
        );
        for e in 0..EXPERTS {
            weights.insert(
                format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                random(rng, &[MOE_INTERMEDIATE, HIDDEN])?,
            );
            weights.insert(
                format!("{p}.mlp.experts.{e}.up_proj.weight"),
                random(rng, &[MOE_INTERMEDIATE, HIDDEN])?,
            );
            weights.insert(
                format!("{p}.mlp.experts.{e}.down_proj.weight"),
                random(rng, &[HIDDEN, MOE_INTERMEDIATE])?,
            );
        }
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_qwen3moe_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(qwen3moe()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises Gemma 2's 4 shifted (+1.0) RMSNorms, softcapping, sliding window, tied embeddings, and SPM vocab writer.
pub(crate) fn gemma2() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    write_synthetic_spm(dir.path(), VOCAB)?;
    let config = serde_json::json!({
        "architectures": ["Gemma2ForCausalLM"],
        "model_type": "gemma2",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "attention_bias": false,
        "query_pre_attn_scalar": HEAD_DIM,
        "hidden_activation": "gelu_pytorch_tanh",
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000.0,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0,
        "sliding_window": 128,
        "tie_word_embeddings": true,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 3);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), random(rng, &[HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            random(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            random(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.pre_feedforward_layernorm.weight"),
            random(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_feedforward_layernorm.weight"),
            random(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.mlp.gate_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_gemma2_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(gemma2()?.path(), None).await
}

// Exercises Qwen v1 (`transformer.h.*`, fused QKV `c_attn` + bias, `w1`/`w2`/`c_proj`).
pub(crate) fn qwen1() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let config = serde_json::json!({
        "architectures": ["QWenLMHeadModel"],
        "model_type": "qwen",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "kv_channels": HEAD_DIM,
        "layer_norm_epsilon": 1e-6,
        "rotary_emb_base": 10_000,
        "max_position_embeddings": 1024,
        "seq_length": 1024,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 4);
    let mut weights = HashMap::from([
        (
            "transformer.wte.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        (
            "transformer.ln_f.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("transformer.h.{i}");
        weights.insert(format!("{p}.ln_1.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.ln_2.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(
            format!("{p}.attn.c_attn.weight"),
            random(rng, &[3 * HIDDEN, HIDDEN])?,
        );
        weights.insert(format!("{p}.attn.c_attn.bias"), random(rng, &[3 * HIDDEN])?);
        weights.insert(
            format!("{p}.attn.c_proj.weight"),
            random(rng, &[HIDDEN, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.w1.weight"),
            random(rng, &[INTERMEDIATE / 2, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.w2.weight"),
            random(rng, &[INTERMEDIATE / 2, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.c_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE / 2])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_qwen1_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(qwen1()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises Qwen3.5 linear-attention GDN (V-head reorder with LK=2 != LV=4, shared-input merges,
// `-exp(A_log)`, `+1.0` shifted norms, MRoPE sections) alongside a full-attention layer.
pub(crate) fn qwen35() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let (lk, lv, lkd, lvd, ck, hd) = (2usize, 4usize, 8usize, 16usize, 4usize, 16usize);
    let conv_dim = 2 * lk * lkd + lv * lvd;
    let config = serde_json::json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": hd,
        "linear_num_key_heads": lk,
        "linear_num_value_heads": lv,
        "linear_key_head_dim": lkd,
        "linear_value_head_dim": lvd,
        "linear_conv_kernel_dim": ck,
        "full_attention_interval": 2,
        "hidden_act": "silu",
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": true
        },
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 5);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), random(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
        // Layer 0: linear_attention (GDN)
        (
            "model.layers.0.input_layernorm.weight".to_string(),
            random(rng, &[HIDDEN])?,
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".to_string(),
            random(rng, &[HIDDEN])?,
        ),
        (
            "model.layers.0.linear_attn.A_log".to_string(),
            random(rng, &[lv])?,
        ),
        (
            "model.layers.0.linear_attn.conv1d.weight".to_string(),
            random(rng, &[conv_dim, 1, ck])?,
        ),
        (
            "model.layers.0.linear_attn.dt_bias".to_string(),
            random(rng, &[lv])?,
        ),
        (
            "model.layers.0.linear_attn.in_proj_qkv.weight".to_string(),
            random(rng, &[conv_dim, HIDDEN])?,
        ),
        (
            "model.layers.0.linear_attn.in_proj_z.weight".to_string(),
            random(rng, &[lv * lvd, HIDDEN])?,
        ),
        (
            "model.layers.0.linear_attn.in_proj_a.weight".to_string(),
            random(rng, &[lv, HIDDEN])?,
        ),
        (
            "model.layers.0.linear_attn.in_proj_b.weight".to_string(),
            random(rng, &[lv, HIDDEN])?,
        ),
        (
            "model.layers.0.linear_attn.norm.weight".to_string(),
            near_one(rng, &[lvd])?,
        ),
        (
            "model.layers.0.linear_attn.out_proj.weight".to_string(),
            random(rng, &[HIDDEN, lv * lvd])?,
        ),
        // Layer 1: full_attention (gated Q + Q/K norms)
        (
            "model.layers.1.input_layernorm.weight".to_string(),
            random(rng, &[HIDDEN])?,
        ),
        (
            "model.layers.1.post_attention_layernorm.weight".to_string(),
            random(rng, &[HIDDEN])?,
        ),
        (
            "model.layers.1.self_attn.q_proj.weight".to_string(),
            random(rng, &[HEADS * hd * 2, HIDDEN])?,
        ),
        (
            "model.layers.1.self_attn.k_proj.weight".to_string(),
            random(rng, &[KV_HEADS * hd, HIDDEN])?,
        ),
        (
            "model.layers.1.self_attn.v_proj.weight".to_string(),
            random(rng, &[KV_HEADS * hd, HIDDEN])?,
        ),
        (
            "model.layers.1.self_attn.o_proj.weight".to_string(),
            random(rng, &[HIDDEN, HEADS * hd])?,
        ),
        (
            "model.layers.1.self_attn.q_norm.weight".to_string(),
            random(rng, &[hd])?,
        ),
        (
            "model.layers.1.self_attn.k_norm.weight".to_string(),
            random(rng, &[hd])?,
        ),
    ]);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.mlp.gate_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_qwen35_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(qwen35()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises Phi-3 / Phi-4 fused `qkv_proj` + `gate_up_proj`, GPT2Tokenizer path, and `sliding_window`.
pub(crate) fn phi3() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let mut tok_cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        dir.path().join("tokenizer_config.json"),
    )?)?;
    tok_cfg["tokenizer_class"] = serde_json::json!("GPT2Tokenizer");
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        tok_cfg.to_string(),
    )?;
    let config = serde_json::json!({
        "architectures": ["Phi3ForCausalLM"],
        "model_type": "phi3",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "hidden_act": "silu",
        "max_position_embeddings": 1024,
        "original_max_position_embeddings": 1024,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10_000.0,
        "sliding_window": 256,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 6);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.qkv_proj.weight"),
            random(rng, &[(HEADS + 2 * KV_HEADS) * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.mlp.gate_up_proj.weight"),
            random(rng, &[2 * INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_phi3_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(phi3()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises StarCoder2 LayerNorm biases, QKV/O biases, and `mlp.c_fc`/`mlp.c_proj`.
pub(crate) fn starcoder2() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let config = serde_json::json!({
        "architectures": ["Starcoder2ForCausalLM"],
        "model_type": "starcoder2",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "hidden_act": "gelu_pytorch_tanh",
        "max_position_embeddings": 1024,
        "norm_epsilon": 1e-5,
        "rope_theta": 100_000.0,
        "use_bias": true,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 7);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("model.norm.bias".to_string(), random(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(format!("{p}.input_layernorm.bias"), random(rng, &[HIDDEN])?);
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.bias"),
            random(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.bias"),
            random(rng, &[HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.bias"),
            random(rng, &[KV_HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.bias"),
            random(rng, &[KV_HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.bias"),
            random(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.c_fc.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(format!("{p}.mlp.c_fc.bias"), random(rng, &[INTERMEDIATE])?);
        weights.insert(
            format!("{p}.mlp.c_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        );
        weights.insert(format!("{p}.mlp.c_proj.bias"), random(rng, &[HIDDEN])?);
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_starcoder2_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(starcoder2()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises OLMo 2 post-attention/post-FFN norms and full-width Q/K RMSNorms.
pub(crate) fn olmo2() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let config = serde_json::json!({
        "architectures": ["Olmo2ForCausalLM"],
        "model_type": "olmo2",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "hidden_act": "silu",
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "rope_theta": 500_000.0,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 8);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_feedforward_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_norm.weight"),
            near_one(rng, &[HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_norm.weight"),
            near_one(rng, &[KV_HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.mlp.gate_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_olmo2_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(olmo2()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises Granite multipliers (embedding/attention/residual/logits) and rotary Q/K permutation.
pub(crate) fn granite() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let config = serde_json::json!({
        "architectures": ["GraniteForCausalLM"],
        "model_type": "granite",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "hidden_act": "silu",
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10_000.0,
        "attention_multiplier": 0.25,
        "embedding_multiplier": 2.0,
        "residual_multiplier": 0.5,
        "logits_scaling": 2.0,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 9);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.mlp.gate_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_granite_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(granite()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises ERNIE 4.5 dense fused `qkv_proj`/`up_gate_proj` splitting and SentencePiece vocab.
pub(crate) fn ernie45() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    write_synthetic_spm(dir.path(), VOCAB)?;
    let config = serde_json::json!({
        "architectures": ["Ernie4_5ForCausalLM"],
        "model_type": "ernie4_5",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10_000.0,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 10);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.mlp.gate_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_ernie45_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(ernie45()?.path(), None).await
}

// Exercises LFM2 hybrid conv + full_attention, per-layer `head_count_kv`, shortconv squeeze, and tied embeddings.
pub(crate) fn lfm2() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let l_cache = 3usize;
    let config = serde_json::json!({
        "architectures": ["Lfm2ForCausalLM"],
        "model_type": "lfm2",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "block_ff_dim": INTERMEDIATE,
        "block_auto_adjust_ff_dim": false,
        "num_hidden_layers": 2,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "max_position_embeddings": 1024,
        "norm_eps": 1e-5,
        "rope_theta": 1_000_000.0,
        "conv_L_cache": l_cache,
        "layer_types": ["conv", "full_attention"],
        "tie_word_embeddings": true,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 11);
    let weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        (
            "model.embedding_norm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        // Layer 0: shortconv
        (
            "model.layers.0.operator_norm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        (
            "model.layers.0.conv.in_proj.weight".to_string(),
            random(rng, &[3 * HIDDEN, HIDDEN])?,
        ),
        (
            "model.layers.0.conv.conv.weight".to_string(),
            random(rng, &[HIDDEN, 1, l_cache])?,
        ),
        (
            "model.layers.0.conv.out_proj.weight".to_string(),
            random(rng, &[HIDDEN, HIDDEN])?,
        ),
        (
            "model.layers.0.ffn_norm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        (
            "model.layers.0.feed_forward.w1.weight".to_string(),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        ),
        (
            "model.layers.0.feed_forward.w2.weight".to_string(),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        ),
        (
            "model.layers.0.feed_forward.w3.weight".to_string(),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        ),
        // Layer 1: full attention
        (
            "model.layers.1.operator_norm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        (
            "model.layers.1.self_attn.q_proj.weight".to_string(),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        ),
        (
            "model.layers.1.self_attn.k_proj.weight".to_string(),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        ),
        (
            "model.layers.1.self_attn.v_proj.weight".to_string(),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        ),
        (
            "model.layers.1.self_attn.out_proj.weight".to_string(),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        ),
        (
            "model.layers.1.self_attn.q_layernorm.weight".to_string(),
            near_one(rng, &[HEAD_DIM])?,
        ),
        (
            "model.layers.1.self_attn.k_layernorm.weight".to_string(),
            near_one(rng, &[HEAD_DIM])?,
        ),
        (
            "model.layers.1.ffn_norm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        (
            "model.layers.1.feed_forward.w1.weight".to_string(),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        ),
        (
            "model.layers.1.feed_forward.w2.weight".to_string(),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        ),
        (
            "model.layers.1.feed_forward.w3.weight".to_string(),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        ),
    ]);
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_lfm2_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(lfm2()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises EXAONE 4.0 post-norm layers, per-head Q/K RMSNorms, and sliding/full attention pattern.
pub(crate) fn exaone4() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let config = serde_json::json!({
        "architectures": ["Exaone4ForCausalLM"],
        "model_type": "exaone4",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "hidden_act": "silu",
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-5,
        "rope_theta": 1_000_000.0,
        "sliding_window": 128,
        "layer_types": ["sliding_attention", "full_attention"],
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 12);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_feedforward_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_norm.weight"),
            near_one(rng, &[HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_norm.weight"),
            near_one(rng, &[HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.mlp.gate_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_exaone4_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(exaone4()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises GPT-OSS 3D packed experts (`gate_up_proj` transpose+deinterleave, `down_proj` transpose),
// attention sinks, QKV/O biases, and YaRN RoPE scaling.
#[tokio::test]
async fn converted_gpt_oss_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    let hf_dir = tempfile::tempdir()?;
    let ref_dir = tempfile::tempdir()?;
    write_common_files(hf_dir.path())?;
    write_common_files(ref_dir.path())?;
    let config = serde_json::json!({
        "architectures": ["GptOssForCausalLM"],
        "model_type": "gpt_oss",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "num_local_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-5,
        "rope_theta": 150_000.0,
        "sliding_window": 128,
        "layer_types": ["sliding_attention", "full_attention"],
        "attention_bias": true,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 32.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "truncate": false
        },
        "tie_word_embeddings": false,
    });
    std::fs::write(hf_dir.path().join("config.json"), config.to_string())?;
    std::fs::write(ref_dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 13);
    let mut shared = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    let mut hf_weights = HashMap::new();
    let mut ref_weights = HashMap::new();
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        shared.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        shared.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        shared.insert(
            format!("{p}.self_attn.q_proj.weight"),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        );
        shared.insert(
            format!("{p}.self_attn.q_proj.bias"),
            random(rng, &[HEADS * HEAD_DIM])?,
        );
        shared.insert(
            format!("{p}.self_attn.k_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        shared.insert(
            format!("{p}.self_attn.k_proj.bias"),
            random(rng, &[KV_HEADS * HEAD_DIM])?,
        );
        shared.insert(
            format!("{p}.self_attn.v_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        shared.insert(
            format!("{p}.self_attn.v_proj.bias"),
            random(rng, &[KV_HEADS * HEAD_DIM])?,
        );
        shared.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        shared.insert(
            format!("{p}.self_attn.o_proj.bias"),
            random(rng, &[HIDDEN])?,
        );
        shared.insert(format!("{p}.self_attn.sinks"), random(rng, &[HEADS])?);
        shared.insert(
            format!("{p}.mlp.router.weight"),
            random(rng, &[EXPERTS, HIDDEN])?,
        );
        shared.insert(format!("{p}.mlp.router.bias"), random(rng, &[EXPERTS])?);

        let gate = random(rng, &[EXPERTS, INTERMEDIATE, HIDDEN])?;
        let up = random(rng, &[EXPERTS, INTERMEDIATE, HIDDEN])?;
        let down = random(rng, &[EXPERTS, HIDDEN, INTERMEDIATE])?;
        let gate_b = random(rng, &[EXPERTS, INTERMEDIATE])?;
        let up_b = random(rng, &[EXPERTS, INTERMEDIATE])?;
        let down_b = random(rng, &[EXPERTS, HIDDEN])?;

        // Pack into HF's interleaved `[E, H, 2*FF]` / `[E, FF, H]` layout for `HfGgufSource`.
        let gate_up = Tensor::stack(&[&gate, &up], 2)?
            .reshape((EXPERTS, 2 * INTERMEDIATE, HIDDEN))?
            .transpose(1, 2)?
            .contiguous()?;
        let gate_up_b =
            Tensor::stack(&[&gate_b, &up_b], 2)?.reshape((EXPERTS, 2 * INTERMEDIATE))?;
        let down_t = down.transpose(1, 2)?.contiguous()?;
        hf_weights.insert(format!("{p}.mlp.experts.gate_up_proj"), gate_up);
        hf_weights.insert(format!("{p}.mlp.experts.gate_up_proj_bias"), gate_up_b);
        hf_weights.insert(format!("{p}.mlp.experts.down_proj"), down_t);
        hf_weights.insert(format!("{p}.mlp.experts.down_proj_bias"), down_b.clone());

        // Reference split float layout expected by `TextModelBuilder`'s unquantized GPT-OSS loader.
        ref_weights.insert(format!("{p}.mlp.experts.gate_proj.weight"), gate);
        ref_weights.insert(format!("{p}.mlp.experts.gate_proj.bias"), gate_b);
        ref_weights.insert(format!("{p}.mlp.experts.up_proj.weight"), up);
        ref_weights.insert(format!("{p}.mlp.experts.up_proj.bias"), up_b);
        ref_weights.insert(format!("{p}.mlp.experts.down_proj.weight"), down);
        ref_weights.insert(format!("{p}.mlp.experts.down_proj.bias"), down_b);
    }
    for (k, v) in shared {
        hf_weights.insert(k.clone(), v.clone());
        ref_weights.insert(k, v);
    }
    save_weights(hf_dir.path(), hf_weights)?;
    save_weights(ref_dir.path(), ref_weights)?;

    let source = HfGgufSource::open(
        hf_dir.path(),
        &ConvertOptions {
            outtype: Some(FloatType::F32),
            tokenizer_pre: Some(DEFAULT_PRE_TOKENIZER.to_string()),
        },
    )?;
    let out = tempfile::tempdir()?;
    requantize_source(
        &source,
        &out.path().join(CONVERTED_GGUF),
        &float_plan(),
        |_, _, _| {},
    )?;
    let tokens = (0..PROMPT_TOKENS)
        .map(|t| (t * 7 % VOCAB) as u32)
        .collect::<Vec<_>>();
    let checkpoint = TextModelBuilder::new(ref_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let expected = scores(&checkpoint, tokens.clone()).await?;
    drop(checkpoint);
    let gguf = GgufModelBuilder::new(out.path().to_string_lossy(), vec![CONVERTED_GGUF])
        .with_tok_model_id(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let converted = scores(&gguf, tokens).await?;
    for (i, (a, b)) in expected.iter().zip(&converted).enumerate().skip(1) {
        let (a, b) = (a.unwrap_or(f32::NAN), b.unwrap_or(f32::NAN));
        anyhow::ensure!(
            (a - b).abs() < LOGPROB_TOLERANCE,
            "token {i}: checkpoint {a}, converted GGUF {b}"
        );
    }
    Ok(())
}

// Exercises GLM-4 sandwich norms, partial RoPE (`partial_rotary_factor`), QKV biases, and fused `gate_up_proj`.
pub(crate) fn glm4() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let config = serde_json::json!({
        "architectures": ["Glm4ForCausalLM"],
        "model_type": "glm4",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "hidden_act": "silu",
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10_000.0,
        "partial_rotary_factor": 0.5,
        "attention_bias": true,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 14);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_self_attn_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_mlp_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.bias"),
            random(rng, &[HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.bias"),
            random(rng, &[KV_HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.bias"),
            random(rng, &[KV_HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.mlp.gate_up_proj.weight"),
            random(rng, &[2 * INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_glm4_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(glm4()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises DeepSeek-V3 MLA (`kv_b_proj` split into transposed `attn_k_b` + `attn_v_b`),
// dense + MoE layers, shared experts, and `e_score_correction_bias`.
pub(crate) fn deepseek2() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let (q_lora, kv_lora, qk_nope, qk_rope, v_hd) = (16usize, 16usize, 8usize, 4usize, 8usize);
    let config = serde_json::json!({
        "architectures": ["DeepseekV3ForCausalLM"],
        "model_type": "deepseek_v3",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "q_lora_rank": q_lora,
        "kv_lora_rank": kv_lora,
        "qk_nope_head_dim": qk_nope,
        "qk_rope_head_dim": qk_rope,
        "v_head_dim": v_hd,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "n_shared_experts": 1,
        "first_k_dense_replace": 1,
        "n_group": 2,
        "topk_group": 1,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": true,
        "topk_method": "noaux_tc",
        "scoring_func": "sigmoid",
        "hidden_act": "silu",
        "attention_bias": false,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000.0,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 15);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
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
            random(rng, &[q_lora, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_a_layernorm.weight"),
            near_one(rng, &[q_lora])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_b_proj.weight"),
            random(rng, &[HEADS * (qk_nope + qk_rope), q_lora])?,
        );
        weights.insert(
            format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            random(rng, &[kv_lora + qk_rope, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.kv_a_layernorm.weight"),
            near_one(rng, &[kv_lora])?,
        );
        weights.insert(
            format!("{p}.self_attn.kv_b_proj.weight"),
            random(rng, &[HEADS * (qk_nope + v_hd), kv_lora])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * v_hd])?,
        );
        if i == 0 {
            weights.insert(
                format!("{p}.mlp.gate_proj.weight"),
                random(rng, &[INTERMEDIATE, HIDDEN])?,
            );
            weights.insert(
                format!("{p}.mlp.up_proj.weight"),
                random(rng, &[INTERMEDIATE, HIDDEN])?,
            );
            weights.insert(
                format!("{p}.mlp.down_proj.weight"),
                random(rng, &[HIDDEN, INTERMEDIATE])?,
            );
        } else {
            weights.insert(
                format!("{p}.mlp.gate.weight"),
                random(rng, &[EXPERTS, HIDDEN])?,
            );
            weights.insert(
                format!("{p}.mlp.gate.e_score_correction_bias"),
                random(rng, &[EXPERTS])?,
            );
            weights.insert(
                format!("{p}.mlp.shared_experts.gate_proj.weight"),
                random(rng, &[MOE_INTERMEDIATE, HIDDEN])?,
            );
            weights.insert(
                format!("{p}.mlp.shared_experts.up_proj.weight"),
                random(rng, &[MOE_INTERMEDIATE, HIDDEN])?,
            );
            weights.insert(
                format!("{p}.mlp.shared_experts.down_proj.weight"),
                random(rng, &[HIDDEN, MOE_INTERMEDIATE])?,
            );
            for e in 0..EXPERTS {
                weights.insert(
                    format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                    random(rng, &[MOE_INTERMEDIATE, HIDDEN])?,
                );
                weights.insert(
                    format!("{p}.mlp.experts.{e}.up_proj.weight"),
                    random(rng, &[MOE_INTERMEDIATE, HIDDEN])?,
                );
                weights.insert(
                    format!("{p}.mlp.experts.{e}.down_proj.weight"),
                    random(rng, &[HIDDEN, MOE_INTERMEDIATE])?,
                );
            }
        }
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_deepseek2_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(deepseek2()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises HunYuan Dense post-RoPE Q/K norms (`query_layernorm`/`key_layernorm`),
// dynamic NTK-alpha RoPE scaling, and tied embeddings.
pub(crate) fn hunyuan_dense() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let config = serde_json::json!({
        "architectures": ["HunYuanDenseV1ForCausalLM"],
        "model_type": "hunyuan_v1_dense",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "hidden_act": "silu",
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10_000.0,
        "rope_scaling": {"rope_type": "dynamic", "factor": 1.0, "alpha": 50.0},
        "tie_word_embeddings": true,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 16);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.query_layernorm.weight"),
            near_one(rng, &[HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.key_layernorm.weight"),
            near_one(rng, &[HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.mlp.gate_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_hunyuan_dense_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(hunyuan_dense()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises Mamba 1 (`backbone.*`, `A_log` -> `-exp`, `conv1d` squeeze, and tied `lm_head` deduplication).
pub(crate) fn mamba() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let (d_inner, d_state, d_conv, dt_rank) = (2 * HIDDEN, 16usize, 4usize, 2usize);
    let config = serde_json::json!({
        "architectures": ["MambaForCausalLM"],
        "model_type": "mamba",
        "vocab_size": VOCAB,
        "pad_vocab_size_multiple": 2,
        "hidden_size": HIDDEN,
        "intermediate_size": d_inner,
        "state_size": d_state,
        "conv_kernel": d_conv,
        "time_step_rank": dt_rank,
        "num_hidden_layers": LAYERS,
        "layer_norm_epsilon": 1e-5,
        "tie_word_embeddings": true,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 17);
    let emb = random(rng, &[VOCAB, HIDDEN])?;
    let mut weights = HashMap::from([
        ("backbone.embeddings.weight".to_string(), emb.clone()),
        (
            "backbone.norm_f.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        ("lm_head.weight".to_string(), emb),
    ]);
    for i in 0..LAYERS {
        let p = format!("backbone.layers.{i}");
        weights.insert(format!("{p}.norm.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(
            format!("{p}.mixer.in_proj.weight"),
            random(rng, &[2 * d_inner, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mixer.conv1d.weight"),
            random(rng, &[d_inner, 1, d_conv])?,
        );
        weights.insert(format!("{p}.mixer.conv1d.bias"), random(rng, &[d_inner])?);
        weights.insert(
            format!("{p}.mixer.x_proj.weight"),
            random(rng, &[dt_rank + 2 * d_state, d_inner])?,
        );
        weights.insert(
            format!("{p}.mixer.dt_proj.weight"),
            random(rng, &[d_inner, dt_rank])?,
        );
        weights.insert(format!("{p}.mixer.dt_proj.bias"), random(rng, &[d_inner])?);
        weights.insert(
            format!("{p}.mixer.A_log"),
            random(rng, &[d_inner, d_state])?,
        );
        weights.insert(format!("{p}.mixer.D"), near_one(rng, &[d_inner])?);
        weights.insert(
            format!("{p}.mixer.out_proj.weight"),
            random(rng, &[HIDDEN, d_inner])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_mamba_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(mamba()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises Falcon-H1 parallel Attention + Mamba-2, bare `ffn_norm`, `ssm_norm` group reshape,
// and folded muP multipliers (including 5-band `mamba.in_proj`).
pub(crate) fn falcon_h1() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    let (d_ssm, d_head, d_state, d_conv, n_groups) = (32usize, 8usize, 16usize, 4usize, 2usize);
    let n_mamba_heads = d_ssm / d_head;
    let conv_dim = d_ssm + 2 * n_groups * d_state;
    let config = serde_json::json!({
        "architectures": ["FalconH1ForCausalLM"],
        "model_type": "falcon_h1",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "mamba_d_ssm": d_ssm,
        "mamba_d_head": d_head,
        "mamba_d_state": d_state,
        "mamba_d_conv": d_conv,
        "mamba_n_groups": n_groups,
        "mamba_n_heads": n_mamba_heads,
        "mamba_expand": 1,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-5,
        "rope_theta": 100_000.0,
        "hidden_act": "silu",
        "attention_in_multiplier": 0.5,
        "attention_out_multiplier": 1.25,
        "key_multiplier": 2.0,
        "ssm_in_multiplier": 0.5,
        "ssm_out_multiplier": 1.5,
        "mlp_multipliers": [0.75, 1.25],
        "ssm_multipliers": [0.5, 1.5, 2.0, 0.25, 1.25],
        "embedding_multiplier": 2.0,
        "lm_head_multiplier": 0.5,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 18);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        (
            "model.final_layernorm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.pre_ff_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.mamba.in_proj.weight"),
            random(rng, &[d_ssm + conv_dim + n_mamba_heads, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.mamba.conv1d.weight"),
            random(rng, &[conv_dim, 1, d_conv])?,
        );
        weights.insert(format!("{p}.mamba.conv1d.bias"), random(rng, &[conv_dim])?);
        weights.insert(format!("{p}.mamba.dt_bias"), random(rng, &[n_mamba_heads])?);
        weights.insert(format!("{p}.mamba.A_log"), random(rng, &[n_mamba_heads])?);
        weights.insert(format!("{p}.mamba.D"), near_one(rng, &[n_mamba_heads])?);
        weights.insert(format!("{p}.mamba.norm.weight"), near_one(rng, &[d_ssm])?);
        weights.insert(
            format!("{p}.mamba.out_proj.weight"),
            random(rng, &[HIDDEN, d_ssm])?,
        );
        weights.insert(
            format!("{p}.feed_forward.gate_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.feed_forward.up_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.feed_forward.down_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_falcon_h1_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(falcon_h1()?.path(), Some(DEFAULT_PRE_TOKENIZER)).await
}

// Exercises Jamba hybrid Mamba 1 (with dt/B/C RMSNorms) + NoPE Attention + Dense/MoE layers
// and SentencePiece vocabulary.
pub(crate) fn jamba() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    write_synthetic_spm(dir.path(), VOCAB)?;
    let (expand, d_state, d_conv, dt_rank) = (2usize, 16usize, 4usize, 2usize);
    let d_inner = expand * HIDDEN;
    let config = serde_json::json!({
        "architectures": ["JambaForCausalLM"],
        "model_type": "jamba",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 2,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "attn_layer_offset": 1,
        "attn_layer_period": 2,
        "expert_layer_offset": 1,
        "expert_layer_period": 2,
        "num_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "mamba_expand": expand,
        "mamba_d_state": d_state,
        "mamba_d_conv": d_conv,
        "mamba_dt_rank": dt_rank,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 19);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        (
            "model.final_layernorm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
        // Layer 0: Mamba 1 + dense
        (
            "model.layers.0.input_layernorm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        (
            "model.layers.0.pre_ff_layernorm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        (
            "model.layers.0.mamba.in_proj.weight".to_string(),
            random(rng, &[2 * d_inner, HIDDEN])?,
        ),
        (
            "model.layers.0.mamba.conv1d.weight".to_string(),
            random(rng, &[d_inner, 1, d_conv])?,
        ),
        (
            "model.layers.0.mamba.conv1d.bias".to_string(),
            random(rng, &[d_inner])?,
        ),
        (
            "model.layers.0.mamba.x_proj.weight".to_string(),
            random(rng, &[dt_rank + 2 * d_state, d_inner])?,
        ),
        (
            "model.layers.0.mamba.dt_proj.weight".to_string(),
            random(rng, &[d_inner, dt_rank])?,
        ),
        (
            "model.layers.0.mamba.dt_proj.bias".to_string(),
            random(rng, &[d_inner])?,
        ),
        (
            "model.layers.0.mamba.dt_layernorm.weight".to_string(),
            near_one(rng, &[dt_rank])?,
        ),
        (
            "model.layers.0.mamba.b_layernorm.weight".to_string(),
            near_one(rng, &[d_state])?,
        ),
        (
            "model.layers.0.mamba.c_layernorm.weight".to_string(),
            near_one(rng, &[d_state])?,
        ),
        (
            "model.layers.0.mamba.A_log".to_string(),
            random(rng, &[d_inner, d_state])?,
        ),
        (
            "model.layers.0.mamba.D".to_string(),
            near_one(rng, &[d_inner])?,
        ),
        (
            "model.layers.0.mamba.out_proj.weight".to_string(),
            random(rng, &[HIDDEN, d_inner])?,
        ),
        (
            "model.layers.0.feed_forward.gate_proj.weight".to_string(),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        ),
        (
            "model.layers.0.feed_forward.up_proj.weight".to_string(),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        ),
        (
            "model.layers.0.feed_forward.down_proj.weight".to_string(),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        ),
        // Layer 1: Attention + MoE
        (
            "model.layers.1.input_layernorm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        (
            "model.layers.1.pre_ff_layernorm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        (
            "model.layers.1.self_attn.q_proj.weight".to_string(),
            random(rng, &[HEADS * HEAD_DIM, HIDDEN])?,
        ),
        (
            "model.layers.1.self_attn.k_proj.weight".to_string(),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        ),
        (
            "model.layers.1.self_attn.v_proj.weight".to_string(),
            random(rng, &[KV_HEADS * HEAD_DIM, HIDDEN])?,
        ),
        (
            "model.layers.1.self_attn.o_proj.weight".to_string(),
            random(rng, &[HIDDEN, HEADS * HEAD_DIM])?,
        ),
        (
            "model.layers.1.feed_forward.router.weight".to_string(),
            random(rng, &[EXPERTS, HIDDEN])?,
        ),
    ]);
    for e in 0..EXPERTS {
        weights.insert(
            format!("model.layers.1.feed_forward.experts.{e}.gate_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("model.layers.1.feed_forward.experts.{e}.up_proj.weight"),
            random(rng, &[INTERMEDIATE, HIDDEN])?,
        );
        weights.insert(
            format!("model.layers.1.feed_forward.experts.{e}.down_proj.weight"),
            random(rng, &[HIDDEN, INTERMEDIATE])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_jamba_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(jamba()?.path(), None).await
}

pub(crate) fn write_synthetic_rwkv_vocab(dir: &Path, vocab: usize) -> anyhow::Result<()> {
    let mut text = String::new();
    for i in 1..vocab {
        if i == 261 {
            text.push_str("261 '\\n\\n' 2\n");
        } else {
            let s = format!("t{i}");
            text.push_str(&format!("{i} '{s}' {}\n", s.len()));
        }
    }
    std::fs::write(dir.join("rwkv_vocab_v20230424.txt"), text)?;
    Ok(())
}

// Exercises RWKV-6 Finch (`rwkv.blocks.*`, 5-way fused lerp, transposed `time_maa_w1/w2`,
// `time_decay_w1/w2`, and RWKV World tokenizer).
pub(crate) fn rwkv6() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    write_synthetic_rwkv_vocab(dir.path(), VOCAB)?;
    let (hs, ff, tm_d, td_d) = (16usize, 96usize, 32usize, 64usize);
    let nh = HIDDEN / hs;
    let config = serde_json::json!({
        "architectures": ["Rwkv6ForCausalLM"],
        "model_type": "rwkv6",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": ff,
        "num_hidden_layers": LAYERS,
        "head_size": hs,
        "layer_norm_epsilon": 1e-5,
        "rescale_every": 0,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 20);
    let mut weights = HashMap::from([
        (
            "rwkv.embeddings.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        (
            "rwkv.blocks.0.pre_ln.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        (
            "rwkv.blocks.0.pre_ln.bias".to_string(),
            random(rng, &[HIDDEN])?,
        ),
        ("rwkv.ln_out.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("rwkv.ln_out.bias".to_string(), random(rng, &[HIDDEN])?),
        ("head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("rwkv.blocks.{i}");
        weights.insert(format!("{p}.ln1.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.ln1.bias"), random(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.ln2.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.ln2.bias"), random(rng, &[HIDDEN])?);
        for tag in ["x", "w", "k", "v", "r", "g"] {
            weights.insert(
                format!("{p}.attention.time_maa_{tag}"),
                random(rng, &[1, 1, HIDDEN])?,
            );
        }
        weights.insert(
            format!("{p}.attention.time_maa_w1"),
            random(rng, &[HIDDEN, 5 * tm_d])?,
        );
        weights.insert(
            format!("{p}.attention.time_maa_w2"),
            random(rng, &[5, tm_d, HIDDEN])?,
        );
        weights.insert(format!("{p}.attention.time_faaaa"), random(rng, &[nh, hs])?);
        weights.insert(
            format!("{p}.attention.time_decay"),
            random(rng, &[1, 1, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.attention.time_decay_w1"),
            random(rng, &[HIDDEN, td_d])?,
        );
        weights.insert(
            format!("{p}.attention.time_decay_w2"),
            random(rng, &[td_d, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.attention.key.weight"),
            random(rng, &[HIDDEN, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.attention.value.weight"),
            random(rng, &[HIDDEN, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.attention.receptance.weight"),
            random(rng, &[HIDDEN, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.attention.gate.weight"),
            random(rng, &[HIDDEN, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.attention.ln_x.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(format!("{p}.attention.ln_x.bias"), random(rng, &[HIDDEN])?);
        weights.insert(
            format!("{p}.attention.output.weight"),
            random(rng, &[HIDDEN, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.feed_forward.time_maa_k"),
            random(rng, &[1, 1, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.feed_forward.time_maa_r"),
            random(rng, &[1, 1, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.feed_forward.key.weight"),
            random(rng, &[ff, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.feed_forward.receptance.weight"),
            random(rng, &[HIDDEN, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.feed_forward.value.weight"),
            random(rng, &[HIDDEN, ff])?,
        );
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_rwkv6_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(rwkv6()?.path(), None).await
}

// Exercises RWKV-7 Goose in fla-hub layout (`_lora.lora.*`, 6-way fused lerp, layer-0 dummy `v`
// mirrored from `a`, flattened `r_k`, and RWKV World tokenizer).
pub(crate) fn rwkv7() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_common_files(dir.path())?;
    write_synthetic_rwkv_vocab(dir.path(), VOCAB)?;
    let (hd, ff, rank) = (16usize, 128usize, 32usize);
    let nh = HIDDEN / hd;
    let config = serde_json::json!({
        "architectures": ["RWKV7ForCausalLM"],
        "model_type": "rwkv7",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": ff,
        "num_hidden_layers": LAYERS,
        "head_dim": hd,
        "norm_eps": 1e-5,
        "decay_low_rank_dim": rank,
        "a_low_rank_dim": rank,
        "v_low_rank_dim": rank,
        "gate_low_rank_dim": rank,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED ^ 21);
    let mut weights = HashMap::from([
        (
            "model.embeddings.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        (
            "model.layers.0.pre_norm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        (
            "model.layers.0.pre_norm.bias".to_string(),
            random(rng, &[HIDDEN])?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        ("model.norm.bias".to_string(), random(rng, &[HIDDEN])?),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        weights.insert(format!("{p}.attn_norm.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.attn_norm.bias"), random(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.ffn_norm.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.ffn_norm.bias"), random(rng, &[HIDDEN])?);
        for tag in ["r", "w", "k", "v", "a", "g"] {
            weights.insert(format!("{p}.attn.x_{tag}"), random(rng, &[1, 1, HIDDEN])?);
        }
        for (name, has_bias) in [("w", true), ("a", true), ("v", true), ("g", false)] {
            if name == "v" && i == 0 {
                continue;
            }
            weights.insert(
                format!("{p}.attn.{name}_lora.lora.0.weight"),
                random(rng, &[rank, HIDDEN])?,
            );
            weights.insert(
                format!("{p}.attn.{name}_lora.lora.2.weight"),
                random(rng, &[HIDDEN, rank])?,
            );
            if has_bias {
                weights.insert(
                    format!("{p}.attn.{name}_lora.lora.2.bias"),
                    random(rng, &[HIDDEN])?,
                );
            }
        }
        weights.insert(format!("{p}.attn.k_k"), random(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.attn.k_a"), random(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.attn.r_k"), random(rng, &[nh, hd])?);
        weights.insert(
            format!("{p}.attn.r_proj.weight"),
            random(rng, &[HIDDEN, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.attn.k_proj.weight"),
            random(rng, &[HIDDEN, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.attn.v_proj.weight"),
            random(rng, &[HIDDEN, HIDDEN])?,
        );
        weights.insert(
            format!("{p}.attn.o_proj.weight"),
            random(rng, &[HIDDEN, HIDDEN])?,
        );
        weights.insert(format!("{p}.attn.g_norm.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.attn.g_norm.bias"), random(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.ffn.x_k"), random(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.ffn.key.weight"), random(rng, &[ff, HIDDEN])?);
        weights.insert(format!("{p}.ffn.value.weight"), random(rng, &[HIDDEN, ff])?);
    }
    save_weights(dir.path(), weights)?;
    Ok(dir)
}

#[tokio::test]
async fn converted_rwkv7_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    assert_converted_matches_checkpoint(rwkv7()?.path(), None).await
}
