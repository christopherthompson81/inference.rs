//! Tiny random-weight DeepSeek-V4 in the published files' layout: their tensor names, stored types and config keys, FP8
//! E4M3 weights with a scale for each 128x128 block, and experts in MXFP4 (V4-Flash, V4-Pro) or FP8 (V4-Flash-Base).

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(any(feature = "cuda", feature = "vulkan"))]
use inference::PagedCacheType;
use inference::{IsqType, Model, ModelDType, PagedAttentionMetaBuilder, TextModelBuilder};
use inference_models_deepseek::deepseek_v4::{DeepseekV4, DeepseekV4Config};
use inference_models_deepseek::deepseek_v4_mtp::CHECKPOINT_ISQ;
use inference_models_deepseek::loaders::DeepSeekV4Loader;
use inference_nn::{
    device_map::DummyDeviceMapper,
    loaders::IsqModelLoader,
    model::{IsqModel, NormalLoadingMetadata},
    paged_attention::AttentionImplementation,
    utils::varbuilder_utils::{DeviceForLoadTensor, from_mmaped_safetensors},
};
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};
use regex::Regex;
use safetensors::{Dtype, View};

use crate::tiny_harness::{
    ReferenceLogits, assert_decode_close, assert_matches_reference_logits, convert_hf_to_gguf,
    greedy_decode, load_gguf_cpu, load_hf_cpu, max_abs_diff, near_one as near_one_std,
    prompt_logprobs, rand_tensor, run_transformers_reference, total_drafts, transformers_golden,
};

#[path = "../support/traces.rs"]
pub(crate) mod traces;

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
const GGUF: &str = "deepseek_v4_published.gguf";

pub(crate) const VOCAB: usize = 266;
// more than one block and more than one MXFP4 group wide
pub(crate) const HIDDEN: usize = 160;
pub(crate) const MOE_INTER: usize = 64;
pub(crate) const HEADS: usize = 4;
pub(crate) const HEAD_DIM: usize = 64;
pub(crate) const Q_LORA: usize = 32;
pub(crate) const QK_ROPE: usize = 16;
pub(crate) const O_GROUPS: usize = 2;
pub(crate) const O_LORA: usize = 128;
pub(crate) const HC_MULT: usize = 4;
const EXPERTS: usize = 4;
const TOP_K_EXPERTS: usize = 2;
const HASH_LAYERS: usize = 2;
const INDEX_HEADS: usize = 8;
const INDEX_HEAD_DIM: usize = 64;
const SPARSE_TOPK: usize = 4;
// more than the prompt compresses to, so that every entry is kept
const DENSE_TOPK: usize = 64;
// as the published files, which list one ratio more than the model has layers
const COMPRESS_RATIOS: [usize; 5] = [0, 128, 4, 4, 0];
const LAYERS: usize = COMPRESS_RATIOS.len() - 1;

// each row of an n-gram table has scales of its own
const ENGRAM_TABLE: &str = ".engram.embed.weight";
const FP8_BLOCK: usize = 128;
const E4M3_MAX: f32 = 448.0;
const E8M0_BIAS: i32 = 127;
const MXFP4_GROUP: usize = 32;
const MXFP4_MAX: f32 = 6.0;
const MXFP4_VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
const MXFP4_SIGN: u8 = 8;

const WEIGHT_STD: f32 = 0.05;
const WEIGHT_SEED: u64 = 0xD504_F4F8;
const PROMPT_LEN: usize = 134;
pub(crate) const PROMPT_ROWS: usize = 8;
pub(crate) const DECODE_STEPS: usize = 6;
pub(crate) const CPU_TOL: f32 = 1e-4;
#[cfg(feature = "cuda")]
const CUDA_TOL: f32 = 1e-1;
#[cfg(feature = "vulkan")]
const VULKAN_TOL: f32 = 1e-1;
const DECODED_TOL: f32 = 1e-4;
const UQFF_FILE: &str = "model.uqff";
const UQFF_DRAFTS: usize = 2;
// Q8_0 against the reference's own weights
const Q8_0_TOL: f32 = 3e-1;
// FP8 weights reload as f32, and Q8_0 kernels round the activations that differ in their last bits
const Q8_0_DECODE_TOL: f32 = 1e-3;
// 8-bit K/V moves the sparse attention's picks a little further than f32 K/V on CUDA does
#[cfg(any(feature = "cuda", feature = "vulkan"))]
const QUANTIZED_KV_TOL: f32 = 2e-1;
#[cfg(feature = "cuda")]
const DECODED_CUDA_TOL: f32 = 1e-3;
#[cfg(feature = "cuda")]
const CACHED_EXPERTS: usize = 2;
#[cfg(feature = "vulkan")]
const DECODED_VULKAN_TOL: f32 = 2e-2;

/// How a published checkpoint stores the routed experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpertDtype {
    /// MXFP4 with E8M0 scales, beside FP8 weights with E8M0 scales.
    Fp4,
    /// FP8 as every other weight, all with F32 scales.
    Fp8,
}

impl ExpertDtype {
    fn name(self) -> &'static str {
        match self {
            Self::Fp4 => "fp4",
            Self::Fp8 => "fp8",
        }
    }
}

/// A tensor as a file stores it, for the types `DType` lacks.
pub(crate) struct Stored {
    pub(crate) dtype: Dtype,
    pub(crate) shape: Vec<usize>,
    data: Vec<u8>,
}

impl From<&Tensor> for Stored {
    fn from(tensor: &Tensor) -> Self {
        Self {
            dtype: View::dtype(&tensor),
            shape: tensor.dims().to_vec(),
            data: View::data(&tensor).into_owned(),
        }
    }
}

impl View for &Stored {
    fn dtype(&self) -> Dtype {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }
    fn data_len(&self) -> usize {
        self.data.len()
    }
}

/// The smallest power of two at least `value`, as an E8M0 code.
fn e8m0_at_least(value: f32) -> u8 {
    (value.log2().ceil() as i32 + E8M0_BIAS) as u8
}

fn e8m0_value(code: u8) -> f32 {
    2f32.powi(i32::from(code) - E8M0_BIAS)
}

/// The FP8 codes of a weight, their scales, and the values they stand for.
fn pack_fp8(
    weight: &Tensor,
    [high, wide]: [usize; 2],
    e8m0: bool,
) -> anyhow::Result<(Stored, Stored, Tensor)> {
    let (rows, cols) = weight.dims2()?;
    let grid = (rows.div_ceil(high), cols.div_ceil(wide));
    let block = |i: usize| i / cols / high * grid.1 + i % cols / wide;
    let mut values = weight.flatten_all()?.to_vec1::<f32>()?;
    let mut scales = vec![0f32; grid.0 * grid.1];
    for (i, value) in values.iter().enumerate() {
        scales[block(i)] = scales[block(i)].max(value.abs() / E4M3_MAX);
    }
    let codes = scales
        .iter()
        .copied()
        .map(e8m0_at_least)
        .collect::<Vec<_>>();
    let scale = if e8m0 {
        scales = codes.iter().copied().map(e8m0_value).collect();
        Stored {
            dtype: Dtype::F8_E8M0,
            shape: vec![grid.0, grid.1],
            data: codes,
        }
    } else {
        Stored::from(&Tensor::from_slice(&scales, grid, &Device::Cpu)?)
    };
    for (i, value) in values.iter_mut().enumerate() {
        *value /= scales[block(i)];
    }
    let codes = Tensor::from_vec(values, (rows, cols), &Device::Cpu)?.to_dtype(DType::F8E4M3)?;
    let mut decoded = codes
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    for (i, value) in decoded.iter_mut().enumerate() {
        *value *= scales[block(i)];
    }
    let decoded = Tensor::from_vec(decoded, (rows, cols), &Device::Cpu)?;
    Ok((Stored::from(&codes), scale, decoded))
}

/// As [`pack_fp8`], in MXFP4: two codes to a byte, the first in the low nibble.
fn pack_mxfp4(weight: &Tensor) -> anyhow::Result<(Stored, Stored, Tensor)> {
    let (rows, cols) = weight.dims2()?;
    anyhow::ensure!(cols.is_multiple_of(MXFP4_GROUP), "{cols} columns");
    let values = weight.flatten_all()?.to_vec1::<f32>()?;
    let (mut packed, mut scales, mut decoded) = (Vec::new(), Vec::new(), Vec::new());
    for group in values.as_chunks::<MXFP4_GROUP>().0 {
        let max = group.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = e8m0_at_least(max / MXFP4_MAX);
        scales.push(scale);
        let scale = e8m0_value(scale);
        let codes = group
            .iter()
            .map(|v| {
                let far = |code: &usize| (MXFP4_VALUES[*code] - v.abs() / scale).abs();
                let code = (0..MXFP4_VALUES.len())
                    .min_by(|a, b| far(a).total_cmp(&far(b)))
                    .expect("eight codes");
                let sign = if *v < 0.0 { -1.0 } else { 1.0 };
                decoded.push(sign * MXFP4_VALUES[code] * scale);
                code as u8 | if *v < 0.0 { MXFP4_SIGN } else { 0 }
            })
            .collect::<Vec<_>>();
        packed.extend(codes.as_chunks::<2>().0.iter().map(|[a, b]| a | b << 4));
    }
    Ok((
        Stored {
            dtype: Dtype::I8,
            shape: vec![rows, cols / 2],
            data: packed,
        },
        Stored {
            dtype: Dtype::F8_E8M0,
            shape: vec![rows, cols / MXFP4_GROUP],
            data: scales,
        },
        Tensor::from_vec(decoded, (rows, cols), &Device::Cpu)?,
    ))
}

fn is_fp8_weight(name: &str) -> bool {
    const FP8_MODULES: [&str; 8] = [
        "wq_a",
        "wq_b",
        "wkv",
        "wo_a",
        "wo_b",
        "e_proj",
        "h_proj",
        "main_proj",
    ];
    let Some(module) = name.strip_suffix(".weight") else {
        return false;
    };
    module.contains(".shared_experts.")
        || !module.contains(".compressor.")
            && FP8_MODULES
                .iter()
                .any(|m| module.ends_with(&format!(".{m}")))
}

fn is_f32(name: &str) -> bool {
    name.contains("hc_")
        || [".attn_sink", ".ape", ".gate.bias", ".gate.bias_vl"]
            .iter()
            .any(|suffix| name.ends_with(suffix))
}

/// F32 weights under their published names as the published files store them, and the values that leaves them.
pub(crate) fn publish(
    weights: &HashMap<String, Tensor>,
    experts: ExpertDtype,
) -> anyhow::Result<(HashMap<String, Stored>, HashMap<String, Tensor>)> {
    publish_in_blocks(weights, experts, FP8_BLOCK)
}

/// As [`publish`], with a scale for each `block` by `block` weights.
pub(crate) fn publish_in_blocks(
    weights: &HashMap<String, Tensor>,
    experts: ExpertDtype,
    block: usize,
) -> anyhow::Result<(HashMap<String, Stored>, HashMap<String, Tensor>)> {
    let (mut stored, mut decoded) = (HashMap::new(), HashMap::new());
    for (name, weight) in weights {
        let expert = name.contains(".experts.");
        let (codes, scale, values) = if expert && experts == ExpertDtype::Fp4 {
            pack_mxfp4(weight)?
        } else if expert || is_fp8_weight(name) {
            pack_fp8(weight, [block; 2], experts == ExpertDtype::Fp4)?
        } else if name.ends_with(ENGRAM_TABLE) {
            pack_fp8(weight, [1, block], true)?
        } else {
            let weight = if weight.dtype() == DType::I64 {
                weight.clone()
            } else if is_f32(name) {
                weight.to_dtype(DType::F32)?
            } else {
                weight.to_dtype(DType::BF16)?
            };
            stored.insert(name.clone(), Stored::from(&weight));
            decoded.insert(name.clone(), weight);
            continue;
        };
        let module = name.strip_suffix(".weight").expect("a module's weight");
        stored.insert(format!("{module}.scale"), scale);
        stored.insert(name.clone(), codes);
        decoded.insert(name.clone(), values);
    }
    Ok((stored, decoded))
}

/// The published `quantization_config`, with the key that says how the experts are stored.
pub(crate) fn set_quantization(config: &mut serde_json::Value, experts: ExpertDtype) {
    config["expert_dtype"] = experts.name().into();
    config["quantization_config"] = serde_json::json!({
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "scale_fmt": "ue8m0",
        "weight_block_size": [FP8_BLOCK, FP8_BLOCK]
    });
}

pub(crate) fn save_stored(stored: &HashMap<String, Stored>, dir: &Path) -> anyhow::Result<()> {
    safetensors::serialize_to_file(stored, None, &dir.join("model.safetensors"))?;
    Ok(())
}

pub(crate) struct Weights {
    pub(crate) rng: StdRng,
    pub(crate) tensors: HashMap<String, Tensor>,
}

impl Weights {
    /// A weight whose blocks and groups differ in size, so that each needs its own scale.
    pub(crate) fn matrix(&mut self, name: String, rows: usize, cols: usize) -> anyhow::Result<()> {
        const SIZES: [f32; 3] = [0.5, 1.0, 2.0];
        let mut values = rand_tensor(&mut self.rng, &[rows, cols], WEIGHT_STD)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (i, value) in values.iter_mut().enumerate() {
            let (r, c) = (i / cols, i % cols);
            let block = r / FP8_BLOCK + 2 * (c / FP8_BLOCK);
            *value *= SIZES[(block + 1) % SIZES.len()] * SIZES[(r + c / MXFP4_GROUP) % SIZES.len()];
        }
        let weight = Tensor::from_vec(values, (rows, cols), &Device::Cpu)?;
        self.tensors.insert(format!("{name}.weight"), weight);
        Ok(())
    }

    fn norm(&mut self, name: String, size: usize) -> anyhow::Result<()> {
        let norm = near_one_std(&mut self.rng, &[size], 0.1)?;
        self.tensors.insert(format!("{name}.weight"), norm);
        Ok(())
    }

    fn rand(&mut self, name: String, shape: &[usize], std: f32) -> anyhow::Result<()> {
        let tensor = rand_tensor(&mut self.rng, shape, std)?;
        self.tensors.insert(name, tensor);
        Ok(())
    }

    fn hyper(&mut self, name: String, mixes: usize, scales: usize) -> anyhow::Result<()> {
        self.rand(format!("{name}_fn"), &[mixes, HC_MULT * HIDDEN], WEIGHT_STD)?;
        self.rand(format!("{name}_base"), &[mixes], 0.2)?;
        let scale = (rand_tensor(&mut self.rng, &[scales], 0.2)? + 0.5)?;
        self.tensors.insert(format!("{name}_scale"), scale);
        Ok(())
    }

    fn compressor(&mut self, name: String, ratio: usize, dim: usize) -> anyhow::Result<()> {
        // a CSA compressor's windows overlap
        let width = if ratio == FP8_BLOCK { dim } else { 2 * dim };
        self.matrix(format!("{name}.wkv"), width, HIDDEN)?;
        self.matrix(format!("{name}.wgate"), width, HIDDEN)?;
        self.rand(format!("{name}.ape"), &[ratio, width], 0.2)?;
        self.norm(format!("{name}.norm"), dim)
    }

    fn block(&mut self, p: &str, ratio: usize, hash_layer: Option<usize>) -> anyhow::Result<()> {
        self.norm(format!("{p}.attn_norm"), HIDDEN)?;
        self.norm(format!("{p}.ffn_norm"), HIDDEN)?;
        self.hyper(format!("{p}.hc_attn"), (2 + HC_MULT) * HC_MULT, 3)?;
        self.hyper(format!("{p}.hc_ffn"), (2 + HC_MULT) * HC_MULT, 3)?;

        let a = format!("{p}.attn");
        self.matrix(format!("{a}.wq_a"), Q_LORA, HIDDEN)?;
        self.norm(format!("{a}.q_norm"), Q_LORA)?;
        self.matrix(format!("{a}.wq_b"), HEADS * HEAD_DIM, Q_LORA)?;
        self.matrix(format!("{a}.wkv"), HEAD_DIM, HIDDEN)?;
        self.norm(format!("{a}.kv_norm"), HEAD_DIM)?;
        self.matrix(
            format!("{a}.wo_a"),
            O_GROUPS * O_LORA,
            HEADS * HEAD_DIM / O_GROUPS,
        )?;
        self.matrix(format!("{a}.wo_b"), HIDDEN, O_GROUPS * O_LORA)?;
        self.rand(format!("{a}.attn_sink"), &[HEADS], 0.2)?;
        if ratio != 0 {
            self.compressor(format!("{a}.compressor"), ratio, HEAD_DIM)?;
        }
        if ratio == 4 {
            let indexer = format!("{a}.indexer");
            self.compressor(format!("{indexer}.compressor"), ratio, INDEX_HEAD_DIM)?;
            self.matrix(
                format!("{indexer}.wq_b"),
                INDEX_HEADS * INDEX_HEAD_DIM,
                Q_LORA,
            )?;
            self.matrix(format!("{indexer}.weights_proj"), INDEX_HEADS, HIDDEN)?;
        }

        let m = format!("{p}.ffn");
        self.matrix(format!("{m}.gate"), EXPERTS, HIDDEN)?;
        if let Some(layer) = hash_layer {
            let experts = (0..VOCAB)
                .flat_map(|token| {
                    let first = (token + layer) % EXPERTS;
                    [first as i64, ((first + 1 + token % 3) % EXPERTS) as i64]
                })
                .collect::<Vec<_>>();
            let experts = Tensor::from_vec(experts, (VOCAB, TOP_K_EXPERTS), &Device::Cpu)?;
            self.tensors.insert(format!("{m}.gate.tid2eid"), experts);
        } else {
            self.rand(format!("{m}.gate.bias"), &[EXPERTS], 0.3)?;
        }
        let experts = (0..EXPERTS).map(|e| format!("{m}.experts.{e}"));
        for mlp in experts.chain([format!("{m}.shared_experts")]) {
            self.matrix(format!("{mlp}.w1"), MOE_INTER, HIDDEN)?;
            self.matrix(format!("{mlp}.w2"), HIDDEN, MOE_INTER)?;
            self.matrix(format!("{mlp}.w3"), MOE_INTER, HIDDEN)?;
        }
        Ok(())
    }
}

/// Every weight of the tiny model in F32, its MTP layer included, under the published names.
fn tiny_weights() -> anyhow::Result<HashMap<String, Tensor>> {
    let mut w = Weights {
        rng: StdRng::seed_from_u64(WEIGHT_SEED),
        tensors: HashMap::new(),
    };
    w.rand("embed.weight".into(), &[VOCAB, HIDDEN], 0.15)?;
    w.rand("head.weight".into(), &[VOCAB, HIDDEN], 0.15)?;
    w.norm("norm".into(), HIDDEN)?;
    w.hyper("hc_head".into(), HC_MULT, 1)?;
    for (layer, &ratio) in COMPRESS_RATIOS[..LAYERS].iter().enumerate() {
        w.block(
            &format!("layers.{layer}"),
            ratio,
            (layer < HASH_LAYERS).then_some(layer),
        )?;
    }
    w.block("mtp.0", 0, None)?;
    w.norm("mtp.0.enorm".into(), HIDDEN)?;
    w.norm("mtp.0.hnorm".into(), HIDDEN)?;
    w.norm("mtp.0.norm".into(), HIDDEN)?;
    w.matrix("mtp.0.e_proj".into(), HIDDEN, HIDDEN)?;
    w.matrix("mtp.0.h_proj".into(), HIDDEN, HIDDEN)?;
    w.hyper("mtp.0.hc_head".into(), HC_MULT, 1)?;
    Ok(w.tensors)
}

fn tiny_config(index_topk: usize) -> serde_json::Value {
    let mut config = serde_json::json!({
        "architectures": ["DeepseekV4ForCausalLM"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 0,
        "compress_ratios": COMPRESS_RATIOS,
        "compress_rope_theta": 160000,
        "eos_token_id": 1,
        "hc_eps": 1e-6,
        "hc_mult": HC_MULT,
        "hc_sinkhorn_iters": 20,
        "head_dim": HEAD_DIM,
        "hidden_act": "silu",
        "hidden_size": HIDDEN,
        "index_head_dim": INDEX_HEAD_DIM,
        "index_n_heads": INDEX_HEADS,
        "index_topk": index_topk,
        "initializer_range": 0.02,
        "max_position_embeddings": 512,
        "model_type": "deepseek_v4",
        "moe_intermediate_size": MOE_INTER,
        "n_routed_experts": EXPERTS,
        "n_shared_experts": 1,
        "norm_topk_prob": true,
        "num_attention_heads": HEADS,
        "num_experts_per_tok": TOP_K_EXPERTS,
        "num_hash_layers": HASH_LAYERS,
        "num_hidden_layers": LAYERS,
        "num_key_value_heads": 1,
        "num_nextn_predict_layers": 1,
    });
    // apart, since one `json!` of every key passes the macro's recursion limit
    let rest = serde_json::json!({
        "o_groups": O_GROUPS,
        "o_lora_rank": O_LORA,
        "q_lora_rank": Q_LORA,
        "qk_rope_head_dim": QK_ROPE,
        "rms_norm_eps": 1e-6,
        "rope_scaling": {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 4,
            "original_max_position_embeddings": 128,
            "type": "yarn"
        },
        "rope_theta": 10000,
        "routed_scaling_factor": 1.5,
        "scoring_func": "sqrtsoftplus",
        "sliding_window": 8,
        "swiglu_limit": 2.0,
        "tie_word_embeddings": false,
        "topk_method": "noaux_tc",
        "torch_dtype": "bfloat16",
        "use_cache": true,
        "vocab_size": VOCAB
    });
    let rest = rest.as_object().expect("an object").clone();
    config.as_object_mut().expect("an object").extend(rest);
    config
}

pub(crate) fn checkpoint_dir(config: &serde_json::Value) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    Ok(dir)
}

struct Tiny {
    published: tempfile::TempDir,
    /// The same values with no quantization.
    decoded: tempfile::TempDir,
}

fn build_tiny(experts: ExpertDtype, index_topk: usize) -> anyhow::Result<Tiny> {
    let mut config = tiny_config(index_topk);
    let decoded = checkpoint_dir(&config)?;
    set_quantization(&mut config, experts);
    let published = checkpoint_dir(&config)?;
    let mut weights = tiny_weights()?;
    if experts == ExpertDtype::Fp8 {
        // V4-Flash-Base repeats the model's own embeddings and head under its MTP layer
        for (copy, own) in [("emb.tok_emb", "embed"), ("head", "head")] {
            let own = weights[&format!("{own}.weight")].clone();
            weights.insert(format!("mtp.0.{copy}.weight"), own);
        }
    }
    let (stored, values) = publish(&weights, experts)?;
    save_stored(&stored, published.path())?;
    inference_tensor::safetensors::save(&values, decoded.path().join("model.safetensors"))?;
    Ok(Tiny { published, decoded })
}

pub(crate) fn prompt() -> Vec<u32> {
    (0..PROMPT_LEN)
        .map(|i| ((i * 7 + 3) % (VOCAB - 2) + 2) as u32)
        .collect()
}

fn reference(
    experts: ExpertDtype,
    index_topk: usize,
    dir: &Path,
) -> anyhow::Result<ReferenceLogits> {
    let kept = if index_topk == DENSE_TOPK {
        "_dense"
    } else {
        ""
    };
    transformers_golden(&format!("deepseek_v4_{}{kept}", experts.name()), || {
        run_transformers_reference(
            "deepseek_v4",
            &serde_json::json!({
                "ckpt_dir": dir.to_string_lossy(),
                "prompt": prompt(),
                "prompt_rows": PROMPT_ROWS,
                "decode_steps": DECODE_STEPS,
            }),
        )
    })
}

// the reference's cache is F32, ours F16 by default, and it rounds no activations, as our CPU kernels do to int8: enough
// to change what the sparse attention picks
pub(crate) fn exact_cpu() {
    unsafe {
        std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1");
        std::env::set_var(inference_tensor::quantized::CPU_EXACT_ENV, "1");
    }
}

pub(crate) async fn load_on(dir: &Path, device: &str, paged: bool) -> anyhow::Result<Model> {
    let mut builder = TextModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device(device);
    if paged {
        builder = builder.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
    }
    Ok(builder.build().await?)
}

async fn check_on(device: &str, index_topk: usize, tol: f32) -> anyhow::Result<()> {
    for experts in [ExpertDtype::Fp4, ExpertDtype::Fp8] {
        let tiny = build_tiny(experts, index_topk)?;
        let reference = reference(experts, index_topk, tiny.published.path())?;
        for paged in [false, true] {
            let label = format!("deepseek_v4 {} {device} paged={paged}", experts.name());
            let model = load_on(tiny.published.path(), device, paged).await?;
            assert_matches_reference_logits(&label, &model, &prompt(), &reference, tol).await?;
        }
    }
    Ok(())
}

/// The GPU kernels round activations. The sparse attention turns that into other entries kept, so there it keeps all of
/// them; the same values unpacked agree on CUDA to 1e-5 with it sparse.
#[cfg(any(feature = "cuda", feature = "vulkan"))]
async fn check_on_gpu(device: &str, tol: f32, decoded_tol: f32) -> anyhow::Result<()> {
    check_on(device, DENSE_TOPK, tol).await?;
    for experts in [ExpertDtype::Fp4, ExpertDtype::Fp8] {
        let tiny = build_tiny(experts, SPARSE_TOPK)?;
        let reference = reference(experts, SPARSE_TOPK, tiny.published.path())?;
        let label = format!("deepseek_v4 {} decoded {device}", experts.name());
        let model = load_on(tiny.decoded.path(), device, true).await?;
        assert_matches_reference_logits(&label, &model, &prompt(), &reference, decoded_tol).await?;
    }
    Ok(())
}

#[tokio::test]
async fn published_layout_matches_transformers() -> anyhow::Result<()> {
    exact_cpu();
    check_on("cpu", SPARSE_TOPK, CPU_TOL).await
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn published_layout_cuda_matches_transformers() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    check_on_gpu("cuda:0", CUDA_TOL, DECODED_CUDA_TOL).await
}

/// FP4 experts in host memory: the CPU runs the ones the GPU does not cache.
#[cfg(feature = "cuda")]
#[tokio::test]
async fn offloaded_fp4_experts_match_transformers() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let tiny = build_tiny(ExpertDtype::Fp4, DENSE_TOPK)?;
    let reference = reference(ExpertDtype::Fp4, DENSE_TOPK, tiny.published.path())?;
    for (cache, tol) in [
        (None, CUDA_TOL),
        (Some(PagedCacheType::Unquantized), CUDA_TOL),
        // what an offloaded model stores by default
        (Some(PagedCacheType::Auto), QUANTIZED_KV_TOL),
    ] {
        let mut builder = TextModelBuilder::new(tiny.published.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_device("cuda:0")
            .with_moe_expert_cache(CACHED_EXPERTS);
        if let Some(cache) = cache {
            let paged = PagedAttentionMetaBuilder::default().with_paged_cache_type(cache);
            builder = builder.with_paged_attn(paged.build()?);
        }
        let model = builder.build().await?;
        let label = format!("deepseek_v4 fp4 offloaded, K/V {cache:?}");
        assert_matches_reference_logits(&label, &model, &prompt(), &reference, tol).await?;
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn published_layout_vulkan_matches_transformers() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    check_on_gpu("vulkan:0", VULKAN_TOL, DECODED_VULKAN_TOL).await
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn quantized_kv_on_vulkan_matches_transformers() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let tiny = build_tiny(ExpertDtype::Fp4, DENSE_TOPK)?;
    let reference = reference(ExpertDtype::Fp4, DENSE_TOPK, tiny.published.path())?;
    let cache = PagedCacheType::Quant { k: 8, v: 8 };
    let paged = PagedAttentionMetaBuilder::default().with_paged_cache_type(cache);
    let model = TextModelBuilder::new(tiny.published.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(paged.build()?)
        .build()
        .await?;
    let label = format!("deepseek_v4 fp4 vulkan, K/V {cache}");
    let tol = QUANTIZED_KV_TOL;
    assert_matches_reference_logits(&label, &model, &prompt(), &reference, tol).await?;
    Ok(())
}

#[tokio::test]
async fn published_layout_converts_to_gguf() -> anyhow::Result<()> {
    exact_cpu();
    for experts in [ExpertDtype::Fp4, ExpertDtype::Fp8] {
        let tiny = build_tiny(experts, SPARSE_TOPK)?;
        let reference = reference(experts, SPARSE_TOPK, tiny.published.path())?;
        let gguf = tempfile::tempdir()?;
        convert_hf_to_gguf(
            tiny.published.path(),
            &gguf.path().join(GGUF),
            "deepseek-v3",
        )?;
        let label = format!("deepseek_v4 {} GGUF", experts.name());
        let model = load_gguf_cpu(gguf.path(), GGUF, tiny.published.path(), true).await?;
        assert_matches_reference_logits(&label, &model, &prompt(), &reference, CPU_TOL).await?;
    }
    Ok(())
}

pub(crate) fn load_model(dir: &Path) -> anyhow::Result<DeepseekV4> {
    load_model_with(dir, None)
}

pub(crate) fn load_model_with(dir: &Path, drafter: Option<&Path>) -> anyhow::Result<DeepseekV4> {
    let config = std::fs::read_to_string(dir.join("config.json"))?;
    let mut config = DeepseekV4Config::from_json(&config)?;
    config.mtp = true;
    config.checkpoint_dir = Some(dir.to_string_lossy().into_owned());
    config.mtp_checkpoint = drafter.map(|path| path.to_string_lossy().into_owned());
    let vb = from_mmaped_safetensors(
        vec![dir.join("model.safetensors")],
        Some(DType::F32),
        &Device::Cpu,
        Vec::new(),
        true,
        None,
        |_| true,
        Arc::new(|_| DeviceForLoadTensor::Base),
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
        &config,
        vb,
        meta,
        AttentionImplementation::Eager,
    )?)
}

/// Every tensor of the checkpoint goes into a UQFF, quantized or beside those that are, under its own name.
#[test]
fn uqff_leaves_no_tensor_out() -> anyhow::Result<()> {
    let loader = DeepSeekV4Loader;
    for experts in [ExpertDtype::Fp4, ExpertDtype::Fp8] {
        let tiny = build_tiny(experts, SPARSE_TOPK)?;
        let model = load_model(tiny.published.path())?;
        let experts_only = model.residual_tensors_moe_experts_only();
        for (quantized, residual) in [
            (loader.isq_layer_regexes("")?, model.residual_tensors()),
            (
                loader.isq_layer_regexes_moqe("")?,
                experts_only.expect("a mixture of experts"),
            ),
        ] {
            assert_residual_is_the_rest(tiny.decoded.path(), &quantized, residual)?;
        }
    }
    Ok(())
}

/// `residual` holds each of the checkpoint's tensors that `quantized` does not name, and no other.
pub(crate) fn assert_residual_is_the_rest(
    checkpoint: &Path,
    quantized: &[Regex],
    residual: Vec<(String, Tensor)>,
) -> anyhow::Result<()> {
    let mut residual = residual.into_iter().collect::<HashMap<_, _>>();
    let stored =
        inference_tensor::safetensors::load(checkpoint.join("model.safetensors"), &Device::Cpu)?;
    for (name, tensor) in stored {
        // V4-Flash-Base's second copies of the embeddings and the head
        let copy = ["mtp.0.emb.tok_emb.weight", "mtp.0.head.weight"].contains(&name.as_str());
        if copy || quantized.iter().any(|layer| layer.is_match(&name)) {
            continue;
        }
        let kept = residual
            .remove(&name)
            .ok_or_else(|| anyhow::anyhow!("{name} is left out"))?;
        anyhow::ensure!(kept.dims() == tensor.dims(), "{name}: {:?}", kept.shape());
        let same = if tensor.dtype() == DType::F8E8M0 {
            kept.data() == tensor.data()
        } else {
            let values = |t: &Tensor| t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
            values(&kept)? == values(&tensor)?
        };
        anyhow::ensure!(same, "{name} changed");
    }
    anyhow::ensure!(residual.is_empty(), "not stored: {:?}", residual.keys());
    Ok(())
}

async fn uqff_reload_on(device: &str) -> anyhow::Result<()> {
    exact_cpu();
    // a CUDA build has no paged attention on the CPU, which MTP needs
    let paged = device != "cpu" || cfg!(not(any(feature = "cuda", feature = "vulkan")));
    for experts in [ExpertDtype::Fp4, ExpertDtype::Fp8] {
        let tiny = build_tiny(experts, DENSE_TOPK)?;
        let reference = reference(experts, DENSE_TOPK, tiny.published.path())?;
        for experts_only in [false, true] {
            let written = tempfile::tempdir()?;
            let load = async |dir: &Path, uqff: Option<PathBuf>| -> anyhow::Result<Model> {
                let mut builder = TextModelBuilder::new(dir.to_string_lossy())
                    .with_dtype(ModelDType::F32)
                    .with_device(device);
                builder = match uqff {
                    Some(file) => builder.from_uqff(vec![file]),
                    None => builder
                        .with_isq(IsqType::Q8_0)
                        .write_uqff(written.path().join(UQFF_FILE)),
                };
                if experts_only {
                    builder = builder.with_mixture_qexperts_isq();
                }
                if paged {
                    builder = builder
                        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
                        .with_builtin_mtp(Some(UQFF_DRAFTS));
                }
                Ok(builder.build().await?)
            };
            let label = format!(
                "deepseek_v4 {} UQFF {device} experts_only={experts_only}",
                experts.name()
            );
            let model = load(tiny.published.path(), None).await?;
            assert_matches_reference_logits(&label, &model, &prompt(), &reference, Q8_0_TOL)
                .await?;
            let logits = prompt_logprobs(&model, &prompt()).await?;
            let answer = greedy_decode(&model, &prompt(), DECODE_STEPS).await?;
            drop(model);

            for entry in std::fs::read_dir(tiny.published.path())? {
                let path = entry?.path();
                let copy = written.path().join(path.file_name().expect("a file"));
                if !copy.exists() && path.extension().is_none_or(|ext| ext != "safetensors") {
                    std::fs::copy(&path, copy)?;
                }
            }
            let file = traces::uqff_files(written.path())?[0].clone();
            // the checkpoint's own path names its packed weights, by a config the UQFF's load leaves out
            let model = load(tiny.published.path(), Some(file.clone())).await?;
            let diff = max_abs_diff(&logits, &prompt_logprobs(&model, &prompt()).await?);
            anyhow::ensure!(
                diff < CPU_TOL,
                "{label}: off by {diff} beside its checkpoint"
            );
            drop(model);

            let model = load(written.path(), Some(file)).await?;
            let diff = max_abs_diff(&logits, &prompt_logprobs(&model, &prompt()).await?);
            eprintln!("{label}: reload off by {diff:.3e}");
            anyhow::ensure!(diff < CPU_TOL, "{label}: reload off by {diff}");
            let reloaded = greedy_decode(&model, &prompt(), DECODE_STEPS).await?;
            assert_decode_close(&label, &answer, &reloaded, Q8_0_DECODE_TOL)?;
            anyhow::ensure!(!paged || total_drafts(&model)? > 0, "{label}: no drafts");
        }
    }
    Ok(())
}

#[tokio::test]
async fn uqff_reloads_as_written() -> anyhow::Result<()> {
    uqff_reload_on("cpu").await
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn uqff_reloads_as_written_cuda() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    uqff_reload_on("cuda:0").await
}

/// The MTP layer has no reference in transformers, so its packed weights are held to the same values unpacked.
#[test]
fn published_mtp_layer_matches_its_decoded_weights() -> anyhow::Result<()> {
    const TOKENS: usize = 5;
    exact_cpu();
    for experts in [ExpertDtype::Fp4, ExpertDtype::Fp8] {
        let tiny = build_tiny(experts, SPARSE_TOPK)?;
        let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED);
        let embeds = rand_tensor(rng, &[1, TOKENS, HIDDEN], 1.0)?;
        let hidden = rand_tensor(rng, &[1, TOKENS, HC_MULT, HIDDEN], 1.0)?;
        let logits = |dir: &Path| -> anyhow::Result<Vec<f32>> {
            let (logits, _) = load_model(dir)?.mtp_draft_logits_direct(&embeds, &hidden, &[0])?;
            Ok(logits.flatten_all()?.to_vec1()?)
        };
        let diff = max_abs_diff(
            &logits(tiny.published.path())?,
            &logits(tiny.decoded.path())?,
        );
        eprintln!("deepseek_v4 {} MTP logits: {diff:.3e}", experts.name());
        anyhow::ensure!(
            diff < DECODED_TOL,
            "{experts:?}: MTP logits differ by {diff}"
        );
    }
    Ok(())
}

async fn drafts_change_nothing_on(device: &str, tol: f32) -> anyhow::Result<()> {
    for experts in [ExpertDtype::Fp4, ExpertDtype::Fp8] {
        let tiny = build_tiny(experts, DENSE_TOPK)?;
        let dir = tiny.published.path();
        let plain = load_on(dir, device, true).await?;
        let drafting = TextModelBuilder::new(dir.to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_device(device)
            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
            .with_builtin_mtp(Some(2))
            .build()
            .await?;
        let plain = greedy_decode(&plain, &prompt(), DECODE_STEPS).await?;
        let drafted = greedy_decode(&drafting, &prompt(), DECODE_STEPS).await?;
        assert_decode_close("published MTP vs plain", &plain, &drafted, tol)?;
    }
    Ok(())
}

// a CUDA build has no paged attention on the CPU, which MTP needs
#[cfg(not(any(feature = "cuda", feature = "vulkan")))]
#[tokio::test]
async fn published_mtp_layer_drafts() -> anyhow::Result<()> {
    exact_cpu();
    drafts_change_nothing_on("cpu", CPU_TOL).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn published_mtp_layer_drafts_on_metal() -> anyhow::Result<()> {
    drafts_change_nothing_on("metal:0", CPU_TOL).await
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn published_mtp_layer_drafts_cuda() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    drafts_change_nothing_on("cuda:0", CUDA_TOL).await
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn published_mtp_layer_drafts_vulkan() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    drafts_change_nothing_on("vulkan:0", VULKAN_TOL).await
}

pub(crate) const DSPARK_STAGES: usize = 3;
pub(crate) const DSPARK_BLOCK: usize = 5;
const DSPARK_TAPS: [usize; 3] = [1, 2, 3];
pub(crate) const DSPARK_RANK: usize = 32;
pub(crate) const DSPARK_NOISE: usize = VOCAB - 1;
// one within the window of 8, one past it
const DSPARK_FIRST_ROWS: [usize; 2] = [5, 11];
const DSPARK_ANCHORS: [u32; 3] = [17, 4, 201];

/// The tiny model with a DSpark drafter in place of its MTP layer.
fn dspark_weights() -> anyhow::Result<HashMap<String, Tensor>> {
    let mut w = Weights {
        rng: StdRng::seed_from_u64(WEIGHT_SEED + 1),
        tensors: tiny_weights()?,
    };
    w.tensors.retain(|name, _| {
        !["enorm", "hnorm", "e_proj", "h_proj", "norm"]
            .iter()
            .any(|module| name.starts_with(&format!("mtp.0.{module}.")))
            && !name.starts_with("mtp.0.hc_head")
    });
    for stage in 1..DSPARK_STAGES {
        w.block(&format!("mtp.{stage}"), 0, None)?;
    }
    w.matrix("mtp.0.main_proj".into(), HIDDEN, DSPARK_TAPS.len() * HIDDEN)?;
    w.norm("mtp.0.main_norm".into(), HIDDEN)?;
    let last = format!("mtp.{}", DSPARK_STAGES - 1);
    w.norm(format!("{last}.norm"), HIDDEN)?;
    w.hyper(format!("{last}.hc_head"), HC_MULT, 1)?;
    for name in ["markov_w1", "markov_w2"] {
        let name = format!("{last}.markov_head.{name}.weight");
        w.rand(name, &[VOCAB, DSPARK_RANK], 0.3)?;
    }
    w.rand(
        format!("{last}.confidence_head.proj.weight"),
        &[1, HIDDEN + DSPARK_RANK],
        0.1,
    )?;
    Ok(w.tensors)
}

fn build_dspark(experts: ExpertDtype) -> anyhow::Result<tempfile::TempDir> {
    dspark_checkpoint(experts, &dspark_weights()?)
}

fn dspark_checkpoint(
    experts: ExpertDtype,
    weights: &HashMap<String, Tensor>,
) -> anyhow::Result<tempfile::TempDir> {
    let mut config = tiny_config(DENSE_TOPK);
    config["compress_ratios"] = [&COMPRESS_RATIOS[..LAYERS], &[0; DSPARK_STAGES]]
        .concat()
        .into();
    config["dspark_block_size"] = DSPARK_BLOCK.into();
    config["dspark_noise_token_id"] = DSPARK_NOISE.into();
    config["dspark_target_layer_ids"] = DSPARK_TAPS.to_vec().into();
    config["dspark_markov_rank"] = DSPARK_RANK.into();
    set_quantization(&mut config, experts);
    let dir = checkpoint_dir(&config)?;
    save_stored(&publish(weights, experts)?.0, dir.path())?;
    Ok(dir)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct BlockDraft {
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
}

/// Each sequence's drafts, after every row its context grows by.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct BlockDrafts {
    sequences: Vec<Vec<BlockDraft>>,
}

/// The drafter alone as llama.cpp's converter lays it out: its `dflash` architecture, the experts of a layer stacked.
/// V4.1's drafter carries its hyper-connection weights and is told by the layer that reads a tapped state.
pub(crate) fn write_dspark_gguf(
    weights: &HashMap<String, Tensor>,
    taps: &[usize],
    path: &Path,
) -> anyhow::Result<()> {
    use inference_tensor::quantized::{GgmlDType, QTensor, gguf_file};
    const BLOCK: [(&str, &str); 21] = [
        ("attn_norm.weight", "attn_norm.weight"),
        ("ffn_norm.weight", "ffn_norm.weight"),
        ("hc_attn_fn", "hc_attn_fn.weight"),
        ("hc_attn_base", "hc_attn_base.weight"),
        ("hc_attn_scale", "hc_attn_scale.weight"),
        ("hc_ffn_fn", "hc_ffn_fn.weight"),
        ("hc_ffn_base", "hc_ffn_base.weight"),
        ("hc_ffn_scale", "hc_ffn_scale.weight"),
        ("attn.attn_sink", "attn_sinks.weight"),
        ("attn.wq_a.weight", "attn_q_a.weight"),
        ("attn.wq_b.weight", "attn_q_b.weight"),
        ("attn.q_norm.weight", "attn_q_a_norm.weight"),
        ("attn.wkv.weight", "attn_kv.weight"),
        ("attn.kv_norm.weight", "attn_kv_a_norm.weight"),
        ("attn.wo_a.weight", "attn_output_a.weight"),
        ("attn.wo_b.weight", "attn_output_b.weight"),
        ("ffn.gate.weight", "ffn_gate_inp.weight"),
        ("ffn.gate.bias", "exp_probs_b.bias"),
        ("ffn.shared_experts.w1.weight", "ffn_gate_shexp.weight"),
        ("ffn.shared_experts.w2.weight", "ffn_down_shexp.weight"),
        ("ffn.shared_experts.w3.weight", "ffn_up_shexp.weight"),
    ];
    const EXPERT: [(&str, &str); 3] = [
        ("w1", "ffn_gate_exps"),
        ("w2", "ffn_down_exps"),
        ("w3", "ffn_up_exps"),
    ];
    const ROOT: [(usize, &str, &str); 11] = [
        (0, "main_proj.weight", "fc.weight"),
        (0, "main_norm.weight", "enc.output_norm.weight"),
        (2, "norm.weight", "output_norm.weight"),
        (2, "hc_head_fn", "output_hc_fn.weight"),
        (2, "hc_head_base", "output_hc_base.weight"),
        (2, "hc_head_scale", "output_hc_scale.weight"),
        (2, "markov_head.markov_w1.weight", "markov_w1.weight"),
        (2, "markov_head.markov_w2.weight", "markov_w2.weight"),
        (2, "markov_head.embed.weight", "markov_w1.weight"),
        (2, "markov_head.head.weight", "markov_w2.weight"),
        (2, "confidence_head.proj.weight", "conf_proj.weight"),
    ];
    let mut tensors = Vec::new();
    let mut add = |name: String, tensor: &Tensor| -> anyhow::Result<()> {
        let tensor = tensor.to_dtype(DType::F32)?;
        tensors.push((name, QTensor::quantize(&tensor, GgmlDType::F32)?));
        Ok(())
    };
    for (stage, ours, theirs) in ROOT {
        if let Some(tensor) = weights.get(&format!("mtp.{stage}.{ours}")) {
            add(theirs.to_string(), tensor)?;
        }
    }
    let experts = weights["mtp.0.ffn.gate.bias"].elem_count();
    for stage in 0..DSPARK_STAGES {
        for (ours, theirs) in BLOCK {
            let tensor = &weights[&format!("mtp.{stage}.{ours}")];
            add(format!("blk.{stage}.{theirs}"), tensor)?;
        }
        for (ours, theirs) in EXPERT {
            let experts = (0..experts)
                .map(|e| &weights[&format!("mtp.{stage}.ffn.experts.{e}.{ours}.weight")])
                .collect::<Vec<_>>();
            let stacked = Tensor::stack(&experts, 0)?;
            add(format!("blk.{stage}.{theirs}.weight"), &stacked)?;
        }
    }
    let count = |value: usize| gguf_file::Value::U32(u32::try_from(value).expect("a small count"));
    let carried = !weights.contains_key("mtp.2.hc_head_fn");
    let offset = usize::from(!carried);
    let taps = taps.iter().map(|tap| count(tap + offset)).collect();
    let metadata = [
        (
            "general.architecture",
            gguf_file::Value::String("dflash".into()),
        ),
        ("dflash.block_count", count(DSPARK_STAGES)),
        ("dflash.block_size", count(DSPARK_BLOCK)),
        ("dflash.expert_count", count(experts)),
        ("dflash.expert_used_count", count(experts / 2)),
        ("dflash.hyper_connection.count", count(HC_MULT)),
        (
            "dflash.hyper_connection.single_pass",
            gguf_file::Value::Bool(carried),
        ),
        ("dflash.target_layers", gguf_file::Value::Array(taps)),
        ("tokenizer.ggml.mask_token_id", count(DSPARK_NOISE)),
    ];
    let metadata = metadata.iter().map(|(k, v)| (*k, v)).collect::<Vec<_>>();
    let tensors = tensors
        .iter()
        .map(|(n, t)| (n.as_str(), t))
        .collect::<Vec<_>>();
    gguf_file::write(&mut std::fs::File::create(path)?, &metadata, &tensors)?;
    Ok(())
}

/// Two sequences of other lengths drafted together, as the published code drafts each alone.
#[test]
fn dspark_drafts_as_published() -> anyhow::Result<()> {
    exact_cpu();
    let checkpoint = build_dspark(ExpertDtype::Fp4)?;
    let (tapped, golden) = dspark_reference("deepseek_v4_dspark", checkpoint.path())?;

    // a model without a drafter of its own beside the GGUF, and beside the checkpoint with one
    let plain = build_tiny(ExpertDtype::Fp4, DENSE_TOPK)?;
    let gguf = checkpoint.path().join("drafter.gguf");
    let (_, decoded) = publish(&dspark_weights()?, ExpertDtype::Fp4)?;
    write_dspark_gguf(&decoded, &DSPARK_TAPS, &gguf)?;
    let of_checkpoint = checkpoint.path().join("drafter");
    std::fs::create_dir(&of_checkpoint)?;
    for file in ["config.json", "model.safetensors"] {
        std::fs::copy(checkpoint.path().join(file), of_checkpoint.join(file))?;
    }
    for (label, model, tol) in [
        ("own", load_model(checkpoint.path())?, CPU_TOL),
        (
            "gguf",
            load_model_with(plain.published.path(), Some(&gguf))?,
            CPU_TOL,
        ),
    ] {
        check_dspark(label, &model, &tapped, &golden, tol)?;
    }
    // a drafter from another checkpoint is quantized on loading, as the model's own is here
    let model = load_model_with(plain.published.path(), Some(&of_checkpoint))?;
    let prior = inference_quant::get_immediate_isq();
    inference_quant::set_immediate_isq(
        Some(CHECKPOINT_ISQ),
        vec![Regex::new(r"^mtp\.")?],
        inference_quant::IsqCaptureMode::Immediate,
    );
    let own = load_model(checkpoint.path());
    inference_quant::set_immediate_isq_params(prior);
    let (own, other) = (
        draft_dspark(&own?, &tapped)?,
        draft_dspark(&model, &tapped)?,
    );
    for ((sequence, step, own), (_, _, other)) in own.iter().zip(&other) {
        let diff = max_abs_diff(&own.logits.concat(), &other.logits.concat());
        let rounded = &golden.sequences[*sequence][*step].logits;
        let rounding = max_abs_diff(&own.logits.concat(), &rounded.concat());
        eprintln!("quantized sequence {sequence} step {step}: {diff:.3e}, rounding {rounding:.3e}");
        anyhow::ensure!(diff < CPU_TOL && own.tokens == other.tokens);
        anyhow::ensure!(rounding > CPU_TOL, "the drafter was not quantized");
    }
    Ok(())
}

/// The states two sequences' drafter reads, and what the published code drafts from them.
pub(crate) fn dspark_reference(
    mode: &str,
    checkpoint: &Path,
) -> anyhow::Result<(HashMap<String, Tensor>, BlockDrafts)> {
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED + 2);
    let tapped = DSPARK_FIRST_ROWS
        .iter()
        .enumerate()
        .map(|(i, first)| {
            let rows = first + DSPARK_ANCHORS.len();
            let shape = [1, rows, DSPARK_TAPS.len() * HIDDEN];
            Ok((format!("sequence{i}"), rand_tensor(&mut rng, &shape, 1.0)?))
        })
        .collect::<anyhow::Result<HashMap<_, _>>>()?;
    let golden: BlockDrafts = transformers_golden(mode, || {
        let path = checkpoint.join("tapped");
        inference_tensor::safetensors::save(&tapped, &path)?;
        run_transformers_reference(
            mode,
            &serde_json::json!({
                "ckpt_dir": checkpoint.to_string_lossy(),
                "tapped": path.to_string_lossy(),
                "first_rows": DSPARK_FIRST_ROWS,
                "anchors": DSPARK_ANCHORS,
            }),
        )
    })?;
    Ok((tapped, golden))
}

/// `(sequence, step, drafts)` over the tapped rows.
fn draft_dspark(
    model: &DeepseekV4,
    tapped: &HashMap<String, Tensor>,
) -> anyhow::Result<Vec<(usize, usize, BlockDraft)>> {
    let drafter = model.dspark().expect("the checkpoint's drafter");
    let rows = |sequence: usize, from: usize, count: usize| {
        tapped[&format!("sequence{sequence}")].narrow(1, from, count)
    };
    for (sequence, &first) in DSPARK_FIRST_ROWS.iter().enumerate() {
        // rows a refused draft left behind are written over
        drafter.extend(sequence, 0, &rows(sequence, 0, first + 1)?)?;
    }
    let mut drafts = Vec::new();
    for (step, &anchor) in DSPARK_ANCHORS.iter().enumerate() {
        for (sequence, &first) in DSPARK_FIRST_ROWS.iter().enumerate() {
            drafter.extend(sequence, first + step, &rows(sequence, first + step, 1)?)?;
        }
        let (tokens, logits) =
            model.dspark_draft(drafter, &[0, 1], &[anchor; 2], DSPARK_BLOCK, |logits| {
                logits.argmax(1)?.to_vec1::<u32>()
            })?;
        for (sequence, (tokens, logits)) in
            tokens.into_iter().zip(logits.to_vec3::<f32>()?).enumerate()
        {
            drafts.push((sequence, step, BlockDraft { tokens, logits }));
        }
    }
    Ok(drafts)
}

pub(crate) fn check_dspark(
    label: &str,
    model: &DeepseekV4,
    tapped: &HashMap<String, Tensor>,
    golden: &BlockDrafts,
    tol: f32,
) -> anyhow::Result<()> {
    for (sequence, step, drafts) in draft_dspark(model, tapped)? {
        let golden = &golden.sequences[sequence][step];
        let diff = max_abs_diff(&drafts.logits.concat(), &golden.logits.concat());
        eprintln!("{label} sequence {sequence} step {step}: {diff:.3e}");
        anyhow::ensure!(
            diff < tol,
            "{label} sequence {sequence} step {step}: {diff}"
        );
        anyhow::ensure!(
            drafts.tokens == golden.tokens,
            "{:?}, {:?}",
            drafts.tokens,
            golden.tokens
        );
    }
    Ok(())
}

/// Drafts of the whole block leave the answer alone, and those of a drafter that knows the answer are taken.
async fn dspark_changes_nothing_on(device: &str, tol: f32) -> anyhow::Result<()> {
    for experts in [ExpertDtype::Fp4, ExpertDtype::Fp8] {
        dspark_changes_nothing(
            device,
            &dspark_weights()?,
            ["markov_w1", "markov_w2"],
            |weights| dspark_checkpoint(experts, weights),
            tol,
        )
        .await?;
    }
    Ok(())
}

pub(crate) async fn dspark_changes_nothing(
    device: &str,
    weights: &HashMap<String, Tensor>,
    [embed, head]: [&str; 2],
    checkpoint: impl Fn(&HashMap<String, Tensor>) -> anyhow::Result<tempfile::TempDir>,
    tol: f32,
) -> anyhow::Result<()> {
    const STEPS: usize = 24;
    // over the head's own logits
    const KNOWN: f32 = 40.0;
    let random = checkpoint(weights)?;
    let plain = load_on(random.path(), device, true).await?;
    let expected = greedy_decode(&plain, &prompt(), STEPS).await?;
    drop(plain);
    // the Markov head alone tells the first tokens' successors
    let mut weights = weights.clone();
    let last = format!("mtp.{}.markov_head", DSPARK_STAGES - 1);
    let mut known = vec![vec![0f32; DSPARK_RANK]; VOCAB];
    let mut next = known.clone();
    let mut successor = HashMap::new();
    for (slot, pair) in expected.windows(2).take(DSPARK_RANK).enumerate() {
        let (token, after) = (pair[0].0 as usize, pair[1].0 as usize);
        if known[token].iter().all(|&value| value == 0.) {
            known[token][slot] = KNOWN;
            next[after][slot] = 1.0;
            successor.insert(token, after);
        }
    }
    let tokens = expected
        .iter()
        .map(|step| step.0 as usize)
        .collect::<Vec<_>>();
    let mut foreseen = 0;
    // the step after the prompt drafts nothing
    let mut at = 1;
    while at + 1 < tokens.len() {
        let hits = tokens[at..]
            .windows(2)
            .take(DSPARK_BLOCK)
            .take_while(|pair| successor.get(&pair[0]) == Some(&pair[1]))
            .count();
        at += hits + 1;
        // the last round is counted after the answer is out
        if at + 1 < tokens.len() {
            foreseen += hits;
        }
    }
    weights.insert(
        format!("{last}.{embed}.weight"),
        Tensor::new(known, &Device::Cpu)?,
    );
    weights.insert(
        format!("{last}.{head}.weight"),
        Tensor::new(next, &Device::Cpu)?,
    );
    let knowing = checkpoint(&weights)?;
    for (label, dir, knows) in [("random", &random, false), ("knowing", &knowing, true)] {
        let drafting = TextModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_device(device)
            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
            .with_builtin_mtp(Some(DSPARK_BLOCK))
            .build()
            .await?;
        let drafted = greedy_decode(&drafting, &prompt(), STEPS).await?;
        assert_decode_close(
            &format!("{label} DSpark vs plain"),
            &expected,
            &drafted,
            tol,
        )?;
        let stats = drafting.speculative_stats()?.data;
        let made: usize = stats.iter().map(|m| m.draft_tokens_proposed).sum();
        let taken: usize = stats.iter().map(|m| m.draft_tokens_accepted).sum();
        eprintln!("{label}: {taken} of {made} drafts taken, {foreseen} foreseen");
        anyhow::ensure!(made > taken, "{label}: no draft was refused");
        anyhow::ensure!(
            !knows || (foreseen > 0 && taken >= foreseen),
            "{label}: {taken} of {made} taken, {foreseen} foreseen"
        );
    }
    Ok(())
}

// a CUDA build has no paged attention on the CPU, which drafting needs
#[cfg(not(any(feature = "cuda", feature = "vulkan")))]
#[tokio::test]
async fn dspark_drafts() -> anyhow::Result<()> {
    exact_cpu();
    dspark_changes_nothing_on("cpu", CPU_TOL).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn dspark_drafts_on_metal() -> anyhow::Result<()> {
    dspark_changes_nothing_on("metal:0", CPU_TOL).await
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn dspark_drafts_cuda() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    dspark_changes_nothing_on("cuda:0", CUDA_TOL).await
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn dspark_drafts_vulkan() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    dspark_changes_nothing_on("vulkan:0", VULKAN_TOL).await
}

/// V4-Flash-DSpark and Vision-Exp hold a DSpark drafter under `mtp.`: no part of the model, and no MTP layer.
#[tokio::test]
async fn dspark_drafter_tensors_are_no_mtp_layer() -> anyhow::Result<()> {
    exact_cpu();
    let tiny = build_tiny(ExpertDtype::Fp4, SPARSE_TOPK)?;
    let reference = reference(ExpertDtype::Fp4, SPARSE_TOPK, tiny.published.path())?;
    let dir = tiny.published.path();
    save_stored(&publish(&dspark_weights()?, ExpertDtype::Fp4)?.0, dir)?;

    let model = load_hf_cpu(dir, true).await?;
    let label = "deepseek_v4 beside a DSpark drafter";
    assert_matches_reference_logits(label, &model, &prompt(), &reference, CPU_TOL).await?;
    let gguf = tempfile::tempdir()?;
    convert_hf_to_gguf(dir, &gguf.path().join(GGUF), "deepseek-v3")?;
    let model = load_gguf_cpu(gguf.path(), GGUF, dir, true).await?;
    let label = "deepseek_v4 GGUF converted beside a DSpark drafter";
    assert_matches_reference_logits(label, &model, &prompt(), &reference, CPU_TOL).await?;
    let error = TextModelBuilder::new(dir.to_string_lossy())
        .with_device("cpu")
        .with_builtin_mtp(Some(2))
        .build()
        .await
        .err()
        .expect("a DSpark drafter must not load without its config");
    let error = format!("{error:?}");
    anyhow::ensure!(error.contains("DSpark"), "{error}");
    Ok(())
}

#[test]
fn codes_without_their_scale_are_refused() -> anyhow::Result<()> {
    for experts in [ExpertDtype::Fp4, ExpertDtype::Fp8] {
        let tiny = build_tiny(experts, SPARSE_TOPK)?;
        let dir = tiny.published.path();
        let (mut stored, _) = publish(&tiny_weights()?, experts)?;
        for module in [
            "layers.0.attn.wq_a",
            "layers.0.attn.wo_a",
            "layers.2.attn.indexer.wq_b",
            "layers.2.ffn.shared_experts.w1",
            "layers.2.ffn.experts.0.w1",
            "layers.2.ffn.experts.1.w2",
            "mtp.0.e_proj",
        ] {
            let name = format!("{module}.scale");
            let scale = stored.remove(&name).expect("a published scale");
            save_stored(&stored, dir)?;
            let error = load_model(dir)
                .err()
                .unwrap_or_else(|| panic!("{experts:?} {module} loaded without its scale"));
            let error = format!("{error:?}");
            anyhow::ensure!(error.contains(module), "{module}: {error}");
            let gguf = tempfile::tempdir()?;
            let error = convert_hf_to_gguf(dir, &gguf.path().join(GGUF), "deepseek-v3")
                .err()
                .unwrap_or_else(|| panic!("{experts:?} {module} converted without its scale"));
            anyhow::ensure!(format!("{error:?}").contains(module), "{module}: {error:?}");
            stored.insert(name, scale);
        }
    }
    Ok(())
}
