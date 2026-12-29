//! llama.cpp `dflash` GGUF drafters: the config from their metadata, their tensors under the checkpoint's names, and
//! their quantized projections in their own blocks (stacked by rows where the drafter fuses projections).

use std::path::Path;
use std::sync::Arc;

use inference_quant::{
    GgufArchive, GgufBindingMap, GgufRawMatMul, GgufTensorBinding, GgufType, GgufWeightSource,
    QuantMethod, RawGgufTensor, ShardedVarBuilder,
};
use inference_tensor::quantized::gguf_file::Value;
use inference_tensor::{D, DType, Device, Result, Tensor};

pub(super) const ARCHITECTURE: &str = "dflash";
// tensors only a GGUF stacks: a DSpark block's mask rows, and the taps' norms
pub(super) const MASK_EMBEDDINGS: &str = "mask_embeddings";
pub(super) const TAP_NORM_ROWS: &str = "tap_norms";
const DFLASH2_ARCHITECTURE: &str = "DFlash2DraftModel";
const DFLASH_ARCHITECTURE: &str = "DFlashDraftModel";
const SLIDING: &str = "sliding_attention";
const FULL: &str = "full_attention";
const SOFTCAP_AFTER_CORRECTION: &str = "after_correction";
// llama.cpp writes the taps as layer inputs: a checkpoint's layer id plus one
const TAP_OFFSET: usize = 1;
// the only tap llama.cpp's converter writes for the layer-input convention this drafter port reads
const LAYER_INPUT_TAP: &str = "layer_input";
const LILICORR_ARCHITECTURE: &str = "LiLiCorrDraftModel";
const LILICORR: &str = "lilicorr";
// a scorer layer's modules under llama.cpp's block names; the feature MLP takes a block of its own past the layers
const LILICORR_LAYER_NAMES: [(&str, &str); 5] = [
    ("attn_norm.", "attn_norm."),
    ("attn.out_proj.", "attn_output."),
    ("mlp_norm.", "ffn_norm."),
    ("mlp.up_proj.", "ffn_up."),
    ("mlp.down_proj.", "ffn_down."),
];
const LILICORR_FEATURE_NAMES: [(&str, &str); 3] = [
    ("feature_norm.", "ffn_norm."),
    ("feature_mlp.up_proj.", "ffn_up."),
    ("feature_mlp.down_proj.", "ffn_down."),
];
const SELECTOR_PREDECESSOR: &str = "selector_predecessor.weight";
const DSPARK_ARCHITECTURE: &str = "DSparkDraftModel";
const MARKOV_W1: &str = "markov_w1.weight";
const JOINT_PROJECTION: &str = "joint_proj.weight";
const RNN_HEAD: &str = "rnn";
// a DSpark drafter's own embedding of the block's masks, one row each
const MASK_ROWS: &str = "mask_embd.weight";
// a norm row per tap
const TAP_NORMS: &str = "fc_norm.weight";
const TARGET_IDS: &str = "d2t";

/// The drafter GGUF at `path`, or None for another file (an EAGLE-3 GGUF, say).
pub(super) fn open(path: &Path) -> Result<Option<Arc<GgufArchive>>> {
    if path.extension().is_none_or(|ext| ext != "gguf") {
        return Ok(None);
    }
    let archive = GgufArchive::open([path])?;
    let is_dflash = matches!(
        archive.metadata_value("general.architecture"),
        Some(Value::String(arch)) if arch == ARCHITECTURE
    );
    Ok(is_dflash.then(|| Arc::new(archive)))
}

fn uint(value: &Value) -> Option<usize> {
    match *value {
        Value::I32(v) => usize::try_from(v).ok(),
        Value::I64(v) => usize::try_from(v).ok(),
        ref v => v.to_u64().ok().and_then(|v| usize::try_from(v).ok()),
    }
}

fn float(value: &Value) -> Option<f64> {
    value
        .to_f64()
        .or_else(|_| value.to_f32().map(f64::from))
        .ok()
}

/// The checkpoint `config.json` the GGUF's metadata describes.
pub(super) fn config(archive: &GgufArchive) -> Result<serde_json::Value> {
    let meta = |key: &str| archive.metadata_value(&format!("{ARCHITECTURE}.{key}"));
    let required = |key: &str| -> Result<usize> {
        meta(key).and_then(uint).ok_or_else(|| {
            inference_tensor::Error::msg(format!("the DFlash GGUF has no `{ARCHITECTURE}.{key}`"))
        })
    };
    let optional = |key: &str| meta(key).and_then(uint);
    let real = |key: &str| meta(key).and_then(float);
    if let Some(tap) = meta("target_feature_tap") {
        let tap = tap.to_string().map_err(inference_tensor::Error::msg)?;
        if tap != LAYER_INPUT_TAP {
            inference_tensor::bail!("DFlash GGUF taps `{tap}`; only layer inputs are supported");
        }
    }
    let layers = required("block_count")?;
    let heads = required("attention.head_count")?;
    let taps = meta("target_layers")
        .ok_or_else(|| inference_tensor::Error::msg("the DFlash GGUF has no target layers"))?
        .to_vec()
        .map_err(inference_tensor::Error::msg)?
        .iter()
        .map(|id| {
            uint(id)
                .and_then(|id| id.checked_sub(TAP_OFFSET))
                .ok_or_else(|| {
                    inference_tensor::Error::msg(
                        "DFlash GGUF target layers must be layer inputs past 0",
                    )
                })
        })
        .collect::<Result<Vec<_>>>()?;
    let sliding = match meta("attention.sliding_window_pattern") {
        Some(pattern) => pattern
            .to_vec()
            .map_err(inference_tensor::Error::msg)?
            .iter()
            .map(|v| v.to_bool().map_err(inference_tensor::Error::msg))
            .collect::<Result<Vec<_>>>()?,
        None => vec![optional("attention.sliding_window").is_some(); layers],
    };
    let rope_pattern = match meta("attention.rope_pattern") {
        Some(val) => match val.to_vec() {
            Ok(arr) => Some(
                arr.iter()
                    .map(|v| v.to_bool().map_err(inference_tensor::Error::msg))
                    .collect::<Result<Vec<_>>>()?,
            ),
            Err(_) => Some(vec![
                val.to_bool().map_err(inference_tensor::Error::msg)?;
                layers
            ]),
        },
        None => None,
    };
    let markov = archive.tensor_info(MARKOV_W1).ok();
    let vocab_rows = archive.tensor_info(SELECTOR_PREDECESSOR).ok().or(markov);
    let vocab = match vocab_rows {
        Some(info) => info.shape().first().copied(),
        None => archive
            .metadata_value("tokenizer.ggml.tokens")
            .and_then(|tokens| tokens.to_vec().ok())
            .map(Vec::len),
    }
    .ok_or_else(|| inference_tensor::Error::msg("the DFlash GGUF names no vocabulary size"))?;
    let lilicorr = |key: &str| archive.metadata_value(&format!("{LILICORR}.{key}"));
    let architecture = if lilicorr("candidate_topk").is_some() {
        LILICORR_ARCHITECTURE
    } else if optional("conv_kernel_size").is_some() {
        DFLASH2_ARCHITECTURE
    } else if markov.is_some() {
        DSPARK_ARCHITECTURE
    } else {
        DFLASH_ARCHITECTURE
    };
    // llama.cpp's window counts the anchor of a block whose masks have rows of their own
    let own_masks = archive.contains_tensor(MASK_ROWS);
    let window = optional("attention.sliding_window").map(|w| w - usize::from(own_masks));
    let after_correction = meta("selector_softcap_after_correction")
        .and_then(|v| v.to_bool().ok())
        .unwrap_or(false);
    let mut dflash = serde_json::json!({
        "block_size": required("block_size")?,
        "target_layer_ids": taps,
        "mask_token_id": archive
            .metadata_value("tokenizer.ggml.mask_token_id")
            .and_then(uint)
            .ok_or_else(|| inference_tensor::Error::msg("the DFlash GGUF has no mask token"))?,
    });
    let extra = [
        (
            "conv_kernel_size",
            optional("conv_kernel_size").map(serde_json::Value::from),
        ),
        (
            "conv_group_size",
            optional("conv_group_size").map(serde_json::Value::from),
        ),
        (
            "selector_rank",
            optional("selector_rank").map(serde_json::Value::from),
        ),
        (
            "selector_top_k",
            optional("selector_top_k").map(serde_json::Value::from),
        ),
        (
            "final_logit_softcapping",
            real("final_logit_softcapping").map(serde_json::Value::from),
        ),
        (
            "output_multiplier",
            real("logit_scale").map(serde_json::Value::from),
        ),
        (
            "input_embedding_scale",
            real("embedding_scale").map(serde_json::Value::from),
        ),
        (
            "selector_softcap_mode",
            after_correction.then(|| SOFTCAP_AFTER_CORRECTION.into()),
        ),
    ];
    for (key, value) in extra {
        if let Some(value) = value {
            dflash[key] = value;
        }
    }
    for key in [
        "candidate_topk",
        "hidden_size",
        "num_layers",
        "num_heads",
        "factor_dim",
    ] {
        if let Some(value) = lilicorr(key).and_then(uint) {
            dflash[format!("{LILICORR}_{key}")] = value.into();
        }
    }
    for key in ["vector_eps", "logit_scale"] {
        if let Some(value) = lilicorr(key).and_then(float) {
            dflash[format!("{LILICORR}_{key}")] = value.into();
        }
    }
    if let (Some(mlp), Some(hidden)) = (
        lilicorr("mlp_hidden_size").and_then(uint),
        lilicorr("hidden_size").and_then(uint),
    ) {
        #[allow(clippy::cast_precision_loss)]
        let ratio = mlp as f64 / hidden as f64;
        dflash[format!("{LILICORR}_mlp_ratio")] = ratio.into();
    }
    let draft_vocab = archive
        .tensor_info(TARGET_IDS)
        .ok()
        .and_then(|info| info.shape().first().copied());
    let markov_rank = markov.and_then(|info| info.shape().last().copied());
    let head_type = archive
        .contains_tensor(JOINT_PROJECTION)
        .then_some(RNN_HEAD);
    let flag = |key: &str| meta(key).and_then(|v| v.to_bool().ok());
    Ok(serde_json::json!({
        "architectures": [architecture],
        "draft_vocab_size": draft_vocab,
        "markov_rank": markov_rank,
        "markov_head_type": head_type,
        "sample_from_anchor": flag("sample_from_anchor"),
        "window_before_block": own_masks.then_some(true),
        "hidden_act": meta("hidden_act").and_then(|v| v.to_string().ok()),
        "hidden_size": required("embedding_length")?,
        "intermediate_size": required("feed_forward_length")?,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": optional("attention.head_count_kv").unwrap_or(heads),
        "head_dim": optional("attention.key_length"),
        "max_position_embeddings": optional("context_length"),
        "rms_norm_eps": real("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
        "vocab_size": vocab,
        "rope_theta": real("rope.freq_base"),
        "sliding_window": window,
        "layer_types": sliding.iter().map(|&s| if s { SLIDING } else { FULL }).collect::<Vec<_>>(),
        "rope_pattern": rope_pattern,
        "is_causal": flag("attention.causal"),
        "dflash_config": dflash,
    }))
}

/// The unquantized tensors (norms, convolutions, selector) under the checkpoint's names, in `dtype` on `device`.
pub(super) fn var_builder(
    archive: &Arc<GgufArchive>,
    layers: usize,
    dtype: DType,
    device: &Device,
) -> Result<ShardedVarBuilder> {
    let mut names = vec![
        (
            "hidden_norm.weight".to_string(),
            "enc.output_norm.weight".to_string(),
        ),
        ("norm.weight".to_string(), "output_norm.weight".to_string()),
        (
            "candidate_selector.hidden_projection.weight".to_string(),
            "selector_hidden.weight".to_string(),
        ),
        (
            "markov_head.markov_w1.weight".to_string(),
            MARKOV_W1.to_string(),
        ),
        (
            "markov_head.joint_proj.weight".to_string(),
            JOINT_PROJECTION.to_string(),
        ),
        (
            "markov_head.joint_proj.bias".to_string(),
            "joint_proj.bias".to_string(),
        ),
        (MASK_EMBEDDINGS.to_string(), MASK_ROWS.to_string()),
        (TAP_NORM_ROWS.to_string(), TAP_NORMS.to_string()),
        (
            "candidate_selector.predecessor_codebook".to_string(),
            SELECTOR_PREDECESSOR.to_string(),
        ),
        (
            "candidate_selector.successor_codebook".to_string(),
            "selector_successor.weight".to_string(),
        ),
    ];
    for i in 0..layers {
        for (ours, theirs) in [
            ("input_layernorm.weight", "attn_norm.weight"),
            ("post_attention_layernorm.weight", "ffn_norm.weight"),
            ("self_attn.q_norm.weight", "attn_q_norm.weight"),
            ("self_attn.k_norm.weight", "attn_k_norm.weight"),
            ("self_attn.attention_sink_bias", "attn_sinks.weight"),
            ("self_attn.g_proj.weight", "attn_gate.weight"),
            ("attention_conv.base_kernel", "attn_conv_base"),
            (
                "attention_conv.kernel_projection.weight",
                "attn_conv_proj.weight",
            ),
            ("mlp_conv.base_kernel", "ffn_conv_base"),
            ("mlp_conv.kernel_projection.weight", "ffn_conv_proj.weight"),
        ] {
            names.push((format!("layers.{i}.{ours}"), format!("blk.{i}.{theirs}")));
        }
    }
    let scorer_layers = archive
        .metadata_value(&format!("{LILICORR}.num_layers"))
        .and_then(uint)
        .unwrap_or(0);
    names.extend(lilicorr_names(scorer_layers).into_iter().map(|name| {
        let theirs = lilicorr_tensor(&name, layers, scorer_layers);
        (format!("{LILICORR}.{name}"), theirs)
    }));
    let bindings = names
        .into_iter()
        .filter(|(_, theirs)| archive.contains_tensor(theirs))
        .map(|(ours, theirs)| (ours, GgufTensorBinding::tensor(theirs)))
        .collect::<GgufBindingMap>();
    let source = Arc::new(GgufWeightSource::new(archive.clone(), &bindings, dtype)?);
    Ok(source.sharded_var_builder(device.clone()))
}

// the scorer's tensors the var builder serves: its norms, biases and embeddings
fn lilicorr_names(layers: usize) -> Vec<String> {
    let mut names = [
        "token_proj.bias",
        "pass_hidden_proj.bias",
        "context_proj.bias",
        "feature_norm.weight",
        "feature_norm.bias",
        "feature_mlp.up_proj.bias",
        "feature_mlp.down_proj.bias",
        "slot_embedding",
        "rank_embedding",
        "attention_bias.bias",
        "output_norm.weight",
        "anchor_norm.weight",
        "factor_input_proj.bias",
        "out_head.bias",
        "in_head.bias",
        "anchor_out_head.bias",
    ]
    .map(String::from)
    .to_vec();
    for layer in 0..layers {
        for name in [
            "attn_norm.weight",
            "attn.in_proj_bias",
            "attn.out_proj.bias",
            "mlp_norm.weight",
            "mlp.up_proj.bias",
            "mlp.down_proj.bias",
        ] {
            names.push(format!("layers.{layer}.{name}"));
        }
    }
    names
}

/// The LiLiCorr scorer's tensor `name` as the GGUF names it, after a backbone of `backbone` layers.
pub(super) fn lilicorr_tensor(name: &str, backbone: usize, scorer_layers: usize) -> String {
    let renamed = |names: &[(&str, &str)], block: usize, name: &str| {
        names.iter().find_map(|(ours, theirs)| {
            name.strip_prefix(ours)
                .map(|rest| layer_tensor(block, &format!("{theirs}{rest}")))
        })
    };
    if let Some(block) = renamed(&LILICORR_FEATURE_NAMES, backbone + scorer_layers, name) {
        return block;
    }
    if let Some((layer, rest)) = name
        .strip_prefix("layers.")
        .and_then(|name| name.split_once('.'))
        && let Ok(layer) = layer.parse::<usize>()
        && let Some(block) = renamed(&LILICORR_LAYER_NAMES, backbone + layer, rest)
    {
        return block;
    }
    let name = match name {
        "slot_embedding" | "rank_embedding" => format!("{name}.weight"),
        _ => name.replace("in_proj_", "in_proj."),
    };
    format!("{LILICORR}.{name}")
}

/// Layer `layer`'s tensor `name` (`attn_q.weight`, say) as the GGUF names it.
pub(super) fn layer_tensor(layer: usize, name: &str) -> String {
    format!("blk.{layer}.{name}")
}

// a weight's tensor-wide scale (`<name>.scale` beside `<name>.weight`, NVFP4's second level)
fn tensor_scale(archive: &GgufArchive, weight: &str) -> Result<Option<f32>> {
    let name = format!("{}.scale", weight.strip_suffix(".weight").unwrap_or(weight));
    if !archive.contains_tensor(&name) {
        return Ok(None);
    }
    let data = archive.tensor_data(&name)?;
    match *data.bytes() {
        [a, b, c, d] if data.info().dtype().gguf_type() == Some(GgufType::F32) => {
            Ok(Some(f32::from_le_bytes([a, b, c, d])))
        }
        _ => inference_tensor::bail!("the DFlash GGUF's `{name}` is not one F32 value"),
    }
}

/// `weight`'s tensor-wide scale over `reference`'s, 1 where the file scales neither.
pub(super) fn scale_ratio(archive: &GgufArchive, weight: &str, reference: &str) -> Result<f32> {
    match (
        tensor_scale(archive, weight)?,
        tensor_scale(archive, reference)?,
    ) {
        (Some(scale), Some(reference)) => Ok(scale / reference),
        (None, None) => Ok(1.0),
        _ => inference_tensor::bail!(
            "the DFlash GGUF scales only one of `{weight}` and `{reference}`"
        ),
    }
}

/// Projections of one input whose outputs follow each other, in as few layers as their weight types allow.
pub(super) struct FusedLinear(Vec<Arc<dyn QuantMethod>>);

impl From<Arc<dyn QuantMethod>> for FusedLinear {
    fn from(layer: Arc<dyn QuantMethod>) -> Self {
        Self(vec![layer])
    }
}

impl FusedLinear {
    /// `names` stacked, a layer for each run of them stored in one type and scale (Q4_K_M keeps some layers' values in
    /// Q6_K).
    pub(super) fn open(archive: &GgufArchive, names: &[String], device: &Device) -> Result<Self> {
        let stored = |name: &String| -> Result<_> {
            let kind = archive.tensor_data(name)?.info().dtype().gguf_type();
            Ok((kind, tensor_scale(archive, name)?))
        };
        let kinds = names.iter().map(stored).collect::<Result<Vec<_>>>()?;
        let mut layers = Vec::new();
        let mut start = 0;
        for run in kinds.chunk_by(|a, b| a == b) {
            let end = start + run.len();
            layers.push(stacked_linear(archive, &names[start..end], 1.0, device)?);
            start = end;
        }
        Ok(Self(layers))
    }

    pub(super) fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let [layer] = &self.0[..] else {
            let outputs = self.0.iter().map(|layer| layer.forward(xs));
            return Tensor::cat(&outputs.collect::<Result<Vec<_>>>()?, D::Minus1);
        };
        layer.forward(xs)
    }
}

/// One linear over `names` stacked by rows, their blocks kept as stored; they must share a type and a width. An NVFP4
/// stack's outputs take its first tensor's scale, times `rescale`.
pub(super) fn stacked_linear(
    archive: &GgufArchive,
    names: &[String],
    rescale: f32,
    device: &Device,
) -> Result<Arc<dyn QuantMethod>> {
    let mut bytes = Vec::new();
    let (mut rows, mut kind) = (0, None);
    for name in names {
        let data = archive.tensor_data(name)?;
        let info = data.info();
        let [r, c] = info.shape()[..] else {
            inference_tensor::bail!("DFlash GGUF projection `{name}` is not a matrix");
        };
        let ty = info.dtype().gguf_type().ok_or_else(|| {
            inference_tensor::Error::msg(format!(
                "DFlash GGUF projection `{name}` has no kernel type"
            ))
        })?;
        match kind {
            None => kind = Some((ty, c)),
            Some(prev) if prev != (ty, c) => inference_tensor::bail!(
                "DFlash GGUF projections stacked with `{name}` differ in type or width"
            ),
            Some(_) => {}
        }
        rows += r;
        bytes.extend_from_slice(data.bytes());
    }
    let (ty, cols) =
        kind.ok_or_else(|| inference_tensor::Error::msg("no DFlash GGUF projection to stack"))?;
    if let Some(scale) = tensor_scale(archive, &names[0])? {
        if ty != GgufType::Nvfp4 {
            inference_tensor::bail!("the DFlash GGUF scales `{}`, which is not NVFP4", names[0]);
        }
        let raw = RawGgufTensor::new(ty, &[rows, cols], bytes, device)?;
        return Ok(Arc::new(
            GgufRawMatMul::new(raw, None).with_output_scale(Some(scale * rescale)),
        ));
    }
    inference_quant::gguf_linear(ty, &[rows, cols], bytes, device, true)
}

#[cfg(test)]
mod tests {
    use super::{FusedLinear, lilicorr_tensor};
    use inference_quant::GgufArchive;
    use inference_tensor::quantized::{GgmlDType, QTensor, gguf_file};
    use inference_tensor::{DType, Device, Result, Tensor};

    // the CPU's kernels round the inputs to 8 bits; outputs in another order are over 1 apart
    const TOLERANCE: f32 = 1e-1;

    // a Q4_K_M drafter stores some layers' values wider than the queries and keys they are fused with
    #[test]
    fn fused_projections_of_mixed_types_keep_their_order() -> Result<()> {
        const COLS: usize = 256;
        let device = &Device::Cpu;
        let stored = [
            ("blk.0.attn_k.weight", 3, GgmlDType::Q4K),
            ("blk.0.attn_v.weight", 2, GgmlDType::Q6K),
            ("blk.1.attn_k.weight", 3, GgmlDType::Q4K),
            ("blk.1.attn_v.weight", 2, GgmlDType::Q4K),
        ];
        let tensors = stored
            .iter()
            .map(|(name, rows, dtype)| {
                let weight = Tensor::randn(0f32, 0.1, (*rows, COLS), device)?;
                Ok((*name, QTensor::quantize(&weight, *dtype)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("drafter.gguf");
        let entries = tensors.iter().map(|(n, t)| (*n, t)).collect::<Vec<_>>();
        gguf_file::write(&mut std::fs::File::create(&path)?, &[], &entries)?;

        let names = stored.map(|(name, ..)| name.to_string());
        let fused = FusedLinear::open(&GgufArchive::open([&path])?, &names, device)?;
        assert_eq!(fused.0.len(), 3);
        let xs = Tensor::randn(0f32, 1.0, (1, 4, COLS), device)?;
        let weights = tensors
            .iter()
            .map(|(_, tensor)| tensor.dequantize(device))
            .collect::<Result<Vec<_>>>()?;
        let expected = xs.broadcast_matmul(&Tensor::cat(&weights, 0)?.t()?)?;
        let apart = (fused.forward(&xs)?.to_dtype(DType::F32)? - expected)?;
        let apart = apart.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(apart < TOLERANCE, "{apart}");
        Ok(())
    }

    // the names of a published LiLiCorr GGUF: five backbone blocks, two scorer layers and the feature MLP's block
    #[test]
    fn the_scorer_tensors_take_the_blocks_past_the_backbone() {
        for (ours, theirs) in [
            ("token_proj.weight", "lilicorr.token_proj.weight"),
            ("slot_embedding", "lilicorr.slot_embedding.weight"),
            ("attention_bias.bias", "lilicorr.attention_bias.bias"),
            ("output_norm.weight", "lilicorr.output_norm.weight"),
            ("layers.0.attn_norm.weight", "blk.5.attn_norm.weight"),
            ("layers.0.attn.out_proj.weight", "blk.5.attn_output.weight"),
            ("layers.1.mlp_norm.weight", "blk.6.ffn_norm.weight"),
            ("layers.1.mlp.up_proj.bias", "blk.6.ffn_up.bias"),
            ("layers.1.mlp.down_proj.weight", "blk.6.ffn_down.weight"),
            (
                "layers.1.attn.in_proj_weight",
                "lilicorr.layers.1.attn.in_proj.weight",
            ),
            (
                "layers.0.attn.in_proj_bias",
                "lilicorr.layers.0.attn.in_proj.bias",
            ),
            ("feature_norm.bias", "blk.7.ffn_norm.bias"),
            ("feature_mlp.up_proj.weight", "blk.7.ffn_up.weight"),
            ("feature_mlp.down_proj.bias", "blk.7.ffn_down.bias"),
        ] {
            assert_eq!(lilicorr_tensor(ours, 5, 2), theirs);
        }
    }
}
