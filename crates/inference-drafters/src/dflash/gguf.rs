//! llama.cpp `dflash` GGUF drafters: the config from their metadata, their tensors under the checkpoint's names, and
//! their quantized projections in their own blocks (stacked by rows where the drafter fuses projections).

use std::path::Path;
use std::sync::Arc;

use inference_quant::{
    GgufArchive, GgufBindingMap, GgufTensorBinding, GgufWeightSource, QuantMethod,
    ShardedVarBuilder,
};
use inference_tensor::quantized::gguf_file::Value;
use inference_tensor::{DType, Device, Result};

pub(super) const ARCHITECTURE: &str = "dflash";
const DFLASH2_ARCHITECTURE: &str = "DFlash2DraftModel";
const DFLASH_ARCHITECTURE: &str = "DFlashDraftModel";
const SLIDING: &str = "sliding_attention";
const FULL: &str = "full_attention";
const SOFTCAP_AFTER_CORRECTION: &str = "after_correction";
// llama.cpp writes the taps as layer inputs: a checkpoint's layer id plus one
const TAP_OFFSET: usize = 1;
// the only tap llama.cpp's converter writes for the layer-input convention this drafter port reads
const LAYER_INPUT_TAP: &str = "layer_input";
const SELECTOR_PREDECESSOR: &str = "selector_predecessor.weight";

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
    let vocab = match archive.tensor_info(SELECTOR_PREDECESSOR) {
        Ok(info) => info.shape().first().copied(),
        Err(_) => archive
            .metadata_value("tokenizer.ggml.tokens")
            .and_then(|tokens| tokens.to_vec().ok())
            .map(Vec::len),
    }
    .ok_or_else(|| inference_tensor::Error::msg("the DFlash GGUF names no vocabulary size"))?;
    let v2 = optional("conv_kernel_size").is_some();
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
    Ok(serde_json::json!({
        "architectures": [if v2 { DFLASH2_ARCHITECTURE } else { DFLASH_ARCHITECTURE }],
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
        "sliding_window": optional("attention.sliding_window"),
        "layer_types": sliding.iter().map(|&s| if s { SLIDING } else { FULL }).collect::<Vec<_>>(),
        "is_causal": meta("attention.causal").and_then(|v| v.to_bool().ok()),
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
    let bindings = names
        .into_iter()
        .filter(|(_, theirs)| archive.contains_tensor(theirs))
        .map(|(ours, theirs)| (ours, GgufTensorBinding::tensor(theirs)))
        .collect::<GgufBindingMap>();
    let source = Arc::new(GgufWeightSource::new(archive.clone(), &bindings, dtype)?);
    Ok(source.sharded_var_builder(device.clone()))
}

/// Layer `layer`'s tensor `name` (`attn_q.weight`, say) as the GGUF names it.
pub(super) fn layer_tensor(layer: usize, name: &str) -> String {
    format!("blk.{layer}.{name}")
}

/// One linear over `names` stacked by rows, their blocks kept as stored; they must share a type and a width.
pub(super) fn stacked_linear(
    archive: &GgufArchive,
    names: &[String],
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
    inference_quant::gguf_linear(ty, &[rows, cols], bytes, device, true)
}
