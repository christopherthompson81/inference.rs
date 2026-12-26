//! llama.cpp's GGUF of the DSpark drafter alone (architecture `dflash` over V4's hyper-connected layers).

use std::path::Path;
use std::sync::Arc;

use inference_quant::{
    GgufArchive, GgufBindingMap, GgufTensorBinding, GgufWeightSource, ShardedVarBuilder,
};
use inference_tensor::quantized::gguf_file::Value;
use inference_tensor::{DType, Device, Error, Result};

use crate::deepseek_v4_dspark::DsparkConfig;

const ARCHITECTURE: &str = "dflash";
const MARKOV_EMBED: &str = "markov_w1.weight";
// llama.cpp names the layer that reads a tapped state, the checkpoint the one that wrote it
const TAP_OFFSET: usize = 1;

const FIRST_STAGE: [(&str, &str); 2] = [
    ("main_proj.weight", "fc.weight"),
    ("main_norm.weight", "enc.output_norm.weight"),
];
const LAST_STAGE: [(&str, &str); 6] = [
    ("norm.weight", "output_norm.weight"),
    ("hc_head_fn", "output_hc_fn.weight"),
    ("hc_head_base", "output_hc_base.weight"),
    ("hc_head_scale", "output_hc_scale.weight"),
    ("markov_head.markov_w1.weight", MARKOV_EMBED),
    ("markov_head.markov_w2.weight", "markov_w2.weight"),
];
const EVERY_STAGE: [(&str, &str); 24] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("attn_hc.fn.weight", "hc_attn_fn.weight"),
    ("attn_hc.base.weight", "hc_attn_base.weight"),
    ("attn_hc.scale.weight", "hc_attn_scale.weight"),
    ("ffn_hc.fn.weight", "hc_ffn_fn.weight"),
    ("ffn_hc.base.weight", "hc_ffn_base.weight"),
    ("ffn_hc.scale.weight", "hc_ffn_scale.weight"),
    ("self_attn.q_a_proj.weight", "attn_q_a.weight"),
    ("self_attn.q_a_norm.weight", "attn_q_a_norm.weight"),
    ("self_attn.q_b_proj.weight", "attn_q_b.weight"),
    ("self_attn.kv_proj.weight", "attn_kv.weight"),
    ("self_attn.kv_norm.weight", "attn_kv_a_norm.weight"),
    ("self_attn.o_a_proj.weight", "attn_output_a.weight"),
    ("self_attn.o_b_proj.weight", "attn_output_b.weight"),
    ("self_attn.sinks.weight", "attn_sinks.weight"),
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.gate.e_score_correction_bias", "exp_probs_b.bias"),
    ("mlp.experts.gate_proj.weight", "ffn_gate_exps.weight"),
    ("mlp.experts.up_proj.weight", "ffn_up_exps.weight"),
    ("mlp.experts.down_proj.weight", "ffn_down_exps.weight"),
    (
        "mlp.shared_experts.gate_proj.weight",
        "ffn_gate_shexp.weight",
    ),
    ("mlp.shared_experts.up_proj.weight", "ffn_up_shexp.weight"),
    (
        "mlp.shared_experts.down_proj.weight",
        "ffn_down_shexp.weight",
    ),
];

fn uint(value: &Value) -> Option<usize> {
    match *value {
        Value::I32(v) => usize::try_from(v).ok(),
        Value::I64(v) => usize::try_from(v).ok(),
        ref v => v.to_u64().ok().and_then(|v| usize::try_from(v).ok()),
    }
}

/// The drafter at `path`: its config, and its tensors under the names of a V4 checkpoint's `mtp.*`.
pub(crate) fn open(
    path: &Path,
    dtype: DType,
    device: &Device,
) -> Result<(DsparkConfig, ShardedVarBuilder)> {
    let archive = Arc::new(GgufArchive::open([path])?);
    let architecture = match archive.metadata_value("general.architecture") {
        Some(Value::String(architecture)) => architecture.as_str(),
        _ => "",
    };
    let meta = |key: &str| archive.metadata_value(&format!("{ARCHITECTURE}.{key}"));
    let single_pass = meta("hyper_connection.single_pass").and_then(|v| v.to_bool().ok());
    if architecture != ARCHITECTURE
        || meta("hyper_connection.count").is_none()
        || !archive.contains_tensor(MARKOV_EMBED)
        || single_pass == Some(true)
    {
        inference_tensor::bail!("{} holds no DeepSeek V4 DSpark drafter", path.display());
    }
    let missing = |key: &str| Error::msg(format!("the DSpark GGUF has no usable `{key}`"));
    let required = |key: &str| meta(key).and_then(uint).ok_or_else(|| missing(key));
    let taps = meta("target_layers")
        .and_then(|taps| taps.to_vec().ok())
        .and_then(|taps| {
            taps.iter()
                .map(|tap| uint(tap)?.checked_sub(TAP_OFFSET))
                .collect::<Option<Vec<_>>>()
        })
        .ok_or_else(|| missing("target_layers"))?;
    let config = DsparkConfig {
        dspark_block_size: Some(required("block_size")?),
        dspark_noise_token_id: archive
            .metadata_value("tokenizer.ggml.mask_token_id")
            .and_then(uint)
            .and_then(|id| u32::try_from(id).ok()),
        dspark_target_layer_ids: Some(taps),
        dspark_markov_rank: archive.tensor_info(MARKOV_EMBED)?.shape().last().copied(),
    };

    let stages = required("block_count")?;
    let last = stages.saturating_sub(1);
    let first = FIRST_STAGE.map(|(ours, theirs)| (0, ours, theirs.to_string()));
    let end = LAST_STAGE.map(|(ours, theirs)| (last, ours, theirs.to_string()));
    let every = (0..stages).flat_map(|stage| {
        EVERY_STAGE.map(|(ours, theirs)| (stage, ours, format!("blk.{stage}.{theirs}")))
    });
    let bindings = first
        .into_iter()
        .chain(end)
        .chain(every)
        .filter(|(_, _, theirs)| archive.contains_tensor(theirs))
        .map(|(stage, ours, theirs)| {
            (
                format!("mtp.{stage}.{ours}"),
                GgufTensorBinding::tensor(theirs),
            )
        })
        .collect::<GgufBindingMap>();
    let source = Arc::new(GgufWeightSource::new(archive, &bindings, dtype)?);
    Ok((config, source.sharded_var_builder(device.clone())))
}
