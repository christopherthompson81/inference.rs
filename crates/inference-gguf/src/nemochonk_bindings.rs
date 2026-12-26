//! NemoChonk from llama.cpp's GGUFs, under the names of Mistral's own checkpoint: a text model, its MTP head and its
//! images' `pixtral` projector.

use anyhow::{Context, Result, bail};
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use serde_json::{Value as JsonValue, json};

use super::{
    mistral3_bindings::{
        self, PROJECTOR, PixtralNames, ProjectorModules, VISION_HEAD_COUNT, bind_pixtral,
        spatial_merge_size,
    },
    multimodal_binding_utils::{
        TensorInventory, map_usize, metadata_usize, validate_architecture, validate_projector,
    },
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    whisper_audio_bindings::token_id,
};

pub const TEXT_ARCHITECTURE: &str = "nemochonk";
const FAMILY: &str = "NemoChonk";
const IMAGE_TOKEN: &str = "[IMG]";
const PIXTRAL: PixtralNames = PixtralNames {
    family: FAMILY,
    tower: "vision_encoder",
    projector: ProjectorModules {
        norm: "pre_mm_projector_norm",
        merger: "patch_merger.merging_layer",
        linear_1: "vision_language_adapter.w_in",
        linear_2: "vision_language_adapter.w_out",
    },
};
pub(crate) const MTP_LAYER: &str = "mtp_layers.0";

/// The tensors by llama.cpp's name and by the checkpoint's, whose logits and log decays a GGUF holds worked out.
pub(crate) const ROOT: [(&str, &str); 4] = [
    ("token_embd.weight", "tok_embeddings.weight"),
    ("output_norm.weight", "norm.weight"),
    ("output.weight", "output.weight"),
    ("hc_head_read.weight", "wide_residual_readout.read"),
];
pub(crate) const MIXER: [(&str, &str); 22] = [
    ("attn_norm.weight", "attention_norm.weight"),
    ("hc_attn_read.weight", "attention_connection.reader.read"),
    ("hc_attn_write.weight", "attention_connection.writer.write"),
    (
        "hc_attn_mix.weight",
        "attention_connection.writer.retention",
    ),
    ("attn_q.weight", "attention.wq.weight"),
    ("attn_k.weight", "attention.wk.weight"),
    ("attn_v.weight", "attention.wv.weight"),
    ("attn_output.weight", "attention.wo.weight"),
    ("attn_gate.weight", "attention.wo_gate.weight"),
    ("ssm_conv1d.weight", "attention.conv1d.weight"),
    ("ssm_alpha.weight", "attention.w_decay.weight"),
    ("ssm_beta.weight", "attention.w_beta.weight"),
    ("ssm_a.weight", "attention.decay.rate"),
    ("ssm_dt.bias", "attention.decay.dt_bias"),
    ("ssm_norm.weight", "attention.o_norm.weight"),
    (
        "indexer.q_norm.weight",
        "attention.indexer.q_input_norm.weight",
    ),
    ("indexer.q_norm.bias", "attention.indexer.q_input_norm.bias"),
    ("indexer.k_norm.weight", "attention.indexer.k_norm.weight"),
    ("indexer.k_norm.bias", "attention.indexer.k_norm.bias"),
    ("indexer.attn_q_b.weight", "attention.indexer.wq_b.weight"),
    ("indexer.attn_k.weight", "attention.indexer.wk.weight"),
    (
        "indexer.proj.weight",
        "attention.indexer.weights_proj.weight",
    ),
];
pub(crate) const FFN: [(&str, &str); 17] = [
    ("ffn_norm.weight", "ffn_norm.weight"),
    ("hc_ffn_read.weight", "ffn_connection.reader.read"),
    ("hc_ffn_write.weight", "ffn_connection.writer.write"),
    ("hc_ffn_mix.weight", "ffn_connection.writer.retention"),
    ("ffn_up.weight", "ffn.ffn.w1.weight"),
    ("ffn_down.weight", "ffn.ffn.w2.weight"),
    ("hc_moe_read.weight", "shortcut_moe_reader.read"),
    ("ffn_pre_exp_norm.weight", "shortcut_moe_pre_norm.weight"),
    ("ffn_gate_inp.weight", "gate.weight"),
    ("exp_probs_b.bias", "router_biases"),
    ("ffn_latent_down.weight", "routed_expert_down_proj.weight"),
    ("ffn_latent_up.weight", "routed_expert_up_proj.weight"),
    ("ffn_routed_norm.weight", "routed_expert_norm.weight"),
    ("ffn_up_exps.weight", "experts.up_proj.weight"),
    ("ffn_down_exps.weight", "experts.down_proj.weight"),
    ("ffn_up_shexp.weight", "shared_experts.w1.weight"),
    ("ffn_down_shexp.weight", "shared_experts.w2.weight"),
];
pub(crate) const MTP: [(&str, &str); 4] = [
    ("nextn.eh_proj.weight", "mtp_linear.weight"),
    ("nextn.enorm.weight", "mtp_norm_e.weight"),
    ("nextn.hnorm.weight", "mtp_norm_h.weight"),
    ("nextn.shared_head_norm.weight", "mtp_norm.weight"),
];

fn named<'a>(names: &[(&str, &'a str)], source: &str) -> Option<&'a str> {
    let found = names.iter().find(|(name, _)| *name == source);
    found.map(|(_, native)| *native)
}

/// The GGUF's name for the tensor a checkpoint calls `native`, where `names` has it.
pub(crate) fn named_by_checkpoint<'a>(names: &[(&'a str, &str)], native: &str) -> Option<&'a str> {
    let found = names.iter().find(|(_, name)| *name == native);
    found.map(|(source, _)| *source)
}

// llama.cpp stores what each stream keeps as a diagonal mixing matrix
fn diagonal(source: &str, shape: &[usize]) -> Result<GgufTensorBinding> {
    let &[streams, columns] = shape else {
        bail!("GGUF tensor `{source}` must be a matrix, found {shape:?}");
    };
    if streams != columns {
        bail!("GGUF tensor `{source}` must be square, found {shape:?}");
    }
    let flat = || GgufTensorBinding::tensor(source).reshape(vec![streams * columns]);
    let kept = (0..streams).map(|stream| flat().slice(0, stream * (columns + 1), 1));
    Ok(GgufTensorBinding::concat(kept.collect(), 0))
}

// each block's mixer and feed-forward in the checkpoint's numbering
fn layer_indices(pattern: &str) -> Vec<(usize, usize)> {
    let mixers = pattern
        .char_indices()
        .filter(|(_, layer)| matches!(layer, 'M' | '*'));
    let dense = |idx: usize| pattern[idx + 1..].starts_with('-');
    mixers
        .map(|(idx, _)| (idx, idx + usize::from(dense(idx))))
        .collect()
}

pub fn build_nemochonk_text_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let config =
        synthesize_normal_config_value(&NormalLoaderType::NemoChonk, archive.metadata(), &names)?;
    let pattern = config["hybrid_layer_pattern"]
        .as_str()
        .context("a synthesized NemoChonk config has a layer pattern")?;
    bind_text(&TensorInventory::from_archive(archive), &names, pattern)
}

fn bind_text(
    inventory: &TensorInventory<'_>,
    names: &[String],
    pattern: &str,
) -> Result<GgufBindingMap> {
    let blocks = layer_indices(pattern);
    let mut bindings = GgufBindingMap::new();
    for source in names {
        if let Some(native) = named(&ROOT, source) {
            bindings.insert(native, GgufTensorBinding::tensor(source));
            continue;
        }
        let Some((block, role)) = source
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
        else {
            continue;
        };
        let block = block
            .parse::<usize>()
            .with_context(|| format!("GGUF tensor `{source}` names no block"))?;
        let native = match blocks.get(block) {
            Some((mixer, ffn)) => named(&MIXER, role)
                .map(|native| format!("layers.{mixer}.{native}"))
                .or_else(|| named(&FFN, role).map(|native| format!("layers.{ffn}.{native}"))),
            None => named(&MTP, role).map(str::to_string).or_else(|| {
                named(&MIXER, role)
                    .or_else(|| named(&FFN, role))
                    .map(|native| format!("{MTP_LAYER}.{native}"))
            }),
        };
        let native = native.with_context(|| format!("unknown {FAMILY} GGUF tensor `{source}`"))?;
        let binding = if role.ends_with("_mix.weight") {
            diagonal(source, inventory.shape(source)?)?
        } else {
            GgufTensorBinding::tensor(source)
        };
        bindings.insert(native, binding);
    }
    Ok(bindings)
}

pub fn build_nemochonk_vl_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let mut bindings = build_normal_bindings(
        archive,
        &NormalLoaderType::NemoChonk,
        CanonicalGgufArchitecture::NemoChonk,
    )?;
    bind_pixtral(
        &TensorInventory::from_archive(archive),
        &mut bindings,
        &PIXTRAL,
        metadata_usize(archive, VISION_HEAD_COUNT)?,
    )?;
    Ok(bindings)
}

/// `params.json` from the merged text and projector GGUFs.
pub fn synthesize_nemochonk_vl_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let mut config =
        synthesize_normal_config_value(&NormalLoaderType::NemoChonk, metadata, &names)?;
    let mut vision: JsonValue = mistral3_bindings::pixtral_config(metadata)?;
    let image_size = map_usize(metadata, "clip.vision.preproc_image_size")
        .or_else(|_| map_usize(metadata, "clip.vision.image_size"))?;
    vision["max_image_size"] = json!(image_size);
    vision["image_token_id"] = json!(token_id(metadata, IMAGE_TOKEN, FAMILY)?);
    vision["spatial_merge_size"] = json!(spatial_merge_size(metadata)?);
    vision["mm_projector_id"] = json!("patch_merge");
    vision["add_pre_mm_projector_layer_norm"] = json!(true);
    config["vision_encoder"] = vision;
    config["architectures"] = json!(["MistralLarge5ForConditionalGeneration"]);
    Ok(config.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const PATTERN: &str = "M-*EM";

    #[test]
    fn blocks_take_the_checkpoints_layer_numbers() -> Result<()> {
        let shapes: Vec<(&str, Vec<usize>)> = vec![
            ("token_embd.weight", vec![8, 4]),
            ("hc_head_read.weight", vec![3]),
            ("blk.0.ssm_a.weight", vec![2]),
            ("blk.0.ffn_up.weight", vec![8, 4]),
            ("blk.0.hc_attn_mix.weight", vec![3, 3]),
            ("blk.1.attn_q.weight", vec![4, 4]),
            ("blk.1.ffn_up_exps.weight", vec![4, 8, 4]),
            ("blk.2.attn_q.weight", vec![4, 4]),
            ("blk.3.attn_q.weight", vec![4, 4]),
            ("blk.3.ffn_down_exps.weight", vec![4, 4, 8]),
            ("blk.3.nextn.eh_proj.weight", vec![4, 8]),
        ];
        let inventory = TensorInventory::new(shapes.iter().map(|(n, s)| (*n, s.as_slice())));
        let names = shapes
            .iter()
            .map(|(n, _)| n.to_string())
            .collect::<Vec<_>>();
        let bindings = bind_text(&inventory, &names, PATTERN)?;
        for (native, source) in [
            ("tok_embeddings.weight", "token_embd.weight"),
            ("wide_residual_readout.read", "hc_head_read.weight"),
            ("layers.0.attention.decay.rate", "blk.0.ssm_a.weight"),
            ("layers.1.ffn.ffn.w1.weight", "blk.0.ffn_up.weight"),
            ("layers.2.attention.wq.weight", "blk.1.attn_q.weight"),
            (
                "layers.2.experts.up_proj.weight",
                "blk.1.ffn_up_exps.weight",
            ),
            ("layers.4.attention.wq.weight", "blk.2.attn_q.weight"),
            ("mtp_layers.0.attention.wq.weight", "blk.3.attn_q.weight"),
            (
                "mtp_layers.0.experts.down_proj.weight",
                "blk.3.ffn_down_exps.weight",
            ),
            ("mtp_linear.weight", "blk.3.nextn.eh_proj.weight"),
        ] {
            let bound = bindings.get(native);
            assert_eq!(bound, Some(&GgufTensorBinding::tensor(source)), "{native}");
        }
        let retention = "layers.0.attention_connection.writer.retention";
        let source = "blk.0.hc_attn_mix.weight";
        assert_eq!(bindings.get(retention), Some(&diagonal(source, &[3, 3])?));
        Ok(())
    }

    #[test]
    fn a_tensor_no_layer_takes_is_an_error() {
        let shapes: [(&str, &[usize]); 1] = [("blk.0.attn_rot.weight", &[4])];
        let inventory = TensorInventory::new(shapes);
        assert!(bind_text(&inventory, &[shapes[0].0.to_string()], PATTERN).is_err());
    }
}
