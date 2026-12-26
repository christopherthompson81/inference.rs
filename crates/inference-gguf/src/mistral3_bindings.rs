use std::collections::HashMap;

use anyhow::Result;
use inference_quant::{GgufArchive, GgufBindingMap};
use inference_tensor::quantized::gguf_file::Value as GgufValue;
use serde_json::{Value as JsonValue, json};

use super::multimodal_binding_utils::{
    TensorInventory, bind_llama_text, bind_required, bind_required_linear, bind_required_linears,
    bind_required_with, inverse_llama_permute, map_usize, metadata_usize, validate_architecture,
    validate_projector,
};

const FAMILY: &str = "Mistral 3/Pixtral";
pub const PROJECTOR: &str = "pixtral";
pub(super) const NAMES: PixtralNames = PixtralNames {
    family: FAMILY,
    tower: "vision_tower",
    projector: PROJECTOR_MODULES,
};
pub(super) const PROJECTOR_MODULES: ProjectorModules = ProjectorModules {
    norm: "multi_modal_projector.norm",
    merger: "multi_modal_projector.patch_merger.merging_layer",
    linear_1: "multi_modal_projector.linear_1",
    linear_2: "multi_modal_projector.linear_2",
};
pub(super) const VISION_HEAD_COUNT: &str = "clip.vision.attention.head_count";

pub fn build_mistral3_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, "mistral3")?;
    validate_projector(archive, PROJECTOR)?;
    build_mistral3_bindings_from_inventory(
        &TensorInventory::from_archive(archive),
        metadata_usize(archive, VISION_HEAD_COUNT)?,
    )
}

fn build_mistral3_bindings_from_inventory(
    inventory: &TensorInventory<'_>,
    vision_heads: usize,
) -> Result<GgufBindingMap> {
    let mut bindings = GgufBindingMap::new();
    bind_llama_text(
        inventory,
        &mut bindings,
        "language_model.model",
        "language_model.lm_head",
        FAMILY,
    )?;
    bind_pixtral(inventory, &mut bindings, &NAMES, vision_heads)?;
    Ok(bindings)
}

pub(super) fn spatial_merge_size(metadata: &HashMap<String, GgufValue>) -> Result<usize> {
    map_usize(metadata, "clip.vision.spatial_merge_size")
}

/// The tower's part of the published config, from the projector's metadata.
pub(super) fn pixtral_config(metadata: &HashMap<String, GgufValue>) -> Result<JsonValue> {
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    Ok(json!({
        "hidden_size": vision("embedding_length")?,
        "image_size": vision("image_size")?,
        "patch_size": vision("patch_size")?,
        "intermediate_size": vision("feed_forward_length")?,
        "num_hidden_layers": vision("block_count")?,
        "num_attention_heads": vision("attention.head_count")?,
        "hidden_act": "silu",
    }))
}

/// Where a model keeps Pixtral's tower and Mistral 3's projector.
pub(super) struct PixtralNames {
    pub family: &'static str,
    pub tower: &'static str,
    pub projector: ProjectorModules,
}

pub(super) struct ProjectorModules {
    pub norm: &'static str,
    pub merger: &'static str,
    pub linear_1: &'static str,
    pub linear_2: &'static str,
}

/// llama.cpp's Pixtral tower and projector, with the Q/K order its converter changes put back.
pub(super) fn bind_pixtral(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    names: &PixtralNames,
    vision_heads: usize,
) -> Result<()> {
    let PixtralNames {
        family,
        tower,
        projector,
    } = names;
    for (native, source) in [(projector.linear_1, "mm.1"), (projector.linear_2, "mm.2")] {
        bind_required_linear(inventory, bindings, native, source)?;
    }
    for (native, source) in [
        (projector.norm, "mm.input_norm.weight"),
        (projector.merger, "mm.patch_merger.weight"),
    ] {
        let native = format!("{native}.weight");
        bind_required(inventory, bindings, native, source)?;
    }
    bind_required(
        inventory,
        bindings,
        format!("{tower}.patch_conv.weight"),
        "v.patch_embd.weight",
    )?;
    bind_required(
        inventory,
        bindings,
        format!("{tower}.ln_pre.weight"),
        "v.pre_ln.weight",
    )?;

    for layer in inventory.require_layers("v.blk.", family)? {
        let native = format!("{tower}.transformer.layers.{layer}");
        let source = format!("v.blk.{layer}");
        bind_inverse_linear(
            inventory,
            bindings,
            &format!("{native}.attention.q_proj"),
            &format!("{source}.attn_q"),
            vision_heads,
        )?;
        bind_inverse_linear(
            inventory,
            bindings,
            &format!("{native}.attention.k_proj"),
            &format!("{source}.attn_k"),
            vision_heads,
        )?;
        bind_required_linears(
            inventory,
            bindings,
            &native,
            &source,
            &[
                ("attention.v_proj", "attn_v"),
                ("attention.o_proj", "attn_out"),
                ("feed_forward.gate_proj", "ffn_gate"),
                ("feed_forward.up_proj", "ffn_up"),
                ("feed_forward.down_proj", "ffn_down"),
            ],
        )?;
        bind_required(
            inventory,
            bindings,
            format!("{native}.attention_norm.weight"),
            format!("{source}.ln1.weight"),
        )?;
        bind_required(
            inventory,
            bindings,
            format!("{native}.ffn_norm.weight"),
            format!("{source}.ln2.weight"),
        )?;
    }
    Ok(())
}

fn bind_inverse_linear(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    native: &str,
    source: &str,
    heads: usize,
) -> Result<()> {
    for suffix in ["weight", "bias"] {
        let source = format!("{source}.{suffix}");
        if suffix == "weight" || inventory.contains(&source) {
            bind_required_with(
                inventory,
                bindings,
                format!("{native}.{suffix}"),
                source,
                |source, shape| inverse_llama_permute(source, shape, heads),
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::multimodal_binding_utils::binding_sources;

    #[test]
    fn maps_complete_mistral3_inventory() {
        let tensors = tensor_inventory();
        let inventory = TensorInventory::new(
            tensors
                .iter()
                .map(|(name, shape)| (name.as_str(), shape.as_slice())),
        );
        let bindings = build_mistral3_bindings_from_inventory(&inventory, 2).unwrap();
        let expected = tensors
            .iter()
            .map(|(name, _)| name.clone())
            .collect::<BTreeSet<_>>();

        assert_eq!(binding_sources(&bindings), expected);
        assert_eq!(
            bindings.get("vision_tower.transformer.layers.0.attention.q_proj.weight"),
            Some(&inverse_llama_permute("v.blk.0.attn_q.weight".to_string(), &[8, 8], 2).unwrap())
        );
    }

    #[test]
    fn rejects_invalid_vision_permutation_shape() {
        let tensors = tensor_inventory()
            .into_iter()
            .map(|(name, shape)| {
                if name == "v.blk.0.attn_q.weight" {
                    (name, vec![7, 8])
                } else {
                    (name, shape)
                }
            })
            .collect::<Vec<_>>();
        let inventory = TensorInventory::new(
            tensors
                .iter()
                .map(|(name, shape)| (name.as_str(), shape.as_slice())),
        );
        let error = build_mistral3_bindings_from_inventory(&inventory, 2).unwrap_err();

        assert!(error.to_string().contains("inverse-permuted"));
    }

    fn tensor_inventory() -> Vec<(String, Vec<usize>)> {
        let mut tensors = vec![
            ("token_embd.weight".to_string(), vec![8, 8]),
            ("output_norm.weight".to_string(), vec![8]),
            ("output.weight".to_string(), vec![8, 8]),
            ("mm.1.weight".to_string(), vec![8, 8]),
            ("mm.2.weight".to_string(), vec![8, 8]),
            ("mm.input_norm.weight".to_string(), vec![8]),
            ("mm.patch_merger.weight".to_string(), vec![8, 32]),
            ("v.patch_embd.weight".to_string(), vec![8, 3, 2, 2]),
            ("v.pre_ln.weight".to_string(), vec![8]),
        ];
        for role in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            tensors.push((format!("blk.0.{role}.weight"), vec![8, 8]));
        }
        for role in ["attn_norm", "ffn_norm"] {
            tensors.push((format!("blk.0.{role}.weight"), vec![8]));
        }
        for role in [
            "attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down",
        ] {
            tensors.push((format!("v.blk.0.{role}.weight"), vec![8, 8]));
        }
        for role in ["ln1", "ln2"] {
            tensors.push((format!("v.blk.0.{role}.weight"), vec![8]));
        }
        tensors
    }
}
