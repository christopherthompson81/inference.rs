//! Locks Qwen3.5 dense and MoE text-only prefill on tiny made-up weights, so sharing their text model moves nothing
//! it does not mean to.

use std::collections::HashMap;

use anyhow::Result;
use inference_nn::loaders::{DeviceMappedModelLoader, MultimodalModelLoader};
use inference_nn::paged_attention::AttentionImplementation;
use inference_nn::testing::{
    Snapshot, assert_snapshot, forward_multimodal, load_synthesized, metadata, names_digest,
    patched,
};
use inference_tensor::{DType, Tensor};
use serde_json::{Value, json};

use crate::loaders::{Qwen3_5Loader, Qwen3_5MoeLoader, Qwen3_5TextLoader};

const VOCAB: usize = 64;
const HIDDEN: usize = 64;
const LAYERS: usize = 4;
const MOE_INTERMEDIATE: usize = 32;
const EXPERTS: usize = 4;
// The alternate MLX layout the loaders probe for; leaving it absent selects the HF names.
const MLX_NAMES: &[&str] = &["vision_tower.", "language_model."];
// the optional table of an MTP head over a reduced vocabulary
const REDUCED_HEAD_IDS: &str = "mtp.d2t";

fn text() -> Value {
    json!({
        "head_dim": 32,
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": 128,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "hidden_act": "silu",
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1]
        },
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "tie_word_embeddings": false,
    })
}

fn moe_text() -> Value {
    patched(
        text(),
        json!({
            "moe_intermediate_size": MOE_INTERMEDIATE,
            "shared_expert_intermediate_size": 64,
            "num_experts": EXPERTS,
            "num_experts_per_tok": 2,
        }),
    )
}

fn config(text: Value) -> Value {
    json!({
        "text_config": text,
        "vision_config": {
            "depth": 2,
            "hidden_size": 32,
            "out_hidden_size": HIDDEN,
            "intermediate_size": 48,
            "num_heads": 2,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
        "image_token_id": 60,
        "video_token_id": 61,
        "vision_start_token_id": 62,
        "vision_end_token_id": 63,
        "tie_word_embeddings": false,
        "quantization_config": null,
    })
}

// HF stores the Qwen3.5 MoE experts one by one; layout detection reads these shapes before any tensor.
fn expert_shapes() -> HashMap<String, Vec<usize>> {
    experts_under((0..LAYERS).map(|layer| format!("model.language_model.layers.{layer}")))
}

fn experts_under(layers: impl Iterator<Item = String>) -> HashMap<String, Vec<usize>> {
    layers
        .flat_map(|layer| (0..EXPERTS).map(move |expert| format!("{layer}.mlp.experts.{expert}")))
        .flat_map(|p| {
            [
                (
                    format!("{p}.gate_proj.weight"),
                    vec![MOE_INTERMEDIATE, HIDDEN],
                ),
                (
                    format!("{p}.up_proj.weight"),
                    vec![MOE_INTERMEDIATE, HIDDEN],
                ),
                (
                    format!("{p}.down_proj.weight"),
                    vec![HIDDEN, MOE_INTERMEDIATE],
                ),
            ]
        })
        .collect()
}

fn prefill(
    loader: &dyn MultimodalModelLoader,
    config: &Value,
    shapes: HashMap<String, Vec<usize>>,
    dtype: DType,
) -> Result<(Tensor, u64)> {
    let (model, seen) = load_synthesized(MLX_NAMES, shapes, dtype, |vb| {
        loader.load(
            &config.to_string(),
            vb,
            metadata(),
            AttentionImplementation::Eager,
        )
    })?;
    Ok((
        forward_multimodal(model.as_ref())?,
        names_digest(seen.keys()),
    ))
}

fn check(logits: Tensor, digest: u64, names: u64, expected: Snapshot) -> Result<()> {
    assert_eq!(digest, names, "tensor names moved: {digest:#x}");
    assert_snapshot(&logits, VOCAB, &expected)
}

#[test]
fn qwen3_5_dense_prefill() -> Result<()> {
    let (logits, digest) = prefill(&Qwen3_5Loader, &config(text()), HashMap::new(), DType::F32)?;
    check(
        logits,
        digest,
        0xf2c1_663c_5a1e_bf86,
        Snapshot {
            probes: [-0.94613516, 0.67169124, 3.330963, 4.801997],
            sum: 21.30183,
            l2: 50.22795,
        },
    )
}

#[test]
fn qwen3_5_moe_prefill() -> Result<()> {
    let (logits, digest) = prefill(
        &Qwen3_5MoeLoader,
        &config(moe_text()),
        expert_shapes(),
        DType::F32,
    )?;
    check(
        logits,
        digest,
        0xdcb1_500e_458e_6eb2,
        Snapshot {
            probes: [-1.1597177, -0.73483646, 4.277953, 6.743806],
            sum: 32.44188,
            l2: 52.393734,
        },
    )
}

#[test]
fn qwen3_5_moe_prefill_bf16() -> Result<()> {
    // every expert taken, so that no near tie in the routing decides the pinned logits
    let text = patched(moe_text(), json!({ "num_experts_per_tok": EXPERTS }));
    let (logits, digest) = prefill(
        &Qwen3_5MoeLoader,
        &config(text),
        expert_shapes(),
        DType::BF16,
    )?;
    check(
        logits,
        digest,
        0xdcb1_500e_458e_6eb2,
        // the fused output gate rounds sigmoid(gate) * y to BF16 once
        Snapshot {
            probes: [-1.78125, -0.8046875, 3.859375, 5.53125],
            sum: 6.048462,
            l2: 51.713963,
        },
    )
}

// Device mapping places weights by these sizes, so each must be what the load actually reads.
fn sizing_matches_the_loaded_weights(
    loader: &impl MultimodalModelLoader,
    text: Value,
    mut shapes: HashMap<String, Vec<usize>>,
) -> Result<()> {
    let base = config(patched(text, json!({ "mtp_num_hidden_layers": 1 })));
    let with_mtp = patched(base.clone(), json!({ "_inference_mtp": true }));
    shapes.extend(experts_under(std::iter::once("mtp.layers.0".to_string())));
    let absent = [MLX_NAMES, &[REDUCED_HEAD_IDS]].concat();
    let (_, seen) = load_synthesized(&absent, shapes, DType::F32, |vb| {
        loader.load(
            &with_mtp.to_string(),
            vb,
            metadata(),
            AttentionImplementation::Eager,
        )
    })?;
    let loaded_bytes = |prefix: &str| -> usize {
        seen.iter()
            .filter(|(name, _)| name.starts_with(prefix))
            .map(|(_, elems)| elems * DType::F32.size_in_bytes())
            .sum()
    };
    let layers = loader.layer_sizes_in_bytes(
        &base.to_string(),
        DType::F32,
        inference_quant::PackFactor::ONE,
        None,
    )?;
    assert_eq!(
        layers.iter().sum::<usize>(),
        loaded_bytes("model.language_model.layers.")
    );
    let non_mapped = |config: &Value| {
        loader.non_mapped_size_in_bytes(
            &config.to_string(),
            DType::F32,
            inference_quant::PackFactor::ONE,
            None,
            None,
        )
    };
    assert_eq!(
        non_mapped(&with_mtp)? - non_mapped(&base)?,
        loaded_bytes("mtp.")
    );
    Ok(())
}

#[test]
fn qwen3_5_sizing_matches_the_loaded_weights() -> Result<()> {
    sizing_matches_the_loaded_weights(&Qwen3_5Loader, text(), HashMap::new())
}

#[test]
fn qwen3_5_moe_sizing_matches_the_loaded_weights() -> Result<()> {
    sizing_matches_the_loaded_weights(&Qwen3_5MoeLoader, moe_text(), expert_shapes())
}

#[test]
fn text_loader_reserves_the_mtp_layer_when_asked() -> Result<()> {
    let text = patched(text(), json!({ "mtp_num_hidden_layers": 1 }));
    let with_mtp = patched(text.clone(), json!({ "_inference_mtp": true }));
    let layers = |config: &Value| -> Result<usize> {
        Ok(Qwen3_5TextLoader
            .model_config(&config.to_string())?
            .num_layers())
    };
    assert_eq!(layers(&text)?, LAYERS);
    assert_eq!(layers(&with_mtp)?, LAYERS + 1);
    let head = |loader: &dyn DeviceMappedModelLoader, base: &Value, mtp: &Value| -> Result<usize> {
        let size = |config: &Value| {
            loader.non_mapped_size_in_bytes(
                &config.to_string(),
                DType::F32,
                inference_quant::PackFactor::ONE,
                None,
                None,
            )
        };
        Ok(size(mtp)? - size(base)?)
    };
    // the text-only and multimodal loaders size the same head
    let multimodal = config(text.clone());
    let multimodal_mtp = patched(multimodal.clone(), json!({ "_inference_mtp": true }));
    assert_eq!(
        head(&Qwen3_5TextLoader, &text, &with_mtp)?,
        head(&Qwen3_5Loader, &multimodal, &multimodal_mtp)?
    );
    Ok(())
}

// the most peak prefill memory a token took on Qwen3.5 0.8B, 9B and 27B (by intermediate size), which the estimate covers
const MEASURED_DENSE_PREFILL: [(usize, usize); 3] =
    [(3584, 135_168), (12_288, 266_240), (17_408, 397_312)];

#[test]
fn dense_prompt_activations_cover_the_measured_peaks() -> Result<()> {
    for (intermediate, measured) in MEASURED_DENSE_PREFILL {
        let text = patched(text(), json!({ "intermediate_size": intermediate }));
        for (loader, config) in [
            (
                &Qwen3_5TextLoader as &dyn DeviceMappedModelLoader,
                text.clone(),
            ),
            (&Qwen3_5Loader, config(text.clone())),
        ] {
            let estimate = loader
                .prompt_activation_bytes_per_token(&config.to_string())?
                .expect("a dense Qwen3.5 reports its prefill activations");
            assert!(
                estimate >= measured,
                "{estimate} < {measured} at {intermediate}"
            );
        }
    }
    Ok(())
}
