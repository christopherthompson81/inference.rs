//! Mage-VL from llama.cpp's GGUF pair: a `qwen3` text GGUF beside a `magevl` projector.

use anyhow::Result;
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_required, bind_required_linear, map_usize, metadata_usize,
        under_language_model, validate_architecture, validate_projector,
    },
    nemotron_omni_bindings::map_f64,
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "magevl";
pub const TEXT_ARCHITECTURE: &str = "qwen3";
const FAMILY: &str = "Mage-VL";
const IMAGE_TOKEN: &str = "<|image_pad|>";
const VIDEO_TOKEN: &str = "<|video_pad|>";
const TOWER: &str = "model.visual";
const TOWER_TENSORS: &str = "v.";
const BLOCKS: &str = "v.blk.";
const PATCH_EMBEDDING: &str = "v.patch_embd.weight";
/// The pairs of half a head that time, height and width turn, of `ROPE_PARTS`.
const ROPE_SPLIT: [usize; 3] = [2, 3, 3];
const ROPE_PARTS: usize = 8;

/// `(heads * head_dim, ..)` rows in the checkpoint's order. llama.cpp's converter puts each head's even rows before its
/// odd ones, and in both the pairs that turn with time first, then those of height and width.
fn checkpoint_rows(
    rows: GgufTensorBinding,
    [heads, head_dim]: [usize; 2],
    columns: Option<usize>,
) -> GgufTensorBinding {
    let pairs = head_dim / 2;
    let unit = pairs / 2 / ROPE_PARTS;
    let whole = |first: Vec<usize>| first.into_iter().chain(columns).collect::<Vec<_>>();
    let by_head = rows.reshape(whole(vec![heads, head_dim]));
    let in_order = |base: usize| {
        let mut runs = Vec::new();
        for half in 0..2 {
            let mut start = base;
            for parts in ROPE_SPLIT {
                let len = parts * unit;
                runs.push(by_head.clone().slice(1, start + half * len, len));
                start += 2 * len;
            }
        }
        GgufTensorBinding::concat(runs, 1)
    };
    GgufTensorBinding::interleave(vec![in_order(0), in_order(pairs)], 1)
        .reshape(whole(vec![heads * head_dim]))
}

pub fn build_mage_vl_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let text = build_normal_bindings(
        archive,
        &NormalLoaderType::Qwen3,
        CanonicalGgufArchitecture::Qwen3,
    )?;
    let mut bindings = under_language_model(&text);
    let inventory = TensorInventory::from_archive(archive);
    bind_required(
        &inventory,
        &mut bindings,
        format!("{TOWER}.embeddings.patch_embedding.weight"),
        PATCH_EMBEDDING,
    )?;
    let modules = [
        ("layernorm_pre", "v.pre_ln"),
        ("merger.ln_q", "v.post_ln"),
        ("merger.mlp.0", "mm.0"),
        ("merger.mlp.2", "mm.2"),
    ];
    for (native, source) in modules {
        bind_required_linear(
            &inventory,
            &mut bindings,
            &format!("{TOWER}.{native}"),
            source,
        )?;
    }

    let width = metadata_usize(archive, "clip.vision.embedding_length")?;
    let heads = metadata_usize(archive, "clip.vision.attention.head_count")?;
    let head_dim = width / heads;
    anyhow::ensure!(
        head_dim.is_multiple_of(4 * ROPE_PARTS),
        "a {FAMILY} projector's heads of {head_dim} do not split 4:6:6"
    );
    for layer in inventory.require_layers(BLOCKS, FAMILY)? {
        let native = format!("{TOWER}.encoder.layers.{layer}");
        let source = format!("{BLOCKS}{layer}");
        for (module, stored) in [
            ("layer_norm1", "ln1"),
            ("layer_norm2", "ln2"),
            ("self_attn.proj", "attn_out"),
            ("mlp.fc1", "ffn_up"),
            ("mlp.fc2", "ffn_down"),
        ] {
            bind_required_linear(
                &inventory,
                &mut bindings,
                &format!("{native}.{module}"),
                &format!("{source}.{stored}"),
            )?;
        }
        for (part, columns) in [("weight", Some(width)), ("bias", None)] {
            let stored = format!("{source}.attn_qkv.{part}");
            inventory.shape(&stored)?;
            let third =
                |i: usize| GgufTensorBinding::tensor(stored.as_str()).slice(0, i * width, width);
            let turned = |i: usize| checkpoint_rows(third(i), [heads, head_dim], columns);
            bindings.insert(
                format!("{native}.self_attn.qkv.{part}"),
                GgufTensorBinding::concat(vec![turned(0), turned(1), third(2)], 0),
            );
        }
    }
    Ok(bindings)
}

/// The published config's sections, from the merged text and projector GGUFs.
pub fn synthesize_mage_vl_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    // the tower's `v.rope_freqs` would read as a text model's scaled frequencies
    let of_text = |name: &&String| !name.starts_with(TOWER_TENSORS);
    let tensor_names = archive.tensors().keys().filter(of_text);
    let tensor_names = tensor_names.cloned().collect::<Vec<_>>();
    let text = synthesize_normal_config_value(&NormalLoaderType::Qwen3, metadata, &tensor_names)?;
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let config = json!({
        "architectures": ["MageVLForConditionalGeneration"],
        "model_type": "mage_vl",
        "image_token_id": token_id(metadata, IMAGE_TOKEN, FAMILY)?,
        "video_token_id": token_id(metadata, VIDEO_TOKEN, FAMILY)?,
        "min_pixels": vision("image_min_pixels")?,
        "max_pixels": vision("image_max_pixels")?,
        "vision_config": {
            "hidden_size": vision("embedding_length")?,
            "intermediate_size": vision("feed_forward_length")?,
            "num_hidden_layers": vision("block_count")?,
            "num_attention_heads": vision("attention.head_count")?,
            "patch_size": vision("patch_size")?,
            "spatial_merge_size": vision("spatial_merge_size")?,
            "out_hidden_size": text["hidden_size"],
            "hidden_act": "gelu",
            "layer_norm_eps": map_f64(metadata, "clip.vision.attention.layer_norm_epsilon")?,
        },
        "text_config": text,
    });
    Ok(config.to_string())
}
