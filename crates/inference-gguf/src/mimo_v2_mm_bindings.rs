//! MiMo V2.5 and V2.6 from llama.cpp's GGUF pair: a `mimo2` text GGUF beside a `mimovl` projector, whose audio half
//! holds the encoder of the codec. The config takes from the published ones what llama.cpp writes no metadata for.

use anyhow::{Context, Result, bail};
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use serde_json::{Value as Json, json};

use super::{
    metadata::ContentMetadata,
    multimodal_binding_utils::{
        TensorInventory, bind_required, bind_required_linear, bind_required_linears,
        bind_required_with, map_usize, validate_architecture, validate_projector,
    },
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    qwen_multimodal_bindings::bind_qwen25_vl_tower,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "mimovl";
pub const TEXT_ARCHITECTURE: &str = "mimo2";
const FAMILY: &str = "MiMo V2";
const TOWER: &str = "visual";
const CODEBOOKS: &str = "a.rvq.codebook.weight";
const CODE_EMBEDDINGS: &str = "mm.a.code_embd.weight";
const EVERY_PATCH: i32 = -1;

const CODEC_LAYER: &[(&str, &str)] = &[
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.out_proj", "attn_out"),
    ("self_attn_layer_norm", "ln1"),
    ("fc1", "ffn_up"),
    ("fc2", "ffn_down"),
    ("final_layer_norm", "ln2"),
];
const GROUP_LAYER: &[(&str, &str)] = &[
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_out"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
    ("input_layernorm", "ln1"),
    ("post_attention_layernorm", "ln2"),
];

pub(super) fn integers(archive: &GgufArchive, key: &str) -> Result<Vec<i32>> {
    let (path_prefix, key) = key
        .rsplit_once('.')
        .context("a metadata key has a prefix")?;
    ContentMetadata {
        path_prefix,
        metadata: archive.metadata(),
    }
    .get_value(key)
}

pub fn build_mimo_v2_mm_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let mut bindings = build_normal_bindings(
        archive,
        &NormalLoaderType::MimoV2,
        CanonicalGgufArchitecture::Mimo2,
    )?;
    bind_qwen25_vl_tower(archive, TOWER, &mut bindings)?;
    let inventory = TensorInventory::from_archive(archive);
    for layer in inventory.layer_indices("v.blk.") {
        let source = format!("v.blk.{layer}.attn_sinks");
        if inventory.contains(&source) {
            let native = format!("{TOWER}.blocks.{layer}.attn.sinks");
            bind_required(&inventory, &mut bindings, native, source)?;
        }
    }
    if inventory.contains(CODEBOOKS) {
        bind_ears(archive, &inventory, &mut bindings)?;
    }
    Ok(bindings)
}

fn bind_ears(
    archive: &GgufArchive,
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    for (native, source) in [("conv1", "a.conv1d.1"), ("conv2", "a.conv1d.2")] {
        let (native, weight) = (format!("encoder.{native}"), format!("{source}.weight"));
        bind_required(inventory, bindings, format!("{native}.weight"), weight)?;
        // llama.cpp gives the bias a second dimension
        bind_required_with(
            inventory,
            bindings,
            format!("{native}.bias"),
            format!("{source}.bias"),
            |source, shape| {
                Ok(GgufTensorBinding::tensor(source).reshape(vec![shape.iter().product()]))
            },
        )?;
    }
    for layer in inventory.require_layers("a.blk.", FAMILY)? {
        let (native, source) = (format!("encoder.layers.{layer}"), format!("a.blk.{layer}"));
        bind_required_linears(inventory, bindings, &native, &source, CODEC_LAYER)?;
    }
    let group = "audio_encoder.input_local_transformer";
    for layer in inventory.require_layers("mm.a.local_blk.", FAMILY)? {
        let native = format!("{group}.layers.{layer}");
        let source = format!("mm.a.local_blk.{layer}");
        bind_required_linears(inventory, bindings, &native, &source, GROUP_LAYER)?;
    }
    for (native, source) in [
        ("encoder.layer_norm", "a.post_ln"),
        ("encoder.down_sample_layer.0", "a.downsample.conv"),
        ("encoder.down_sample_norm", "a.downsample.norm"),
        (&format!("{group}.norm"), "mm.a.local_norm"),
        ("audio_encoder.projection.mlp.0", "mm.a.mlp.1"),
        ("audio_encoder.projection.mlp.2", "mm.a.mlp.2"),
    ] {
        bind_required_linear(inventory, bindings, native, source)?;
    }
    // the books lie in one tensor, each filled up to the longest
    let sizes = integers(archive, "clip.audio.rvq.codebook_size")?;
    let width = inventory.shape(CODEBOOKS)?[2];
    for (book, size) in sizes.into_iter().enumerate() {
        let size = usize::try_from(size)?;
        bindings.insert(
            format!("encoder.quantizer.vq.layers.{book}._codebook.embed"),
            GgufTensorBinding::tensor(CODEBOOKS)
                .slice(0, book, 1)
                .slice(1, 0, size)
                .reshape(vec![size, width]),
        );
    }
    let [books, codes, width] = *inventory.shape(CODE_EMBEDDINGS)? else {
        bail!("{FAMILY}'s `{CODE_EMBEDDINGS}` has a table a codebook");
    };
    for book in 0..books {
        bindings.insert(
            format!("speech_embeddings.{book}.weight"),
            GgufTensorBinding::tensor(CODE_EMBEDDINGS)
                .slice(0, book, 1)
                .reshape(vec![codes, width]),
        );
    }
    Ok(())
}

/// The published config from the merged text and projector GGUFs.
pub fn synthesize_mimo_v2_mm_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let mut config =
        synthesize_normal_config_value(&NormalLoaderType::MimoV2, metadata, &tensor_names)?;
    let inventory = TensorInventory::from_archive(archive);
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let token = |token: &str| token_id(metadata, token, FAMILY);
    let kinds = integers(archive, "clip.vision.wa_pattern_mode")?;
    let (heads, kv_heads) = (
        vision("attention.head_count")?,
        vision("attention.head_count_kv")?,
    );
    let hidden_size = config["hidden_size"].clone();
    config["architectures"] = json!(["MiMoV2ForCausalLM"]);
    config["vision_config"] = json!({
        "depth": vision("block_count")?,
        "hidden_size": vision("embedding_length")?,
        "intermediate_size": vision("feed_forward_length")?,
        "out_hidden_size": hidden_size,
        "num_heads": heads,
        "num_key_value_heads": kv_heads,
        "qk_channels": inventory.shape("v.blk.0.attn_qkv.weight")?[0] / (heads + 2 * kv_heads),
        "hidden_act": "silu",
        "patch_size": vision("patch_size")?,
        "spatial_merge_size": vision("spatial_merge_size")?,
        "temporal_patch_size": 2,
        "fullatt_block_indexes": (kinds.iter().enumerate())
            .filter_map(|(layer, kind)| (*kind == EVERY_PATCH).then_some(layer))
            .collect::<Vec<_>>(),
        "vit_window_attn_types": kinds,
        "use_sink": true,
        "visual_token_window_size": vision("window_size")?,
    });
    config["processor_config"] = json!({
        "image_token_id": token("<|image_pad|>")?,
        "video_token_id": token("<|video_pad|>")?,
        "audio_token_id": token("<|audio_pad|>")?,
        "vision_start_token_id": token("<|vision_start|>")?,
        "vision_end_token_id": token("<|vision_end|>")?,
        "video_start_token_id": token("<|mimo_video_start|>")?,
        "video_end_token_id": token("<|mimo_video_end|>")?,
        "audio_start_token_id": token("<|mimo_audio_start|>")?,
        "audio_end_token_id": token("<|mimo_audio_end|>")?,
        "image_min_pixels": 8192,
        "image_max_pixels": 8_388_608,
        "video_min_pixels": 8192,
        "video_max_pixels": 8_388_608,
        "video_total_max_pixels": 268_435_456,
        "audio_input_id_per_second": 25.0,
        "audio_group_size": 4,
        "fps": 1.0,
        "max_frames": 3600,
    });
    if inventory.contains(CODEBOOKS) {
        config["audio_config"] = ears_config(archive, &inventory, hidden_size)?;
        config["audio_tokenizer"] = codec_config(archive, &inventory)?;
    }
    Ok(config.to_string())
}

fn ears_config(archive: &GgufArchive, inventory: &TensorInventory<'_>, out: Json) -> Result<Json> {
    let audio = |key: &str| map_usize(archive.metadata(), &format!("clip.audio.{key}"));
    let [books, codes, width] = inventory.shape(CODE_EMBEDDINGS)? else {
        bail!("{FAMILY}'s `{CODE_EMBEDDINGS}` has a table a codebook");
    };
    Ok(json!({
        "audio_channels": books,
        "group_size": audio("local_group_size")?,
        "input_local_dim": width,
        "input_local_layers": audio("local_block_count")?,
        // llama.cpp gives both stacks the codec's
        "input_local_attn_heads": audio("attention.head_count")?,
        "input_local_intermediate_size": inventory.shape("mm.a.local_blk.0.ffn_up.weight")?[0],
        "out_hidden_size": out,
        "speech_vocab_size": codes.to_string(),
    }))
}

fn codec_config(archive: &GgufArchive, inventory: &TensorInventory<'_>) -> Result<Json> {
    let audio = |key: &str| map_usize(archive.metadata(), &format!("clip.audio.{key}"));
    let kinds = integers(archive, "clip.audio.wa_pattern_mode")?;
    let wide = kinds.iter().position(|kind| *kind == EVERY_PATCH);
    let kernel = |conv: &str| Ok::<_, anyhow::Error>(inventory.shape(conv)?[2]);
    let sizes = integers(archive, "clip.audio.rvq.codebook_size")?;
    Ok(json!({
        "d_model": audio("embedding_length")?,
        "encoder_layers": audio("block_count")?,
        "encoder_attention_heads": audio("attention.head_count")?,
        "encoder_ffn_dim": audio("feed_forward_length")?,
        "encoder_skip_layer_id": 3,
        "encoder_causal": true,
        "encoder_attn_window_size": [audio("window_size")?, 0],
        "hybrid_attention": wide.is_some(),
        // the last layer of each block hears everything
        "swa_per_block": wide.map_or(1, |layer| layer + 1),
        "kernel_size": kernel("a.conv1d.1.weight")?,
        "stride_size": 2,
        "avg_pooler": kernel("a.downsample.conv.weight")?,
        "n_mels": audio("num_mel_bins")?,
        "nfft": 960,
        "hop_length": 240,
        "sampling_rate": 24_000,
        "num_quantizers": sizes.len(),
        "codebook_size": sizes,
        "rope_theta": 10_000.0,
        "activation_function": "gelu",
    }))
}
