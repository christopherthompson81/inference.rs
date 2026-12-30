use std::collections::{BTreeSet, HashMap};

use anyhow::{Context, Result, bail};
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use inference_tensor::quantized::gguf_file::Value;

use inference_nn::{
    gdn::GDN_V_HEAD_LAYOUT_CONFIG_KEY,
    loaders::{MultimodalLoaderType, NormalLoaderType},
};
use serde_json::json;

use super::normal_config::synthesize_normal_config_value;
use super::qwen_omni_config::{synthesize_qwen3_omni_config, synthesize_qwen25_omni_config};

const GENERAL_ARCHITECTURE: &str = "general.architecture";
const PROJECTOR_TYPE: &str = "clip.projector_type";
const VISION_PROJECTOR_TYPE: &str = "clip.vision.projector_type";
const AUDIO_PROJECTOR_TYPE: &str = "clip.audio.projector_type";
const DEEPSTACK_LAYERS: &str = "clip.vision.is_deepstack_layers";
const SPATIAL_MERGE: &str = "clip.vision.spatial_merge_size";
const POSITION_EMBEDDING: &str = "v.position_embd.weight";
// Qwen3.5's and Qwen4's published image processors
const PATCHES_MERGED: usize = 2;
const FRAMES_MERGED: usize = 2;
const IMAGE_PIXELS: [usize; 2] = [65_536, 16_777_216];
const IMAGE_NORM: [f32; 3] = [0.5; 3];

const QWEN2VL_PROJECTOR: &str = "qwen2vl_merger";
const QWEN25VL_PROJECTOR: &str = "qwen2.5vl_merger";
const QWEN3VL_PROJECTOR: &str = "qwen3vl_merger";
const QWEN3A_PROJECTOR: &str = "qwen3a";
const QWEN25O_PROJECTOR: &str = "qwen2.5o";
// EXAONE 4.5: Qwen2.5-VL's tower with GQA beside an `exaone4` text stack
const EXAONE45_PROJECTOR: &str = "exaone4_5";
// the released Qwen3-ASR checkpoints keep the model under `thinker.`
const QWEN3_ASR_TEXT: &str = "thinker.model";
const QWEN3_ASR_LM_HEAD: &str = "thinker.lm_head";
const QWEN3_ASR_AUDIO: &str = "thinker.audio_tower";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum QwenMultimodalFamily {
    Qwen2Vl,
    Qwen25Vl,
    Qwen25Omni,
    Qwen3Vl,
    Qwen3VlMoe,
    Qwen3OmniMoe,
    Qwen35,
    Qwen35Moe,
    // Qwen3.8-Flash-Next: Qwen3.5 MoE with hyper-connections and PLE, text only for now
    Qwen4Exp,
    // a Qwen3 dense text model under the `qwen3vl` architecture, with the AuT audio tower
    Qwen3Asr,
    Exaone45,
}

impl QwenMultimodalFamily {
    fn loader_type(self) -> MultimodalLoaderType {
        match self {
            Self::Qwen2Vl => MultimodalLoaderType::Qwen2VL,
            Self::Qwen25Vl => MultimodalLoaderType::Qwen2_5VL,
            Self::Qwen25Omni => MultimodalLoaderType::Qwen2_5Omni,
            Self::Qwen3Vl => MultimodalLoaderType::Qwen3VL,
            Self::Qwen3VlMoe => MultimodalLoaderType::Qwen3VLMoE,
            Self::Qwen3OmniMoe => MultimodalLoaderType::Qwen3OmniMoe,
            Self::Qwen35 => MultimodalLoaderType::Qwen3_5,
            Self::Qwen35Moe => MultimodalLoaderType::Qwen3_5Moe,
            Self::Qwen4Exp => MultimodalLoaderType::Qwen4Exp,
            Self::Qwen3Asr => MultimodalLoaderType::Qwen3Asr,
            Self::Exaone45 => MultimodalLoaderType::Exaone4_5,
        }
    }

    fn uses_qwen3_vision(self) -> bool {
        matches!(
            self,
            Self::Qwen3Vl
                | Self::Qwen3VlMoe
                | Self::Qwen3OmniMoe
                | Self::Qwen35
                | Self::Qwen35Moe
                | Self::Qwen4Exp
        )
    }

    // the text stack's and the head's native names
    fn text_names(self) -> (&'static str, &'static str) {
        match self {
            Self::Qwen2Vl | Self::Qwen25Vl => ("model", "lm_head"),
            Self::Qwen3Asr | Self::Qwen3OmniMoe | Self::Qwen25Omni => {
                (QWEN3_ASR_TEXT, QWEN3_ASR_LM_HEAD)
            }
            _ => ("model.language_model", "lm_head"),
        }
    }

    // the Qwen2-VL-style tower's native prefix
    fn vision_prefix(self) -> &'static str {
        match self {
            Self::Exaone45 => "model.visual",
            Self::Qwen3OmniMoe | Self::Qwen25Omni => "thinker.visual",
            _ => "visual",
        }
    }

    // post-norm layers (EXAONE 4's), whose post-attention norm llama.cpp names `post_attention_norm`
    fn has_post_norms(self) -> bool {
        self == Self::Exaone45
    }

    fn has_gemma_norm_offsets(self) -> bool {
        matches!(self, Self::Qwen35 | Self::Qwen35Moe | Self::Qwen4Exp)
    }
}

const JOINT_HEAD_PREFIXES: [&str; 3] = ["decision.", "dec.blk.", "token_types."];

struct TensorInventory {
    shapes: HashMap<String, Vec<usize>>,
}

impl TensorInventory {
    fn from_archive(archive: &GgufArchive) -> Self {
        Self {
            shapes: archive
                .tensors()
                .iter()
                .map(|(name, info)| (name.clone(), info.shape().to_vec()))
                .collect(),
        }
    }

    #[cfg(test)]
    fn new(tensors: impl IntoIterator<Item = (String, Vec<usize>)>) -> Self {
        Self {
            shapes: tensors.into_iter().collect(),
        }
    }

    fn contains(&self, name: &str) -> bool {
        self.shapes.contains_key(name)
    }

    fn shape(&self, name: &str) -> Result<&[usize]> {
        self.shapes
            .get(name)
            .map(Vec::as_slice)
            .with_context(|| format!("cannot find GGUF tensor `{name}`"))
    }

    fn layer_indices(&self, prefix: &str) -> BTreeSet<usize> {
        self.shapes
            .keys()
            .filter_map(|name| name.strip_prefix(prefix)?.split_once('.')?.0.parse().ok())
            .collect()
    }
}

#[derive(Clone, Copy, Debug)]
struct GdnMetadata {
    key_heads: usize,
    value_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
}

impl GdnMetadata {
    fn value_per_key(self) -> Result<usize> {
        if self.key_heads == 0
            || self.value_heads == 0
            || !self.value_heads.is_multiple_of(self.key_heads)
        {
            bail!(
                "Qwen3.5 GDN has {} key heads and {} value heads",
                self.key_heads,
                self.value_heads
            );
        }
        Ok(self.value_heads / self.key_heads)
    }

    fn key_dim(self) -> Result<usize> {
        self.key_heads
            .checked_mul(self.key_head_dim)
            .context("Qwen3.5 GDN key dimension overflow")
    }

    fn value_dim(self) -> Result<usize> {
        self.value_heads
            .checked_mul(self.value_head_dim)
            .context("Qwen3.5 GDN value dimension overflow")
    }
}

pub fn qwen_multimodal_loader_type(archive: &GgufArchive) -> Result<MultimodalLoaderType> {
    qwen_family(archive).map(QwenMultimodalFamily::loader_type)
}

pub fn build_qwen_multimodal_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let family = qwen_family(archive)?;
    let inventory = TensorInventory::from_archive(archive);
    let deepstack_layers = metadata_bool_indices(archive, DEEPSTACK_LAYERS)?;
    let gdn = if family.has_gemma_norm_offsets() {
        Some(read_gdn_metadata(archive)?)
    } else {
        None
    };
    let mut bindings = build_qwen_multimodal_bindings_from_inventory(
        &inventory,
        family,
        deepstack_layers.as_deref(),
        gdn,
    )?;
    if family == QwenMultimodalFamily::Qwen4Exp {
        bind_flash_next(archive, &inventory, &mut bindings)?;
    }
    if matches!(
        family,
        QwenMultimodalFamily::Qwen35
            | QwenMultimodalFamily::Qwen35Moe
            | QwenMultimodalFamily::Qwen4Exp
            | QwenMultimodalFamily::Exaone45
    ) {
        bind_mtp(archive, &inventory, family, &mut bindings)?;
    }
    Ok(bindings)
}

pub fn normalize_qwen_multimodal_config(
    loader_type: &MultimodalLoaderType,
    config: &str,
) -> Result<String> {
    if *loader_type == MultimodalLoaderType::Qwen3Asr {
        return nest_qwen3_asr_config(config);
    }
    if !matches!(
        loader_type,
        MultimodalLoaderType::Qwen3_5
            | MultimodalLoaderType::Qwen3_5Moe
            | MultimodalLoaderType::Qwen4Exp
            | MultimodalLoaderType::MiniCpmV
            | MultimodalLoaderType::FishRealtime
    ) {
        return Ok(config.to_string());
    }
    let mut config: serde_json::Value =
        serde_json::from_str(config).context("Qwen3.5 multimodal config is not valid JSON")?;
    let config = config
        .as_object_mut()
        .context("Qwen3.5 multimodal config requires a JSON object")?;
    config.insert("quantization_config".to_string(), serde_json::Value::Null);
    let text_config = config
        .get_mut("text_config")
        .and_then(serde_json::Value::as_object_mut)
        .context("Qwen3.5 multimodal config requires an object-valued `text_config`")?;
    text_config.insert("quantization_config".to_string(), serde_json::Value::Null);
    text_config.insert(
        GDN_V_HEAD_LAYOUT_CONFIG_KEY.to_string(),
        serde_json::Value::String("tiled".to_string()),
    );
    serde_json::to_string(&config).context("Failed to serialize Qwen3.5 multimodal config")
}

pub fn build_qwen35_text_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let architecture = metadata_string(archive, GENERAL_ARCHITECTURE)?
        .context("GGUF metadata is missing `general.architecture`")?;
    let family = match architecture {
        "qwen35" => QwenMultimodalFamily::Qwen35,
        "qwen35moe" | "clover_moe" => QwenMultimodalFamily::Qwen35Moe,
        "qwen4exp" => QwenMultimodalFamily::Qwen4Exp,
        _ => bail!("Qwen3.5 text binding does not support `{architecture}`"),
    };
    let inventory = TensorInventory::from_archive(archive);
    let mut bindings = GgufBindingMap::new();
    let gdn = Some(read_gdn_metadata(archive)?);
    bind_text(&inventory, family, gdn, &mut bindings)?;
    if family == QwenMultimodalFamily::Qwen4Exp {
        bind_flash_next(archive, &inventory, &mut bindings)?;
    }
    bind_mtp(archive, &inventory, family, &mut bindings)?;
    Ok(bindings)
}

// Qwen3.8-Flash-Next's hyper-connections (`hc_*`, `output_hc_*`) and PLE (`ple_*`, the n-gram table).
fn bind_flash_next(
    archive: &GgufArchive,
    inventory: &TensorInventory,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let family = QwenMultimodalFamily::Qwen4Exp;
    let model = "model.language_model";
    let hyper = |bindings: &mut GgufBindingMap, native: &str, source: &str| -> Result<()> {
        bind_text_norm(
            inventory,
            bindings,
            family,
            format!("{native}.hc_norm.weight"),
            format!("{source}_norm.weight"),
        );
        for (target, role) in [
            ("input_mix_weight_down", "down"),
            ("input_mix_weight_up", "up"),
            ("block_inject_weight", "inject"),
        ] {
            bind(
                inventory,
                bindings,
                format!("{native}.{target}.weight"),
                format!("{source}_{role}.weight"),
            );
        }
        // llama.cpp converts the down and inject projections, which read the same normed streams, as one `[down |
        // inject]` weight; the up projection's width says where the down rows end
        let merged = format!("{source}_down_inject.weight");
        if inventory.contains(&merged) {
            let &[rows, _] = inventory.shape(&merged)? else {
                bail!("Flash-Next hyper-connection `{merged}` must be rank 2");
            };
            let up = format!("{source}_up.weight");
            let &[_, low_rank] = inventory.shape(&up)? else {
                bail!("Flash-Next hyper-connection `{up}` must be rank 2");
            };
            if low_rank >= rows {
                bail!(
                    "Flash-Next hyper-connection `{merged}` has {rows} rows for a {low_rank}-wide down"
                );
            }
            for (target, start, len) in [
                ("input_mix_weight_down", 0, low_rank),
                ("block_inject_weight", low_rank, rows - low_rank),
            ] {
                bindings.insert(
                    format!("{native}.{target}.weight"),
                    GgufTensorBinding::tensor(&merged).slice(0, start, len),
                );
            }
        }
        Ok(())
    };
    // llama.cpp splits the indexer's fused `index_qk_proj` into its query and key halves
    let indexer = |bindings: &mut GgufBindingMap, native: &str, source: &str| {
        let indexer = format!("{native}.self_attn.indexer");
        for (target, role) in [("index_q_proj", "q_proj"), ("index_k_proj", "k_proj")] {
            bind(
                inventory,
                bindings,
                format!("{indexer}.{target}.weight"),
                format!("{source}.indexer.{role}.weight"),
            );
        }
        for (target, role) in [("q_layernorm", "q_norm"), ("k_layernorm", "k_norm")] {
            bind_text_norm(
                inventory,
                bindings,
                family,
                format!("{indexer}.{target}.weight"),
                format!("{source}.indexer.{role}.weight"),
            );
        }
    };
    hyper(
        bindings,
        &format!("{model}.hyper_connection_mixer"),
        "output_hc",
    )?;
    // the built-in MTP head's block (after the main stack, in the model's file or its own) and its own mixer
    if let Some(first) = mtp_first_block(archive)? {
        let source = format!("blk.{first}");
        hyper(
            bindings,
            "mtp.layers.0.attn_hyper_connection",
            &format!("{source}.hc_attn"),
        )?;
        hyper(
            bindings,
            "mtp.layers.0.mlp_hyper_connection",
            &format!("{source}.hc_ffn"),
        )?;
        indexer(bindings, "mtp.layers.0", &source);
        hyper(
            bindings,
            "mtp.hyper_connection_mixer",
            &format!("{source}.nextn.hc_head"),
        )?;
    }
    for layer in inventory.layer_indices("blk.") {
        let native = format!("{model}.layers.{layer}");
        hyper(
            bindings,
            &format!("{native}.attn_hyper_connection"),
            &format!("blk.{layer}.hc_attn"),
        )?;
        hyper(
            bindings,
            &format!("{native}.mlp_hyper_connection"),
            &format!("blk.{layer}.hc_ffn"),
        )?;
        for (target, role) in [("key_proj", "ple_key"), ("value_proj", "ple_value")] {
            bind(
                inventory,
                bindings,
                format!("{native}.ple.{target}.weight"),
                format!("blk.{layer}.{role}.weight"),
            );
        }
        for (target, role) in [
            ("norm_key", "ple_norm_key"),
            ("norm_query", "ple_norm_query"),
            ("norm_conv", "ple_norm_conv"),
        ] {
            bind_text_norm(
                inventory,
                bindings,
                family,
                format!("{native}.ple.{target}.weight"),
                format!("blk.{layer}.{role}.weight"),
            );
        }
        indexer(bindings, &native, &format!("blk.{layer}"));
        // llama.cpp squeezes the depthwise conv's unit dimension
        let conv = format!("blk.{layer}.ple_conv1d.weight");
        if inventory.contains(&conv) {
            let binding = match inventory.shape(&conv)? {
                [channels, kernel] => {
                    GgufTensorBinding::tensor(&conv).reshape(vec![*channels, 1, *kernel])
                }
                [_, 1, _] => GgufTensorBinding::tensor(&conv),
                shape => bail!("PLE conv `{conv}` has an unexpected shape {shape:?}"),
            };
            bindings.insert(format!("{native}.ple.conv1d.weight"), binding);
        }
    }
    let ple_layers = metadata_usize_values(archive, "qwen4exp.ple.layers")?;
    if let [layer] = ple_layers.as_slice() {
        bind(
            inventory,
            bindings,
            format!("{model}.layers.{layer}.ple.ple_embedding.ngram_embedding.weight"),
            "per_layer_token_embd.weight",
        );
    }
    Ok(())
}

// The first MTP block: the `nextn` blocks are the last of the block count
fn mtp_first_block(archive: &GgufArchive) -> Result<Option<usize>> {
    let architecture = metadata_string(archive, GENERAL_ARCHITECTURE)?
        .context("GGUF metadata is missing `general.architecture`")?;
    let nextn_key = format!("{architecture}.nextn_predict_layers");
    if archive.metadata().get(&nextn_key).is_none() {
        return Ok(None);
    }
    let block_count = metadata_usize(archive, &format!("{architecture}.block_count"))?;
    let nextn_layers = metadata_usize(archive, &nextn_key)?;
    block_count
        .checked_sub(nextn_layers)
        .map(Some)
        .with_context(|| {
            format!("`{nextn_key}` ({nextn_layers}) exceeds the block count {block_count}")
        })
}

// llama.cpp stores the built-in MTP head as the blocks after the main stack, plus `nextn` fc and norm tensors.
fn bind_mtp(
    archive: &GgufArchive,
    inventory: &TensorInventory,
    family: QwenMultimodalFamily,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let architecture = metadata_string(archive, GENERAL_ARCHITECTURE)?
        .context("GGUF metadata is missing `general.architecture`")?;
    let nextn_key = format!("{architecture}.nextn_predict_layers");
    if archive.metadata().get(&nextn_key).is_none() {
        return Ok(());
    }
    let block_count = metadata_usize(archive, &format!("{architecture}.block_count"))?;
    let nextn_layers = metadata_usize(archive, &nextn_key)?;
    let first = block_count.checked_sub(nextn_layers).with_context(|| {
        format!("`{nextn_key}` ({nextn_layers}) exceeds the block count {block_count}")
    })?;
    bind_mtp_layers(inventory, family, first, nextn_layers, bindings)
}

fn bind_mtp_layers(
    inventory: &TensorInventory,
    family: QwenMultimodalFamily,
    first: usize,
    nextn_layers: usize,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    for mtp_layer in 0..nextn_layers {
        let native = format!("mtp.layers.{mtp_layer}");
        let source = format!("blk.{}", first + mtp_layer);
        bind_layer(inventory, family, None, &native, &source, bindings)?;
    }
    let source = format!("blk.{first}.nextn");
    bind(
        inventory,
        bindings,
        "mtp.fc.weight",
        format!("{source}.eh_proj.weight"),
    );
    // a head drafting over a reduced vocabulary of its own
    bind(
        inventory,
        bindings,
        "mtp.lm_head.weight",
        format!("{source}.shared_head_head.weight"),
    );
    bind(inventory, bindings, "mtp.d2t", "d2t");
    for (target, role) in [
        ("mtp.pre_fc_norm_embedding.weight", "enorm.weight"),
        ("mtp.pre_fc_norm_hidden.weight", "hnorm.weight"),
        ("mtp.norm.weight", "shared_head_norm.weight"),
    ] {
        bind_text_norm(
            inventory,
            bindings,
            family,
            target,
            format!("{source}.{role}"),
        );
    }
    Ok(())
}

// the GGUF binds the original repos' `thinker.` names, so an `-hf` repo's flat config takes their nested form
fn nest_qwen3_asr_config(config: &str) -> Result<String> {
    const NESTED: [&str; 3] = ["audio_config", "text_config", "audio_token_id"];
    let mut config: serde_json::Value =
        serde_json::from_str(config).context("Qwen3-ASR config is not valid JSON")?;
    let object = config
        .as_object_mut()
        .context("Qwen3-ASR config requires a JSON object")?;
    if !object.contains_key("thinker_config") {
        let thinker = NESTED
            .iter()
            .filter_map(|key| Some(((*key).to_string(), object.remove(*key)?)))
            .collect::<serde_json::Map<_, _>>();
        object.insert(
            "thinker_config".to_string(),
            serde_json::Value::Object(thinker),
        );
    }
    serde_json::to_string(&config).context("Failed to serialize Qwen3-ASR config")
}

fn qwen_family(archive: &GgufArchive) -> Result<QwenMultimodalFamily> {
    let architecture = metadata_string(archive, GENERAL_ARCHITECTURE)?
        .context("GGUF metadata is missing `general.architecture`")?;
    let projector = projector_type(archive)?;
    qwen_family_from_names(architecture, projector)
}

/// Whether `architecture` is a Qwen multimodal GGUF's text side, under any projector it pairs with.
pub fn is_qwen_multimodal_architecture(architecture: &str) -> bool {
    [
        QWEN2VL_PROJECTOR,
        QWEN25VL_PROJECTOR,
        QWEN25O_PROJECTOR,
        QWEN3VL_PROJECTOR,
        QWEN3A_PROJECTOR,
        EXAONE45_PROJECTOR,
    ]
    .into_iter()
    .any(|projector| qwen_family_from_names(architecture, Some(projector)).is_ok())
}

/// Whether a text GGUF of `architecture` beside a `projector` describes its own config.
pub fn describes_own_config(architecture: &str, projector: &str) -> bool {
    matches!(
        qwen_family_from_names(architecture, Some(projector)),
        Ok(QwenMultimodalFamily::Qwen25Omni | QwenMultimodalFamily::Qwen3OmniMoe)
    )
}

/// The text model of a family whose config [`synthesize_qwen35_vl_configs`] makes, with its class in transformers.
fn qwen35_text(family: QwenMultimodalFamily) -> Option<(NormalLoaderType, &'static str)> {
    match family {
        QwenMultimodalFamily::Qwen35 => {
            Some((NormalLoaderType::Qwen3_5, "Qwen3_5ForConditionalGeneration"))
        }
        QwenMultimodalFamily::Qwen35Moe => Some((
            NormalLoaderType::Qwen3_5Moe,
            "Qwen3_5MoeForConditionalGeneration",
        )),
        QwenMultimodalFamily::Qwen4Exp => Some((
            NormalLoaderType::Qwen4Exp,
            "Qwen4MoeForConditionalGeneration",
        )),
        _ => None,
    }
}

/// Whether [`synthesize_qwen35_vl_configs`] can stand in for the base repository of these GGUFs, when they name none.
pub fn needs_no_base_model(architecture: &str, projector: &str) -> bool {
    qwen_family_from_names(architecture, Some(projector))
        .is_ok_and(|family| qwen35_text(family).is_some())
}

/// `config.json` and `preprocessor_config.json` of a Qwen3.5 or Qwen4 whose merged GGUFs name no base repository, with
/// the published models' pixel limits where the projector has none.
pub fn synthesize_qwen35_vl_configs(archive: &GgufArchive) -> Result<Option<[String; 2]>> {
    // the caller has any architecture's
    let Some((text, class)) = qwen_family(archive).ok().and_then(qwen35_text) else {
        return Ok(None);
    };
    let names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let mut text = synthesize_normal_config_value(&text, archive.metadata(), &names)?;
    let tied = !archive.contains_tensor("output.weight");
    text["tie_word_embeddings"] = tied.into();
    let vision = |key: &str| metadata_usize(archive, &format!("clip.vision.{key}"));
    let positions = archive.tensors().get(POSITION_EMBEDDING);
    let positions = positions.and_then(|info| info.shape().first().copied());
    let positions = positions.with_context(|| format!("GGUF has no `{POSITION_EMBEDDING}`"))?;
    let merge = match archive.metadata_value(SPATIAL_MERGE) {
        Some(_) => metadata_usize(archive, SPATIAL_MERGE)?,
        None => PATCHES_MERGED,
    };
    let patch = vision("patch_size")?;
    let token = |token| super::whisper_audio_bindings::token_id(archive.metadata(), token, class);
    let config = json!({
        "architectures": [class],
        "image_token_id": token("<|image_pad|>")?,
        "text_config": text,
        "tie_word_embeddings": tied,
        "video_token_id": token("<|video_pad|>")?,
        "vision_config": {
            "deepstack_visual_indexes": metadata_bool_indices(archive, DEEPSTACK_LAYERS)?.unwrap_or_default(),
            "depth": vision("block_count")?,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": vision("embedding_length")?,
            "in_channels": 3,
            "intermediate_size": vision("feed_forward_length")?,
            "num_heads": vision("attention.head_count")?,
            "num_position_embeddings": positions,
            "out_hidden_size": vision("projection_dim")?,
            "patch_size": patch,
            "spatial_merge_size": merge,
            "temporal_patch_size": FRAMES_MERGED,
        },
        "vision_end_token_id": token("<|vision_end|>")?,
        "vision_start_token_id": token("<|vision_start|>")?,
    });
    let [fewest, most] = IMAGE_PIXELS;
    let preprocessor = json!({
        "image_mean": IMAGE_NORM,
        "image_std": IMAGE_NORM,
        "merge_size": merge,
        "patch_size": patch,
        "size": {
            "longest_edge": vision("image_max_pixels").unwrap_or(most),
            "shortest_edge": vision("image_min_pixels").unwrap_or(fewest),
        },
        "temporal_patch_size": FRAMES_MERGED,
    });
    Ok(Some([config.to_string(), preprocessor.to_string()]))
}

/// The config the merged GGUFs describe, for the families that need no base repository.
pub fn synthesize_qwen_multimodal_config(archive: &GgufArchive) -> Result<Option<String>> {
    match qwen_family(archive)? {
        QwenMultimodalFamily::Qwen25Omni => synthesize_qwen25_omni_config(archive).map(Some),
        QwenMultimodalFamily::Qwen3OmniMoe => {
            let marked = metadata_bool_indices(archive, DEEPSTACK_LAYERS)?.unwrap_or_default();
            let deepstack = written_deepstack_layers(marked, |name| archive.contains_tensor(name));
            synthesize_qwen3_omni_config(archive, &deepstack).map(Some)
        }
        _ => Ok(None),
    }
}

// llama.cpp's converter used to mark Qwen3-Omni's deepstack layers without writing their mergers
fn written_deepstack_layers(marked: Vec<usize>, written: impl Fn(&str) -> bool) -> Vec<usize> {
    let any = marked
        .iter()
        .any(|layer| written(&format!("v.deepstack.{layer}.norm.weight")));
    if any || marked.is_empty() {
        return marked;
    }
    tracing::warn!(
        "This projector lacks the deepstack mergers its metadata names, so images and videos are seen less well than \
         with the published checkpoint. Convert the checkpoint again with a current llama.cpp to have them."
    );
    Vec::new()
}

fn qwen_family_from_names(
    architecture: &str,
    projector: Option<&str>,
) -> Result<QwenMultimodalFamily> {
    let family = match architecture {
        "qwen2vl" => match projector {
            Some(QWEN2VL_PROJECTOR) => QwenMultimodalFamily::Qwen2Vl,
            Some(QWEN25VL_PROJECTOR) => QwenMultimodalFamily::Qwen25Vl,
            Some(QWEN25O_PROJECTOR) => QwenMultimodalFamily::Qwen25Omni,
            Some(other) => bail!("unsupported Qwen 2 VL projector `{other}`"),
            None => bail!(
                "`qwen2vl` requires projector metadata to distinguish Qwen 2 VL from Qwen 2.5 VL"
            ),
        },
        "qwen3vl" if projector == Some(QWEN3A_PROJECTOR) => QwenMultimodalFamily::Qwen3Asr,
        "exaone4" => {
            require_projector(projector, EXAONE45_PROJECTOR)?;
            QwenMultimodalFamily::Exaone45
        }
        "qwen3vl" => {
            require_projector(projector, QWEN3VL_PROJECTOR)?;
            QwenMultimodalFamily::Qwen3Vl
        }
        "qwen3vlmoe" if projector == Some(QWEN3A_PROJECTOR) => QwenMultimodalFamily::Qwen3OmniMoe,
        "qwen3vlmoe" => {
            require_projector(projector, QWEN3VL_PROJECTOR)?;
            QwenMultimodalFamily::Qwen3VlMoe
        }
        "qwen35" => {
            require_projector(projector, QWEN3VL_PROJECTOR)?;
            QwenMultimodalFamily::Qwen35
        }
        "qwen35moe" => {
            require_projector(projector, QWEN3VL_PROJECTOR)?;
            QwenMultimodalFamily::Qwen35Moe
        }
        // Qwen3.8-Flash-Next's vision tower is Qwen3-VL's
        "qwen4exp" => {
            require_projector(projector, QWEN3VL_PROJECTOR)?;
            QwenMultimodalFamily::Qwen4Exp
        }
        other => bail!("unsupported Qwen multimodal GGUF architecture `{other}`"),
    };
    Ok(family)
}

fn require_projector(projector: Option<&str>, expected: &str) -> Result<()> {
    match projector {
        Some(projector) if projector == expected => Ok(()),
        Some(projector) => {
            bail!("expected Qwen vision projector `{expected}`, found `{projector}`")
        }
        None => bail!("Qwen multimodal GGUF requires vision projector metadata `{expected}`"),
    }
}

// a projector with both encoders names each one's type, and the sound's tells the omni models apart
fn projector_type(archive: &GgufArchive) -> Result<Option<&str>> {
    let whole = metadata_string(archive, PROJECTOR_TYPE)?;
    let vision = metadata_string(archive, VISION_PROJECTOR_TYPE)?;
    let audio = metadata_string(archive, AUDIO_PROJECTOR_TYPE)?;
    if let (Some(whole), Some(part)) = (whole, vision.or(audio))
        && whole != part
    {
        bail!("GGUF projector metadata conflicts: `{whole}` and `{part}`");
    }
    Ok(audio.or(whole).or(vision))
}

fn metadata_string<'a>(archive: &'a GgufArchive, key: &str) -> Result<Option<&'a str>> {
    match archive.metadata_value(key) {
        Some(Value::String(value)) => Ok(Some(value)),
        Some(_) => bail!("GGUF metadata `{key}` must be a string"),
        None => Ok(None),
    }
}

fn metadata_bool_indices(archive: &GgufArchive, key: &str) -> Result<Option<Vec<usize>>> {
    let Some(value) = archive.metadata_value(key) else {
        return Ok(None);
    };
    let Value::Array(values) = value else {
        bail!("GGUF metadata `{key}` must be a boolean array");
    };
    values
        .iter()
        .enumerate()
        .filter_map(|(index, value)| match value {
            Value::Bool(true) => Some(Ok(index)),
            Value::Bool(false) => None,
            _ => Some(Err(anyhow::anyhow!(
                "GGUF metadata `{key}` must be a boolean array"
            ))),
        })
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

fn metadata_usize(archive: &GgufArchive, key: &str) -> Result<usize> {
    let value = archive
        .metadata_value(key)
        .with_context(|| format!("GGUF metadata is missing `{key}`"))?;
    let value = match value {
        Value::U8(value) => *value as u64,
        Value::U16(value) => *value as u64,
        Value::U32(value) => *value as u64,
        Value::U64(value) => *value,
        Value::I8(value) if *value >= 0 => *value as u64,
        Value::I16(value) if *value >= 0 => *value as u64,
        Value::I32(value) if *value >= 0 => *value as u64,
        Value::I64(value) if *value >= 0 => *value as u64,
        _ => bail!("GGUF metadata `{key}` must be a nonnegative integer"),
    };
    usize::try_from(value).with_context(|| format!("GGUF metadata `{key}` does not fit usize"))
}

pub(super) fn metadata_usize_values(archive: &GgufArchive, key: &str) -> Result<Vec<usize>> {
    let Some(Value::Array(values)) = archive.metadata_value(key) else {
        bail!("GGUF metadata `{key}` must be an integer array");
    };
    values
        .iter()
        .map(|value| match value {
            Value::U32(value) => Ok(*value as usize),
            Value::I32(value) if *value >= 0 => Ok(*value as usize),
            Value::U64(value) => usize::try_from(*value).map_err(anyhow::Error::from),
            Value::I64(value) if *value >= 0 => {
                usize::try_from(*value).map_err(anyhow::Error::from)
            }
            _ => bail!("GGUF metadata `{key}` must hold nonnegative integers"),
        })
        .collect()
}

fn read_gdn_metadata(archive: &GgufArchive) -> Result<GdnMetadata> {
    let architecture = metadata_string(archive, GENERAL_ARCHITECTURE)?
        .context("GGUF metadata is missing `general.architecture`")?;
    let prefix = architecture;
    let key_heads = metadata_usize(archive, &format!("{prefix}.ssm.group_count"))?;
    let value_heads = metadata_usize(archive, &format!("{prefix}.ssm.time_step_rank"))?;
    let key_head_dim = metadata_usize(archive, &format!("{prefix}.ssm.state_size"))?;
    let value_dim = metadata_usize(archive, &format!("{prefix}.ssm.inner_size"))?;
    if value_heads == 0 || !value_dim.is_multiple_of(value_heads) {
        bail!("Qwen3.5 GDN inner size {value_dim} is not divisible by {value_heads} value heads");
    }
    let metadata = GdnMetadata {
        key_heads,
        value_heads,
        key_head_dim,
        value_head_dim: value_dim / value_heads,
    };
    metadata.value_per_key()?;
    Ok(metadata)
}

fn build_qwen_multimodal_bindings_from_inventory(
    inventory: &TensorInventory,
    family: QwenMultimodalFamily,
    deepstack_layers: Option<&[usize]>,
    gdn: Option<GdnMetadata>,
) -> Result<GgufBindingMap> {
    let mut bindings = GgufBindingMap::new();
    bind_text(inventory, family, gdn, &mut bindings)?;
    if family == QwenMultimodalFamily::Qwen3Asr {
        bind_qwen3_audio(inventory, &mut bindings, QWEN3_ASR_AUDIO)?;
    } else if family == QwenMultimodalFamily::Qwen3OmniMoe {
        if inventory.contains("v.patch_embd.weight") {
            bind_qwen3_vision_at(inventory, "thinker.visual", deepstack_layers, &mut bindings)?;
        }
        if inventory.contains("a.conv2d.1.weight") {
            bind_qwen3_audio(inventory, &mut bindings, QWEN3_ASR_AUDIO)?;
        }
    } else if family == QwenMultimodalFamily::Qwen25Omni {
        if inventory.contains("v.patch_embd.weight") {
            bind_qwen2_vision(inventory, family, family.vision_prefix(), &mut bindings)?;
        }
        if inventory.contains("a.conv1d.1.weight") {
            bind_qwen2_5_omni_audio(inventory, &mut bindings)?;
        }
    } else if family.uses_qwen3_vision() {
        bind_qwen3_vision_at(inventory, "model.visual", deepstack_layers, &mut bindings)?;
    } else {
        bind_qwen2_vision(inventory, family, family.vision_prefix(), &mut bindings)?;
    }
    Ok(bindings)
}

fn bind_text(
    inventory: &TensorInventory,
    family: QwenMultimodalFamily,
    gdn: Option<GdnMetadata>,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let (model, lm_head) = family.text_names();
    bind(
        inventory,
        bindings,
        format!("{model}.embed_tokens.weight"),
        "token_embd.weight",
    );
    bind_text_norm(
        inventory,
        bindings,
        family,
        format!("{model}.norm.weight"),
        "output_norm.weight",
    );
    bind(
        inventory,
        bindings,
        format!("{lm_head}.weight"),
        "output.weight",
    );
    // llama3 RoPE's factors, which llama.cpp's converter precomputes
    bind(
        inventory,
        bindings,
        format!("{model}.rope_freqs.weight"),
        "rope_freqs.weight",
    );
    let head = inference_nn::decision::DECISION_HEAD;
    bind(
        inventory,
        bindings,
        format!("{head}.weight"),
        "cls.output.weight",
    );
    bind(
        inventory,
        bindings,
        format!("{head}.bias"),
        "cls.output.bias",
    );
    // clef's joint decision head keeps llama.cpp's names
    for name in inventory.shapes.keys() {
        if JOINT_HEAD_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
        {
            bindings.insert(name.clone(), GgufTensorBinding::tensor(name.clone()));
        }
    }

    for layer in inventory.layer_indices("blk.") {
        let native = format!("{model}.layers.{layer}");
        let source = format!("blk.{layer}");
        bind_layer(inventory, family, gdn, &native, &source, bindings)?;
    }
    Ok(())
}

// One decoder layer's tensors: attention, norms, feed-forward (dense or experts) and GDN.
fn bind_layer(
    inventory: &TensorInventory,
    family: QwenMultimodalFamily,
    gdn: Option<GdnMetadata>,
    native: &str,
    source: &str,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    for suffix in ["weight", "bias"] {
        for (target, role) in [
            ("self_attn.q_proj", "attn_q"),
            ("self_attn.k_proj", "attn_k"),
            ("self_attn.v_proj", "attn_v"),
            ("self_attn.o_proj", "attn_output"),
            ("mlp.gate_proj", "ffn_gate"),
            ("mlp.up_proj", "ffn_up"),
            ("mlp.down_proj", "ffn_down"),
            ("mlp.gate", "ffn_gate_inp"),
        ] {
            bind(
                inventory,
                bindings,
                format!("{native}.{target}.{suffix}"),
                format!("{source}.{role}.{suffix}"),
            );
        }
    }
    for (target, role) in [
        ("input_layernorm.weight", "attn_norm.weight"),
        (
            "post_attention_layernorm.weight",
            if family.has_gemma_norm_offsets() || family.has_post_norms() {
                "post_attention_norm.weight"
            } else {
                "ffn_norm.weight"
            },
        ),
        ("self_attn.q_norm.weight", "attn_q_norm.weight"),
        ("self_attn.k_norm.weight", "attn_k_norm.weight"),
        ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
    ] {
        bind_text_norm(
            inventory,
            bindings,
            family,
            format!("{native}.{target}"),
            format!("{source}.{role}"),
        );
    }
    bind_experts(inventory, native, source, bindings);
    bind_shared_expert(inventory, native, source, bindings)?;
    if let Some(gdn) = gdn {
        bind_gdn(inventory, native, source, gdn, bindings)?;
    }
    Ok(())
}

fn bind_experts(
    inventory: &TensorInventory,
    native: &str,
    source: &str,
    bindings: &mut GgufBindingMap,
) {
    for (projection, role) in [
        ("gate", "ffn_gate_exps"),
        ("up", "ffn_up_exps"),
        ("down", "ffn_down_exps"),
    ] {
        bind(
            inventory,
            bindings,
            format!("{native}.mlp.experts.{projection}_proj.weight"),
            format!("{source}.{role}.weight"),
        );
    }
}

fn bind_shared_expert(
    inventory: &TensorInventory,
    native: &str,
    source: &str,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    for (projection, role) in [
        ("gate", "ffn_gate_shexp"),
        ("up", "ffn_up_shexp"),
        ("down", "ffn_down_shexp"),
    ] {
        bind(
            inventory,
            bindings,
            format!("{native}.mlp.shared_expert.{projection}_proj.weight"),
            format!("{source}.{role}.weight"),
        );
    }
    let source_gate = format!("{source}.ffn_gate_inp_shexp.weight");
    if inventory.contains(&source_gate) {
        let shape = inventory.shape(&source_gate)?;
        let binding = match shape {
            [hidden] => GgufTensorBinding::tensor(&source_gate).reshape(vec![1, *hidden]),
            [1, _] => GgufTensorBinding::tensor(&source_gate),
            _ => bail!(
                "Qwen3.5 shared expert gate `{source_gate}` must have shape [hidden] or [1, hidden]"
            ),
        };
        bindings.insert(format!("{native}.mlp.shared_expert_gate.weight"), binding);
    }
    Ok(())
}

fn bind_gdn(
    inventory: &TensorInventory,
    native: &str,
    source: &str,
    metadata: GdnMetadata,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let native = format!("{native}.linear_attn");
    let qkv = format!("{source}.attn_qkv.weight");
    let value_dim = metadata.value_dim()?;
    let qkv_rows = metadata
        .key_dim()?
        .checked_mul(2)
        .and_then(|qk| qk.checked_add(value_dim))
        .context("Qwen3.5 GDN projection dimension overflow")?;
    if inventory.contains(&qkv) {
        let shape = inventory.shape(&qkv)?;
        let &[rows, _] = shape else {
            bail!("Qwen3.5 GDN tensor `{qkv}` must be rank 2");
        };
        if rows != qkv_rows {
            bail!("Qwen3.5 GDN tensor `{qkv}` has incompatible shape {shape:?}");
        }
        bindings.insert(
            format!("{native}.in_proj_qkv.weight"),
            GgufTensorBinding::tensor(&qkv),
        );
    }
    // llama.cpp converts Flash-Next's projections that read the same input as one weight each: `[qkv | gate]` and
    // `[beta | alpha]`
    let value_heads = metadata.value_heads;
    for (merged, halves) in [
        (
            "attn_qkv_gate",
            [
                ("in_proj_qkv", 0, qkv_rows),
                ("in_proj_z", qkv_rows, value_dim),
            ],
        ),
        (
            "ssm_beta_alpha",
            [
                ("in_proj_b", 0, value_heads),
                ("in_proj_a", value_heads, value_heads),
            ],
        ),
    ] {
        let merged = format!("{source}.{merged}.weight");
        if !inventory.contains(&merged) {
            continue;
        }
        let shape = inventory.shape(&merged)?;
        let &[rows, _] = shape else {
            bail!("Qwen3.5 GDN tensor `{merged}` must be rank 2");
        };
        let (_, start, len) = halves[1];
        if rows != start + len {
            bail!("Qwen3.5 GDN tensor `{merged}` has incompatible shape {shape:?}");
        }
        for (target, start, len) in halves {
            bindings.insert(
                format!("{native}.{target}.weight"),
                GgufTensorBinding::tensor(&merged).slice(0, start, len),
            );
        }
    }
    for (target, role) in [
        ("in_proj_z.weight", "attn_gate.weight"),
        ("in_proj_b.weight", "ssm_beta.weight"),
        ("in_proj_a.weight", "ssm_alpha.weight"),
        ("dt_bias", "ssm_dt.bias"),
        ("out_proj.weight", "ssm_out.weight"),
    ] {
        bind(
            inventory,
            bindings,
            format!("{native}.{target}"),
            format!("{source}.{role}"),
        );
    }
    let a = format!("{source}.ssm_a");
    if inventory.contains(&a) {
        bindings.insert(
            format!("{native}.A_log"),
            GgufTensorBinding::tensor(&a).affine(-1.0, 0.0).log(),
        );
    }
    let conv = format!("{source}.ssm_conv1d.weight");
    if inventory.contains(&conv) {
        let shape = inventory.shape(&conv)?;
        let &[channels, kernel] = shape else {
            bail!("Qwen3.5 GDN convolution `{conv}` must be rank 2");
        };
        let value_dim = metadata.value_dim()?;
        let expected_channels = metadata
            .key_dim()?
            .checked_mul(2)
            .and_then(|qk| qk.checked_add(value_dim))
            .context("Qwen3.5 GDN convolution dimension overflow")?;
        if channels != expected_channels {
            bail!("Qwen3.5 GDN convolution `{conv}` has incompatible shape {shape:?}");
        }
        bindings.insert(
            format!("{native}.conv1d.weight"),
            GgufTensorBinding::tensor(&conv).reshape(vec![channels, 1, kernel]),
        );
    }
    bind(
        inventory,
        bindings,
        format!("{native}.norm.weight"),
        format!("{source}.ssm_norm.weight"),
    );
    Ok(())
}

/// Qwen2-VL's tower and merger under `prefix`, for a model that puts another text model behind them.
pub(super) fn bind_qwen2_vl_tower(
    archive: &GgufArchive,
    prefix: &str,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let inventory = TensorInventory::from_archive(archive);
    bind_qwen2_vision(&inventory, QwenMultimodalFamily::Qwen2Vl, prefix, bindings)
}

/// Qwen2.5-VL's tower and merger under `prefix`, likewise.
pub(super) fn bind_qwen25_vl_tower(
    archive: &GgufArchive,
    prefix: &str,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let inventory = TensorInventory::from_archive(archive);
    bind_qwen2_vision(&inventory, QwenMultimodalFamily::Qwen25Vl, prefix, bindings)
}

fn bind_qwen2_vision(
    inventory: &TensorInventory,
    family: QwenMultimodalFamily,
    prefix: &str,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    bind_patch_embedding(inventory, prefix, bindings)?;
    for layer in inventory.layer_indices("v.blk.") {
        let native = format!("{prefix}.blocks.{layer}");
        let source = format!("v.blk.{layer}");
        bind_fused_qkv(inventory, &native, &source, bindings);
        for suffix in ["weight", "bias"] {
            bind(
                inventory,
                bindings,
                format!("{native}.attn.proj.{suffix}"),
                format!("{source}.attn_out.{suffix}"),
            );
            bind(
                inventory,
                bindings,
                format!("{native}.norm1.{suffix}"),
                format!("{source}.ln1.{suffix}"),
            );
            bind(
                inventory,
                bindings,
                format!("{native}.norm2.{suffix}"),
                format!("{source}.ln2.{suffix}"),
            );
            match family {
                QwenMultimodalFamily::Qwen2Vl => {
                    bind(
                        inventory,
                        bindings,
                        format!("{native}.mlp.fc1.{suffix}"),
                        format!("{source}.ffn_up.{suffix}"),
                    );
                    bind(
                        inventory,
                        bindings,
                        format!("{native}.mlp.fc2.{suffix}"),
                        format!("{source}.ffn_down.{suffix}"),
                    );
                }
                QwenMultimodalFamily::Qwen25Vl
                | QwenMultimodalFamily::Qwen25Omni
                | QwenMultimodalFamily::Exaone45 => {
                    for projection in ["gate", "up", "down"] {
                        bind(
                            inventory,
                            bindings,
                            format!("{native}.mlp.{projection}_proj.{suffix}"),
                            format!("{source}.ffn_{projection}.{suffix}"),
                        );
                    }
                }
                _ => unreachable!(),
            }
        }
    }
    bind_merger(
        inventory,
        &format!("{prefix}.merger"),
        "ln_q",
        "mlp.0",
        "mlp.2",
        bindings,
    );
    Ok(())
}

/// Qwen3-VL's tower under `prefix`, with the merger's norm and projections where the pair names them as Qwen3-VL's does.
pub(super) fn bind_qwen3_vl_tower(
    archive: &GgufArchive,
    prefix: &str,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let inventory = TensorInventory::from_archive(archive);
    bind_qwen3_vision_at(&inventory, prefix, Some(&[]), bindings)
}

fn bind_qwen3_vision_at(
    inventory: &TensorInventory,
    prefix: &str,
    deepstack_layers: Option<&[usize]>,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    bind_patch_embedding(inventory, prefix, bindings)?;
    bind(
        inventory,
        bindings,
        format!("{prefix}.pos_embed.weight"),
        "v.position_embd.weight",
    );
    for layer in inventory.layer_indices("v.blk.") {
        let native = format!("{prefix}.blocks.{layer}");
        let source = format!("v.blk.{layer}");
        bind_fused_qkv(inventory, &native, &source, bindings);
        for suffix in ["weight", "bias"] {
            for (target, role) in [
                ("attn.proj", "attn_out"),
                ("norm1", "ln1"),
                ("norm2", "ln2"),
                ("mlp.linear_fc1", "ffn_up"),
                ("mlp.linear_fc2", "ffn_down"),
            ] {
                bind(
                    inventory,
                    bindings,
                    format!("{native}.{target}.{suffix}"),
                    format!("{source}.{role}.{suffix}"),
                );
            }
        }
    }
    bind_merger(
        inventory,
        &format!("{prefix}.merger"),
        "norm",
        "linear_fc1",
        "linear_fc2",
        bindings,
    );

    let layers = deepstack_layers.map(ToOwned::to_owned).unwrap_or_else(|| {
        inventory
            .layer_indices("v.deepstack.")
            .into_iter()
            .collect()
    });
    for (merger, layer) in layers.into_iter().enumerate() {
        for suffix in ["weight", "bias"] {
            for (target, role) in [
                ("norm", "norm"),
                ("linear_fc1", "fc1"),
                ("linear_fc2", "fc2"),
            ] {
                bind(
                    inventory,
                    bindings,
                    format!("{prefix}.deepstack_merger_list.{merger}.{target}.{suffix}"),
                    format!("v.deepstack.{layer}.{role}.{suffix}"),
                );
            }
        }
    }
    Ok(())
}

// llama.cpp's `qwen2.5o` audio tensors onto `thinker.audio_tower` names.
fn bind_qwen2_5_omni_audio(
    inventory: &TensorInventory,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let audio = QWEN3_ASR_AUDIO;
    for conv in 1..=2 {
        for suffix in ["weight", "bias"] {
            bind(
                inventory,
                bindings,
                format!("{audio}.conv{conv}.{suffix}"),
                format!("a.conv1d.{conv}.{suffix}"),
            );
        }
    }
    for (target, source) in [("ln_post", "a.post_ln"), ("proj", "mm.a.fc")] {
        for suffix in ["weight", "bias"] {
            bind(
                inventory,
                bindings,
                format!("{audio}.{target}.{suffix}"),
                format!("{source}.{suffix}"),
            );
        }
    }
    for layer in inventory.layer_indices("a.blk.") {
        let native = format!("{audio}.layers.{layer}");
        let source = format!("a.blk.{layer}");
        for suffix in ["weight", "bias"] {
            for (target, role) in [
                ("self_attn.q_proj", "attn_q"),
                ("self_attn.k_proj", "attn_k"),
                ("self_attn.v_proj", "attn_v"),
                ("self_attn.out_proj", "attn_out"),
                ("self_attn_layer_norm", "ln1"),
                ("fc1", "ffn_up"),
                ("fc2", "ffn_down"),
                ("final_layer_norm", "ln2"),
            ] {
                bind(
                    inventory,
                    bindings,
                    format!("{native}.{target}.{suffix}"),
                    format!("{source}.{role}.{suffix}"),
                );
            }
        }
    }
    Ok(())
}

fn bind_patch_embedding(
    inventory: &TensorInventory,
    native: &str,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let first = "v.patch_embd.weight";
    let second = "v.patch_embd.weight.1";
    if inventory.contains(first) {
        let shape = inventory.shape(first)?;
        let binding = if inventory.contains(second) {
            if inventory.shape(second)? != shape {
                bail!("Qwen vision temporal patch tensors have different shapes");
            }
            GgufTensorBinding::stack(
                vec![
                    GgufTensorBinding::tensor(first),
                    GgufTensorBinding::tensor(second),
                ],
                2,
            )
        } else if shape.len() == 5 {
            GgufTensorBinding::tensor(first)
        } else {
            bail!("Qwen vision patch tensor `{second}` is missing");
        };
        bindings.insert(format!("{native}.patch_embed.proj.weight"), binding);
    }
    bind(
        inventory,
        bindings,
        format!("{native}.patch_embed.proj.bias"),
        "v.patch_embd.bias",
    );
    Ok(())
}

fn bind_fused_qkv(
    inventory: &TensorInventory,
    native: &str,
    source: &str,
    bindings: &mut GgufBindingMap,
) {
    for suffix in ["weight", "bias"] {
        let fused = format!("{source}.attn_qkv.{suffix}");
        if inventory.contains(&fused) {
            bindings.insert(
                format!("{native}.attn.qkv.{suffix}"),
                GgufTensorBinding::tensor(fused),
            );
            continue;
        }
        let inputs = ["q", "k", "v"]
            .into_iter()
            .map(|projection| format!("{source}.attn_{projection}.{suffix}"))
            .collect::<Vec<_>>();
        if inputs.iter().all(|name| inventory.contains(name)) {
            bindings.insert(
                format!("{native}.attn.qkv.{suffix}"),
                GgufTensorBinding::concat(
                    inputs.into_iter().map(GgufTensorBinding::tensor).collect(),
                    0,
                ),
            );
        }
    }
}

fn bind_merger(
    inventory: &TensorInventory,
    native: &str,
    norm: &str,
    first: &str,
    second: &str,
    bindings: &mut GgufBindingMap,
) {
    for suffix in ["weight", "bias"] {
        bind(
            inventory,
            bindings,
            format!("{native}.{norm}.{suffix}"),
            format!("v.post_ln.{suffix}"),
        );
        bind(
            inventory,
            bindings,
            format!("{native}.{first}.{suffix}"),
            format!("mm.0.{suffix}"),
        );
        bind(
            inventory,
            bindings,
            format!("{native}.{second}.{suffix}"),
            format!("mm.2.{suffix}"),
        );
    }
}

fn bind_text_norm(
    inventory: &TensorInventory,
    bindings: &mut GgufBindingMap,
    family: QwenMultimodalFamily,
    native: impl Into<String>,
    source: impl Into<String>,
) {
    let source = source.into();
    if inventory.contains(&source) {
        let binding = GgufTensorBinding::tensor(&source);
        bindings.insert(
            native,
            if family.has_gemma_norm_offsets() {
                binding.affine(1.0, -1.0)
            } else {
                binding
            },
        );
    }
}

/// Qwen3-ASR's audio tower and projector, under `tower` in the checkpoint's names.
pub(super) fn bind_qwen3_audio_tower(
    archive: &GgufArchive,
    bindings: &mut GgufBindingMap,
    tower: &str,
) -> Result<()> {
    bind_qwen3_audio(&TensorInventory::from_archive(archive), bindings, tower)
}

// llama.cpp's `qwen3a` tensors onto the original checkpoints' names under `audio`; the sinusoidal positions Qwen's own
// projectors store are computed instead
fn bind_qwen3_audio(
    inventory: &TensorInventory,
    bindings: &mut GgufBindingMap,
    audio: &str,
) -> Result<()> {
    const CONVS: usize = 3;
    for conv in 1..=CONVS {
        let source = format!("a.conv2d.{conv}");
        bind(
            inventory,
            bindings,
            format!("{audio}.conv2d{conv}.weight"),
            format!("{source}.weight"),
        );
        // llama.cpp keeps the bias as (channels, 1, 1)
        let bias = format!("{source}.bias");
        let channels = *inventory
            .shape(&bias)?
            .first()
            .context("Qwen3 audio conv bias has no dimensions")?;
        bindings.insert(
            format!("{audio}.conv2d{conv}.bias"),
            GgufTensorBinding::tensor(bias).reshape(vec![channels]),
        );
    }
    for (target, source) in [
        ("conv_out", "a.conv_out"),
        ("ln_post", "a.post_ln"),
        ("proj1", "mm.a.mlp.1"),
        ("proj2", "mm.a.mlp.2"),
    ] {
        for suffix in ["weight", "bias"] {
            bind(
                inventory,
                bindings,
                format!("{audio}.{target}.{suffix}"),
                format!("{source}.{suffix}"),
            );
        }
    }
    let layers = inventory.layer_indices("a.blk.");
    if layers.is_empty() {
        bail!("Qwen3 audio mmproj has no `a.blk.*` encoder layers");
    }
    for layer in layers {
        let native = format!("{audio}.layers.{layer}");
        let source = format!("a.blk.{layer}");
        for (target, role) in [
            ("self_attn_layer_norm", "ln1"),
            ("self_attn.q_proj", "attn_q"),
            ("self_attn.k_proj", "attn_k"),
            ("self_attn.v_proj", "attn_v"),
            ("self_attn.out_proj", "attn_out"),
            ("final_layer_norm", "ln2"),
            ("fc1", "ffn_up"),
            ("fc2", "ffn_down"),
        ] {
            for suffix in ["weight", "bias"] {
                bind(
                    inventory,
                    bindings,
                    format!("{native}.{target}.{suffix}"),
                    format!("{source}.{role}.{suffix}"),
                );
            }
        }
    }
    Ok(())
}

fn bind(
    inventory: &TensorInventory,
    bindings: &mut GgufBindingMap,
    native: impl Into<String>,
    source: impl Into<String>,
) {
    let source = source.into();
    if inventory.contains(&source) {
        bindings.insert(native, GgufTensorBinding::tensor(source));
    }
}

#[cfg(test)]
mod tests {
    use std::{io::Write, sync::Arc};

    use inference_quant::{
        ColumnParallelLayer, Comm, GgufWeightSource, Id, QuantizedConfig, QuantizedWeightSource,
        Shard,
    };
    use inference_tensor::{
        DType, Device, Tensor,
        quantized::{GgmlDType, QTensor, gguf_file},
    };
    use tempfile::NamedTempFile;

    use super::*;

    const TINY_HIDDEN_SIZE: usize = 256;
    const TINY_KEY_HEADS: u32 = 1;
    const TINY_VALUE_HEADS: u32 = 2;
    const TINY_KEY_HEAD_DIM: u32 = 1;
    const TINY_VALUE_DIM: u32 = 256;
    const TINY_QKV_ROWS: usize = (2 * TINY_KEY_HEADS * TINY_KEY_HEAD_DIM + TINY_VALUE_DIM) as usize;

    fn inventory(tensors: &[(&str, &[usize])]) -> TensorInventory {
        TensorInventory::new(
            tensors
                .iter()
                .map(|(name, shape)| ((*name).to_string(), shape.to_vec())),
        )
    }

    fn names(bindings: &GgufBindingMap) -> BTreeSet<String> {
        bindings.iter().map(|(name, _)| name.to_string()).collect()
    }

    fn tiny_qwen35_multimodal_archive(
        architecture: &str,
    ) -> Result<(NamedTempFile, Arc<GgufArchive>)> {
        let qkv = q4k_ones(TINY_QKV_ROWS, TINY_HIDDEN_SIZE)?;
        let gate = q4k_ones(TINY_VALUE_DIM as usize, TINY_HIDDEN_SIZE)?;
        let beta = q4k_ones(TINY_VALUE_HEADS as usize, TINY_HIDDEN_SIZE)?;
        let alpha = q4k_ones(TINY_VALUE_HEADS as usize, TINY_HIDDEN_SIZE)?;
        let output = q4k_ones(TINY_HIDDEN_SIZE, TINY_VALUE_DIM as usize)?;
        tiny_gdn_archive(
            architecture,
            &[
                ("blk.0.attn_qkv.weight", &qkv),
                ("blk.0.attn_gate.weight", &gate),
                ("blk.0.ssm_beta.weight", &beta),
                ("blk.0.ssm_alpha.weight", &alpha),
                ("blk.0.ssm_out.weight", &output),
            ],
        )
    }

    fn tiny_gdn_archive(
        architecture: &str,
        tensors: &[(&str, &QTensor)],
    ) -> Result<(NamedTempFile, Arc<GgufArchive>)> {
        let metadata = [
            (
                GENERAL_ARCHITECTURE.to_string(),
                Value::String(architecture.to_string()),
            ),
            (
                PROJECTOR_TYPE.to_string(),
                Value::String(QWEN3VL_PROJECTOR.to_string()),
            ),
            (
                format!("{architecture}.ssm.group_count"),
                Value::U32(TINY_KEY_HEADS),
            ),
            (
                format!("{architecture}.ssm.time_step_rank"),
                Value::U32(TINY_VALUE_HEADS),
            ),
            (
                format!("{architecture}.ssm.state_size"),
                Value::U32(TINY_KEY_HEAD_DIM),
            ),
            (
                format!("{architecture}.ssm.inner_size"),
                Value::U32(TINY_VALUE_DIM),
            ),
        ];
        let mut metadata = metadata.to_vec();
        if architecture == "qwen4exp" {
            metadata.push((
                "qwen4exp.ple.layers".to_string(),
                Value::Array(vec![Value::U32(1)]),
            ));
        }
        let metadata = metadata
            .iter()
            .map(|(key, value)| (key.as_str(), value))
            .collect::<Vec<_>>();

        let mut file = NamedTempFile::new()?;
        gguf_file::write(file.as_file_mut(), &metadata, tensors)?;
        file.as_file_mut().flush()?;
        let archive = Arc::new(GgufArchive::open_file(file.path())?);
        Ok((file, archive))
    }

    fn q4k_ones(rows: usize, cols: usize) -> Result<QTensor> {
        q4k_rows(&[(rows, 1.0)], cols)
    }

    // runs of rows, each run all one value, as one Q4_K tensor
    fn q4k_rows(runs: &[(usize, f64)], cols: usize) -> Result<QTensor> {
        let weight = runs
            .iter()
            .map(|&(rows, value)| Tensor::full(value as f32, (rows, cols), &Device::Cpu))
            .collect::<inference_tensor::Result<Vec<_>>>()?;
        QTensor::quantize(&Tensor::cat(&weight, 0)?, GgmlDType::Q4K).map_err(Into::into)
    }

    #[test]
    fn architecture_and_projector_select_exact_loaders() -> Result<()> {
        let cases = [
            (
                "qwen2vl",
                Some(QWEN2VL_PROJECTOR),
                MultimodalLoaderType::Qwen2VL,
            ),
            (
                "qwen2vl",
                Some(QWEN25VL_PROJECTOR),
                MultimodalLoaderType::Qwen2_5VL,
            ),
            (
                "qwen3vl",
                Some(QWEN3VL_PROJECTOR),
                MultimodalLoaderType::Qwen3VL,
            ),
            (
                "qwen3vlmoe",
                Some(QWEN3VL_PROJECTOR),
                MultimodalLoaderType::Qwen3VLMoE,
            ),
            (
                "qwen35",
                Some(QWEN3VL_PROJECTOR),
                MultimodalLoaderType::Qwen3_5,
            ),
            (
                "qwen35moe",
                Some(QWEN3VL_PROJECTOR),
                MultimodalLoaderType::Qwen3_5Moe,
            ),
            (
                "qwen4exp",
                Some(QWEN3VL_PROJECTOR),
                MultimodalLoaderType::Qwen4Exp,
            ),
            (
                "qwen3vl",
                Some(QWEN3A_PROJECTOR),
                MultimodalLoaderType::Qwen3Asr,
            ),
            (
                "exaone4",
                Some(EXAONE45_PROJECTOR),
                MultimodalLoaderType::Exaone4_5,
            ),
        ];
        for (architecture, projector, expected) in cases {
            assert_eq!(
                qwen_family_from_names(architecture, projector)?.loader_type(),
                expected
            );
        }
        assert!(qwen_family_from_names("qwen2vl", None).is_err());
        assert!(qwen_family_from_names("qwen3vl", None).is_err());
        assert!(qwen_family_from_names("qwen3vl", Some(QWEN2VL_PROJECTOR)).is_err());
        assert!(qwen_family_from_names("exaone4", None).is_err());
        Ok(())
    }

    // EXAONE 4.5 nests both stacks under `model.` and its text layers are post-norm
    #[test]
    fn exaone45_binds_post_norm_text_and_a_nested_tower() -> Result<()> {
        let inventory = inventory(&[
            ("token_embd.weight", &[32, 8]),
            ("output_norm.weight", &[8]),
            ("output.weight", &[32, 8]),
            ("rope_freqs.weight", &[2]),
            ("blk.0.attn_q.weight", &[8, 8]),
            ("blk.0.attn_q_norm.weight", &[4]),
            ("blk.0.post_attention_norm.weight", &[8]),
            ("blk.0.post_ffw_norm.weight", &[8]),
            ("v.patch_embd.weight", &[8, 3, 2, 2]),
            ("v.patch_embd.weight.1", &[8, 3, 2, 2]),
            ("v.blk.0.attn_qkv.weight", &[16, 8]),
            ("v.blk.0.ffn_gate.weight", &[16, 8]),
            ("v.post_ln.weight", &[8]),
            ("mm.0.weight", &[32, 32]),
        ]);
        let bindings = build_qwen_multimodal_bindings_from_inventory(
            &inventory,
            QwenMultimodalFamily::Exaone45,
            None,
            None,
        )?;
        assert_eq!(
            names(&bindings),
            [
                "lm_head.weight",
                "model.language_model.embed_tokens.weight",
                "model.language_model.layers.0.post_attention_layernorm.weight",
                "model.language_model.layers.0.post_feedforward_layernorm.weight",
                "model.language_model.layers.0.self_attn.q_norm.weight",
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "model.language_model.norm.weight",
                "model.language_model.rope_freqs.weight",
                "model.visual.blocks.0.attn.qkv.weight",
                "model.visual.blocks.0.mlp.gate_proj.weight",
                "model.visual.merger.ln_q.weight",
                "model.visual.merger.mlp.0.weight",
                "model.visual.patch_embed.proj.weight",
            ]
            .into_iter()
            .map(String::from)
            .collect()
        );
        Ok(())
    }

    #[test]
    fn a_flat_qwen3_asr_config_takes_the_nested_form() -> Result<()> {
        let flat = r#"{"model_type": "qwen3_asr", "audio_config": {"d_model": 4}, "text_config": {"vocab_size": 8}, "audio_token_id": 7}"#;
        let nested: serde_json::Value = serde_json::from_str(&normalize_qwen_multimodal_config(
            &MultimodalLoaderType::Qwen3Asr,
            flat,
        )?)?;
        assert_eq!(nested["thinker_config"]["audio_token_id"], 7);
        assert_eq!(nested["thinker_config"]["audio_config"]["d_model"], 4);
        assert!(nested.get("audio_config").is_none());
        assert_eq!(nested["model_type"], "qwen3_asr");
        Ok(())
    }

    // every tensor of llama.cpp's Qwen3-ASR pair binds, under the original checkpoints' names
    #[test]
    fn qwen3_asr_inventory_is_exhaustive() -> Result<()> {
        let mut tensors = vec![
            ("token_embd.weight", vec![8, 4]),
            ("output_norm.weight", vec![4]),
            ("output.weight", vec![8, 4]),
            ("a.position_embd.weight", vec![1500, 4]),
            ("a.conv_out.weight", vec![4, 12]),
            ("a.post_ln.weight", vec![4]),
            ("a.post_ln.bias", vec![4]),
            ("mm.a.mlp.1.weight", vec![4, 4]),
            ("mm.a.mlp.1.bias", vec![4]),
            ("mm.a.mlp.2.weight", vec![4, 4]),
            ("mm.a.mlp.2.bias", vec![4]),
        ];
        for conv in 1..=3 {
            tensors.push((format!("a.conv2d.{conv}.weight").leak(), vec![3, 3, 3, 3]));
            tensors.push((format!("a.conv2d.{conv}.bias").leak(), vec![3, 1, 1]));
        }
        for role in [
            "attn_norm",
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "attn_q_norm",
            "attn_k_norm",
            "ffn_norm",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            tensors.push((format!("blk.0.{role}.weight").leak(), vec![4, 4]));
        }
        for role in [
            "ln1", "attn_q", "attn_k", "attn_v", "attn_out", "ln2", "ffn_up", "ffn_down",
        ] {
            for suffix in ["weight", "bias"] {
                tensors.push((format!("a.blk.0.{role}.{suffix}").leak(), vec![4]));
            }
        }
        let tensors = tensors
            .iter()
            .map(|(name, shape)| (*name, shape.as_slice()))
            .collect::<Vec<_>>();
        let inventory = inventory(&tensors);
        let bindings = build_qwen_multimodal_bindings_from_inventory(
            &inventory,
            QwenMultimodalFamily::Qwen3Asr,
            None,
            None,
        )?;
        // one binding per tensor but the stored sinusoid table, which is computed instead
        assert_eq!(names(&bindings).len(), inventory.shapes.len() - 1);
        let names = names(&bindings);
        for name in [
            "thinker.model.embed_tokens.weight",
            "thinker.lm_head.weight",
            "thinker.model.layers.0.self_attn.q_norm.weight",
            "thinker.audio_tower.conv2d1.weight",
            "thinker.audio_tower.layers.0.self_attn_layer_norm.bias",
            "thinker.audio_tower.layers.0.fc2.weight",
            "thinker.audio_tower.ln_post.weight",
            "thinker.audio_tower.proj2.bias",
        ] {
            assert!(names.contains(name), "{name} is not bound");
        }
        assert_eq!(
            bindings.get("thinker.audio_tower.conv2d3.bias"),
            Some(&GgufTensorBinding::tensor("a.conv2d.3.bias").reshape(vec![3]))
        );
        Ok(())
    }

    #[test]
    fn qwen2vl_inventory_is_exhaustive() -> Result<()> {
        let inventory = inventory(&[
            ("token_embd.weight", &[32, 8]),
            ("output_norm.weight", &[8]),
            ("output.weight", &[32, 8]),
            ("blk.0.attn_norm.weight", &[8]),
            ("blk.0.ffn_norm.weight", &[8]),
            ("blk.0.attn_q.weight", &[8, 8]),
            ("blk.0.attn_q.bias", &[8]),
            ("blk.0.attn_k.weight", &[8, 8]),
            ("blk.0.attn_k.bias", &[8]),
            ("blk.0.attn_v.weight", &[8, 8]),
            ("blk.0.attn_v.bias", &[8]),
            ("blk.0.attn_output.weight", &[8, 8]),
            ("blk.0.ffn_gate.weight", &[16, 8]),
            ("blk.0.ffn_up.weight", &[16, 8]),
            ("blk.0.ffn_down.weight", &[8, 16]),
            ("v.patch_embd.weight", &[8, 3, 2, 2]),
            ("v.patch_embd.weight.1", &[8, 3, 2, 2]),
            ("v.blk.0.attn_q.weight", &[8, 8]),
            ("v.blk.0.attn_k.weight", &[8, 8]),
            ("v.blk.0.attn_v.weight", &[8, 8]),
            ("v.blk.0.attn_q.bias", &[8]),
            ("v.blk.0.attn_k.bias", &[8]),
            ("v.blk.0.attn_v.bias", &[8]),
            ("v.blk.0.attn_out.weight", &[8, 8]),
            ("v.blk.0.attn_out.bias", &[8]),
            ("v.blk.0.ln1.weight", &[8]),
            ("v.blk.0.ln1.bias", &[8]),
            ("v.blk.0.ln2.weight", &[8]),
            ("v.blk.0.ln2.bias", &[8]),
            ("v.blk.0.ffn_up.weight", &[16, 8]),
            ("v.blk.0.ffn_up.bias", &[16]),
            ("v.blk.0.ffn_down.weight", &[8, 16]),
            ("v.blk.0.ffn_down.bias", &[8]),
            ("v.post_ln.weight", &[8]),
            ("v.post_ln.bias", &[8]),
            ("mm.0.weight", &[16, 8]),
            ("mm.0.bias", &[16]),
            ("mm.2.weight", &[8, 16]),
            ("mm.2.bias", &[8]),
        ]);
        let bindings = build_qwen_multimodal_bindings_from_inventory(
            &inventory,
            QwenMultimodalFamily::Qwen2Vl,
            None,
            None,
        )?;
        let expected = [
            "lm_head.weight",
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.self_attn.k_proj.bias",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.v_proj.bias",
            "model.layers.0.self_attn.v_proj.weight",
            "model.norm.weight",
            "visual.blocks.0.attn.proj.bias",
            "visual.blocks.0.attn.proj.weight",
            "visual.blocks.0.attn.qkv.bias",
            "visual.blocks.0.attn.qkv.weight",
            "visual.blocks.0.mlp.fc1.bias",
            "visual.blocks.0.mlp.fc1.weight",
            "visual.blocks.0.mlp.fc2.bias",
            "visual.blocks.0.mlp.fc2.weight",
            "visual.blocks.0.norm1.bias",
            "visual.blocks.0.norm1.weight",
            "visual.blocks.0.norm2.bias",
            "visual.blocks.0.norm2.weight",
            "visual.merger.ln_q.bias",
            "visual.merger.ln_q.weight",
            "visual.merger.mlp.0.bias",
            "visual.merger.mlp.0.weight",
            "visual.merger.mlp.2.bias",
            "visual.merger.mlp.2.weight",
            "visual.patch_embed.proj.weight",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        assert_eq!(names(&bindings), expected);
        assert!(matches!(
            bindings.get("visual.blocks.0.attn.qkv.weight"),
            Some(GgufTensorBinding::Concat { dim: 0, .. })
        ));
        assert!(matches!(
            bindings.get("visual.patch_embed.proj.weight"),
            Some(GgufTensorBinding::Stack { dim: 2, .. })
        ));
        Ok(())
    }

    #[test]
    fn qwen25vl_uses_gated_vision_mlp() -> Result<()> {
        let inventory = inventory(&[
            ("token_embd.weight", &[32, 8]),
            ("output_norm.weight", &[8]),
            ("v.patch_embd.weight", &[8, 3, 2, 2]),
            ("v.patch_embd.weight.1", &[8, 3, 2, 2]),
            ("v.blk.0.ffn_gate.weight", &[16, 8]),
            ("v.blk.0.ffn_up.weight", &[16, 8]),
            ("v.blk.0.ffn_down.weight", &[8, 16]),
        ]);
        let bindings = build_qwen_multimodal_bindings_from_inventory(
            &inventory,
            QwenMultimodalFamily::Qwen25Vl,
            None,
            None,
        )?;
        for projection in ["gate", "up", "down"] {
            assert!(
                bindings
                    .get(&format!("visual.blocks.0.mlp.{projection}_proj.weight"))
                    .is_some()
            );
        }
        assert!(bindings.get("visual.blocks.0.mlp.fc1.weight").is_none());
        Ok(())
    }

    #[test]
    fn deepstack_layers_marked_without_their_mergers_are_dropped() {
        let written = |name: &str| name == "v.deepstack.8.norm.weight";
        assert_eq!(written_deepstack_layers(vec![8, 16], written), [8, 16]);
        assert!(written_deepstack_layers(vec![8, 16], |_| false).is_empty());
    }

    #[test]
    fn qwen3vl_maps_deepstack_absolute_layers_to_merger_slots() -> Result<()> {
        let inventory = inventory(&[
            ("token_embd.weight", &[32, 8]),
            ("output_norm.weight", &[8]),
            ("v.patch_embd.weight", &[8, 3, 2, 2]),
            ("v.patch_embd.weight.1", &[8, 3, 2, 2]),
            ("v.patch_embd.bias", &[8]),
            ("v.position_embd.weight", &[16, 8]),
            ("v.blk.0.attn_qkv.weight", &[24, 8]),
            ("v.blk.0.attn_qkv.bias", &[24]),
            ("v.blk.0.attn_out.weight", &[8, 8]),
            ("v.blk.0.ln1.weight", &[8]),
            ("v.blk.0.ln2.weight", &[8]),
            ("v.blk.0.ffn_up.weight", &[16, 8]),
            ("v.blk.0.ffn_down.weight", &[8, 16]),
            ("v.post_ln.weight", &[8]),
            ("mm.0.weight", &[16, 8]),
            ("mm.2.weight", &[8, 16]),
            ("v.deepstack.5.norm.weight", &[8]),
            ("v.deepstack.5.fc1.weight", &[16, 8]),
            ("v.deepstack.5.fc2.weight", &[8, 16]),
            ("v.deepstack.17.norm.weight", &[8]),
            ("v.deepstack.17.fc1.weight", &[16, 8]),
            ("v.deepstack.17.fc2.weight", &[8, 16]),
        ]);
        let bindings = build_qwen_multimodal_bindings_from_inventory(
            &inventory,
            QwenMultimodalFamily::Qwen3Vl,
            Some(&[5, 17]),
            None,
        )?;
        assert!(matches!(
            bindings.get("model.visual.blocks.0.attn.qkv.weight"),
            Some(GgufTensorBinding::Tensor(source)) if source == "v.blk.0.attn_qkv.weight"
        ));
        assert!(
            bindings
                .get("model.visual.deepstack_merger_list.0.norm.weight")
                .is_some()
        );
        assert!(
            bindings
                .get("model.visual.deepstack_merger_list.1.linear_fc2.weight")
                .is_some()
        );
        assert!(
            bindings
                .get("model.visual.deepstack_merger_list.5.norm.weight")
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn moe_experts_bind_directly_for_fast_weight_source() -> Result<()> {
        let inventory = inventory(&[
            ("token_embd.weight", &[32, 8]),
            ("output_norm.weight", &[8]),
            ("blk.0.ffn_gate_inp.weight", &[4, 8]),
            ("blk.0.ffn_gate_exps.weight", &[4, 16, 8]),
            ("blk.0.ffn_up_exps.weight", &[4, 16, 8]),
            ("blk.0.ffn_down_exps.weight", &[4, 8, 16]),
        ]);
        let bindings = build_qwen_multimodal_bindings_from_inventory(
            &inventory,
            QwenMultimodalFamily::Qwen3VlMoe,
            None,
            None,
        )?;
        for (projection, source) in [
            ("gate", "blk.0.ffn_gate_exps.weight"),
            ("up", "blk.0.ffn_up_exps.weight"),
            ("down", "blk.0.ffn_down_exps.weight"),
        ] {
            assert!(matches!(
                bindings.get(&format!(
                    "model.language_model.layers.0.mlp.experts.{projection}_proj.weight"
                )),
                Some(GgufTensorBinding::Tensor(actual)) if actual == source
            ));
        }
        Ok(())
    }

    #[test]
    fn qwen35_moe_preserves_tiled_gdn_and_inverts_remaining_transforms() -> Result<()> {
        let metadata = GdnMetadata {
            key_heads: 2,
            value_heads: 4,
            key_head_dim: 2,
            value_head_dim: 2,
        };
        let inventory = inventory(&[
            ("token_embd.weight", &[32, 8]),
            ("output_norm.weight", &[8]),
            ("blk.0.attn_norm.weight", &[8]),
            ("blk.0.post_attention_norm.weight", &[8]),
            ("blk.0.attn_qkv.weight", &[16, 8]),
            ("blk.0.attn_gate.weight", &[8, 8]),
            ("blk.0.ssm_beta.weight", &[4, 8]),
            ("blk.0.ssm_alpha.weight", &[4, 8]),
            ("blk.0.ssm_dt.bias", &[4]),
            ("blk.0.ssm_a", &[4]),
            ("blk.0.ssm_conv1d.weight", &[16, 3]),
            ("blk.0.ssm_norm.weight", &[2]),
            ("blk.0.ssm_out.weight", &[8, 8]),
            ("blk.0.ffn_gate_exps.weight", &[4, 2, 8]),
            ("blk.0.ffn_up_exps.weight", &[4, 2, 8]),
            ("blk.0.ffn_down_exps.weight", &[4, 8, 2]),
            ("blk.0.ffn_gate_inp.weight", &[4, 8]),
            ("blk.0.ffn_gate_shexp.weight", &[2, 8]),
            ("blk.0.ffn_up_shexp.weight", &[2, 8]),
            ("blk.0.ffn_down_shexp.weight", &[8, 2]),
            ("blk.0.ffn_gate_inp_shexp.weight", &[8]),
        ]);
        let bindings = build_qwen_multimodal_bindings_from_inventory(
            &inventory,
            QwenMultimodalFamily::Qwen35Moe,
            None,
            Some(metadata),
        )?;
        assert!(matches!(
            bindings.get("model.language_model.norm.weight"),
            Some(GgufTensorBinding::Affine {
                mul,
                add,
                ..
            }) if *mul == 1.0 && *add == -1.0
        ));
        assert!(matches!(
            bindings.get("model.language_model.layers.0.linear_attn.A_log"),
            Some(GgufTensorBinding::Log { .. })
        ));
        assert!(matches!(
            bindings.get("model.language_model.layers.0.linear_attn.conv1d.weight"),
            Some(GgufTensorBinding::Reshape { dims, .. }) if dims == &[16, 1, 3]
        ));
        assert!(matches!(
            bindings.get(
                "model.language_model.layers.0.mlp.shared_expert_gate.weight"
            ),
            Some(GgufTensorBinding::Reshape { dims, .. }) if dims == &[1, 8]
        ));
        assert!(matches!(
            bindings.get(
                "model.language_model.layers.0.mlp.experts.gate_proj.weight"
            ),
            Some(GgufTensorBinding::Tensor(source))
                if source == "blk.0.ffn_gate_exps.weight"
        ));
        for (target, source) in [
            ("in_proj_qkv.weight", "blk.0.attn_qkv.weight"),
            ("in_proj_z.weight", "blk.0.attn_gate.weight"),
            ("in_proj_b.weight", "blk.0.ssm_beta.weight"),
            ("in_proj_a.weight", "blk.0.ssm_alpha.weight"),
            ("dt_bias", "blk.0.ssm_dt.bias"),
            ("out_proj.weight", "blk.0.ssm_out.weight"),
        ] {
            assert!(matches!(
                bindings.get(&format!(
                    "model.language_model.layers.0.linear_attn.{target}"
                )),
                Some(GgufTensorBinding::Tensor(actual)) if actual == source
            ));
        }
        Ok(())
    }

    #[test]
    fn qwen35_nextn_block_binds_the_built_in_mtp_head() -> Result<()> {
        let inventory = inventory(&[
            ("blk.1.attn_q.weight", &[8, 16]),
            ("blk.1.attn_norm.weight", &[8]),
            ("blk.1.ffn_gate.weight", &[8, 12]),
            ("blk.1.nextn.eh_proj.weight", &[16, 8]),
            ("blk.1.nextn.enorm.weight", &[8]),
            ("blk.1.nextn.hnorm.weight", &[8]),
            ("blk.1.nextn.shared_head_norm.weight", &[8]),
            ("blk.1.nextn.shared_head_head.weight", &[4, 8]),
            ("d2t", &[4]),
        ]);
        let mut bindings = GgufBindingMap::new();
        bind_mtp_layers(
            &inventory,
            QwenMultimodalFamily::Qwen35,
            1,
            1,
            &mut bindings,
        )?;
        for (target, source) in [
            (
                "mtp.layers.0.self_attn.q_proj.weight",
                "blk.1.attn_q.weight",
            ),
            ("mtp.layers.0.mlp.gate_proj.weight", "blk.1.ffn_gate.weight"),
            ("mtp.fc.weight", "blk.1.nextn.eh_proj.weight"),
            ("mtp.lm_head.weight", "blk.1.nextn.shared_head_head.weight"),
            ("mtp.d2t", "d2t"),
        ] {
            assert!(
                matches!(bindings.get(target), Some(GgufTensorBinding::Tensor(actual)) if actual == source),
                "{target}"
            );
        }
        // llama.cpp stores Qwen3.5 norms with the Gemma offset folded in, the MTP ones too
        for target in [
            "mtp.layers.0.input_layernorm.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.norm.weight",
        ] {
            assert!(
                matches!(bindings.get(target), Some(GgufTensorBinding::Affine { add, .. }) if *add == -1.0),
                "{target}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_decision_head_binds_beside_the_tied_embeddings() -> Result<()> {
        let inventory = inventory(&[
            ("token_embd.weight", &[32, 8]),
            ("output_norm.weight", &[8]),
            ("cls.output.weight", &[8, 4]),
            ("cls.output.bias", &[4]),
            ("decision.proj_memory.weight", &[4, 8]),
            ("dec.blk.0.ffn_up.weight", &[8, 4]),
            ("token_types.weight", &[3, 4]),
        ]);
        let bindings = build_qwen_multimodal_bindings_from_inventory(
            &inventory,
            QwenMultimodalFamily::Qwen35,
            None,
            None,
        )?;
        let head = inference_nn::decision::DECISION_HEAD;
        for (target, source) in [("weight", "cls.output.weight"), ("bias", "cls.output.bias")] {
            assert!(matches!(
                bindings.get(&format!("{head}.{target}")),
                Some(GgufTensorBinding::Tensor(actual)) if actual == source
            ));
        }
        assert!(bindings.get("lm_head.weight").is_none());
        // clef's joint head keeps llama.cpp's names
        for name in [
            "decision.proj_memory.weight",
            "dec.blk.0.ffn_up.weight",
            "token_types.weight",
        ] {
            assert!(matches!(
                bindings.get(name),
                Some(GgufTensorBinding::Tensor(actual)) if actual == name
            ));
        }
        Ok(())
    }

    #[test]
    fn qwen35_text_preserves_tiled_quantized_gdn_weights() -> Result<()> {
        let metadata = GdnMetadata {
            key_heads: 2,
            value_heads: 4,
            key_head_dim: 2,
            value_head_dim: 2,
        };
        let inventory = inventory(&[
            ("token_embd.weight", &[32, 8]),
            ("output_norm.weight", &[8]),
            ("blk.0.attn_qkv.weight", &[16, 8]),
            ("blk.0.attn_gate.weight", &[8, 8]),
            ("blk.0.ssm_beta.weight", &[4, 8]),
            ("blk.0.ssm_alpha.weight", &[4, 8]),
            ("blk.0.ssm_dt.bias", &[4]),
            ("blk.0.ssm_a", &[4]),
            ("blk.0.ssm_conv1d.weight", &[16, 3]),
            ("blk.0.ssm_norm.weight", &[2]),
            ("blk.0.ssm_out.weight", &[8, 8]),
        ]);
        let bindings = build_qwen_multimodal_bindings_from_inventory(
            &inventory,
            QwenMultimodalFamily::Qwen35,
            None,
            Some(metadata),
        )?;
        for (target, source) in [
            ("in_proj_qkv.weight", "blk.0.attn_qkv.weight"),
            ("in_proj_z.weight", "blk.0.attn_gate.weight"),
            ("in_proj_b.weight", "blk.0.ssm_beta.weight"),
            ("in_proj_a.weight", "blk.0.ssm_alpha.weight"),
            ("dt_bias", "blk.0.ssm_dt.bias"),
            ("out_proj.weight", "blk.0.ssm_out.weight"),
        ] {
            assert!(matches!(
                bindings.get(&format!(
                    "model.language_model.layers.0.linear_attn.{target}"
                )),
                Some(GgufTensorBinding::Tensor(actual)) if actual == source
            ));
        }
        assert!(matches!(
            bindings.get("model.language_model.layers.0.linear_attn.A_log"),
            Some(GgufTensorBinding::Log { .. })
        ));
        assert!(matches!(
            bindings.get("model.language_model.layers.0.linear_attn.conv1d.weight"),
            Some(GgufTensorBinding::Reshape { dims, .. }) if dims == &[16, 1, 3]
        ));
        Ok(())
    }

    #[test]
    fn qwen35_multimodal_q4k_gdn_stays_packed() -> Result<()> {
        for architecture in ["qwen35", "qwen35moe"] {
            let (_file, archive) = tiny_qwen35_multimodal_archive(architecture)?;
            let bindings = build_qwen_multimodal_bindings(&archive)?;
            let source = GgufWeightSource::new(archive, &bindings, DType::F32)?;
            for (projection, expected_shape) in [
                ("in_proj_qkv", [TINY_QKV_ROWS, TINY_HIDDEN_SIZE]),
                ("in_proj_z", [TINY_VALUE_DIM as usize, TINY_HIDDEN_SIZE]),
                ("in_proj_b", [TINY_VALUE_HEADS as usize, TINY_HIDDEN_SIZE]),
                ("in_proj_a", [TINY_VALUE_HEADS as usize, TINY_HIDDEN_SIZE]),
                ("out_proj", [TINY_HIDDEN_SIZE, TINY_VALUE_DIM as usize]),
            ] {
                let layer = source
                    .load_linear(
                        &format!("model.language_model.layers.0.linear_attn.{projection}"),
                        &Device::Cpu,
                        Shard::default(),
                    )?
                    .unwrap();

                assert_eq!(layer.name(), "gguf", "{architecture} {projection}");
                let qweight = layer
                    .get_qtensor()
                    .unwrap_or_else(|| panic!("{architecture} {projection} did not stay packed"));
                assert_eq!(
                    qweight.dtype(),
                    GgmlDType::Q4K,
                    "{architecture} {projection}"
                );
                assert_eq!(
                    qweight.shape().dims(),
                    expected_shape,
                    "{architecture} {projection}"
                );
            }
        }
        Ok(())
    }

    // llama.cpp converts Flash-Next's same-input projections as one weight each; their halves load as the separate
    // tensors do, packed
    #[test]
    fn flash_next_merged_projections_load_as_their_halves() -> Result<()> {
        const HC_DIM: usize = 4 * TINY_HIDDEN_SIZE;
        const HC_LOW_RANK: usize = 8;
        const HC_STREAMS: usize = 4;
        let (qkv_rows, value_dim, value_heads) = (
            TINY_QKV_ROWS,
            TINY_VALUE_DIM as usize,
            TINY_VALUE_HEADS as usize,
        );
        let output = q4k_ones(TINY_HIDDEN_SIZE, value_dim)?;
        let hc_up = q4k_rows(&[(HC_DIM, 1.0)], HC_LOW_RANK * 32)?;
        let split = [
            q4k_rows(&[(qkv_rows, 1.0)], TINY_HIDDEN_SIZE)?,
            q4k_rows(&[(value_dim, 2.0)], TINY_HIDDEN_SIZE)?,
            q4k_rows(&[(value_heads, 3.0)], TINY_HIDDEN_SIZE)?,
            q4k_rows(&[(value_heads, 4.0)], TINY_HIDDEN_SIZE)?,
        ];
        let (_split_file, split_archive) = tiny_gdn_archive(
            "qwen4exp",
            &[
                ("blk.0.attn_qkv.weight", &split[0]),
                ("blk.0.attn_gate.weight", &split[1]),
                ("blk.0.ssm_beta.weight", &split[2]),
                ("blk.0.ssm_alpha.weight", &split[3]),
                ("blk.0.ssm_out.weight", &output),
            ],
        )?;
        let qkv_gate = q4k_rows(&[(qkv_rows, 1.0), (value_dim, 2.0)], TINY_HIDDEN_SIZE)?;
        let beta_alpha = q4k_rows(&[(value_heads, 3.0), (value_heads, 4.0)], TINY_HIDDEN_SIZE)?;
        let down_inject = q4k_rows(&[(HC_LOW_RANK * 32, 5.0), (HC_STREAMS, 6.0)], HC_DIM)?;
        let (_merged_file, merged_archive) = tiny_gdn_archive(
            "qwen4exp",
            &[
                ("blk.0.attn_qkv_gate.weight", &qkv_gate),
                ("blk.0.ssm_beta_alpha.weight", &beta_alpha),
                ("blk.0.ssm_out.weight", &output),
                ("blk.0.hc_attn_up.weight", &hc_up),
                ("blk.0.hc_attn_down_inject.weight", &down_inject),
            ],
        )?;
        let load =
            |archive: &Arc<GgufArchive>, projection: &str| -> Result<(GgmlDType, Vec<f32>)> {
                let bindings = build_qwen_multimodal_bindings(archive)?;
                let source = GgufWeightSource::new(archive.clone(), &bindings, DType::F32)?;
                let layer = source
                    .load_linear(
                        &format!("model.language_model.layers.0.linear_attn.{projection}"),
                        &Device::Cpu,
                        Shard::default(),
                    )?
                    .unwrap();
                let qweight = layer
                    .get_qtensor()
                    .unwrap_or_else(|| panic!("{projection} did not stay packed"));
                Ok((
                    qweight.dtype(),
                    qweight.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1()?,
                ))
            };
        for projection in ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"] {
            let merged = load(&merged_archive, projection)?;
            assert_eq!(merged.0, GgmlDType::Q4K, "{projection}");
            assert_eq!(merged, load(&split_archive, projection)?, "{projection}");
        }
        let bindings = build_qwen_multimodal_bindings(&merged_archive)?;
        for (target, expected_start, expected_len) in [
            ("input_mix_weight_down", 0, HC_LOW_RANK * 32),
            ("block_inject_weight", HC_LOW_RANK * 32, HC_STREAMS),
        ] {
            assert!(
                matches!(
                    bindings.get(&format!(
                        "model.language_model.layers.0.attn_hyper_connection.{target}.weight"
                    )),
                    Some(GgufTensorBinding::Slice { dim: 0, start, len, .. })
                        if *start == expected_start && *len == expected_len
                ),
                "{target}"
            );
        }
        Ok(())
    }

    #[test]
    fn qwen35_multimodal_config_selects_tiled_gdn() -> Result<()> {
        for loader_type in [
            MultimodalLoaderType::Qwen3_5,
            MultimodalLoaderType::Qwen3_5Moe,
            MultimodalLoaderType::Qwen4Exp,
        ] {
            let config = normalize_qwen_multimodal_config(
                &loader_type,
                r#"{"text_config":{"_inference_gdn_v_head_layout":"grouped"}}"#,
            )?;
            let config: serde_json::Value = serde_json::from_str(&config)?;
            assert_eq!(config["text_config"][GDN_V_HEAD_LAYOUT_CONFIG_KEY], "tiled");
        }
        Ok(())
    }

    #[test]
    fn qwen35_multimodal_config_uses_gguf_weights_over_hf_quantization_metadata() -> Result<()> {
        let quantization_config = r#"{"quant_method":"awq","bits":4,"group_size":128}"#;
        for (architecture, loader_type) in [
            ("qwen35", MultimodalLoaderType::Qwen3_5),
            ("qwen35moe", MultimodalLoaderType::Qwen3_5Moe),
        ] {
            let config = normalize_qwen_multimodal_config(
                &loader_type,
                &format!(
                    r#"{{"quantization_config":{quantization_config},"text_config":{{"quantization_config":{quantization_config}}}}}"#
                ),
            )?;
            let config: serde_json::Value = serde_json::from_str(&config)?;
            let top_level: Option<QuantizedConfig> =
                serde_json::from_value(config["quantization_config"].clone())?;
            let text: Option<QuantizedConfig> =
                serde_json::from_value(config["text_config"]["quantization_config"].clone())?;
            assert!(top_level.is_none(), "{architecture}");
            assert!(text.is_none(), "{architecture}");

            let (_file, archive) = tiny_qwen35_multimodal_archive(architecture)?;
            let bindings = build_qwen_multimodal_bindings(&archive)?;
            let source = Arc::new(GgufWeightSource::new(archive, &bindings, DType::F32)?);
            let vb = source
                .sharded_var_builder(Device::Cpu)
                .pp("model")
                .pp("language_model")
                .pp("layers")
                .pp(0)
                .pp("linear_attn")
                .pp("in_proj_qkv");
            let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
            let layer = ColumnParallelLayer::new(
                TINY_HIDDEN_SIZE,
                TINY_QKV_ROWS,
                &top_level.or(text),
                false,
                &comm,
                vb,
            )?;
            assert_eq!(layer.name(), "gguf", "{architecture}");
        }
        Ok(())
    }

    #[test]
    fn qwen_multimodal_config_normalization_is_scoped() -> Result<()> {
        let config = r#"{"text_config":{}}"#;
        assert_eq!(
            normalize_qwen_multimodal_config(&MultimodalLoaderType::Qwen3VL, config)?,
            config
        );
        assert!(
            normalize_qwen_multimodal_config(
                &MultimodalLoaderType::Qwen3_5,
                r#"{"text_config":null}"#,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen3.5 main and mmproj GGUF paths"]
    fn local_qwen35moe_archives_have_complete_native_bindings() -> Result<()> {
        let path = std::env::var("INFERENCE_RS_QWEN35_GGUF")
            .map_err(|_| anyhow::anyhow!("INFERENCE_RS_QWEN35_GGUF is not set"))?;
        let mmproj_path = std::env::var("INFERENCE_RS_QWEN35_MMPROJ_GGUF")
            .map_err(|_| anyhow::anyhow!("INFERENCE_RS_QWEN35_MMPROJ_GGUF is not set"))?;
        let mut archive = GgufArchive::open_file(path)?;
        archive.merge_component(GgufArchive::open_file(mmproj_path)?)?;
        let bindings = build_qwen_multimodal_bindings(&archive)?;
        assert_eq!(
            qwen_multimodal_loader_type(&archive)?,
            MultimodalLoaderType::Qwen3_5Moe
        );
        for target in [
            "lm_head.weight",
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.language_model.layers.0.linear_attn.in_proj_z.weight",
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            "model.language_model.layers.0.linear_attn.dt_bias",
            "model.language_model.layers.0.linear_attn.A_log",
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            "model.language_model.layers.0.linear_attn.norm.weight",
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            "model.language_model.layers.0.mlp.gate.weight",
            "model.language_model.layers.0.mlp.experts.gate_proj.weight",
            "model.language_model.layers.0.mlp.experts.up_proj.weight",
            "model.language_model.layers.0.mlp.experts.down_proj.weight",
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
            "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
            "model.language_model.layers.0.mlp.shared_expert_gate.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.3.self_attn.q_proj.weight",
            "model.language_model.layers.3.self_attn.k_proj.weight",
            "model.language_model.layers.3.self_attn.v_proj.weight",
            "model.language_model.layers.3.self_attn.o_proj.weight",
            "model.language_model.layers.3.self_attn.q_norm.weight",
            "model.language_model.layers.3.self_attn.k_norm.weight",
        ] {
            assert!(bindings.get(target).is_some(), "{target}");
        }
        Ok(())
    }

    #[test]
    fn qwen3_omni_bindings_map_text_vision_and_audio() -> Result<()> {
        assert_eq!(
            qwen_family_from_names("qwen3vlmoe", Some(QWEN3A_PROJECTOR))?,
            QwenMultimodalFamily::Qwen3OmniMoe
        );
        let inventory = TensorInventory::new([
            ("token_embd.weight".into(), vec![16, 8]),
            ("output_norm.weight".into(), vec![8]),
            ("output.weight".into(), vec![16, 8]),
            ("blk.0.attn_norm.weight".into(), vec![8]),
            ("blk.0.attn_q.weight".into(), vec![8, 8]),
            ("blk.0.attn_k.weight".into(), vec![8, 8]),
            ("blk.0.attn_v.weight".into(), vec![8, 8]),
            ("blk.0.attn_output.weight".into(), vec![8, 8]),
            ("blk.0.ffn_norm.weight".into(), vec![8]),
            ("blk.0.ffn_gate_inp.weight".into(), vec![4, 8]),
            ("blk.0.ffn_gate_exps.weight".into(), vec![4, 8, 8]),
            ("blk.0.ffn_up_exps.weight".into(), vec![4, 8, 8]),
            ("blk.0.ffn_down_exps.weight".into(), vec![4, 8, 8]),
            ("v.patch_embd.weight".into(), vec![8, 3, 2, 2]),
            ("v.patch_embd.weight.1".into(), vec![8, 3, 2, 2]),
            ("v.position_embd.weight".into(), vec![4, 8]),
            ("v.deepstack.0.norm.weight".into(), vec![8]),
            ("v.deepstack.0.fc1.weight".into(), vec![8, 8]),
            ("v.deepstack.0.fc2.weight".into(), vec![8, 8]),
            ("a.conv2d.1.weight".into(), vec![8, 1, 3, 3]),
            ("a.conv2d.1.bias".into(), vec![8, 1, 1]),
            ("a.conv2d.2.weight".into(), vec![8, 8, 3, 3]),
            ("a.conv2d.2.bias".into(), vec![8, 1, 1]),
            ("a.conv2d.3.weight".into(), vec![8, 8, 3, 3]),
            ("a.conv2d.3.bias".into(), vec![8, 1, 1]),
            ("a.conv_out.weight".into(), vec![8, 8]),
            ("a.blk.0.attn_q.weight".into(), vec![8, 8]),
            ("a.post_ln.weight".into(), vec![8]),
            ("mm.a.mlp.1.weight".into(), vec![8, 8]),
            ("mm.a.mlp.2.weight".into(), vec![8, 8]),
        ]);
        let bindings = build_qwen_multimodal_bindings_from_inventory(
            &inventory,
            QwenMultimodalFamily::Qwen3OmniMoe,
            None,
            None,
        )?;
        for target in [
            "thinker.model.embed_tokens.weight",
            "thinker.lm_head.weight",
            "thinker.visual.pos_embed.weight",
            "thinker.visual.deepstack_merger_list.0.norm.weight",
            "thinker.audio_tower.conv2d1.weight",
            "thinker.audio_tower.conv_out.weight",
            "thinker.audio_tower.proj2.weight",
        ] {
            assert!(bindings.get(target).is_some(), "{target}");
        }
        Ok(())
    }

    #[test]
    fn qwen2_5_omni_bindings_map_text_vision_and_audio() -> Result<()> {
        assert_eq!(
            qwen_family_from_names("qwen2vl", Some(QWEN25O_PROJECTOR))?,
            QwenMultimodalFamily::Qwen25Omni
        );
        let inventory = TensorInventory::new([
            ("token_embd.weight".into(), vec![16, 8]),
            ("output_norm.weight".into(), vec![8]),
            ("output.weight".into(), vec![16, 8]),
            ("blk.0.attn_norm.weight".into(), vec![8]),
            ("blk.0.attn_q.weight".into(), vec![8, 8]),
            ("blk.0.attn_k.weight".into(), vec![8, 8]),
            ("blk.0.attn_v.weight".into(), vec![8, 8]),
            ("blk.0.attn_output.weight".into(), vec![8, 8]),
            ("blk.0.ffn_norm.weight".into(), vec![8]),
            ("blk.0.ffn_gate.weight".into(), vec![8, 8]),
            ("blk.0.ffn_up.weight".into(), vec![8, 8]),
            ("blk.0.ffn_down.weight".into(), vec![8, 8]),
            ("v.patch_embd.weight".into(), vec![8, 3, 2, 2]),
            ("v.patch_embd.weight.1".into(), vec![8, 3, 2, 2]),
            ("v.blk.0.ln1.weight".into(), vec![8]),
            ("v.blk.0.ffn_gate.weight".into(), vec![8, 8]),
            ("a.conv1d.1.weight".into(), vec![8, 8, 3]),
            ("a.conv1d.2.weight".into(), vec![8, 8, 3]),
            ("a.blk.0.attn_q.weight".into(), vec![8, 8]),
            ("a.post_ln.weight".into(), vec![8]),
            ("mm.a.fc.weight".into(), vec![8, 8]),
        ]);
        let bindings = build_qwen_multimodal_bindings_from_inventory(
            &inventory,
            QwenMultimodalFamily::Qwen25Omni,
            None,
            None,
        )?;
        for target in [
            "thinker.model.embed_tokens.weight",
            "thinker.lm_head.weight",
            "thinker.visual.blocks.0.norm1.weight",
            "thinker.visual.blocks.0.mlp.gate_proj.weight",
            "thinker.audio_tower.conv1.weight",
            "thinker.audio_tower.layers.0.self_attn.q_proj.weight",
            "thinker.audio_tower.ln_post.weight",
            "thinker.audio_tower.proj.weight",
        ] {
            assert!(bindings.get(target).is_some(), "{target}");
        }
        Ok(())
    }
}
