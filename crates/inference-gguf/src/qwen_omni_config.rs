//! The `config.json` a Qwen2.5-Omni or Qwen3-Omni thinker's text GGUF and projector describe, with the constants of the
//! published ones where llama.cpp writes no metadata.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use inference_quant::GgufArchive;
use inference_tensor::quantized::gguf_file::Value;
use serde_json::{Value as Json, json};

use super::multimodal_binding_utils::map_usize;
use super::whisper_audio_bindings::token_id;

const QWEN25: &str = "Qwen2.5-Omni";
const QWEN3: &str = "Qwen3-Omni";
const SPATIAL_MERGE: usize = 2;
const TEMPORAL_PATCH: usize = 2;
const QWEN25_VISION_WINDOW: usize = 112;
const QWEN25_AUDIO_WINDOW: usize = 100;
const QWEN3_AUDIO_WINDOW: usize = 50;
const QWEN3_AUDIO_ATTENTION_WINDOW: usize = 800;
const SECONDS_PER_CHUNK: usize = 2;
const QWEN25_POSITIONS_PER_SECOND: usize = 25;
const QWEN3_POSITIONS_PER_SECOND: usize = 13;

struct Source<'a> {
    metadata: &'a HashMap<String, Value>,
    architecture: &'static str,
    family: &'static str,
    archive: &'a GgufArchive,
}

impl Source<'_> {
    fn text(&self, key: &str) -> Result<usize> {
        map_usize(self.metadata, &format!("{}.{key}", self.architecture))
    }

    fn text_float(&self, key: &str) -> Result<f64> {
        let key = format!("{}.{key}", self.architecture);
        match self.metadata.get(&key) {
            Some(Value::F32(value)) => Ok(f64::from(*value)),
            Some(Value::F64(value)) => Ok(*value),
            _ => bail!("GGUF metadata `{key}` must be a float"),
        }
    }

    fn sections(&self) -> Result<Vec<u64>> {
        let key = format!("{}.rope.dimension_sections", self.architecture);
        let Some(Value::Array(sections)) = self.metadata.get(&key) else {
            bail!("GGUF metadata `{key}` must be an array");
        };
        // llama.cpp pads them to four planes
        let sections = sections.iter().take(3).map(|section| match section {
            Value::I32(section) => Ok(u64::try_from(*section)?),
            Value::U32(section) => Ok(u64::from(*section)),
            _ => bail!("GGUF metadata `{key}` must hold integers"),
        });
        sections.collect()
    }

    fn clip(&self, key: &str) -> Result<usize> {
        map_usize(self.metadata, &format!("clip.{key}"))
    }

    // a tensor's size along `dim` in row-major order
    fn size(&self, tensor: &str, dim: usize) -> Result<usize> {
        let info = self.archive.tensors().get(tensor);
        let info = info.with_context(|| format!("{} GGUF has no `{tensor}`", self.family))?;
        let size = info.shape().get(dim).copied();
        size.with_context(|| format!("`{tensor}` has no dimension {dim}"))
    }

    fn token(&self, token: &str) -> Result<usize> {
        token_id(self.metadata, token, self.family)
    }

    fn text_config(&self) -> Result<Json> {
        Ok(json!({
            "hidden_act": "silu",
            "hidden_size": self.text("embedding_length")?,
            "intermediate_size": self.text("feed_forward_length")?,
            "max_position_embeddings": self.text("context_length")?,
            "num_attention_heads": self.text("attention.head_count")?,
            "num_hidden_layers": self.text("block_count")?,
            "num_key_value_heads": self.text("attention.head_count_kv")?,
            "rms_norm_eps": self.text_float("attention.layer_norm_rms_epsilon")?,
            "rope_scaling": {"mrope_section": self.sections()?, "rope_type": "default", "type": "default"},
            "rope_theta": self.text_float("rope.freq_base")?,
            "sliding_window": null,
            "vocab_size": self.size("token_embd.weight", 0)?,
        }))
    }

    fn vision_config(&self) -> Result<Json> {
        Ok(json!({
            "depth": self.clip("vision.block_count")?,
            "hidden_size": self.clip("vision.embedding_length")?,
            "in_chans": 3,
            // the converter writes another number as Qwen2.5-Omni's
            "intermediate_size": self.size("v.blk.0.ffn_up.weight", 0)?,
            "num_heads": self.clip("vision.attention.head_count")?,
            "out_hidden_size": self.clip("vision.projection_dim")?,
            "patch_size": self.clip("vision.patch_size")?,
            "spatial_merge_size": SPATIAL_MERGE,
            "temporal_patch_size": TEMPORAL_PATCH,
        }))
    }

    fn audio_config(&self) -> Result<Json> {
        Ok(json!({
            "activation_function": "gelu",
            "d_model": self.clip("audio.embedding_length")?,
            "encoder_attention_heads": self.clip("audio.attention.head_count")?,
            "encoder_ffn_dim": self.clip("audio.feed_forward_length")?,
            "encoder_layers": self.clip("audio.block_count")?,
            "num_mel_bins": self.clip("audio.num_mel_bins")?,
            "output_dim": self.clip("audio.projection_dim")?,
        }))
    }

    fn thinker(&self, positions_per_second: usize) -> Json {
        json!({
            "position_id_per_seconds": positions_per_second,
            "seconds_per_chunk": SECONDS_PER_CHUNK,
            "tie_word_embeddings": !self.archive.contains_tensor("output.weight"),
        })
    }
}

fn with(mut config: Json, fields: Json) -> Json {
    if let (Some(config), Json::Object(fields)) = (config.as_object_mut(), fields) {
        config.extend(fields);
    }
    config
}

pub fn synthesize_qwen25_omni_config(archive: &GgufArchive) -> Result<String> {
    let source = Source {
        metadata: archive.metadata(),
        architecture: "qwen2vl",
        family: QWEN25,
        archive,
    };
    let depth = source.clip("vision.block_count")?;
    // every so many layers one attends past its window
    let pattern = source.clip("vision.n_wa_pattern")?.max(1);
    let full = (0..depth).filter(|layer| (layer + 1) % pattern == 0);
    let vision = json!({
        "fullatt_block_indexes": full.collect::<Vec<_>>(),
        "hidden_act": "silu",
        "window_size": QWEN25_VISION_WINDOW,
    });
    let thinker = json!({
        "audio_config": with(source.audio_config()?, json!({"n_window": QWEN25_AUDIO_WINDOW})),
        "audio_end_token_id": source.token("<|audio_eos|>")?,
        "audio_start_token_id": source.token("<|audio_bos|>")?,
        "audio_token_index": source.token("<|AUDIO|>")?,
        "image_token_index": source.token("<|IMAGE|>")?,
        "text_config": source.text_config()?,
        "video_token_index": source.token("<|VIDEO|>")?,
        "vision_config": with(source.vision_config()?, vision),
    });
    let config = json!({
        "architectures": ["Qwen2_5OmniModel"],
        "model_type": "qwen2_5_omni",
        "thinker_config": with(thinker, source.thinker(QWEN25_POSITIONS_PER_SECOND)),
    });
    Ok(config.to_string())
}

pub fn synthesize_qwen3_omni_config(
    archive: &GgufArchive,
    deepstack_layers: &[usize],
) -> Result<String> {
    let source = Source {
        metadata: archive.metadata(),
        architecture: "qwen3vlmoe",
        family: QWEN3,
        archive,
    };
    let text = json!({
        "decoder_sparse_step": 1,
        "head_dim": source.text("attention.key_length")?,
        "mlp_only_layers": [],
        "moe_intermediate_size": source.text("expert_feed_forward_length")?,
        "norm_topk_prob": true,
        "num_experts": source.text("expert_count")?,
        "num_experts_per_tok": source.text("expert_used_count")?,
    });
    let vision = json!({
        "deepstack_visual_indexes": deepstack_layers,
        "hidden_act": "gelu_pytorch_tanh",
        "num_position_embeddings": source.size("v.position_embd.weight", 0)?,
    });
    let audio = json!({
        "downsample_hidden_size": source.size("a.conv2d.1.weight", 0)?,
        "n_window": QWEN3_AUDIO_WINDOW,
        "n_window_infer": QWEN3_AUDIO_ATTENTION_WINDOW,
    });
    let thinker = json!({
        "audio_config": with(source.audio_config()?, audio),
        "audio_end_token_id": source.token("<|audio_end|>")?,
        "audio_start_token_id": source.token("<|audio_start|>")?,
        "audio_token_id": source.token("<|audio_pad|>")?,
        "image_token_id": source.token("<|image_pad|>")?,
        "text_config": with(source.text_config()?, text),
        "video_token_id": source.token("<|video_pad|>")?,
        "vision_config": with(source.vision_config()?, vision),
    });
    let config = json!({
        "architectures": ["Qwen3OmniMoeForConditionalGeneration"],
        "model_type": "qwen3_omni_moe",
        "thinker_config": with(thinker, source.thinker(QWEN3_POSITIONS_PER_SECOND)),
    });
    Ok(config.to_string())
}
