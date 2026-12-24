use super::*;

use crate::phi4_vision::{
    self, Phi4VisionConfig, SKIPPED_LAYERS, TEXT, inputs_processor::IMAGE_TOKEN,
};
use inference_nn::paged_attention::ModelConfigMetadata;

/// `MultimodalLoader` for Phi-4-reasoning-vision (`Phi4ForCausalLMV`).
pub struct Phi4VisionLoader;

/// A layer whose queries, keys and values are one projection, and its gate and up another.
struct FusedLayerShape(DecoderLayerShape);

impl TextLayerShape for FusedLayerShape {
    fn hidden_size(&self) -> usize {
        self.0.hidden_size
    }

    fn elems(&self, weight_pack_factor: inference_quant::PackFactor) -> usize {
        self.0.elems(weight_pack_factor)
    }

    fn attention_projections(&self) -> &'static str {
        "qkv_proj|o_proj"
    }

    fn mlp_projections(&self) -> &'static str {
        "gate_up_proj|down_proj"
    }

    fn model_config(&self, num_layers: usize, max_seq_len: usize) -> ModelConfigMetadata {
        self.0.model_config(num_layers, max_seq_len, None)
    }
}

impl ImageTextLoader for Phi4VisionLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = Phi4VisionConfig::from_json(config)?;
        let (text, mut tower) = (&cfg.text, cfg.tower());
        tower.num_hidden_layers -= SKIPPED_LAYERS;
        let layer = DecoderLayerShape {
            hidden_size: text.hidden_size,
            num_attention_heads: text.num_attention_heads,
            num_key_value_heads: text.num_key_value_heads,
            head_dim: text.head_dim(),
            qkv_bias: false,
            o_bias: false,
            qk_norm: false,
            norms: 2,
            mlp: MlpShape::Gated {
                intermediate_size: text.intermediate_size,
            },
        };
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: "lm_head",
            layer: Box::new(FusedLayerShape(layer)),
            num_layers: text.num_hidden_layers,
            vocab_size: text.vocab_size,
            max_position_embeddings: text.max_position_embeddings,
            tie_word_embeddings: text.tie_word_embeddings,
            tower_elems: tower.weight_elems()
                + (tower.hidden_size + text.hidden_size) * text.hidden_size,
            tower_act_elems: 2
                * cfg.max_num_patches
                * tower.intermediate_size.max(text.hidden_size),
        })
    }

    fn image_text(&self) -> Option<&'static str> {
        Some(IMAGE_TOKEN)
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Phi4VisionConfig::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(phi4_vision::load(
            &Phi4VisionConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
