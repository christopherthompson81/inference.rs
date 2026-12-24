use super::*;

use crate::internvl::{self, InternVlConfig, InternVlText, TEXT, inputs_processor::IMAGE_TOKEN};
use inference_nn::paged_attention::ModelConfigMetadata;

/// `MultimodalLoader` for InternVL 2.5, 3 and 3.5 (`InternVLChatModel`, `InternVLForConditionalGeneration`).
pub struct InternVlLoader;

/// A Qwen3 layer whose feed-forward is experts.
struct ExpertLayerShape {
    // without the feed-forward
    layer: DecoderLayerShape,
    experts: usize,
    intermediate_size: usize,
}

impl TextLayerShape for ExpertLayerShape {
    fn hidden_size(&self) -> usize {
        self.layer.hidden_size
    }

    fn elems(&self, weight_pack_factor: inference_quant::PackFactor) -> usize {
        let hidden = self.layer.hidden_size;
        let expert = 3 * (hidden * self.intermediate_size / weight_pack_factor);
        self.layer.elems(weight_pack_factor) + self.experts * (expert + hidden)
    }

    fn attention_projections(&self) -> &'static str {
        self.layer.attention_projections()
    }

    fn mlp_projections(&self) -> &'static str {
        r"(?:experts\.(?:\d+\.)?)?(?:gate_proj|up_proj|down_proj)"
    }

    fn model_config(&self, num_layers: usize, max_seq_len: usize) -> ModelConfigMetadata {
        self.layer.model_config(num_layers, max_seq_len, None)
    }
}

/// What a layout needs of a text config, whichever model's it is.
macro_rules! text_layout {
    ($text:expr, $layer:expr) => {{
        let text = $text;
        TextLayout {
            layer: $layer,
            num_layers: text.num_hidden_layers,
            vocab_size: text.vocab_size,
            max_position_embeddings: text.max_position_embeddings,
            tie_word_embeddings: text.tie_word_embeddings,
        }
    }};
}

struct TextLayout {
    layer: Box<dyn TextLayerShape>,
    num_layers: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    tie_word_embeddings: bool,
}

fn text_layout(text: &InternVlText) -> TextLayout {
    macro_rules! qwen_layer {
        ($text:expr, $head_dim:expr, $qwen3:expr, $intermediate:expr) => {
            DecoderLayerShape {
                hidden_size: $text.hidden_size,
                num_attention_heads: $text.num_attention_heads,
                num_key_value_heads: $text.num_key_value_heads,
                head_dim: $head_dim,
                qkv_bias: !$qwen3,
                o_bias: false,
                qk_norm: $qwen3,
                norms: 2,
                mlp: MlpShape::Gated {
                    intermediate_size: $intermediate,
                },
            }
        };
    }
    match text {
        InternVlText::Qwen2(text) => {
            let head_dim = text.hidden_size / text.num_attention_heads;
            let layer = qwen_layer!(text, head_dim, false, text.intermediate_size);
            text_layout!(text, Box::new(layer))
        }
        InternVlText::Qwen3(text) => {
            let layer = qwen_layer!(text, text.head_dim(), true, text.intermediate_size);
            text_layout!(text, Box::new(layer))
        }
        InternVlText::Qwen3Moe(text) => {
            let layer = ExpertLayerShape {
                layer: qwen_layer!(text, text.head_dim(), true, 0),
                experts: text.num_experts,
                intermediate_size: text.moe_intermediate_size,
            };
            text_layout!(text, Box::new(layer))
        }
        InternVlText::InternLm(text, layout) => {
            text_layout!(text, Box::new(text.layer_shape(*layout)))
        }
    }
}

impl ImageTextLoader for InternVlLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = InternVlConfig::from_json(config)?;
        let (text, vision) = (cfg.text()?, &cfg.vision_config);
        let hidden = text.hidden_size();
        let merged = vision.hidden_size * cfg.merge().pow(2);
        let TextLayout {
            layer,
            num_layers,
            vocab_size,
            max_position_embeddings,
            tie_word_embeddings,
        } = text_layout(&text);
        // an image's tiles are encoded together, a thumbnail with them
        let patches = (cfg.max_dynamic_patch + 1) * vision.patches_per_side().pow(2);
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: text.lm_head(),
            layer,
            num_layers,
            vocab_size,
            max_position_embeddings,
            tie_word_embeddings,
            tower_elems: vision.weight_elems() + (merged + hidden) * hidden,
            tower_act_elems: 2 * patches * vision.intermediate_size,
        })
    }

    fn image_text(&self) -> Option<&'static str> {
        Some(IMAGE_TOKEN)
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(InternVlConfig::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(internvl::load(
            &InternVlConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
