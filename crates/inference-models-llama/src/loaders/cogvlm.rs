use super::*;

use crate::cogvlm::{self, CogVlmConfig, LM_HEAD, TEXT};

// where the template names the token that stands for the image
const TEMPLATE_IMAGE: &str = "IMAGE_TOKEN";
const COGVLM_IMAGE: &str = "<unk>";
const COGVLM2_IMAGE: &str = "<|reserved_special_token_0|>";

/// `MultimodalLoader` for CogVLM and CogVLM2 (`CogVLMForCausalLM`).
pub struct CogVlmLoader;

impl ImageTextLoader for CogVlmLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = CogVlmConfig::from_json(config)?;
        let vision = &cfg.vision_config;
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            layer: Box::new(cfg.layer_shape()),
            num_layers: cfg.num_hidden_layers,
            vocab_size: cfg.vocab_size,
            max_position_embeddings: cfg.max_position_embeddings,
            tie_word_embeddings: cfg.tie_word_embeddings,
            tower_elems: cfg.tower_elems(),
            tower_act_elems: vision.num_positions * vision.intermediate_size,
        })
    }

    // CogVLM's repositories have no template, and CogVLM2's carry Llama 3's
    fn chat_template(&self, config: &str) -> Option<String> {
        let image = match CogVlmConfig::from_json(config).ok()?.is_cogvlm2() {
            true => COGVLM2_IMAGE,
            false => COGVLM_IMAGE,
        };
        let template = include_str!("../cogvlm/chat_template.jinja");
        Some(template.replace(TEMPLATE_IMAGE, image))
    }

    // CogVLM's repositories have no tokenizer: it is Vicuna's
    fn bos_eos(&self, config: &str) -> Option<(String, String)> {
        let cfg = CogVlmConfig::from_json(config).ok()?;
        (!cfg.is_cogvlm2()).then(|| ("<s>".to_string(), "</s>".to_string()))
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(CogVlmConfig::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        anyhow::ensure!(is_gptx, "CogVLM's rotated pairs are half a head apart");
        Ok(Box::new(cogvlm::load(
            &CogVlmConfig::from_json(config)?,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
