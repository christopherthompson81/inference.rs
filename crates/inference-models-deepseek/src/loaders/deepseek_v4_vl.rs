use super::*;

use crate::deepseek_v4_vl::{Config as DeepSeekV4VlConfig, DeepSeekV4VlModel};
use crate::prompts::{self, DeepSeekV4Efforts};

/// `MultimodalLoader` for DeepSeek-V4 with its vision tower (`vision_n_layers > 0`).
pub struct DeepSeekV4VlLoader;

pub struct DeepSeekV4VlPrefixer {
    placeholder: &'static str,
}

impl MultimodalPromptPrefixer for DeepSeekV4VlPrefixer {
    // the model's encoder joins the blocks of a user message, images among them, with a blank line
    fn prefix_image(&self, image_indexes: Vec<usize>, prompt: &str) -> String {
        if prompt.matches(self.placeholder).count() == image_indexes.len() {
            return prompt.to_string();
        }
        let mut blocks = vec![self.placeholder; image_indexes.len()];
        blocks.extend((!prompt.is_empty()).then_some(prompt));
        blocks.join("\n\n")
    }

    fn placed_image(&self) -> Option<&'static str> {
        Some(self.placeholder)
    }
}

fn parse(config: &str) -> Result<DeepSeekV4VlConfig> {
    DeepSeekV4VlConfig::parse(config)
}

impl MultimodalModelLoader for DeepSeekV4VlLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(DeepSeekV4VlModel::new(
            &parse(config)?,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(parse(config)?))
    }

    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }

    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        true
    }

    fn supports_encoder_cache(&self, _config: &str) -> bool {
        true
    }

    fn modalities(&self, _config: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![SupportedModality::Text, SupportedModality::Vision],
            output: vec![SupportedModality::Text],
        })
    }

    fn prefixer(&self, config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        let config = parse(config).expect("the config of a model that is loaded");
        Arc::new(DeepSeekV4VlPrefixer {
            placeholder: config.image_placeholder(),
        })
    }

    fn default_chat_template(&self, _config: &str) -> Option<String> {
        // the one release with a vision tower is of the later form
        Some(prompts::deepseek_v4(DeepSeekV4Efforts::LowHighMax))
    }
    fn encoder_chat_template(&self, _config: &str, source: &str) -> Option<String> {
        prompts::deepseek_v4_for(source)
    }
}

impl IsqModelLoader for DeepSeekV4VlLoader {
    fn promoted_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        DeepSeekV4Loader.promoted_isq_predicates(config)
    }

    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        DeepSeekV4Loader.isq_layer_regexes(config)
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        DeepSeekV4Loader.immediate_isq_predicates(config)
    }

    fn isq_layer_regexes_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        DeepSeekV4Loader.isq_layer_regexes_moqe(config)
    }

    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        DeepSeekV4Loader.immediate_isq_predicates_moqe(config)
    }
}

impl DeviceMappedModelLoader for DeepSeekV4VlLoader {
    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        _params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let v = parse(config)?.vision;
        let max_patches =
            v.vision_max_n_token * v.vision_downsample_ratio * v.vision_downsample_ratio;
        Ok(max_patches * (v.vision_inter_dim + 4 * v.vision_dim))
    }

    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let v = parse(config)?.vision;
        let text = DeepSeekV4Loader.non_mapped_size_in_bytes(
            config,
            dtype,
            weight_pack_factor,
            quantization,
            matformer_config,
        )?;
        let patch_elems = v.patch_features() * v.vision_dim;
        let per_block = 4 * v.vision_dim * v.vision_dim + 3 * v.vision_dim * v.vision_inter_dim;
        let aligner = v.aligner_in_dim() * v.hidden_size + v.hidden_size * v.hidden_size;
        let sentinels = 4 * v.hidden_size;
        let tower = (patch_elems + v.vision_n_layers * per_block + aligner + sentinels)
            * dtype.size_in_bytes();
        Ok(text + tower)
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        DeepSeekV4Loader.layer_sizes_in_bytes(config, dtype, weight_pack_factor, matformer_config)
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        DeepSeekV4Loader.num_layers(config)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        DeepSeekV4Loader.model_config(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_image_is_a_block_before_the_text() {
        const IMAGE_PLACEHOLDER: &str = "<image>";
        let prefixer = DeepSeekV4VlPrefixer {
            placeholder: IMAGE_PLACEHOLDER,
        };
        let prefix = |images, prompt| prefixer.prefix_image(images, prompt);
        assert_eq!(
            prefix(vec![0, 1], "Compare them."),
            format!("{IMAGE_PLACEHOLDER}\n\n{IMAGE_PLACEHOLDER}\n\nCompare them.")
        );
        assert_eq!(prefix(vec![0], ""), IMAGE_PLACEHOLDER);
        let placed = format!("Compare {IMAGE_PLACEHOLDER} with the last.");
        assert_eq!(prefix(vec![0], &placed), placed);
    }
}
