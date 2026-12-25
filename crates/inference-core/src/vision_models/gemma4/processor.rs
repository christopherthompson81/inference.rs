use anyhow::Result;
use inference_models_gemma::diffusion_gemma::config::DiffusionGemmaConfig;
use inference_models_gemma::gemma4::config::{
    Gemma4BidirectionalAttention, Gemma4Config, Gemma4VisionConfig, max_soft_tokens,
};
use inference_models_gemma::gemma4::inputs_processor::{
    AUDIO_TOKEN, BOA_TOKEN, BOI_TOKEN, EOA_TOKEN, EOI_TOKEN, Gemma4ImageProcessor, IMAGE_TOKEN,
    VIDEO_TOKEN,
};
use inference_models_gemma::loaders::{DiffusionGemmaLoader, Gemma4Loader};

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;
use crate::vision_models::preprocessor_config::PreProcessorConfig;
use crate::vision_models::processor_config::ProcessorConfig;

// The patch size a text-only checkpoint reports
const NO_VISION_PATCH_SIZE: usize = 16;
const DEFAULT_AUDIO_SEQ_LEN: usize = 750;
const TEMPLATE_ACTION: MessagesAction = MessagesAction::KeepWithAudioAfterText;
const DEFAULT_VIDEO_MAX_SOFT_TOKENS: usize = 70;
const SPECIAL_TOKENS: &[&str] = &[
    IMAGE_TOKEN,
    BOI_TOKEN,
    EOI_TOKEN,
    AUDIO_TOKEN,
    BOA_TOKEN,
    EOA_TOKEN,
    VIDEO_TOKEN,
];

struct ProcessorSettings<'a> {
    processor_config: Option<ProcessorConfig>,
    preprocessor_config: &'a PreProcessorConfig,
    vision: Option<&'a Gemma4VisionConfig>,
    supports_audio: bool,
    raw_audio_frame_size: Option<usize>,
    is_unified: bool,
    /// Tokens fed per decode step; block-diffusion models set this to the canvas length.
    decode_window: Option<usize>,
    bidirectional_attention: Gemma4BidirectionalAttention,
    vision_attention_on_full_layers: bool,
}

impl ProcessorSettings<'_> {
    fn image_processor(self) -> Result<Gemma4ImageProcessor> {
        let (patch_size, pooling_kernel_size, image_tokens) = match self.vision {
            Some(vision) => (
                vision.patch_size,
                vision.pooling_kernel_size,
                vision.image_soft_tokens(self.preprocessor_config)?,
            ),
            None => (NO_VISION_PATCH_SIZE, 1, 0),
        };
        let pooled = pooling_kernel_size * pooling_kernel_size;
        let video_tokens = (self.preprocessor_config.video.as_deref())
            .map(max_soft_tokens)
            .transpose()?
            .flatten()
            .unwrap_or(DEFAULT_VIDEO_MAX_SOFT_TOKENS);
        Ok(Gemma4ImageProcessor {
            patch_size,
            pooling_kernel_size,
            // the unified model pads images and frames to one length
            default_output_length: image_tokens.max(video_tokens),
            max_patches: image_tokens * pooled,
            audio_seq_length: (self.processor_config)
                .and_then(|config| config.audio_seq_length)
                .unwrap_or(DEFAULT_AUDIO_SEQ_LEN),
            raw_audio_frame_size: self.raw_audio_frame_size,
            video_max_patches: video_tokens * pooled,
            is_unified: self.is_unified,
            supports_images: self.vision.is_some(),
            supports_audio: self.supports_audio,
            decode_window: self.decode_window,
            bidirectional_attention: self.bidirectional_attention,
            vision_attention_on_full_layers: self.vision_attention_on_full_layers,
        })
    }
}

fn gemma4_processor(
    model_config: &str,
    processor_config: Option<ProcessorConfig>,
    preprocessor_config: &PreProcessorConfig,
) -> Result<Gemma4ImageProcessor> {
    let cfg = Gemma4Config::from_json(model_config)?;
    let raw_audio_frame_size = cfg
        .audio_config
        .as_ref()
        .and_then(|audio_cfg| cfg.is_unified().then_some(audio_cfg.input_feat_size()));
    ProcessorSettings {
        processor_config,
        preprocessor_config,
        vision: cfg.vision_config.as_ref(),
        supports_audio: cfg.audio_config.is_some(),
        raw_audio_frame_size,
        is_unified: cfg.is_unified(),
        decode_window: None,
        bidirectional_attention: cfg.text_config.bidirectional_attention(),
        vision_attention_on_full_layers: false,
    }
    .image_processor()
}

fn diffusion_gemma_processor(
    model_config: &str,
    processor_config: Option<ProcessorConfig>,
    preprocessor_config: &PreProcessorConfig,
) -> Result<Gemma4ImageProcessor> {
    let cfg = DiffusionGemmaConfig::from_json(model_config)?;
    ProcessorSettings {
        processor_config,
        preprocessor_config,
        vision: cfg.vision_config.as_ref(),
        supports_audio: false,
        raw_audio_frame_size: None,
        is_unified: false,
        decode_window: Some(cfg.canvas_length),
        bidirectional_attention: cfg.text_config.bidirectional_attention(),
        vision_attention_on_full_layers: true,
    }
    .image_processor()
}

processor_factory!(Gemma4Loader => |model_config, processor_config, preprocessor_config, _| {
    let inputs = gemma4_processor(model_config, processor_config, &preprocessor_config)
        .expect("Failed to read the Gemma 4 configs");
    media_processor(inputs, SPECIAL_TOKENS, TEMPLATE_ACTION)
});

processor_factory!(DiffusionGemmaLoader => |model_config, processor_config, preprocessor_config, _| {
    let inputs = diffusion_gemma_processor(model_config, processor_config, &preprocessor_config)
        .expect("Failed to read the DiffusionGemma configs");
    media_processor(inputs, SPECIAL_TOKENS, TEMPLATE_ACTION)
});

#[cfg(test)]
mod tests {
    use inference_nn::loaders::DeviceMappedModelLoader;
    use serde_json::json;

    use super::*;

    // a processor config as published, with a budget an image and a frame
    fn preprocessor(image: Option<usize>, video: usize) -> PreProcessorConfig {
        let config = json!({
            "image_processor": {"image_processor_type": "Gemma4ImageProcessor", "max_soft_tokens": image},
            "video_processor": {"video_processor_type": "Gemma4VideoProcessor", "max_soft_tokens": video},
        });
        PreProcessorConfig::from_processor_config_json(&config.to_string()).unwrap()
    }

    fn config(vision: serde_json::Value) -> String {
        let mut text = json!({
            "head_dim": 32, "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 64, "intermediate_size": 96,
            "max_position_embeddings": 256, "num_attention_heads": 4, "num_hidden_layers": 2,
            "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "sliding_window": 16, "vocab_size": 128,
        });
        text["layer_types"] = json!(["sliding_attention", "full_attention"]);
        json!({"text_config": text, "vision_config": vision, "canvas_length": 8}).to_string()
    }

    #[test]
    fn defaults_audio_seq_length_to_reference_cap() {
        let config = config(json!({}));
        let processor = gemma4_processor(&config, None, &PreProcessorConfig::default()).unwrap();
        assert_eq!(processor.audio_seq_length, DEFAULT_AUDIO_SEQ_LEN);
    }

    #[test]
    fn a_processor_configs_soft_tokens_go_before_the_models() {
        const POOLED: usize = 9;
        let config = config(json!({"default_output_length": 140}));
        for (image, video, expected) in [
            (Some(1120), 140, 1120),
            (Some(280), 560, 280),
            (None, 70, 140),
        ] {
            let preprocessor = preprocessor(image, video);
            for processor in [gemma4_processor, diffusion_gemma_processor] {
                let processor = processor(&config, None, &preprocessor).unwrap();
                assert_eq!(processor.max_patches, expected * POOLED);
                assert_eq!(processor.video_max_patches, video * POOLED);
                assert_eq!(processor.default_output_length, expected.max(video));
            }
            let longest = Gemma4Loader.longest_image_tokens(&config, &preprocessor, None);
            assert_eq!(longest.unwrap(), Some(expected));
        }
        for refused in [preprocessor(Some(300), 70), preprocessor(None, 300)] {
            let error = gemma4_processor(&config, None, &refused).err().unwrap();
            assert!(error.to_string().contains("got 300"), "{error}");
        }
    }
}
