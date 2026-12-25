#![allow(clippy::cast_possible_truncation)]

use anyhow::Result;
use image::{DynamicImage, GenericImageView};
use inference_audio::AudioInput;
use inference_tensor::{DType, Device, Tensor};
use inference_vision::pil_resize_rgb_bicubic;

use super::EmbeddingGemma2Config;
use crate::embedding::media::{EmbeddingMediaProcessor, MediaInput, PreparedMedia};
use crate::gemma4::audio_processing::AudioProcessor;
use crate::gemma4::config::Gemma4VisionConfig;
use crate::gemma4::inputs_processor::{audio_soft_tokens, resize_dims};
use crate::media_inputs::preprocessor_config::PreProcessorConfig;

/// The published processor: Gemma 4's image resize and mel spectrogram, with no cap on a clip's tokens but its 30 s.
pub struct EmbeddingGemma2Processor {
    config: EmbeddingGemma2Config,
    image_tokens: usize,
    audio: AudioProcessor,
}

impl EmbeddingGemma2Processor {
    pub fn new(config: EmbeddingGemma2Config, settings: &PreProcessorConfig) -> Result<Self> {
        let image_tokens = (config.vision_config.as_ref())
            .map_or(Ok(0), |vision| vision.image_soft_tokens(settings))?;
        Ok(Self {
            config,
            image_tokens,
            // its settings are the extractor's defaults
            audio: AudioProcessor::new(&PreProcessorConfig::default()),
        })
    }

    fn vision(&self) -> Result<&Gemma4VisionConfig> {
        let vision = self.config.vision_config.as_ref();
        vision.ok_or_else(|| anyhow::anyhow!("the model has no vision tower"))
    }
}

impl EmbeddingMediaProcessor for EmbeddingGemma2Processor {
    fn reads_images(&self) -> bool {
        self.config.vision_config.is_some()
    }

    fn reads_audio(&self) -> bool {
        self.config.audio_config.is_some()
    }

    fn image(&self, image: &DynamicImage) -> Result<PreparedMedia> {
        let vision = self.vision()?;
        let (patch, pool) = (vision.patch_size, vision.pooling_kernel_size);
        let (width, height) = image.dimensions();
        let max_patches = self.image_tokens * pool * pool;
        let size = (height as usize, width as usize);
        let (height, width) = resize_dims(size, patch, pool, max_patches)?;
        // as PIL's `convert("RGB")`, which drops the alpha channel rather than blending it
        let pixels = pil_resize_rgb_bicubic(&image.to_rgb8(), width, height).into_raw();
        let pixels = Tensor::from_vec(pixels, (1, height, width, 3), &Device::Cpu)?
            .permute((0, 3, 1, 2))?
            .to_dtype(DType::F32)?;
        Ok(PreparedMedia {
            open: self.config.boi_token_id,
            soft: self.config.image_token_id,
            close: self.config.eoi_token_id,
            tokens: (height / (patch * pool)) * (width / (patch * pool)),
            input: MediaInput::Image((pixels / 255.)?),
        })
    }

    fn audio(&self, audio: &AudioInput) -> Result<PreparedMedia> {
        let clip = std::slice::from_ref(audio);
        let (mel, padding, frames) = self.audio.process_audios(clip, &Device::Cpu)?;
        let tokens = audio_soft_tokens(frames[0]);
        anyhow::ensure!(tokens > 0, "the audio is too short to embed");
        Ok(PreparedMedia {
            open: self.config.boa_token_id,
            soft: self.config.audio_token_id,
            close: self.config.eoa_token_index,
            tokens,
            input: MediaInput::Audio { mel, padding },
        })
    }
}
