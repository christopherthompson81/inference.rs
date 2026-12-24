use image::DynamicImage;
use inference_vision::PilFilter;

use crate::media_inputs::{
    image_prompt::{
        ImagePrompt, PixelDefaults, PreparedImage, PromptToken, rgb_pixels, unusable_image,
    },
    preprocessor_config::PreProcessorConfig,
    vision_common::{OPENAI_CLIP_MEAN, OPENAI_CLIP_STD},
};
use crate::vision::mistral3::pixtral_resized_dimensions;

use super::{LightOnOcrConfig, MODEL};

const LONGEST_EDGE: &str = "longest_edge";
const PIXELS: PixelDefaults = PixelDefaults {
    mean: OPENAI_CLIP_MEAN,
    std: OPENAI_CLIP_STD,
    filter: PilFilter::Bicubic,
};

pub struct LightOnOcrImagePrompt {
    image_token: u32,
    patch_size: usize,
    merge_size: usize,
    image_size: usize,
}

impl LightOnOcrImagePrompt {
    pub fn new(cfg: &LightOnOcrConfig) -> Self {
        Self {
            image_token: cfg.image_token_id,
            patch_size: cfg.vision_config.patch_size,
            merge_size: cfg.spatial_merge_size,
            image_size: cfg.vision_config.image_size,
        }
    }
}

impl ImagePrompt for LightOnOcrImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        PromptToken::Id(self.image_token)
    }

    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        let longest = config
            .size
            .as_ref()
            .and_then(|size| size.get(LONGEST_EDGE))
            .map_or(self.image_size, |&edge| edge as usize);
        let (height, width) = pixtral_resized_dimensions(
            (image.height() as usize, image.width() as usize),
            (longest, longest),
            self.patch_size,
        )?;
        let grid = (height / self.patch_size, width / self.patch_size);
        // sides are whole patches, and an odd one's last patch is left out of the merge
        let tokens = (grid.0 / self.merge_size) * (grid.1 / self.merge_size);
        if tokens == 0 {
            return Err(unusable_image(MODEL, image));
        }
        Ok(PreparedImage {
            pixels: rgb_pixels(image, (height, width), config, &PIXELS)?,
            grid: grid.into(),
            tokens: vec![self.placeholder(); tokens],
        })
    }
}
