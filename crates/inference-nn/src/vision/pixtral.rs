//! Pixtral's tower and Mistral 3's projector as the image half of a vision-language model.

use image::DynamicImage;
use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Result, Tensor};
use inference_vision::PilFilter;

use super::{
    image_text::ImageTower,
    mistral3::{
        Mistral3Projector, Mistral3ProjectorConfig, Mistral3VisionConfig, Mistral3VisionModel,
        pixtral_resized_dimensions,
    },
};
use crate::{
    media_inputs::{
        image_prompt::{
            ImagePrompt, PixelDefaults, PreparedImage, PromptImage, PromptToken, rgb_pixels,
            unusable_image,
        },
        preprocessor_config::PreProcessorConfig,
        vision_common::{OPENAI_CLIP_MEAN, OPENAI_CLIP_STD},
    },
    model::NormalLoadingMetadata,
    utils::unvarbuilder::UnVarBuilder,
};

const LONGEST_EDGE: &str = "longest_edge";
const PIXELS: PixelDefaults = PixelDefaults {
    mean: OPENAI_CLIP_MEAN,
    std: OPENAI_CLIP_STD,
    filter: PilFilter::Bicubic,
};

/// The checkpoint's prefixes of the tower and the projector.
#[derive(Clone, Copy)]
pub struct PixtralNames {
    pub tower: &'static str,
    pub projector: &'static str,
}

pub struct PixtralTower {
    names: PixtralNames,
    encoder: Mistral3VisionModel,
    projector: Mistral3Projector,
    dtype: DType,
}

impl PixtralTower {
    pub fn load(
        names: PixtralNames,
        vision: &Mistral3VisionConfig,
        projector: &Mistral3ProjectorConfig,
        vb: &ShardedVarBuilder,
        normal_loading_metadata: &NormalLoadingMetadata,
    ) -> Result<Self> {
        let vb = vb
            .clone()
            .without_lora_registry()
            .set_device(normal_loading_metadata.real_device.clone());
        Ok(Self {
            names,
            encoder: Mistral3VisionModel::new(vision, vb.pp(names.tower), normal_loading_metadata)?,
            projector: Mistral3Projector::new(projector, vb.pp(names.projector))?,
            dtype: vb.dtype(),
        })
    }
}

impl ImageTower for PixtralTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let (_, height, width) = image.pixels.dims3()?;
        let pixels = image
            .pixels
            .unsqueeze(0)?
            .to_device(self.encoder.device())?
            .to_dtype(self.dtype)?;
        let features = self.encoder.forward_image(&pixels)?.squeeze(0)?;
        let size = |side| u32::try_from(side).map_err(inference_tensor::Error::wrap);
        self.projector
            .forward(&features, vec![(size(height)?, size(width)?)])
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp(self.names.tower)
            .extend(self.encoder.residual_tensors());
        uvb.pp(self.names.projector)
            .extend(self.projector.residual_tensors());
        uvb.to_safetensors()
    }
}

/// The tokens that close a row of an image's tokens and the image itself.
#[derive(Clone, Copy)]
pub struct RowTokens {
    pub row: &'static str,
    pub image: &'static str,
}

pub struct PixtralImagePrompt {
    pub model: &'static str,
    pub image_token: u32,
    pub patch_size: usize,
    pub merge_size: usize,
    /// The longest side, where the processor's config has none.
    pub image_size: usize,
    /// Whether sides are resized to whole merged patches; else an odd last patch is left out of the merge.
    pub whole_merges: bool,
    pub rows: Option<RowTokens>,
}

impl ImagePrompt for PixtralImagePrompt {
    fn model(&self) -> &'static str {
        self.model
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
        let merged = self.patch_size * self.merge_size;
        let (height, width) = pixtral_resized_dimensions(
            (image.height() as usize, image.width() as usize),
            (longest, longest),
            if self.whole_merges {
                merged
            } else {
                self.patch_size
            },
        )?;
        let (rows, columns) = (height / merged, width / merged);
        if rows * columns == 0 {
            return Err(unusable_image(self.model, image));
        }
        let mut tokens = Vec::with_capacity(rows * (columns + 1));
        for _ in 0..rows {
            tokens.extend(vec![self.placeholder(); columns]);
            tokens.extend(self.rows.map(|rows| PromptToken::Text(rows.row)));
        }
        if let Some(rows) = self.rows {
            tokens.pop();
            tokens.push(PromptToken::Text(rows.image));
        }
        Ok(PreparedImage {
            pixels: rgb_pixels(image, (height, width), config, &PIXELS)?,
            grid: (height / self.patch_size, width / self.patch_size).into(),
            tokens,
        })
    }
}
