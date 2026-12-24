use image::DynamicImage;
use inference_vision::PilFilter;

use crate::media_inputs::{
    image_prompt::{
        ImageGrid, ImagePrompt, PixelDefaults, PreparedImage, PromptPositions, PromptToken,
        rgb_pixels, unusable_image,
    },
    preprocessor_config::PreProcessorConfig,
};
use crate::vision::image_text::token_runs;

use super::{CogVlmConfig, MODEL};

const PIXELS: PixelDefaults = PixelDefaults {
    mean: [0.48145466, 0.4578275, 0.40821073],
    std: [0.26862954, 0.26130258, 0.27577711],
    filter: PilFilter::Bicubic,
};

// the two edges and the cells between them
const IMAGE_POSITIONS: u32 = 3;

pub struct CogVlmImagePrompt {
    image_token: u32,
    image_size: usize,
    grid: (usize, usize),
}

impl CogVlmImagePrompt {
    pub fn new(cfg: &CogVlmConfig) -> Self {
        Self {
            image_token: cfg.pad_token_id,
            image_size: cfg.vision_config.image_size,
            grid: cfg.image_grid(),
        }
    }

    fn tokens(&self) -> usize {
        self.grid.0 * self.grid.1 + 2
    }
}

impl ImagePrompt for CogVlmImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        PromptToken::Id(self.image_token)
    }

    // an image's cells share a position between those of its two edges; the vision weights take all but the last edge
    #[allow(clippy::cast_possible_truncation)]
    fn positions(&self, ids: &[u32], _grids: &[ImageGrid]) -> Option<PromptPositions> {
        let mut count = (0..ids.len() as u32).collect::<Vec<_>>();
        let mut vision = vec![0; ids.len()];
        let mut shared = 0;
        let mut at = 0;
        let tokens = self.tokens();
        // a shorter run is the token itself, written in the text
        for run in token_runs(ids, self.image_token)
            .into_iter()
            .filter(|run| run.len() == tokens)
        {
            count[at..=run.start]
                .iter_mut()
                .for_each(|position| *position -= shared);
            let first = count[run.start] + 1;
            count[run.start + 1..run.end - 1].fill(first);
            vision[run.start..run.end - 1].fill(1);
            shared += run.len() as u32 - IMAGE_POSITIONS;
            at = run.end - 1;
        }
        count[at..]
            .iter_mut()
            .for_each(|position| *position -= shared);
        Some(PromptPositions {
            planes: vec![count, vision],
            next: ids.len() - shared as usize,
        })
    }

    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        if image.width() == 0 || image.height() == 0 {
            return Err(unusable_image(MODEL, image));
        }
        let size = (self.image_size, self.image_size);
        Ok(PreparedImage {
            pixels: rgb_pixels(image, size, config, &PIXELS)?,
            grid: self.grid.into(),
            tokens: vec![self.placeholder(); self.tokens()],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{CogVlmImagePrompt, ImagePrompt, PromptPositions};

    #[test]
    fn an_image_takes_three_positions() {
        let prompt = CogVlmImagePrompt {
            image_token: 9,
            image_size: 28,
            grid: (2, 2),
        };
        for (ids, want, experts, end) in [
            (vec![1, 9, 3], vec![0, 1, 2], vec![0; 3], 3),
            (
                vec![1, 9, 9, 9, 9, 9, 9, 2, 3],
                vec![0, 1, 2, 2, 2, 2, 3, 4, 5],
                vec![0, 1, 1, 1, 1, 1, 0, 0, 0],
                6,
            ),
        ] {
            let PromptPositions { planes, next } =
                prompt.positions(&ids, &[]).expect("every prompt has some");
            assert_eq!(planes, [want, experts]);
            assert_eq!(next, end);
        }
    }
}
