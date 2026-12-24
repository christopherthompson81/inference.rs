use inference_quant::ShardedVarBuilder;
use inference_tensor::{Result, Tensor};

use super::EmbeddingGemma2Config;
use crate::gemma4::{
    audio::AudioModel, multimodal_embedding::Gemma4MultimodalEmbedder, vision::VisionTower,
};

/// Gemma 4's towers and their projections into the encoder's embeddings. Text embedding requests do not load them.
pub struct EmbeddingGemma2Media {
    vision: Option<(VisionTower, Gemma4MultimodalEmbedder)>,
    audio: Option<(AudioModel, Gemma4MultimodalEmbedder)>,
}

impl EmbeddingGemma2Media {
    pub fn new(cfg: &EmbeddingGemma2Config, vb: &ShardedVarBuilder) -> Result<Self> {
        let hidden = cfg.text_config.hidden_size;
        let embedder = |width: usize, eps: f64, name: &str| {
            Gemma4MultimodalEmbedder::new(width, hidden, eps, vb.pp(name))
        };
        Ok(Self {
            vision: cfg
                .vision_config
                .as_ref()
                .map(|vision| -> Result<_> {
                    Ok((
                        VisionTower::new(vision, vb.pp("vision_tower"))?,
                        embedder(vision.hidden_size, vision.rms_norm_eps, "embed_vision")?,
                    ))
                })
                .transpose()?,
            audio: cfg
                .audio_config
                .as_ref()
                .map(|audio| -> Result<_> {
                    let width = audio.output_proj_dims.unwrap_or(audio.hidden_size);
                    Ok((
                        AudioModel::new(audio, vb.pp("audio_tower"))?,
                        embedder(width, audio.rms_norm_eps, "embed_audio")?,
                    ))
                })
                .transpose()?,
        })
    }

    /// The images' soft tokens `[1, tokens, hidden]`, one image after the other.
    pub fn embed_images(&self, pixel_values: &[Tensor]) -> Result<Tensor> {
        let Some((tower, embedder)) = &self.vision else {
            inference_tensor::bail!("this EmbeddingGemma 2 checkpoint has no vision tower")
        };
        embedder.forward(&tower.forward(pixel_values)?)
    }

    /// The clips' soft tokens `[batch, tokens, hidden]` and the mask of those past each clip's end.
    pub fn embed_audio(&self, mel: &Tensor, mel_mask: &Tensor) -> Result<(Tensor, Tensor)> {
        let Some((tower, embedder)) = &self.audio else {
            inference_tensor::bail!("this EmbeddingGemma 2 checkpoint has no audio tower")
        };
        let (states, mask) = tower.forward(mel, mel_mask)?;
        Ok((embedder.forward(&states)?, mask))
    }
}
