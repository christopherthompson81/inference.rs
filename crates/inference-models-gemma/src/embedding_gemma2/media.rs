use inference_quant::ShardedVarBuilder;
use inference_tensor::{Result, Tensor};

use super::EmbeddingGemma2Config;
use crate::embedding::media::MediaInput;
use crate::gemma4::{
    AUDIO_TOWER_DTYPE, audio::AudioModel, multimodal_embedding::Gemma4MultimodalEmbedder,
    vision::VisionTower, vision_tower_dtype,
};
use crate::utils::unvarbuilder::UnVarBuilder;

const VISION_TOWER: &str = "vision_tower";
const EMBED_VISION: &str = "embed_vision";
const AUDIO_TOWER: &str = "audio_tower";
const EMBED_AUDIO: &str = "embed_audio";

/// Gemma 4's towers and their projections into the encoder's embeddings.
pub struct EmbeddingGemma2Media {
    vision: Option<(VisionTower, Gemma4MultimodalEmbedder)>,
    audio: Option<(AudioModel, Gemma4MultimodalEmbedder)>,
}

impl EmbeddingGemma2Media {
    pub fn new(cfg: &EmbeddingGemma2Config, vb: ShardedVarBuilder) -> Result<Self> {
        let hidden = cfg.text_config.hidden_size;
        let vision = match &cfg.vision_config {
            Some(vision) => {
                let vb = vb.clone().set_dtype(vision_tower_dtype(vb.dtype()));
                let (width, eps) = (vision.hidden_size, vision.rms_norm_eps);
                Some((
                    VisionTower::new(vision, vb.pp(VISION_TOWER))?,
                    Gemma4MultimodalEmbedder::new(width, hidden, eps, vb.pp(EMBED_VISION))?,
                ))
            }
            None => None,
        };
        let audio = match &cfg.audio_config {
            Some(audio) => {
                let vb = vb.set_dtype(AUDIO_TOWER_DTYPE);
                let width = audio.output_proj_dims.unwrap_or(audio.hidden_size);
                let eps = audio.rms_norm_eps;
                Some((
                    AudioModel::new(audio, vb.pp(AUDIO_TOWER))?,
                    Gemma4MultimodalEmbedder::new(width, hidden, eps, vb.pp(EMBED_AUDIO))?,
                ))
            }
            None => None,
        };
        Ok(Self { vision, audio })
    }

    /// The first `tokens` features `[1, tokens, hidden]` of an image or a clip, those after a clip's end being padding.
    pub fn embed(&self, input: &MediaInput, tokens: usize) -> Result<Tensor> {
        let features = match input {
            MediaInput::Image(pixels) => {
                let Some((tower, embedder)) = &self.vision else {
                    inference_tensor::bail!("this EmbeddingGemma 2 checkpoint has no vision tower")
                };
                let weight = &embedder.embedding_projection;
                let (dtype, device) = weight.dtype_and_device();
                let pixels = pixels.to_device(&device)?.to_dtype(dtype)?;
                embedder.forward(&tower.forward(&[pixels])?)?
            }
            MediaInput::Audio { mel, padding } => {
                let Some((tower, embedder)) = &self.audio else {
                    inference_tensor::bail!("this EmbeddingGemma 2 checkpoint has no audio tower")
                };
                let (_, device) = embedder.embedding_projection.dtype_and_device();
                let (states, _) =
                    tower.forward(&mel.to_device(&device)?, &padding.to_device(&device)?)?;
                embedder.forward(&states)?
            }
        };
        features.narrow(1, 0, tokens)
    }

    pub fn add_tensors(&self, uvb: &UnVarBuilder) {
        if let Some((tower, embedder)) = &self.vision {
            uvb.pp(VISION_TOWER).extend(tower.residual_tensors());
            uvb.pp(EMBED_VISION).extend(embedder.residual_tensors());
        }
        if let Some((tower, embedder)) = &self.audio {
            uvb.pp(AUDIO_TOWER).extend(tower.residual_tensors());
            uvb.pp(EMBED_AUDIO).extend(embedder.residual_tensors());
        }
    }
}
