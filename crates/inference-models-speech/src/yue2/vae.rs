//! The decoder that speaks latents as 48 kHz stereo.

use std::path::Path;

use inference_tensor::nn::{Module, VarBuilder};
use inference_tensor::{DType, Device, Tensor};

use super::config::VaeConfig;
use super::{CONFIG, WEIGHTS};
use crate::Watch;
use crate::dac::{Decoder, DecoderShape, Layout};

// latents decoded at once
const TILE: usize = 256;

pub struct AudioVae {
    decoder: Decoder,
    cfg: VaeConfig,
}

impl AudioVae {
    pub fn load(dir: &Path, device: &Device) -> anyhow::Result<Self> {
        let cfg = VaeConfig::from_json(&std::fs::read_to_string(dir.join(CONFIG))?)?;
        // SAFETY: the weights are read-only for the model's life; a file changed underneath it is undefined
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[dir.join(WEIGHTS)], DType::F32, device)?
        };
        let shape = &cfg.decoder_config;
        let rates = shape.strides.iter().rev().copied().collect::<Vec<_>>();
        let shape = DecoderShape {
            in_c: shape.latent_dim,
            out_c: shape.out_channels,
            channels: shape.channels << (rates.len() - 1),
            rates: &rates,
            layout: Layout::Oobleck,
            whole_odd_strides: false,
        };
        let decoder = Decoder::new(&shape, vb.pp("decoder").pp("layers"))?;
        Ok(Self { decoder, cfg })
    }

    pub fn sample_rate(&self) -> usize {
        self.cfg.sample_rate
    }

    pub fn out_channels(&self) -> usize {
        self.cfg.decoder_config.out_channels
    }

    /// The samples of each channel that `frames` latents come out as: an odd stride leaves one out.
    fn samples(&self, frames: usize) -> usize {
        let strides = self.cfg.decoder_config.strides.iter().rev();
        strides.fold(frames, |len, stride| len * stride - stride % 2)
    }

    /// The samples of `latents` `(1, frames, latent)`, each channel's in turn, decoded `tile` frames at once.
    fn tiled(&self, latents: &Tensor, tile: usize, watch: &Watch) -> anyhow::Result<Vec<f32>> {
        let latents = latents
            .to_dtype(DType::F32)?
            .transpose(1, 2)?
            .contiguous()?;
        let frames = latents.dim(2)?;
        let (halo, hop) = (self.cfg.decode_halo_frames, self.cfg.downsampling_ratio);
        let total = self.samples(frames);
        let mut samples = Vec::with_capacity(total * self.out_channels());
        for start in (0..frames).step_by(tile) {
            watch.go_on()?;
            let end = (start + tile).min(frames);
            let (left, right) = (start.saturating_sub(halo), (end + halo).min(frames));
            let around = latents.narrow(2, left, right - left)?.contiguous()?;
            let spoken = self.decoder.forward(&around)?;
            let len = (end * hop).min(total) - start * hop;
            let spoken = spoken.narrow(2, (start - left) * hop, len)?;
            samples.extend(spoken.transpose(1, 2)?.flatten_all()?.to_vec1::<f32>()?);
            watch.rendered();
        }
        Ok(samples)
    }

    /// The steps `decode` takes for so many latents.
    pub(super) fn steps(frames: usize) -> usize {
        frames.div_ceil(TILE)
    }

    pub fn decode(&self, latents: &Tensor, watch: &Watch) -> anyhow::Result<Vec<f32>> {
        self.tiled(latents, TILE, watch)
    }
}
