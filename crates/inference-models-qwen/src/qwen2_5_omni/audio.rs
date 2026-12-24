//! Qwen2.5-Omni's Whisper-style audio encoder: two conv1d layers, fixed sinusoidal positions and bidirectional
//! transformer layers over each chunk of the clip, then stride-2 average pooling, LayerNorm and a projection.

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Conv1d, Conv1dConfig, LayerNorm, Linear, Module};
use inference_tensor::{D, Result, Tensor};

use crate::audio::whisper::{
    WhisperEncoderLayer, WhisperLayerConfig, WhisperLayerNames, sinusoid_positions,
};
use crate::layers::{Activation, conv1d, layer_norm, linear_b};
use crate::utils::unvarbuilder::UnVarBuilder;

use super::config::AudioConfig;

const CONV_KERNEL: usize = 3;
const CONV_STRIDE: usize = 2;
const POOL: usize = 2;
const LAYER_NORM_EPS: f64 = 1e-5;

/// Tokens the audio tower makes of `mel_frames` input frames: an odd last convolution output is dropped.
pub fn audio_token_count(mel_frames: usize) -> usize {
    mel_frames.div_ceil(CONV_STRIDE) / POOL
}

pub struct AudioEncoder {
    conv1: Conv1d,
    conv2: Conv1d,
    layers: Vec<WhisperEncoderLayer>,
    ln_post: LayerNorm,
    proj: Linear,
    activation: Activation,
    positions: Tensor,
    chunk: usize,
}

impl AudioEncoder {
    pub fn new(cfg: &AudioConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let conv_cfg = |stride| Conv1dConfig {
            padding: 1,
            stride,
            ..Default::default()
        };
        let layer_cfg = WhisperLayerConfig {
            d_model: cfg.d_model,
            num_heads: cfg.encoder_attention_heads,
            ffn_dim: cfg.encoder_ffn_dim,
            activation: cfg.activation_function,
            layer_norm_eps: LAYER_NORM_EPS,
            k_bias: false,
            names: WhisperLayerNames::Whisper,
        };
        let layers = (0..cfg.encoder_layers)
            .map(|i| WhisperEncoderLayer::new(&layer_cfg, vb.pp("layers").pp(i)))
            .collect::<Result<Vec<_>>>()?;
        let chunk = CONV_STRIDE * cfg.n_window;
        let positions = Tensor::from_vec(
            sinusoid_positions(cfg.n_window, cfg.d_model),
            (cfg.n_window, cfg.d_model),
            vb.device(),
        )?
        .to_dtype(vb.dtype())?;
        Ok(Self {
            conv1: conv1d(
                cfg.num_mel_bins,
                cfg.d_model,
                CONV_KERNEL,
                conv_cfg(1),
                vb.pp("conv1"),
            )?,
            conv2: conv1d(
                cfg.d_model,
                cfg.d_model,
                CONV_KERNEL,
                conv_cfg(CONV_STRIDE),
                vb.pp("conv2"),
            )?,
            layers,
            ln_post: layer_norm(cfg.d_model, LAYER_NORM_EPS, vb.pp("ln_post"))?,
            proj: linear_b(cfg.d_model, cfg.output_dim, true, vb.pp("proj"))?,
            activation: cfg.activation_function,
            positions,
            chunk,
        })
    }

    // the convolutions, positions and attention all restart at each chunk
    fn encode_chunk(&self, mel: &Tensor) -> Result<Tensor> {
        let xs = self.activation.forward(&self.conv1.forward(mel)?)?;
        let xs = self.activation.forward(&self.conv2.forward(&xs)?)?;
        let xs = xs.transpose(1, 2)?;
        let positions = self.positions.narrow(0, 0, xs.dim(1)?)?;
        let mut xs = xs.broadcast_add(&positions)?;
        for layer in &self.layers {
            xs = layer.forward(&xs)?;
        }
        xs.flatten_to(1)
    }

    /// `(n_mels, frames)` log-mel to `(audio_token_count(frames), output_dim)` embeddings.
    pub fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let mel = mel.to_dtype(self.positions.dtype())?;
        let (n_mels, frames) = mel.dims2()?;
        let (full, rest) = (frames / self.chunk, frames % self.chunk);
        let mut encoded = Vec::with_capacity(2);
        if full > 0 {
            let chunks = mel
                .narrow(1, 0, full * self.chunk)?
                .reshape((n_mels, full, self.chunk))?
                .transpose(0, 1)?
                .contiguous()?;
            encoded.push(self.encode_chunk(&chunks)?);
        }
        if rest > 0 {
            let last = mel.narrow(1, full * self.chunk, rest)?;
            encoded.push(self.encode_chunk(&last.unsqueeze(0)?.contiguous()?)?);
        }
        let xs = Tensor::cat(&encoded, 0)?;
        let tokens = xs.dim(0)? / POOL;
        let xs = xs
            .narrow(0, 0, tokens * POOL)?
            .reshape((tokens, POOL, ()))?
            .mean(D::Minus2)?;
        self.proj.forward(&self.ln_post.forward(&xs)?)
    }

    pub fn residual_tensors(&self, uvb: &UnVarBuilder) {
        uvb.pp("conv1").add(&self.conv1);
        uvb.pp("conv2").add(&self.conv2);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(&uvb.pp("layers").pp(i));
        }
        uvb.pp("ln_post").add(&self.ln_post);
        uvb.pp("proj").add(&self.proj);
    }
}

#[cfg(test)]
mod tests {
    use super::audio_token_count;

    // transformers' ((frames - 1) // 2 + 1 - 2) // 2 + 1
    #[test]
    fn an_odd_last_convolution_output_makes_no_token() {
        for (frames, tokens) in [
            (3, 1),
            (5, 1),
            (7, 2),
            (197, 49),
            (200, 50),
            (201, 50),
            (3000, 750),
        ] {
            assert_eq!(audio_token_count(frames), tokens, "{frames} frames");
        }
    }
}
