//! Qwen2.5-Omni's Whisper-style audio encoder: two conv1d layers, fixed sinusoidal positions, windowed
//! bidirectional transformer layers, stride-2 average pooling, final LayerNorm, and linear projection.

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Conv1d, Conv1dConfig, LayerNorm, Linear, Module};
use inference_tensor::{D, Device, Result, Tensor};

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

/// Tokens emitted by Qwen2.5-Omni's audio tower for `mel_frames` input frames.
pub fn audio_token_count(mel_frames: usize) -> usize {
    if mel_frames == 0 {
        return 0;
    }
    let after_conv2 = (mel_frames - 1) / CONV_STRIDE + 1;
    (after_conv2 - 1) / POOL + 1
}

pub struct AudioEncoder {
    conv1: Conv1d,
    conv2: Conv1d,
    layers: Vec<WhisperEncoderLayer>,
    ln_post: LayerNorm,
    proj: Linear,
    activation: Activation,
    d_model: usize,
    n_window: usize,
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
            d_model: cfg.d_model,
            n_window: cfg.n_window,
        })
    }

    /// `(n_mels, frames)` log-mel to `(audio_token_count(frames), output_dim)` embeddings.
    pub fn forward(&self, mel: &Tensor, device: &Device) -> Result<Tensor> {
        let dtype = self.proj.weight().dtype();
        let xs = mel.unsqueeze(0)?.to_dtype(dtype)?;
        let xs = self.activation.forward(&self.conv1.forward(&xs)?)?;
        let xs = self.activation.forward(&self.conv2.forward(&xs)?)?;
        let xs = xs.transpose(1, 2)?;
        let seq_len = xs.dim(1)?;
        let positions = Tensor::from_vec(
            sinusoid_positions(seq_len, self.d_model),
            (1, seq_len, self.d_model),
            device,
        )?
        .to_dtype(dtype)?;
        let xs = xs.broadcast_add(&positions)?;

        // Windowed bidirectional attention over `n_window` encoder frames per window.
        let window = self.n_window.max(1);
        let full = seq_len / window;
        let mut windows = Vec::with_capacity(2);
        if full > 0 {
            windows.push(
                xs.narrow(1, 0, full * window)?
                    .reshape((full, window, self.d_model))?,
            );
        }
        if seq_len % window != 0 {
            windows.push(xs.narrow(1, full * window, seq_len % window)?);
        }
        let encoded = windows
            .into_iter()
            .map(|mut w| {
                for layer in &self.layers {
                    w = layer.forward(&w)?;
                }
                w.flatten_to(1)
            })
            .collect::<Result<Vec<_>>>()?;
        let xs = Tensor::cat(&encoded, 0)?;
        // Stride-2 average pool over time; repeat the final frame if length is odd so count matches `audio_token_count`.
        let xs = if xs.dim(0)? % POOL != 0 {
            let last = xs.narrow(0, xs.dim(0)? - 1, 1)?;
            Tensor::cat(&[&xs, &last], 0)?
        } else {
            xs
        };
        let pooled_len = xs.dim(0)? / POOL;
        let xs = xs
            .reshape((pooled_len, POOL, self.d_model))?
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
