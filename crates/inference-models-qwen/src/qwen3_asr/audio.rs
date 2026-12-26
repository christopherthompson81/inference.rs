//! The AuT audio encoder of Qwen3-ASR and Qwen3-Omni: per-chunk conv2d downsampling of the log-mel, Whisper encoder
//! layers attending within windows of chunks, and a two-layer projector to the text width. Fish Realtime's layers attend
//! causally instead, over a window that slides on from chunk to chunk.

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module};
use inference_tensor::{Device, Result, Tensor};

use crate::audio::whisper::{
    WhisperCausalState, WhisperEncoderLayer, WhisperLayerConfig, WhisperLayerNames,
    sinusoid_positions,
};
use crate::layers::{Activation, conv2d, layer_norm, linear_b, linear_no_bias};
use crate::utils::unvarbuilder::UnVarBuilder;

use super::config::{AudioAttention, AudioConfig, TowerNames};

const CONV_LAYERS: usize = 3;
const CONV_KERNEL: usize = 3;
const CONV_STRIDE: usize = 2;
const LAYER_NORM_EPS: f64 = 1e-5;

// one stride-2, padding-1 convolution's output length; an empty input stays empty
fn conv_length(length: usize) -> usize {
    if length == 0 {
        0
    } else {
        (length - 1) / CONV_STRIDE + 1
    }
}

fn downsampled(length: usize) -> usize {
    (0..CONV_LAYERS).fold(length, |length, _| conv_length(length))
}

/// The encoder tokens of a clip's `mel_frames`: its full chunks downsample to the same count each, the last to its own.
pub fn audio_token_count(mel_frames: usize, n_window: usize) -> usize {
    let chunk = 2 * n_window;
    mel_frames / chunk * downsampled(chunk) + downsampled(mel_frames % chunk)
}

pub struct AudioEncoder {
    convs: Vec<Conv2d>,
    conv_out: Linear,
    attention: Attention,
    layers: Vec<WhisperEncoderLayer>,
    ln_post: LayerNorm,
    proj1: Linear,
    proj2: Linear,
    activation: Activation,
    chunk: usize,
}

enum Attention {
    // the sinusoids of a chunk's tokens
    Windows { positions: Tensor, chunks: usize },
    Causal { window: usize, theta: f32 },
}

impl AudioEncoder {
    /// `root` at the checkpoint's root: the tower and the projector sit where `names` puts them.
    pub fn new(
        cfg: &AudioConfig,
        root: ShardedVarBuilder,
        names: TowerNames,
        device: &Device,
    ) -> Result<Self> {
        let vb = root.pp(names.tower);
        let [proj1, proj2] = names.projector;
        let conv_cfg = Conv2dConfig {
            padding: 1,
            stride: CONV_STRIDE,
            ..Default::default()
        };
        let channels = cfg.downsample_hidden_size;
        let convs = (1..=CONV_LAYERS)
            .map(|i| {
                let input = if i == 1 { 1 } else { channels };
                conv2d(
                    input,
                    channels,
                    CONV_KERNEL,
                    conv_cfg,
                    vb.pp(format!("conv2d{i}")),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let freq = downsampled(cfg.num_mel_bins);
        let chunk = 2 * cfg.n_window;
        let attention = match cfg.attention {
            AudioAttention::Windows => {
                let tokens = downsampled(chunk);
                let positions = sinusoid_positions(tokens, cfg.d_model);
                Attention::Windows {
                    positions: Tensor::from_vec(positions, (tokens, cfg.d_model), device)?
                        .to_dtype(vb.dtype())?,
                    chunks: cfg.n_window_infer / chunk,
                }
            }
            AudioAttention::Causal { window, theta } => Attention::Causal { window, theta },
        };
        let layer = WhisperLayerConfig {
            d_model: cfg.d_model,
            num_heads: cfg.encoder_attention_heads,
            ffn_dim: cfg.encoder_ffn_dim,
            activation: cfg.activation_function,
            layer_norm_eps: LAYER_NORM_EPS,
            k_bias: true,
            names: WhisperLayerNames::Whisper,
        };
        let layers = (0..cfg.encoder_layers)
            .map(|i| WhisperEncoderLayer::new(&layer, vb.pp("layers").pp(i)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            convs,
            conv_out: linear_no_bias(channels * freq, cfg.d_model, vb.pp("conv_out"))?,
            attention,
            layers,
            ln_post: layer_norm(cfg.d_model, LAYER_NORM_EPS, vb.pp("ln_post"))?,
            proj1: linear_b(cfg.d_model, cfg.d_model, true, root.pp(proj1))?,
            proj2: linear_b(cfg.d_model, cfg.output_dim, true, root.pp(proj2))?,
            activation: cfg.activation_function,
            chunk,
        })
    }

    // `(n_mels, frames)`, whole chunks or fewer frames than one, to the `(tokens, d_model)` of the `valid` ones
    fn embed(&self, mel: &Tensor, valid: usize) -> Result<Tensor> {
        let (n_mels, frames) = mel.dims2()?;
        let width = self.chunk.min(frames);
        let chunks = frames / width;
        let mut xs = mel
            .reshape((n_mels, chunks, width))?
            .transpose(0, 1)?
            .unsqueeze(1)?
            .contiguous()?
            .to_dtype(self.conv_out.weight().dtype())?;
        for conv in &self.convs {
            xs = self.activation.forward(&conv.forward(&xs)?)?;
        }
        // (chunks, channels, freq, time) -> (chunks, time, channels * freq)
        let (_, channels, freq, time) = xs.dims4()?;
        let xs =
            xs.permute((0, 3, 1, 2))?
                .contiguous()?
                .reshape((chunks, time, channels * freq))?;
        let mut xs = self.conv_out.forward(&xs)?;
        if let Attention::Windows { positions, .. } = &self.attention {
            xs = xs.broadcast_add(&positions.narrow(0, 0, time)?)?;
        }
        // keep each chunk's valid positions, in order
        let kept = (0..chunks)
            .map(|chunk| {
                (
                    chunk,
                    downsampled(valid.saturating_sub(chunk * self.chunk).min(self.chunk)),
                )
            })
            .filter(|&(_, length)| length > 0)
            .map(|(chunk, length)| xs.get(chunk)?.narrow(0, 0, length))
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&kept, 0)
    }

    fn project(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.ln_post.forward(xs)?;
        let xs = self.activation.forward(&self.proj1.forward(&xs)?)?;
        self.proj2.forward(&xs)
    }

    /// One clip's `(n_mels, frames)` log-mel, `frames` a multiple of the chunk or fewer than one, with the last
    /// `frames - valid` zero padding, to its `(audio_token_count(valid), output_dim)` text-width embeddings.
    pub fn forward(&self, mel: &Tensor, valid: usize) -> Result<Tensor> {
        let &Attention::Windows { chunks, .. } = &self.attention else {
            return self.forward_causal(mel, valid, &mut self.causal_state()?);
        };
        let xs = self.embed(mel, valid)?;
        // attention is block-diagonal over windows of chunks: each window runs the layers on its own
        let window = chunks * downsampled(self.chunk.min(valid));
        let tokens = xs.dim(0)?;
        let full = tokens / window;
        let mut windows = Vec::with_capacity(2);
        if full > 0 {
            windows.push(
                xs.narrow(0, 0, full * window)?
                    .reshape((full, window, ()))?,
            );
        }
        if tokens % window != 0 {
            windows.push(xs.narrow(0, full * window, tokens % window)?.unsqueeze(0)?);
        }
        let encoded = windows
            .into_iter()
            .map(|mut window| {
                for layer in &self.layers {
                    window = layer.forward(&window)?;
                }
                window.flatten_to(1)
            })
            .collect::<Result<Vec<_>>>()?;
        self.project(&Tensor::cat(&encoded, 0)?)
    }

    /// Where a causal encoder's stream begins.
    pub fn causal_state(&self) -> Result<WhisperCausalState> {
        let &Attention::Causal { window, theta } = &self.attention else {
            inference_tensor::bail!(
                "this audio encoder attends within fixed windows, not causally"
            );
        };
        Ok(WhisperCausalState::new(self.layers.len(), window, theta))
    }

    /// [`Self::forward`] of a causal encoder over the stream's next chunks: `state` carries what came before, so a clip
    /// gives the same embeddings however its chunks are grouped.
    pub fn forward_causal(
        &self,
        mel: &Tensor,
        valid: usize,
        state: &mut WhisperCausalState,
    ) -> Result<Tensor> {
        let xs = self.embed(mel, valid)?.unsqueeze(0)?;
        self.project(&state.encode(&self.layers, &xs)?.squeeze(0)?)
    }

    /// Under the checkpoint's root names.
    pub fn residual_tensors(&self, names: TowerNames) -> Vec<(String, Tensor)> {
        let root = UnVarBuilder::new();
        let uvb = root.pp(names.tower);
        for (i, conv) in self.convs.iter().enumerate() {
            uvb.pp(format!("conv2d{}", i + 1)).add(conv);
        }
        uvb.pp("conv_out").add(&self.conv_out);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(&uvb.pp("layers").pp(i));
        }
        uvb.pp("ln_post").add(&self.ln_post);
        let [proj1, proj2] = names.projector;
        root.pp(proj1).add(&self.proj1);
        root.pp(proj2).add(&self.proj2);
        root.to_safetensors()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashMap};

    use inference_nn::testing::load_synthesized;
    use inference_tensor::DType;

    use super::super::config::Layout;
    use super::*;

    const N_WINDOW: usize = 50;

    // transformers' _get_feat_extract_output_lengths: 13 per full chunk, then the remainder's three halvings
    #[test]
    fn token_counts_follow_the_chunked_downsampling() {
        let reference = |frames: usize| {
            let leave = frames % 100;
            let feat = if leave == 0 { 0 } else { (leave - 1) / 2 + 1 };
            let feat = if feat == 0 { 0 } else { (feat - 1) / 2 + 1 };
            let feat = if feat == 0 { 0 } else { (feat - 1) / 2 + 1 };
            feat + frames / 100 * 13
        };
        for frames in [1, 7, 8, 9, 99, 100, 101, 250, 800, 801, 3000] {
            assert_eq!(
                audio_token_count(frames, N_WINDOW),
                reference(frames),
                "{frames} frames"
            );
        }
    }

    // the names Qwen/Qwen3-ASR-1.7B-hf's safetensors header lists for the tower and projector, layers numbered N
    const TRANSFORMERS_NAMES: [&str; 29] = [
        "model.audio_tower.conv2d1.bias",
        "model.audio_tower.conv2d1.weight",
        "model.audio_tower.conv2d2.bias",
        "model.audio_tower.conv2d2.weight",
        "model.audio_tower.conv2d3.bias",
        "model.audio_tower.conv2d3.weight",
        "model.audio_tower.conv_out.weight",
        "model.audio_tower.layers.N.fc1.bias",
        "model.audio_tower.layers.N.fc1.weight",
        "model.audio_tower.layers.N.fc2.bias",
        "model.audio_tower.layers.N.fc2.weight",
        "model.audio_tower.layers.N.final_layer_norm.bias",
        "model.audio_tower.layers.N.final_layer_norm.weight",
        "model.audio_tower.layers.N.self_attn.k_proj.bias",
        "model.audio_tower.layers.N.self_attn.k_proj.weight",
        "model.audio_tower.layers.N.self_attn.out_proj.bias",
        "model.audio_tower.layers.N.self_attn.out_proj.weight",
        "model.audio_tower.layers.N.self_attn.q_proj.bias",
        "model.audio_tower.layers.N.self_attn.q_proj.weight",
        "model.audio_tower.layers.N.self_attn.v_proj.bias",
        "model.audio_tower.layers.N.self_attn.v_proj.weight",
        "model.audio_tower.layers.N.self_attn_layer_norm.bias",
        "model.audio_tower.layers.N.self_attn_layer_norm.weight",
        "model.audio_tower.ln_post.bias",
        "model.audio_tower.ln_post.weight",
        "model.multi_modal_projector.linear_1.bias",
        "model.multi_modal_projector.linear_1.weight",
        "model.multi_modal_projector.linear_2.bias",
        "model.multi_modal_projector.linear_2.weight",
    ];

    fn tiny() -> AudioConfig {
        AudioConfig {
            d_model: 8,
            encoder_layers: 2,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 16,
            num_mel_bins: 16,
            downsample_hidden_size: 4,
            output_dim: 12,
            n_window: N_WINDOW,
            n_window_infer: 4 * N_WINDOW,
            activation_function: Activation::Gelu,
            attention: AudioAttention::Windows,
        }
    }

    #[test]
    fn the_transformers_layout_reads_the_hf_names() -> anyhow::Result<()> {
        let (_, names) = load_synthesized(&[], HashMap::new(), DType::F32, |vb| {
            Ok(AudioEncoder::new(
                &tiny(),
                vb,
                Layout::Transformers.tower(),
                &Device::Cpu,
            )?)
        })?;
        let numbered = |name: &str| {
            name.split('.')
                .map(|part| {
                    if part.parse::<usize>().is_ok() {
                        "N"
                    } else {
                        part
                    }
                })
                .collect::<Vec<_>>()
                .join(".")
        };
        let read = names
            .keys()
            .map(|name| numbered(name))
            .collect::<BTreeSet<_>>();
        let expected = TRANSFORMERS_NAMES
            .iter()
            .map(|name| name.to_string())
            .collect::<BTreeSet<_>>();
        assert_eq!(read, expected);
        Ok(())
    }
}
