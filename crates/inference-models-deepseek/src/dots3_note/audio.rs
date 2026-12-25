//! dots3-note's ears: a log-mel of each minute through a convolutional stem and a bidirectional encoder that rotates half
//! of every head, then an adapter into the text width.

use inference_audio::whisper::WhisperLogMel;
use inference_quant::{Convolution, ShardedVarBuilder};
use inference_tensor::{
    D, DType, Device, Result, Tensor,
    nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module},
};

use crate::{
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    layers::{self, Activation, RmsNorm},
    ops, serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
    vision::{omni::OmniClip, qwen_vl::apply_rotary_pos_emb_vision},
};

const ENCODER: &str = "dots_encoder.speech_encoder";
const ADAPTER: &str = "audio_adapter.proj";
const STEM: [&str; 3] = ["conv2d1", "conv2d2", "conv2d3"];
const STEM_KERNEL: usize = 3;
pub(super) const SAMPLE_RATE: u32 = 16_000;
const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;
// what the stem's strides make one token of
const TOKEN_FRAMES: usize = 1 << STEM.len();
const NORM_EPS: f64 = 1e-6;
const ADAPTER_NORM_EPS: f64 = 1e-5;

serde_default_fn!(usize, default_chunk_seconds, 60);
serde_default_fn!(usize, default_downsample, 480);
serde_default_fn!(f64, default_rope_theta, 10_000.0);
serde_default_fn!(f64, default_partial_rotary_factor, 0.5);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct EncoderShape {
    pub d_model: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub encoder_layers: usize,
    pub num_mel_bins: usize,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct AudioRope {
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Dots3NoteAudioConfig {
    pub whisper_config: EncoderShape,
    #[serde(default = "default_downsample")]
    pub downsample_hidden_size: usize,
    pub rope_parameters: AudioRope,
    #[serde(default = "default_chunk_seconds")]
    pub chunk_seconds: usize,
    pub whisper_adapter_out_dim: usize,
}

impl Dots3NoteAudioConfig {
    fn stem_width(&self) -> usize {
        self.downsample_hidden_size * self.whisper_config.num_mel_bins.div_ceil(TOKEN_FRAMES)
    }

    fn chunk_samples(&self) -> usize {
        self.chunk_seconds * SAMPLE_RATE as usize
    }

    fn chunk_frames(&self) -> usize {
        self.chunk_samples() / HOP_LENGTH
    }

    pub fn weight_elems(&self) -> usize {
        let (shape, stem) = (&self.whisper_config, self.downsample_hidden_size);
        let (width, out) = (shape.d_model, self.whisper_adapter_out_dim);
        let layer = 4 * width * width + 3 * width * shape.encoder_ffn_dim;
        let convs = STEM_KERNEL.pow(2) * stem * (1 + 2 * stem);
        shape.encoder_layers * layer + convs + self.stem_width() * width + out * (width + out)
    }

    /// The stem's first output over a whole chunk, its largest activation.
    pub fn act_elems(&self) -> usize {
        let mels = self.whisper_config.num_mel_bins;
        self.downsample_hidden_size * mels / 2 * self.chunk_frames() / 2
    }

    /// The log-mel of a clip, `(mels, frames)`, each chunk's against its own peak and filled up to a whole token.
    pub fn clip(&self, samples: &[f32]) -> anyhow::Result<OmniClip> {
        let mel = WhisperLogMel {
            sample_rate: SAMPLE_RATE,
            n_fft: N_FFT,
            hop_length: HOP_LENGTH,
            n_mels: self.whisper_config.num_mel_bins,
        };
        let token = HOP_LENGTH * TOKEN_FRAMES;
        let (mut frames, mut valid_frames, mut tokens) = (Vec::new(), 0, 0);
        for chunk in samples.chunks(self.chunk_samples()) {
            let chunk_tokens = chunk.len().div_ceil(token);
            valid_frames += chunk.len() / HOP_LENGTH;
            tokens += chunk_tokens;
            // silence fills a chunk up; a token of it past the last sample is as good as all
            let filled = ((chunk_tokens + 1) * token).min(self.chunk_samples());
            let mut chunk = chunk.to_vec();
            chunk.resize(filled, 0.0);
            let peak = mel.peak(&chunk);
            frames.extend(mel.frames_in(&chunk, 0..chunk_tokens * TOKEN_FRAMES, peak));
        }
        let shape = (frames.len(), mel.n_mels);
        let mel = Tensor::from_vec(frames.concat(), shape, &Device::Cpu)?;
        Ok(OmniClip {
            mel: mel.t()?.contiguous()?,
            valid_frames,
            tokens,
            hash: 0,
        })
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
    // of each head
    rotated: usize,
    params: SdpaParams,
}

impl Attention {
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn new(shape: &EncoderShape, rotated: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let width = shape.d_model;
        let heads = shape.encoder_attention_heads;
        Ok(Self {
            q: layers::linear(width, width, vb.pp("q_proj"))?,
            k: layers::linear_no_bias(width, width, vb.pp("k_proj"))?,
            v: layers::linear(width, width, vb.pp("v_proj"))?,
            out: layers::linear(width, width, vb.pp("out_proj"))?,
            heads,
            rotated,
            params: SdpaParams {
                n_kv_groups: 1,
                softcap: None,
                softmax_scale: 1.0 / ((width / heads) as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
        })
    }

    fn forward(&self, xs: &Tensor, angles: &Tensor) -> Result<Tensor> {
        let (tokens, width) = xs.dims2()?;
        let split = |xs: Tensor| xs.reshape((tokens, self.heads, ()));
        let heads = |xs: Tensor| xs.unsqueeze(0)?.transpose(1, 2)?.contiguous();
        let turned = |xs: Tensor| {
            let still = xs.dim(D::Minus1)? - self.rotated;
            let turning = xs
                .narrow(D::Minus1, 0, self.rotated)?
                .to_dtype(DType::F32)?;
            let turned = apply_rotary_pos_emb_vision(&turning, angles)?.to_dtype(xs.dtype())?;
            Tensor::cat(
                &[turned, xs.narrow(D::Minus1, self.rotated, still)?],
                D::Minus1,
            )
        };
        let out = Sdpa.run_attention(
            &heads(turned(split(self.q.forward(xs)?)?)?)?,
            &heads(turned(split(self.k.forward(xs)?)?)?)?,
            &heads(split(self.v.forward(xs)?)?)?,
            &AttentionMask::None,
            Some(&FlashParams::empty(false)),
            &self.params,
        )?;
        self.out
            .forward(&out.transpose(1, 2)?.reshape((tokens, width))?)
    }
}

struct Layer {
    attn_norm: RmsNorm,
    attn: Attention,
    norm: RmsNorm,
    // the gate's rows, then the values'
    gate_up: Linear,
    down: Linear,
}

impl Layer {
    fn new(shape: &EncoderShape, rotated: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let (width, inner) = (shape.d_model, shape.encoder_ffn_dim);
        Ok(Self {
            attn_norm: RmsNorm::new(width, NORM_EPS, vb.pp("self_attn_layer_norm"))?,
            attn: Attention::new(shape, rotated, vb.pp("self_attn"))?,
            norm: RmsNorm::new(width, NORM_EPS, vb.pp("final_layer_norm"))?,
            gate_up: layers::linear(width, 2 * inner, vb.pp("fc1"))?,
            down: layers::linear(inner, width, vb.pp("fc2"))?,
        })
    }

    fn forward(&self, xs: &Tensor, angles: &Tensor) -> Result<Tensor> {
        let xs = (xs + self.attn.forward(&self.attn_norm.forward(xs)?, angles)?)?;
        let gate_up = self.gate_up.forward(&self.norm.forward(&xs)?)?;
        let [gate, up] = &gate_up.chunk(2, D::Minus1)?[..] else {
            inference_tensor::bail!("an odd gated width");
        };
        let inner = ops::mul_and_act(&gate.contiguous()?, &up.contiguous()?, Activation::Silu)?;
        &xs + self.down.forward(&inner)?
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("self_attn_layer_norm").add(&self.attn_norm);
        let attn = uvb.pp("self_attn");
        attn.pp("q_proj").add(&self.attn.q);
        attn.pp("k_proj").add(&self.attn.k);
        attn.pp("v_proj").add(&self.attn.v);
        attn.pp("out_proj").add(&self.attn.out);
        uvb.pp("final_layer_norm").add(&self.norm);
        uvb.pp("fc1").add(&self.gate_up);
        uvb.pp("fc2").add(&self.down);
    }
}

pub struct Dots3NoteAudio {
    stem: Vec<Conv2d>,
    stem_out: Linear,
    layers: Vec<Layer>,
    norm: RmsNorm,
    adapter_norm: LayerNorm,
    adapter: [Linear; 2],
    /// `(tokens of a chunk, rotated part of a head)`
    angles: Tensor,
    chunk_frames: usize,
    dtype: DType,
}

impl Dots3NoteAudio {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    pub fn new(cfg: &Dots3NoteAudioConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let (shape, stem) = (&cfg.whisper_config, cfg.downsample_hidden_size);
        let (width, out) = (shape.d_model, cfg.whisper_adapter_out_dim);
        let head_dim = width / shape.encoder_attention_heads;
        let rotated = (head_dim as f64 * cfg.rope_parameters.partial_rotary_factor) as usize;
        let freqs = (0..rotated).step_by(2);
        let freqs = freqs.map(|i| {
            let power = i as f64 / rotated as f64;
            (1.0 / cfg.rope_parameters.rope_theta.powf(power)) as f32
        });
        let freqs = freqs.collect::<Vec<_>>();
        let tokens = cfg.chunk_frames() / TOKEN_FRAMES;
        let angles = (0..tokens)
            .flat_map(|at| [&freqs, &freqs].map(|freqs| freqs.iter().map(move |f| at as f32 * f)))
            .flatten()
            .collect::<Vec<_>>();

        let halved = Conv2dConfig {
            stride: 2,
            padding: 1,
            ..Default::default()
        };
        let encoder = vb.pp(ENCODER);
        let conv = |(i, name): (usize, &&str)| {
            let from = if i == 0 { 1 } else { stem };
            layers::conv2d(from, stem, STEM_KERNEL, halved, encoder.pp(*name))
        };
        let adapter = vb.pp(ADAPTER);
        Ok(Self {
            stem: STEM.iter().enumerate().map(conv).collect::<Result<_>>()?,
            stem_out: layers::linear_no_bias(cfg.stem_width(), width, encoder.pp("conv_out"))?,
            layers: (0..shape.encoder_layers)
                .map(|i| Layer::new(shape, rotated, encoder.pp("layers").pp(i)))
                .collect::<Result<_>>()?,
            norm: RmsNorm::new(width, NORM_EPS, encoder.pp("layer_norm"))?,
            adapter_norm: layers::layer_norm(width, ADAPTER_NORM_EPS, adapter.pp(0))?,
            adapter: [
                layers::linear(width, out, adapter.pp(1))?,
                layers::linear(out, out, adapter.pp(3))?,
            ],
            angles: Tensor::from_vec(angles, (tokens, rotated), vb.device())?,
            chunk_frames: cfg.chunk_frames(),
            dtype: vb.dtype(),
        })
    }

    /// A clip as `(tokens, text width)`, its chunks heard apart.
    pub fn forward(&self, clip: &OmniClip) -> Result<Tensor> {
        let frames = clip.mel.dim(1)?;
        let chunks = (0..frames).step_by(self.chunk_frames).map(|start| {
            let mel = clip
                .mel
                .narrow(1, start, self.chunk_frames.min(frames - start))?;
            let valid = clip.valid_frames - start;
            self.chunk(&mel, valid.min(self.chunk_frames))
        });
        Tensor::cat(&chunks.collect::<Result<Vec<_>>>()?, 0)
    }

    // the frames past the last whole one are zeroed before each convolution and after the last
    fn chunk(&self, mel: &Tensor, mut valid: usize) -> Result<Tensor> {
        let zeroed = |xs: Tensor, valid: usize| {
            let frames = xs.dim(D::Minus1)?;
            if valid == 0 {
                return xs.zeros_like();
            }
            xs.narrow(D::Minus1, 0, valid)?
                .pad_with_zeros(D::Minus1, 0, frames - valid)
        };
        let xs = mel.to_device(self.angles.device())?.to_dtype(self.dtype)?;
        let mut xs = zeroed(xs.unsqueeze(0)?.unsqueeze(0)?, valid)?;
        for conv in &self.stem {
            valid = valid.div_ceil(2);
            let ys = Convolution.forward_2d(conv, &xs.contiguous()?)?;
            xs = zeroed(ys.gelu_erf()?, valid)?;
        }
        let xs = xs.squeeze(0)?.permute((2, 0, 1))?.flatten_from(1)?;
        let mut xs = self.stem_out.forward(&xs.contiguous()?)?;
        let angles = self.angles.narrow(0, 0, xs.dim(0)?)?;
        for layer in &self.layers {
            xs = layer.forward(&xs, &angles)?;
        }
        let xs = self.adapter_norm.forward(&self.norm.forward(&xs)?)?;
        let [first, second] = &self.adapter;
        second.forward(&first.forward(&xs)?.gelu_erf()?)
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let encoder = uvb.pp(ENCODER);
        for (name, conv) in STEM.iter().zip(&self.stem) {
            encoder.pp(name).add(conv);
        }
        encoder.pp("conv_out").add(&self.stem_out);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.add_residual(&encoder.pp("layers").pp(i));
        }
        encoder.pp("layer_norm").add(&self.norm);
        let adapter = uvb.pp(ADAPTER);
        adapter.pp(0).add(&self.adapter_norm);
        adapter.pp(1).add(&self.adapter[0]);
        adapter.pp(3).add(&self.adapter[1]);
        uvb.to_safetensors()
    }
}
