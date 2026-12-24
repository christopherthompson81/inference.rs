//! S3 tokenizer v2, which reads 16 kHz speech as 25 tokens a second: a Whisper-like encoder whose attention adds a
//! depthwise convolution of the values, and a finite scalar quantizer.

use inference_audio::whisper::{LogMelMax, WhisperLogMel};
use inference_nn::layers::{RotaryEmbedding, apply_rotary_preselected_qk};
use inference_tensor::nn::{
    Conv1d, Conv1dConfig, LayerNorm, Linear, Module, VarBuilder, layer_norm, linear,
};
use inference_tensor::{DType, Device, Result, Tensor};

use super::RATE_16K;
use crate::bidirectional::{attend, split_heads};
use crate::weight_norm::conv1d;

const HEAD_DIM: usize = 64;
const THETA: f32 = 10_000.0;
const MAX_POSITIONS: usize = 2048;
const EPS: f64 = 1e-5;
const MEMORY_KERNEL: usize = 31;
/// Mel frames a token spans.
pub const FRAMES_PER_TOKEN: usize = 4;
const DIGITS: usize = 8;
const LEVELS: u32 = 3;
// keeps a saturated digit from rounding outside its levels
const DIGIT_SCALE: f32 = 0.999;

struct Block {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    memory: Tensor,
    attn_norm: LayerNorm,
    up: Linear,
    down: Linear,
    ffn_norm: LayerNorm,
}

pub struct S3Tokenizer {
    mel: WhisperLogMel,
    conv1: Conv1d,
    conv2: Conv1d,
    blocks: Vec<Block>,
    digits: Linear,
    rotary: RotaryEmbedding,
    device: Device,
}

impl S3Tokenizer {
    pub fn new(vb: &VarBuilder) -> Result<Self> {
        let encoder = vb.pp("encoder");
        let (width, n_mels, kernel) = encoder.pp("conv1").get_unchecked("weight")?.dims3()?;
        let halving = Conv1dConfig {
            padding: 1,
            stride: 2,
            ..Default::default()
        };
        let blocks = (0..)
            .map(|i| encoder.pp("blocks").pp(i))
            .take_while(|vb| vb.contains_tensor("attn_ln.weight"))
            .map(|vb| {
                let attn = vb.pp("attn");
                let key = attn.pp("key").get((width, width), "weight")?;
                Ok(Block {
                    q: linear(width, width, attn.pp("query"))?,
                    k: Linear::new(key, None),
                    v: linear(width, width, attn.pp("value"))?,
                    out: linear(width, width, attn.pp("out"))?,
                    memory: attn
                        .pp("fsmn_block")
                        .get((width, 1, MEMORY_KERNEL), "weight")?,
                    attn_norm: layer_norm(width, EPS, vb.pp("attn_ln"))?,
                    up: linear(width, 4 * width, vb.pp("mlp").pp(0))?,
                    down: linear(4 * width, width, vb.pp("mlp").pp(2))?,
                    ffn_norm: layer_norm(width, EPS, vb.pp("mlp_ln"))?,
                })
            })
            .collect::<Result<_>>()?;
        let digits = vb.pp("quantizer").pp("_codebook").pp("project_down");
        Ok(Self {
            mel: WhisperLogMel {
                sample_rate: RATE_16K,
                n_fft: 400,
                hop_length: 160,
                n_mels,
            },
            conv1: conv1d(n_mels, width, kernel, halving, encoder.pp("conv1"))?,
            conv2: conv1d(width, width, kernel, halving, encoder.pp("conv2"))?,
            blocks,
            digits: linear(width, DIGITS, digits)?,
            rotary: RotaryEmbedding::new(
                THETA,
                HEAD_DIM,
                MAX_POSITIONS,
                vb.device(),
                true,
                DType::F32,
            )?,
            device: vb.device().clone(),
        })
    }

    /// The tokens of 16 kHz samples, at most `max` of them.
    pub fn encode(&self, samples: &[f32], max: Option<usize>) -> Result<Vec<u32>> {
        let mut frames = self.mel.frames(samples, LogMelMax::Clip);
        if let Some(max) = max {
            frames.truncate(max * FRAMES_PER_TOKEN);
        }
        let shape = (1, frames.len(), self.mel.n_mels);
        let xs = Tensor::from_vec(frames.concat(), shape, &self.device)?.transpose(1, 2)?;
        let xs = self.conv1.forward(&xs)?.gelu_erf()?;
        let mut xs = self.conv2.forward(&xs)?.gelu_erf()?.transpose(1, 2)?;
        let (_, tokens, width) = xs.dims3()?;
        let heads = width / HEAD_DIM;
        let (cos, sin) = self.rotary.get_cos_sin()?;
        let (cos, sin) = (cos.narrow(0, 0, tokens)?, sin.narrow(0, 0, tokens)?);
        for block in &self.blocks {
            let h = block.attn_norm.forward(&xs)?;
            let v = block.v.forward(&h)?;
            let memory = v
                .transpose(1, 2)?
                .conv1d(&block.memory, MEMORY_KERNEL / 2, 1, 1, width)?
                .transpose(1, 2)?;
            let memory = (memory + &v)?;
            let (q, k) = apply_rotary_preselected_qk(
                &split_heads(&block.q.forward(&h)?, heads)?,
                &split_heads(&block.k.forward(&h)?, heads)?,
                &cos,
                &sin,
                true,
            )?;
            let read = attend(&q, &k, &split_heads(&v, heads)?)?;
            xs = ((xs + block.out.forward(&read)?)? + memory)?;
            let h = block.up.forward(&block.ffn_norm.forward(&xs)?)?;
            xs = (xs + block.down.forward(&h.gelu_erf()?)?)?;
        }
        let digits = self.digits.forward(&xs)?.squeeze(0)?.to_vec2::<f32>()?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let digit = |x: &f32| ((x.tanh() * DIGIT_SCALE).round_ties_even() + 1.0) as u32;
        Ok(digits
            .iter()
            .map(|row| row.iter().rev().fold(0, |id, x| id * LEVELS + digit(x)))
            .collect())
    }
}
