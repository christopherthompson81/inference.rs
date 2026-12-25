//! S3Gen's flow: speech tokens through a conformer that doubles their rate, then a guided flow from noise to mels, both
//! continuing a voice's own tokens and mels.

use inference_nn::layers::Activation;
use inference_tensor::nn::ops::{leaky_relu, mish};
use inference_tensor::nn::{
    Conv1d, Conv1dConfig, LayerNorm, Linear, Module, VarBuilder, layer_norm, linear,
};
use inference_tensor::{D, DType, Device, Result, Tensor};

use super::{Draw, Noise, Voice};
use crate::bidirectional::Attention;
use crate::parakeet::encoder::{
    RelPositionAttention, RelPositionNames, query_blocks, relative_positions,
};
use crate::weight_norm::conv1d;

const EPS: f64 = 1e-5;
const LAYER_EPS: f64 = 1e-12;
const LEAKY_SLOPE: f64 = 0.01;
const HEAD_DIM: usize = 64;
const TIME_SCALE: f32 = 1000.0;
const TIME_BASE: f32 = 10_000.0;
const GUIDANCE: f64 = 0.7;
const NAMES: RelPositionNames = RelPositionNames {
    q: "linear_q",
    k: "linear_k",
    v: "linear_v",
    o: "linear_out",
    pos: "linear_pos",
    bias_u: "pos_bias_u",
    bias_v: "pos_bias_v",
};
/// Mel frames a token is spoken in.
pub const FRAMES_PER_TOKEN: usize = 2;

/// A convolution over padding of `(before, after)` zeros, its sizes the checkpoint's.
struct PaddedConv {
    conv: Conv1d,
    before: usize,
    after: usize,
}

impl PaddedConv {
    fn new(before: usize, after: usize, vb: &VarBuilder) -> Result<Self> {
        let (to, from, kernel) = vb.get_unchecked("weight")?.dims3()?;
        Ok(Self {
            conv: conv1d(from, to, kernel, Conv1dConfig::default(), vb.clone())?,
            before,
            after,
        })
    }

    /// Reads no step after its own.
    fn causal(vb: &VarBuilder) -> Result<Self> {
        let kernel = vb.get_unchecked("weight")?.dim(2)?;
        Self::new(kernel - 1, 0, vb)
    }
}

impl Module for PaddedConv {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.conv
            .forward(&xs.pad_with_zeros(D::Minus1, self.before, self.after)?)
    }
}

struct ConformerLayer {
    attn_norm: LayerNorm,
    attn: RelPositionAttention,
    ffn_norm: LayerNorm,
    up: Linear,
    down: Linear,
}

/// A stack of layers behind a projection of what it reads, scaled as its positions expect.
struct Conformer {
    input: Linear,
    input_norm: LayerNorm,
    layers: Vec<ConformerLayer>,
    width: usize,
}

impl Conformer {
    fn new(input: &VarBuilder, layers: &VarBuilder) -> Result<Self> {
        let (width, from) = input.pp(0).get_unchecked("weight")?.dims2()?;
        let layers = (0..)
            .map(|i| layers.pp(i))
            .take_while(|vb| vb.contains_tensor("norm_mha.weight"))
            .map(|vb| {
                let ffn = vb.pp("feed_forward");
                let inner = ffn.pp("w_1").get_unchecked("weight")?.dim(0)?;
                let attn = vb.pp("self_attn");
                let heads = attn.get_unchecked(NAMES.bias_u)?.dim(0)?;
                Ok(ConformerLayer {
                    attn_norm: layer_norm(width, LAYER_EPS, vb.pp("norm_mha"))?,
                    attn: RelPositionAttention::new(width, heads, true, &NAMES, attn)?,
                    ffn_norm: layer_norm(width, LAYER_EPS, vb.pp("norm_ff"))?,
                    up: linear(width, inner, ffn.pp("w_1"))?,
                    down: linear(inner, width, ffn.pp("w_2"))?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            input: linear(from, width, input.pp(0))?,
            input_norm: layer_norm(width, EPS, input.pp(1))?,
            layers,
            width,
        })
    }

    fn embed(&self, xs: &Tensor) -> Result<Tensor> {
        #[allow(clippy::cast_precision_loss)]
        let scale = (self.width as f64).sqrt();
        self.input_norm.forward(&self.input.forward(xs)?)? * scale
    }

    fn layers(&self, mut xs: Tensor) -> Result<Tensor> {
        let steps = xs.dim(1)?;
        let positions = relative_positions(steps, self.width, xs.dtype(), xs.device())?;
        let blocks = query_blocks(steps, None, xs.dtype(), xs.device())?;
        for layer in &self.layers {
            let h = layer.attn_norm.forward(&xs)?;
            xs = (xs + layer.attn.forward(&h, &positions, &blocks)?)?;
            let h = layer.up.forward(&layer.ffn_norm.forward(&xs)?)?;
            xs = (xs + layer.down.forward(&Activation::Silu.forward(&h)?)?)?;
        }
        Ok(xs)
    }
}

/// Reads tokens `(1, tokens)` as `(1, frames, mels)`.
struct Encoder {
    tokens: Tensor,
    slow: Conformer,
    ahead: PaddedConv,
    behind: PaddedConv,
    double: PaddedConv,
    fast: Conformer,
    norm: LayerNorm,
    proj: Linear,
}

impl Encoder {
    fn new(vb: &VarBuilder) -> Result<Self> {
        let encoder = vb.pp("encoder");
        let look = encoder.pp("pre_lookahead_layer");
        let kernel = look.pp("conv1").get_unchecked("weight")?.dim(D::Minus1)?;
        let (mels, width) = vb.pp("encoder_proj").get_unchecked("weight")?.dims2()?;
        Ok(Self {
            tokens: vb.pp("input_embedding").get_unchecked("weight")?,
            slow: Conformer::new(&encoder.pp("embed").pp("out"), &encoder.pp("encoders"))?,
            ahead: PaddedConv::new(0, kernel - 1, &look.pp("conv1"))?,
            behind: PaddedConv::causal(&look.pp("conv2"))?,
            double: PaddedConv::causal(&encoder.pp("up_layer").pp("conv"))?,
            fast: Conformer::new(
                &encoder.pp("up_embed").pp("out"),
                &encoder.pp("up_encoders"),
            )?,
            norm: layer_norm(width, EPS, encoder.pp("after_norm"))?,
            proj: linear(width, mels, vb.pp("encoder_proj"))?,
        })
    }

    fn forward(&self, tokens: &[u32]) -> Result<Tensor> {
        let ids = Tensor::new(tokens, self.tokens.device())?;
        let xs = self.tokens.index_select(&ids, 0)?.unsqueeze(0)?;
        let xs = self.slow.embed(&xs)?;
        let h = leaky_relu(&self.ahead.forward(&xs.transpose(1, 2)?)?, LEAKY_SLOPE)?;
        let xs = self
            .slow
            .layers((xs + self.behind.forward(&h)?.transpose(1, 2)?)?)?;
        let xs = xs.transpose(1, 2)?;
        let (b, c, steps) = xs.dims3()?;
        let xs = xs
            .unsqueeze(3)?
            .expand((b, c, steps, FRAMES_PER_TOKEN))?
            .reshape((b, c, FRAMES_PER_TOKEN * steps))?;
        let xs = self.double.forward(&xs)?.transpose(1, 2)?;
        let xs = self.fast.layers(self.fast.embed(&xs)?)?;
        self.proj.forward(&self.norm.forward(&xs)?)
    }
}

struct CausalBlock {
    conv: PaddedConv,
    norm: LayerNorm,
}

impl CausalBlock {
    fn new(vb: &VarBuilder) -> Result<Self> {
        let vb = vb.pp("block");
        let width = vb.pp(0).get_unchecked("bias")?.dim(0)?;
        Ok(Self {
            conv: PaddedConv::causal(&vb.pp(0))?,
            norm: layer_norm(width, EPS, vb.pp(2))?,
        })
    }
}

impl Module for CausalBlock {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.conv.forward(xs)?.transpose(1, 2)?;
        mish(&self.norm.forward(&xs)?)?.transpose(1, 2)
    }
}

struct TransformerBlock {
    attn_norm: LayerNorm,
    attn: Attention,
    ffn_norm: LayerNorm,
    up: Linear,
    down: Linear,
}

/// A residual block told the time, then transformer blocks.
struct Stage {
    first: CausalBlock,
    time: Linear,
    second: CausalBlock,
    residual: PaddedConv,
    blocks: Vec<TransformerBlock>,
}

impl Stage {
    fn new(vb: &VarBuilder) -> Result<Self> {
        let resnet = vb.pp(0);
        let (width, time) = resnet.pp("mlp").pp(1).get_unchecked("weight")?.dims2()?;
        let blocks = (0..)
            .map(|i| vb.pp(1).pp(i))
            .take_while(|vb| vb.contains_tensor("norm1.weight"))
            .map(|vb| {
                let attn = vb.pp("attn1");
                let inner = attn.pp("to_q").get_unchecked("weight")?.dim(0)?;
                let read = |name| -> Result<Linear> {
                    let weight = attn.pp(name).get((inner, width), "weight")?;
                    Ok(Linear::new(weight, None))
                };
                let ffn = vb.pp("ff").pp("net");
                let (up, down) = (ffn.pp(0).pp("proj"), ffn.pp(2));
                let hidden = up.get_unchecked("weight")?.dim(0)?;
                Ok(TransformerBlock {
                    attn_norm: layer_norm(width, EPS, vb.pp("norm1"))?,
                    attn: Attention {
                        q: read("to_q")?,
                        k: read("to_k")?,
                        v: read("to_v")?,
                        out: linear(inner, width, attn.pp("to_out").pp(0))?,
                        heads: inner / HEAD_DIM,
                    },
                    ffn_norm: layer_norm(width, EPS, vb.pp("norm3"))?,
                    up: linear(width, hidden, up)?,
                    down: linear(hidden, width, down)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            first: CausalBlock::new(&resnet.pp("block1"))?,
            time: linear(time, width, resnet.pp("mlp").pp(1))?,
            second: CausalBlock::new(&resnet.pp("block2"))?,
            residual: PaddedConv::causal(&resnet.pp("res_conv"))?,
            blocks,
        })
    }

    fn forward(&self, xs: &Tensor, time: &Tensor) -> Result<Tensor> {
        let time = self.time.forward(&mish(time)?)?.unsqueeze(2)?;
        let h = self.first.forward(xs)?.broadcast_add(&time)?;
        let h = self.second.forward(&h)?;
        let mut xs = (h + self.residual.forward(xs)?)?.transpose(1, 2)?;
        for block in &self.blocks {
            let h = block.attn_norm.forward(&xs)?;
            xs = (xs + block.attn.forward(&h, &h)?)?;
            let h = block.up.forward(&block.ffn_norm.forward(&xs)?)?;
            xs = (xs + block.down.forward(&h.gelu_erf()?)?)?;
        }
        xs.transpose(1, 2)
    }
}

/// The velocity of a noisy mel: a U-Net of one width, so its halves only skip over the middle.
struct Estimator {
    time: (Linear, Linear),
    /// Mixes the time a step starts at with the one it ends at, where a mean flow was distilled from guided steps.
    span: Option<Linear>,
    down: Stage,
    down_conv: PaddedConv,
    middle: Vec<Stage>,
    up: Stage,
    up_conv: PaddedConv,
    last: CausalBlock,
    proj: PaddedConv,
    time_width: usize,
    device: Device,
}

impl Estimator {
    fn new(vb: &VarBuilder) -> Result<Self> {
        let (down, up) = (vb.pp("down_blocks").pp(0), vb.pp("up_blocks").pp(0));
        let (time, span) = (vb.pp("time_mlp"), vb.pp("time_embed_mixer"));
        let (inner, width) = time.pp("linear_1").get_unchecked("weight")?.dims2()?;
        Ok(Self {
            time: (
                linear(width, inner, time.pp("linear_1"))?,
                linear(inner, inner, time.pp("linear_2"))?,
            ),
            span: span
                .contains_tensor("weight")
                .then(|| {
                    span.get((inner, 2 * inner), "weight")
                        .map(|w| Linear::new(w, None))
                })
                .transpose()?,
            down: Stage::new(&down)?,
            down_conv: PaddedConv::causal(&down.pp(2))?,
            middle: (0..)
                .map(|i| vb.pp("mid_blocks").pp(i))
                .take_while(|vb| vb.pp(0).contains_tensor("res_conv.weight"))
                .map(|vb| Stage::new(&vb))
                .collect::<Result<_>>()?,
            up: Stage::new(&up)?,
            up_conv: PaddedConv::causal(&up.pp(2))?,
            last: CausalBlock::new(&vb.pp("final_block"))?,
            proj: PaddedConv::causal(&vb.pp("final_proj"))?,
            time_width: width,
            device: vb.device().clone(),
        })
    }

    /// Each stage's time `(1, inner)` at `t`.
    fn time(&self, t: f32) -> Result<Tensor> {
        let half = self.time_width / 2;
        #[allow(clippy::cast_precision_loss)]
        let step = TIME_BASE.ln() / (half - 1) as f32;
        #[allow(clippy::cast_precision_loss)]
        let angles = (0..half).map(|i| TIME_SCALE * t * (-step * i as f32).exp());
        let waves = angles
            .clone()
            .map(f32::sin)
            .chain(angles.map(f32::cos))
            .collect::<Vec<_>>();
        let waves = Tensor::from_vec(waves, (1, self.time_width), &self.device)?;
        let h = Activation::Silu.forward(&self.time.0.forward(&waves)?)?;
        self.time.1.forward(&h)
    }

    fn forward(&self, xs: &Tensor, from: f32, to: f32) -> Result<Tensor> {
        let mut time = self.time(from)?;
        if let Some(span) = &self.span {
            time = span.forward(&Tensor::cat(&[time, self.time(to)?], 1)?)?;
        }
        let skip = self.down.forward(xs, &time)?;
        let mut xs = self.down_conv.forward(&skip)?;
        for stage in &self.middle {
            xs = stage.forward(&xs, &time)?;
        }
        let xs = self.up.forward(&Tensor::cat(&[xs, skip], 1)?, &time)?;
        self.proj
            .forward(&self.last.forward(&self.up_conv.forward(&xs)?)?)
    }
}

pub struct Flow {
    encoder: Encoder,
    speaker: Linear,
    estimator: Estimator,
    mels: usize,
}

impl Flow {
    pub fn new(vb: &VarBuilder) -> Result<Self> {
        let speaker = vb.pp("spk_embed_affine_layer");
        let (mels, width) = speaker.get_unchecked("weight")?.dims2()?;
        Ok(Self {
            encoder: Encoder::new(vb)?,
            speaker: linear(width, mels, speaker)?,
            estimator: Estimator::new(&vb.pp("decoder").pp("estimator"))?,
            mels,
        })
    }

    /// What the flow is told at every step, `(1, 3 * mels, frames)`: the tokens' reading, the speaker and the voice's own
    /// mels.
    fn conditions(&self, tokens: &[u32], voice: &Voice) -> Result<Tensor> {
        let read = [voice.tokens.as_slice(), tokens].concat();
        let read = self.encoder.forward(&read)?.transpose(1, 2)?;
        let frames = read.dim(2)?;
        let norm = voice.xvector.sqr()?.sum_all()?.sqrt()?;
        let speaker = self.speaker.forward(&voice.xvector.broadcast_div(&norm)?)?;
        let speaker = speaker.unsqueeze(2)?.expand((1, self.mels, frames))?;
        let heard = voice.mel.dim(0)?;
        let mel = voice
            .mel
            .t()?
            .unsqueeze(0)?
            .pad_with_zeros(2, 0, frames - heard)?;
        Tensor::cat(&[read, speaker, mel], 1)
    }

    /// The mels `(1, mels, frames)` of `tokens` in `voice`, from `noise` over the voice's frames and theirs.
    pub fn mels(
        &self,
        tokens: &[u32],
        voice: &Voice,
        steps: usize,
        noise: Noise,
    ) -> Result<Tensor> {
        let guided = self.estimator.span.is_none();
        let mut told = self.conditions(tokens, voice)?;
        if guided {
            told = Tensor::cat(&[&told, &told.zeros_like()?], 0)?;
        }
        let frames = told.dim(2)?;
        let mut start = vec![0f32; self.mels * frames];
        if guided {
            noise(Draw::Normal, &mut start);
        } else {
            // the authors' code draws what is said by itself, and first
            let said = FRAMES_PER_TOKEN * tokens.len();
            let mut spoken = vec![0f32; self.mels * said];
            noise(Draw::Normal, &mut spoken);
            noise(Draw::Normal, &mut start);
            for (start, spoken) in start.chunks_mut(frames).zip(spoken.chunks(said)) {
                start[frames - said..].copy_from_slice(spoken);
            }
        }
        let mut xs = Tensor::from_vec(start, (1, self.mels, frames), told.device())?;
        #[allow(clippy::cast_precision_loss)]
        let at = |step: usize| {
            let at = step as f32 / steps as f32;
            if guided {
                1.0 - (at * std::f32::consts::FRAC_PI_2).cos()
            } else {
                at
            }
        };
        for step in 0..steps {
            let (t, next) = (at(step), at(step + 1));
            let rows = if guided {
                Tensor::cat(&[&xs, &xs], 0)?
            } else {
                xs.clone()
            };
            let read = Tensor::cat(&[&rows, &told], 1)?;
            let mut velocity = self
                .estimator
                .forward(&read, t, next)?
                .to_dtype(DType::F32)?;
            if guided {
                let (led, free) = (velocity.narrow(0, 0, 1)?, velocity.narrow(0, 1, 1)?);
                velocity = ((led * (1.0 + GUIDANCE))? - (free * GUIDANCE)?)?;
            }
            xs = (xs + (velocity * f64::from(next - t))?)?;
        }
        let heard = voice.mel.dim(0)?;
        xs.narrow(2, heard, frames - heard)
    }
}
