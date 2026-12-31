//! Mimi, Kyutai's streaming audio codec: its SEANet halves and the causal transformers beside them, in transformers'
//! names (Qwen3-TTS's codec encoder) or in Kyutai's own (Pocket TTS and Moshi). What sits between the halves is each
//! model's; `Decoder` is the whole way from codes to samples in the codec as Kyutai published it.

use inference_nn::attention::{FlashParams, SdpaParams};
use inference_nn::layers::masker::{CausalMaskConfig, CausalMasker};
use inference_nn::layers::{
    Activation, RmsNorm, RotaryEmbedding, Sdpa, apply_rotary_preselected_qk,
};
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{
    Conv1d, Conv1dConfig, ConvTranspose1d, Embedding, LayerNorm, Linear, Module,
};
use inference_tensor::{D, DType, Device, Result, Tensor};

mod decoder;
mod encoder;

pub use decoder::{Decoder, DecoderStream};
pub use encoder::{Encoder, EncoderStream, FRAME};

const ELU_ALPHA: f64 = 1.0;
const CLUSTER_USAGE_EPS: f64 = 1e-5;

pub(crate) fn linear(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    vb: &ShardedVarBuilder,
) -> Result<Linear> {
    let weight = vb.get((out_dim, in_dim), "weight")?;
    let bias = bias.then(|| vb.get(out_dim, "bias")).transpose()?;
    Ok(Linear::new(weight, bias))
}

/// Whose names a checkpoint's tensors have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Names {
    Transformers,
    /// Pocket TTS's.
    Kyutai,
    /// The codec's own file, as Moshi and the models beside it ship it.
    Moshi,
    /// Fish Audio's, whose layers are always gated.
    Fish,
}

impl Names {
    fn conv(self) -> &'static str {
        match self {
            Self::Transformers | Self::Kyutai | Self::Fish => "conv",
            Self::Moshi => "conv.conv",
        }
    }

    fn convtr(self) -> &'static str {
        match self {
            Self::Transformers | Self::Kyutai | Self::Fish => "convtr",
            Self::Moshi => "convtr.convtr",
        }
    }
}

/// A conv padded on the left only, so each output sees its input's past.
pub(crate) struct CausalConv {
    weight: Tensor,
    bias: Option<Tensor>,
    stride: usize,
    dilation: usize,
    groups: usize,
    // the dilated kernel's span less the stride
    padding: usize,
    span: usize,
    // pad with the edge samples instead of zeros (Mimi's downsampler)
    replicate: bool,
}

impl CausalConv {
    pub(crate) fn new(
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        dilation: usize,
        groups: usize,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        Self::with(
            in_ch,
            out_ch,
            (kernel, 1, dilation, groups),
            true,
            false,
            vb,
        )
    }

    /// `shape` is (kernel, stride, dilation, groups).
    pub(crate) fn with(
        in_ch: usize,
        out_ch: usize,
        shape: (usize, usize, usize, usize),
        bias: bool,
        replicate: bool,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let (kernel, stride, dilation, groups) = shape;
        let span = (kernel - 1) * dilation + 1;
        Ok(Self {
            weight: vb.get((out_ch, in_ch / groups, kernel), "weight")?,
            bias: bias.then(|| vb.get(out_ch, "bias")).transpose()?,
            stride,
            dilation,
            groups,
            padding: span - stride,
            span,
            replicate,
        })
    }

    /// Pads `conv`, which pads nothing itself, on the left.
    pub(crate) fn of(conv: &Conv1d) -> Result<Self> {
        let Conv1dConfig {
            stride,
            dilation,
            groups,
            ..
        } = *conv.config();
        let span = (conv.weight().dim(D::Minus1)? - 1) * dilation + 1;
        Ok(Self {
            weight: conv.weight().clone(),
            bias: conv.bias().cloned(),
            stride,
            dilation,
            groups,
            padding: span - stride,
            span,
            replicate: false,
        })
    }

    fn convolve(&self, padded: &Tensor) -> Result<Tensor> {
        let ys = padded.conv1d(&self.weight, 0, self.stride, self.dilation, self.groups)?;
        match &self.bias {
            Some(bias) => ys.broadcast_add(&bias.reshape((1, (), 1))?),
            None => Ok(ys),
        }
    }

    /// `forward` over whole strides of steps that follow those `past` ends with.
    pub(crate) fn step(&self, xs: &Tensor, past: &mut Option<Tensor>) -> Result<Tensor> {
        if self.padding == 0 {
            return self.convolve(xs);
        }
        let xs = match past {
            Some(past) => Tensor::cat(&[&*past, xs], D::Minus1)?,
            None if self.replicate => {
                let edge = xs.narrow(D::Minus1, 0, 1)?;
                Tensor::cat(&[&edge.repeat((1, 1, self.padding))?, xs], D::Minus1)?
            }
            None => xs.pad_with_zeros(D::Minus1, self.padding, 0)?,
        };
        let kept = xs.dim(D::Minus1)? - self.padding;
        *past = Some(xs.narrow(D::Minus1, kept, self.padding)?.contiguous()?);
        self.convolve(&xs)
    }
}

impl Module for CausalConv {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let len = xs.dim(D::Minus1)?;
        // the reference's right padding to a whole last frame
        let frames = (len + self.padding - self.span).div_ceil(self.stride) + 1;
        let ideal = (frames - 1) * self.stride + self.span - self.padding;
        let xs = if self.replicate {
            let edge = |at: usize, n: usize| xs.narrow(D::Minus1, at, 1)?.repeat((1, 1, n));
            let mut parts = Vec::with_capacity(3);
            if self.padding > 0 {
                parts.push(edge(0, self.padding)?);
            }
            parts.push(xs.clone());
            if ideal > len {
                parts.push(edge(len - 1, ideal - len)?);
            }
            Tensor::cat(&parts, D::Minus1)?
        } else {
            xs.pad_with_zeros(D::Minus1, self.padding, ideal - len)?
        };
        self.convolve(&xs)
    }
}

/// A transposed conv trimmed on the right, so it stays causal.
pub(crate) struct CausalTransConv {
    weight: Tensor,
    bias: Tensor,
    stride: usize,
    trim: usize,
}

impl CausalTransConv {
    pub(crate) fn new(
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        stride: usize,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            weight: vb.get((in_ch, out_ch, kernel), "weight")?,
            bias: vb.get(out_ch, "bias")?,
            stride,
            trim: kernel - stride,
        })
    }

    /// Trims `conv`, which has a bias and pads nothing itself, on the right.
    pub(crate) fn of(conv: &ConvTranspose1d) -> Result<Self> {
        let stride = conv.config().stride;
        let Some(bias) = conv.bias() else {
            inference_tensor::bail!("a causal transposed conv is read with its bias")
        };
        Ok(Self {
            weight: conv.weight().clone(),
            bias: bias.clone(),
            stride,
            trim: conv.weight().dim(D::Minus1)? - stride,
        })
    }

    /// `forward` over steps that follow others, `past` being what those add to the first outputs of these.
    pub(crate) fn step(&self, xs: &Tensor, past: &mut Option<Tensor>) -> Result<Tensor> {
        let ys = xs.conv_transpose1d(&self.weight, 0, 0, self.stride, 1, 1)?;
        let whole = ys.dim(D::Minus1)? - self.trim;
        let mut ready = ys.narrow(D::Minus1, 0, whole)?;
        if let Some(past) = past {
            ready = (ready + past.pad_with_zeros(D::Minus1, 0, whole - self.trim)?)?;
        }
        *past = Some(ys.narrow(D::Minus1, whole, self.trim)?.contiguous()?);
        ready.broadcast_add(&self.bias.reshape((1, (), 1))?)
    }
}

impl Module for CausalTransConv {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let ys = xs.conv_transpose1d(&self.weight, 0, 0, self.stride, 1, 1)?;
        let ys = ys.broadcast_add(&self.bias.reshape((1, (), 1))?)?;
        let len = ys.dim(D::Minus1)?;
        ys.narrow(D::Minus1, 0, len - self.trim)
    }
}

/// The step from codec frames to the transformer's: each channel's own transposed conv, two strides wide, no bias.
pub(crate) struct FrameUpsample {
    // (channels, 1, stride), the kernel's halves: what a frame adds to its own steps and to the next frame's
    first: Tensor,
    second: Tensor,
}

impl FrameUpsample {
    pub(crate) fn new(channels: usize, stride: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let weight = vb.get((channels, 1, 2 * stride), "weight")?;
        Ok(Self {
            first: weight.narrow(2, 0, stride)?.contiguous()?,
            second: weight.narrow(2, stride, stride)?.contiguous()?,
        })
    }

    /// `forward` over frames that follow `past`, the last one before them.
    fn step(&self, xs: &Tensor, past: &mut Option<Tensor>) -> Result<Tensor> {
        let (_, channels, frames) = xs.dims3()?;
        let own = xs.squeeze(0)?.unsqueeze(2)?;
        let before = match past {
            Some(past) => Tensor::cat(&[&*past, &own], 1)?,
            None => own.pad_with_zeros(1, 1, 0)?,
        }
        .narrow(1, 0, frames)?;
        *past = Some(own.narrow(1, frames - 1, 1)?);
        (own.broadcast_mul(&self.first)? + before.broadcast_mul(&self.second)?)?.reshape((
            1,
            channels,
            (),
        ))
    }
}

impl Module for FrameUpsample {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.step(xs, &mut None)
    }
}

struct ResnetBlock {
    conv1: CausalConv,
    // one step wide, so it keeps no past
    conv2: CausalConv,
}

impl ResnetBlock {
    fn step(&self, xs: &Tensor, past: &mut Option<Tensor>) -> Result<Tensor> {
        let ys = self.conv1.step(&xs.elu(ELU_ALPHA)?, past)?;
        let ys = self.conv2.forward(&ys.elu(ELU_ALPHA)?)?;
        xs + ys
    }
}

impl Module for ResnetBlock {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let ys = self.conv1.forward(&xs.elu(ELU_ALPHA)?)?;
        let ys = self.conv2.forward(&ys.elu(ELU_ALPHA)?)?;
        xs + ys
    }
}

// a SEANet's layers in order; an ELU sits before each resampling conv and the last conv
enum Layer {
    Conv(CausalConv),
    Resnet(ResnetBlock),
    EluConv(CausalConv),
    EluUpsample(CausalTransConv),
}

/// One SEANet half's shape.
pub(crate) struct SeanetShape<'a> {
    /// The width at the transformer's end.
    pub dimension: usize,
    pub filters: usize,
    /// The decoder's upsampling ratios in order; the encoder downsamples by them reversed.
    pub ratios: &'a [usize],
    pub residual_layers: usize,
    pub dilation_growth: usize,
    pub kernel: usize,
    pub residual_kernel: usize,
    pub last_kernel: usize,
    pub compress: usize,
    pub names: Names,
}

impl SeanetShape<'_> {
    // the residual blocks at one width, numbered from `at`
    fn resnets(
        &self,
        dim: usize,
        vb: &ShardedVarBuilder,
        at: &mut usize,
        layers: &mut Vec<Layer>,
    ) -> Result<()> {
        for j in 0..self.residual_layers {
            let vb = vb.pp(*at).pp("block");
            *at += 1;
            let hidden = dim / self.compress;
            let dilation = self.dilation_growth.pow(u32::try_from(j).unwrap_or(0));
            layers.push(Layer::Resnet(ResnetBlock {
                conv1: CausalConv::new(
                    dim,
                    hidden,
                    self.residual_kernel,
                    dilation,
                    1,
                    &vb.pp(1).pp(self.names.conv()),
                )?,
                conv2: CausalConv::new(hidden, dim, 1, 1, 1, &vb.pp(3).pp(self.names.conv()))?,
            }));
        }
        Ok(())
    }
}

/// A SEANet encoder or decoder over `(1, channels, steps)`.
pub(crate) struct Seanet(Vec<Layer>);

impl Seanet {
    /// `vb` holds the numbered layers (`encoder.layers` or `encoder.model`).
    pub(crate) fn encoder(shape: &SeanetShape, vb: &ShardedVarBuilder) -> Result<Self> {
        let mut layers = vec![Layer::Conv(CausalConv::new(
            1,
            shape.filters,
            shape.kernel,
            1,
            1,
            &vb.pp(0).pp(shape.names.conv()),
        )?)];
        let (mut at, mut dim) = (1, shape.filters);
        for &ratio in shape.ratios.iter().rev() {
            shape.resnets(dim, vb, &mut at, &mut layers)?;
            layers.push(Layer::EluConv(CausalConv::with(
                dim,
                2 * dim,
                (2 * ratio, ratio, 1, 1),
                true,
                false,
                &vb.pp(at + 1).pp(shape.names.conv()),
            )?));
            at += 2;
            dim *= 2;
        }
        layers.push(Layer::EluConv(CausalConv::new(
            dim,
            shape.dimension,
            shape.last_kernel,
            1,
            1,
            &vb.pp(at + 1).pp(shape.names.conv()),
        )?));
        Ok(Self(layers))
    }

    /// `vb` holds the numbered layers (`decoder.model`), under either of Kyutai's names.
    pub(crate) fn decoder(shape: &SeanetShape, vb: &ShardedVarBuilder) -> Result<Self> {
        let mut dim = shape.filters << shape.ratios.len();
        let mut layers = vec![Layer::Conv(CausalConv::new(
            shape.dimension,
            dim,
            shape.kernel,
            1,
            1,
            &vb.pp(0).pp(shape.names.conv()),
        )?)];
        let mut at = 1;
        for &ratio in shape.ratios {
            layers.push(Layer::EluUpsample(CausalTransConv::new(
                dim,
                dim / 2,
                2 * ratio,
                ratio,
                &vb.pp(at + 1).pp(shape.names.convtr()),
            )?));
            at += 2;
            dim /= 2;
            shape.resnets(dim, vb, &mut at, &mut layers)?;
        }
        layers.push(Layer::EluConv(CausalConv::new(
            dim,
            1,
            shape.last_kernel,
            1,
            1,
            &vb.pp(at + 1).pp(shape.names.conv()),
        )?));
        Ok(Self(layers))
    }

    /// `forward` over steps that follow others, `past` holding what each layer keeps of those. An encoder takes whole
    /// strides of all its layers.
    fn step(&self, xs: &Tensor, past: &mut Vec<Option<Tensor>>) -> Result<Tensor> {
        past.resize(self.0.len(), None);
        let mut layers = self.0.iter().zip(past);
        layers.try_fold(xs.clone(), |xs, (layer, past)| match layer {
            Layer::Conv(conv) => conv.step(&xs, past),
            Layer::Resnet(block) => block.step(&xs, past),
            Layer::EluConv(conv) => conv.step(&xs.elu(ELU_ALPHA)?, past),
            Layer::EluUpsample(conv) => conv.step(&xs.elu(ELU_ALPHA)?, past),
        })
    }
}

impl Module for Seanet {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.0.iter().try_fold(xs.clone(), |xs, layer| match layer {
            Layer::Conv(conv) => conv.forward(&xs),
            Layer::Resnet(block) => block.forward(&xs),
            Layer::EluConv(conv) => conv.forward(&xs.elu(ELU_ALPHA)?),
            Layer::EluUpsample(conv) => conv.forward(&xs.elu(ELU_ALPHA)?),
        })
    }
}

enum Projections {
    Split { q: Linear, k: Linear, v: Linear },
    Fused(Linear),
}

enum StepNorm {
    Layer(LayerNorm),
    Rms(RmsNorm),
}

impl Module for StepNorm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Layer(norm) => norm.forward(xs),
            Self::Rms(norm) => norm.forward(xs),
        }
    }
}

struct TransformerLayer {
    input_norm: StepNorm,
    post_norm: StepNorm,
    qkv: Projections,
    o: Linear,
    gate: Option<Linear>,
    fc1: Linear,
    fc2: Linear,
    attn_scale: Tensor,
    mlp_scale: Tensor,
}

pub(crate) struct TransformerShape {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub act: Activation,
    /// Llama's layer: RMS norms and a gated MLP.
    pub gated: bool,
    pub eps: f64,
    pub theta: f64,
    pub max_positions: usize,
    /// The steps each one reads, itself among them; unset, all before it.
    pub window: Option<usize>,
}

/// What a transformer keeps of the steps it has read: each layer's keys and values its window still reaches.
#[derive(Default)]
pub(crate) struct TransformerState {
    layers: Vec<(Tensor, Tensor)>,
    read: usize,
}

/// The causal transformer on either side of the quantizer, over `(1, steps, hidden)`.
pub(crate) struct Transformer {
    layers: Vec<TransformerLayer>,
    rotary: RotaryEmbedding,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    act: Activation,
    window: Option<usize>,
    names: Names,
}

impl Transformer {
    /// `vb` holds `layers`.
    pub(crate) fn new(
        shape: &TransformerShape,
        names: Names,
        vb: &ShardedVarBuilder,
        device: &Device,
    ) -> Result<Self> {
        let hidden = shape.hidden;
        let inner = shape.heads * shape.head_dim;
        let kv = shape.kv_heads * shape.head_dim;
        let gated = shape.gated;
        let norm = |vb: ShardedVarBuilder| -> Result<StepNorm> {
            if gated {
                return Ok(StepNorm::Rms(RmsNorm::new(hidden, shape.eps, vb)?));
            }
            Ok(StepNorm::Layer(LayerNorm::new(
                vb.get(hidden, "weight")?,
                vb.get(hidden, "bias")?,
                shape.eps,
            )))
        };
        let in_proj = match names {
            Names::Moshi => "in_proj_weight",
            _ => "in_proj.weight",
        };
        let layers = (0..shape.layers)
            .map(|i| {
                let vb = vb.pp("layers").pp(i);
                let attn = vb.pp("self_attn");
                let up = |vb: ShardedVarBuilder| linear(hidden, shape.intermediate, false, &vb);
                let down = |vb: ShardedVarBuilder| linear(shape.intermediate, hidden, false, &vb);
                Ok(match names {
                    Names::Transformers => TransformerLayer {
                        input_norm: norm(vb.pp("input_layernorm"))?,
                        post_norm: norm(vb.pp("post_attention_layernorm"))?,
                        qkv: Projections::Split {
                            q: linear(hidden, inner, false, &attn.pp("q_proj"))?,
                            k: linear(hidden, kv, false, &attn.pp("k_proj"))?,
                            v: linear(hidden, kv, false, &attn.pp("v_proj"))?,
                        },
                        o: linear(inner, hidden, false, &attn.pp("o_proj"))?,
                        gate: gated
                            .then(|| up(vb.pp("mlp").pp("gate_proj")))
                            .transpose()?,
                        fc1: up(vb.pp("mlp").pp(if gated { "up_proj" } else { "fc1" }))?,
                        fc2: down(vb.pp("mlp").pp(if gated { "down_proj" } else { "fc2" }))?,
                        attn_scale: vb.pp("self_attn_layer_scale").get(hidden, "scale")?,
                        mlp_scale: vb.pp("mlp_layer_scale").get(hidden, "scale")?,
                    },
                    Names::Kyutai | Names::Moshi => TransformerLayer {
                        input_norm: norm(vb.pp("norm1"))?,
                        post_norm: norm(vb.pp("norm2"))?,
                        // llama.cpp's converter splits it
                        qkv: if attn.contains_tensor(in_proj) {
                            let qkv = attn.get((inner + 2 * kv, hidden), in_proj)?;
                            Projections::Fused(Linear::new(qkv, None))
                        } else {
                            Projections::Split {
                                q: linear(hidden, inner, false, &attn.pp("q_proj"))?,
                                k: linear(hidden, kv, false, &attn.pp("k_proj"))?,
                                v: linear(hidden, kv, false, &attn.pp("v_proj"))?,
                            }
                        },
                        o: linear(inner, hidden, false, &attn.pp("out_proj"))?,
                        gate: None,
                        fc1: up(vb.pp("linear1"))?,
                        fc2: down(vb.pp("linear2"))?,
                        attn_scale: vb.pp("layer_scale_1").get(hidden, "scale")?,
                        mlp_scale: vb.pp("layer_scale_2").get(hidden, "scale")?,
                    },
                    Names::Fish => {
                        let (attn, mlp) = (vb.pp("attention"), vb.pp("feed_forward"));
                        TransformerLayer {
                            input_norm: norm(vb.pp("attention_norm"))?,
                            post_norm: norm(vb.pp("ffn_norm"))?,
                            qkv: Projections::Fused(linear(
                                hidden,
                                inner + 2 * kv,
                                false,
                                &attn.pp("wqkv"),
                            )?),
                            o: linear(inner, hidden, false, &attn.pp("wo"))?,
                            gate: Some(up(mlp.pp("w1"))?),
                            fc1: up(mlp.pp("w3"))?,
                            fc2: down(mlp.pp("w2"))?,
                            attn_scale: vb.pp("attention_layer_scale").get(hidden, "gamma")?,
                            mlp_scale: vb.pp("ffn_layer_scale").get(hidden, "gamma")?,
                        }
                    }
                })
            })
            .collect::<Result<_>>()?;
        #[allow(clippy::cast_possible_truncation)]
        let theta = shape.theta as f32;
        Ok(Self {
            layers,
            rotary: RotaryEmbedding::new(
                theta,
                shape.head_dim,
                shape.max_positions,
                device,
                names == Names::Transformers,
                vb.dtype(),
            )?,
            heads: shape.heads,
            kv_heads: shape.kv_heads,
            head_dim: shape.head_dim,
            act: shape.act,
            window: shape.window,
            names,
        })
    }

    fn qkv(&self, projections: &Projections, xs: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        match projections {
            Projections::Split { q, k, v } => Ok((q.forward(xs)?, k.forward(xs)?, v.forward(xs)?)),
            Projections::Fused(qkv) => {
                let qkv = qkv.forward(xs)?;
                let (q, kv) = (self.heads * self.head_dim, self.kv_heads * self.head_dim);
                Ok((
                    qkv.narrow(D::Minus1, 0, q)?,
                    qkv.narrow(D::Minus1, q, kv)?,
                    qkv.narrow(D::Minus1, q + kv, kv)?,
                ))
            }
        }
    }

    /// Over the steps after those `state` has read, or over a whole sequence without one.
    pub(crate) fn run(
        &self,
        xs: &Tensor,
        mut state: Option<&mut TransformerState>,
    ) -> Result<Tensor> {
        let (b, seq, _) = xs.dims3()?;
        let (past, read) = state.as_mut().map_or_else(Default::default, |state| {
            state.read += seq;
            (std::mem::take(&mut state.layers), state.read - seq)
        });
        let held = past.first().map_or(Ok(0), |(k, _)| k.dim(2))?;
        let before = [held];
        let mut past = past.into_iter();
        let shape = Tensor::zeros((b, seq), DType::U32, xs.device())?;
        let mask = CausalMasker.make_causal_mask(
            &shape,
            &before.as_slice(),
            xs.dtype(),
            &CausalMaskConfig {
                sliding_window: self.window,
                force_custom: true,
            },
        )?;
        let (cos, sin) = self.rotary.get_cos_sin()?;
        let (cos, sin) = (cos.narrow(0, read, seq)?, sin.narrow(0, read, seq)?);
        #[allow(clippy::cast_precision_loss)]
        let params = SdpaParams {
            n_kv_groups: self.heads / self.kv_heads,
            sliding_window: None,
            softcap: None,
            softmax_scale: 1.0 / (self.head_dim as f32).sqrt(),
            sinks: None,
            chunk: None,
        };
        let heads = |t: Tensor| -> Result<Tensor> {
            t.reshape((b, seq, (), self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let mut xs = xs.clone();
        for layer in &self.layers {
            let h = layer.input_norm.forward(&xs)?;
            let (q, k, v) = self.qkv(&layer.qkv, &h)?;
            let (q, k) = apply_rotary_preselected_qk(
                &heads(q)?,
                &heads(k)?,
                &cos,
                &sin,
                self.names == Names::Transformers,
            )?;
            let (mut k, mut v) = (k, heads(v)?);
            if let Some((past_k, past_v)) = past.next() {
                k = Tensor::cat(&[&past_k, &k], 2)?;
                v = Tensor::cat(&[&past_v, &v], 2)?;
            }
            if let Some(state) = &mut state {
                // the next step reads itself and what is kept
                let kept = self.window.map_or(held + seq, |w| (held + seq).min(w - 1));
                let tail = |xs: &Tensor| xs.narrow(2, held + seq - kept, kept)?.contiguous();
                state.layers.push((tail(&k)?, tail(&v)?));
            }
            let attn =
                Sdpa.run_attention(&q, &k, &v, &mask, Some(&FlashParams::empty(false)), &params)?;
            let attn = attn
                .transpose(1, 2)?
                .reshape((b, seq, self.heads * self.head_dim))?;
            xs = (xs + layer.o.forward(&attn)?.broadcast_mul(&layer.attn_scale)?)?;
            let h = layer.post_norm.forward(&xs)?;
            let h = match &layer.gate {
                Some(gate) => (self.act.forward(&gate.forward(&h)?)? * layer.fc1.forward(&h)?)?,
                None => self.act.forward(&layer.fc1.forward(&h)?)?,
            };
            let h = layer.fc2.forward(&h)?;
            xs = (xs + h.broadcast_mul(&layer.mlp_scale)?)?;
        }
        Ok(xs)
    }
}

impl Module for Transformer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.run(xs, None)
    }
}

/// The first `count` codebooks of a quantizer's half, each `(codes, dim)`: `size`, or the file's own without one.
fn tables(
    count: usize,
    size: Option<(usize, usize)>,
    vb: &ShardedVarBuilder,
) -> Result<Vec<Tensor>> {
    let vb = vb.pp("vq");
    // the tables themselves, which llama.cpp's converter stacks
    if !vb.contains_tensor("layers.0._codebook.embedding_sum") {
        let tables = vb.get_unchecked("codebooks")?;
        if let Some((codes, dim)) = size
            && tables.dims()[1..] != [codes, dim]
        {
            inference_tensor::bail!("codebooks are {:?}, not {codes} by {dim}", tables.dims())
        }
        return (0..count).map(|i| tables.get(i)?.contiguous()).collect();
    }
    let book = |i: usize| -> Result<Tensor> {
        let vb = vb.pp("layers").pp(i).pp("_codebook");
        let (usage, sum) = match size {
            Some((codes, dim)) => (
                vb.get(codes, "cluster_usage")?,
                vb.get((codes, dim), "embedding_sum")?,
            ),
            None => (
                vb.get_unchecked("cluster_usage")?,
                vb.get_unchecked("embedding_sum")?,
            ),
        };
        let usage = usage.clamp(CLUSTER_USAGE_EPS, f64::INFINITY)?;
        sum.broadcast_div(&usage.unsqueeze(1)?)
    };
    (0..count).map(book).collect()
}

/// One half of the split residual quantizer: codebooks summed, then a 1x1 conv out.
pub(crate) struct Rvq {
    codebooks: Vec<Embedding>,
    // (out, in, 1), applied as a matmul over the codebook width
    output_proj: Tensor,
}

impl Rvq {
    /// The first `count` codebooks, each `(codes, dim)`, onto `out` channels.
    pub(crate) fn new(
        count: usize,
        (codes, dim): (usize, usize),
        out: usize,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let tables = tables(count, Some((codes, dim)), vb)?;
        Ok(Self {
            codebooks: tables
                .into_iter()
                .map(|table| Embedding::new(table, dim))
                .collect(),
            output_proj: vb.get((out, dim, 1), "output_proj.weight")?.squeeze(2)?,
        })
    }

    /// Codes `(count, frames)` to `(1, out, frames)`.
    pub(crate) fn decode(&self, codes: &Tensor) -> Result<Tensor> {
        let mut sum: Option<Tensor> = None;
        for (i, book) in self.codebooks.iter().enumerate() {
            let e = book.forward(&codes.get(i)?)?;
            sum = Some(match sum {
                Some(s) => (s + e)?,
                None => e,
            });
        }
        let sum = sum.expect("a codebook");
        self.output_proj.matmul(&sum.t()?)?.unsqueeze(0)
    }
}
