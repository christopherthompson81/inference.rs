use inference_tensor::nn::{Activation, LayerNorm, VarBuilder};
use inference_tensor::{Device, Module, Result, Tensor};

use super::config::PPDocLayoutV3Config;
use crate::layers::{ConvNorm, ConvNormSpec, Linear, RTDETR_CONV, linear};

const CSP_BLOCKS: usize = 3;

/// Multi-head self-attention where the position embedding is added to queries and keys only.
pub struct SelfAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    heads: usize,
    head_dim: usize,
}

impl SelfAttention {
    pub fn new(hidden: usize, heads: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            q: linear(hidden, hidden, vb.pp("q_proj"))?,
            k: linear(hidden, hidden, vb.pp("k_proj"))?,
            v: linear(hidden, hidden, vb.pp("v_proj"))?,
            o: linear(hidden, hidden, vb.pp("out_proj"))?,
            heads,
            head_dim: hidden / heads,
        })
    }

    pub fn forward(&self, xs: &Tensor, pos: Option<&Tensor>) -> Result<Tensor> {
        let (b, n, c) = xs.dims3()?;
        let qk_in = match pos {
            Some(p) => xs.broadcast_add(p)?,
            None => xs.clone(),
        };
        let split = |t: Tensor| {
            t.reshape((b, n, self.heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = split(self.q.forward(&qk_in)?)?;
        let k = split(self.k.forward(&qk_in)?)?;
        let v = split(self.v.forward(xs)?)?;
        let scale = (self.head_dim as f64).powf(-0.5);
        let attn = (q.matmul(&k.t()?)? * scale)?;
        let attn = inference_tensor::nn::ops::softmax_last_dim(&attn)?;
        let out = attn.matmul(&v)?.transpose(1, 2)?.reshape((b, n, c))?;
        self.o.forward(&out)
    }
}

pub struct Mlp {
    fc1: Linear,
    fc2: Linear,
    act: Activation,
}

impl Mlp {
    pub fn new(hidden: usize, ffn: usize, act: Activation, vb: &VarBuilder) -> Result<Self> {
        Ok(Self {
            fc1: linear(hidden, ffn, vb.pp("fc1"))?,
            fc2: linear(ffn, hidden, vb.pp("fc2"))?,
            act,
        })
    }
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.fc2.forward(&self.act.forward(&self.fc1.forward(xs)?)?)
    }
}

/// Post-norm transformer layer (`normalize_before=False` in every released config).
struct EncoderLayer {
    self_attn: SelfAttention,
    self_attn_norm: LayerNorm,
    mlp: Mlp,
    final_norm: LayerNorm,
}

impl EncoderLayer {
    fn new(cfg: &PPDocLayoutV3Config, vb: VarBuilder) -> Result<Self> {
        let h = cfg.encoder_hidden_dim;
        Ok(Self {
            self_attn: SelfAttention::new(h, cfg.encoder_attention_heads, vb.pp("self_attn"))?,
            self_attn_norm: inference_tensor::nn::layer_norm(
                h,
                cfg.layer_norm_eps,
                vb.pp("self_attn_layer_norm"),
            )?,
            mlp: Mlp::new(h, cfg.encoder_ffn_dim, cfg.encoder_activation_function, &vb)?,
            final_norm: inference_tensor::nn::layer_norm(
                h,
                cfg.layer_norm_eps,
                vb.pp("final_layer_norm"),
            )?,
        })
    }

    fn forward(&self, xs: &Tensor, pos: &Tensor) -> Result<Tensor> {
        let xs = self
            .self_attn_norm
            .forward(&(xs + self.self_attn.forward(xs, Some(pos))?)?)?;
        self.final_norm.forward(&(&xs + self.mlp.forward(&xs)?)?)
    }
}

/// `[sin_h | cos_h | sin_w | cos_w]` per position, row-major; computed in f64 like the reference.
pub fn sine_pos_embed_2d(
    h: usize,
    w: usize,
    dim: usize,
    temperature: f64,
    dev: &Device,
) -> Result<Tensor> {
    let pos_dim = dim / 4;
    let omega: Vec<f64> = (0..pos_dim)
        .map(|i| 1.0 / temperature.powf(i as f64 / pos_dim as f64))
        .collect();
    let mut data = Vec::with_capacity(h * w * dim);
    for y in 0..h {
        for x in 0..w {
            let (y, x) = (y as f64, x as f64);
            data.extend(omega.iter().map(|o| (y * o).sin() as f32));
            data.extend(omega.iter().map(|o| (y * o).cos() as f32));
            data.extend(omega.iter().map(|o| (x * o).sin() as f32));
            data.extend(omega.iter().map(|o| (x * o).cos() as f32));
        }
    }
    Tensor::from_vec(data, (1, h * w, dim), dev)
}

struct Aifi {
    layers: Vec<EncoderLayer>,
    pos: Tensor,
}

impl Aifi {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = xs.dims4()?;
        // candle CPU batched matmul is wrong for items > 0 when lhs is a transposed view, so materialize
        let mut hs = xs.flatten_from(2)?.transpose(1, 2)?.contiguous()?;
        for l in &self.layers {
            hs = l.forward(&hs, &self.pos)?;
        }
        hs.transpose(1, 2)?.reshape((b, c, h, w))
    }
}

struct CspRepLayer {
    conv1: ConvNorm,
    conv2: ConvNorm,
    /// RepVGG blocks, each re-parameterized into one 3x3 conv.
    bottlenecks: Vec<ConvNorm>,
}

impl CspRepLayer {
    fn new(cfg: &PPDocLayoutV3Config, vb: VarBuilder) -> Result<Self> {
        let out_c = cfg.encoder_hidden_dim;
        let in_c = out_c * 2;
        let hidden = (out_c as f64 * cfg.hidden_expansion) as usize;
        if hidden != out_c {
            inference_tensor::bail!("hidden_expansion != 1.0 (conv3) is not supported");
        }
        let act = cfg.activation_function;
        let bottlenecks = (0..CSP_BLOCKS)
            .map(|i| {
                let vb = vb.pp("bottlenecks").pp(i);
                ConvNormSpec::new(hidden, hidden, 3)
                    .act(act)
                    .names(RTDETR_CONV)
                    .eps(cfg.batch_norm_eps)
                    .load_with_1x1(
                        ConvNormSpec::new(hidden, hidden, 1)
                            .names(RTDETR_CONV)
                            .eps(cfg.batch_norm_eps),
                        vb.pp("conv1"),
                        vb.pp("conv2"),
                    )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            conv1: ConvNormSpec::new(in_c, hidden, 1)
                .act(act)
                .names(RTDETR_CONV)
                .eps(cfg.batch_norm_eps)
                .load(vb.pp("conv1"))?,
            conv2: ConvNormSpec::new(in_c, hidden, 1)
                .act(act)
                .names(RTDETR_CONV)
                .eps(cfg.batch_norm_eps)
                .load(vb.pp("conv2"))?,
            bottlenecks,
        })
    }
}

impl Module for CspRepLayer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut h1 = self.conv1.forward(xs)?;
        for b in &self.bottlenecks {
            h1 = b.forward(&h1)?;
        }
        h1 + self.conv2.forward(xs)?
    }
}

enum ScaleLayer {
    Conv(ConvNorm),
    Up2x,
}

/// Mask-feature FPN: per-level conv(+2x bilinear) heads summed at the finest stride.
struct MaskFeatFpn {
    scale_heads: Vec<Vec<ScaleLayer>>,
    output_conv: ConvNorm,
}

impl MaskFeatFpn {
    fn new(
        in_c: usize,
        strides: &[usize],
        feat_c: usize,
        out_c: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        if strides.windows(2).any(|w| w[0] > w[1]) {
            inference_tensor::bail!("mask feature FPN expects ascending feat_strides");
        }
        let base = strides[0];
        let mut scale_heads = Vec::with_capacity(strides.len());
        for (i, &s) in strides.iter().enumerate() {
            let head_len = ((s as f64).log2() - (base as f64).log2()).max(1.0) as usize;
            let vbh = vb.pp("scale_heads").pp(i).pp("layers");
            let mut layers = Vec::new();
            for k in 0..head_len {
                let ic = if k == 0 { in_c } else { feat_c };
                let idx = layers.len();
                layers.push(ScaleLayer::Conv(
                    ConvNormSpec::new(ic, feat_c, 3)
                        .act(Activation::Silu)
                        .load(vbh.pp(idx))?,
                ));
                if s != base {
                    layers.push(ScaleLayer::Up2x);
                }
            }
            scale_heads.push(layers);
        }
        Ok(Self {
            scale_heads,
            output_conv: ConvNormSpec::new(feat_c, out_c, 3)
                .act(Activation::Silu)
                .load(vb.pp("output_conv"))?,
        })
    }

    fn head(&self, i: usize, xs: &Tensor) -> Result<Tensor> {
        let mut xs = xs.clone();
        for l in &self.scale_heads[i] {
            xs = match l {
                ScaleLayer::Conv(c) => c.forward(&xs)?,
                ScaleLayer::Up2x => {
                    let (_, _, h, w) = xs.dims4()?;
                    xs.upsample_bilinear2d(h * 2, w * 2, false)?
                }
            };
        }
        Ok(xs)
    }

    fn forward(&self, feats: &[Tensor]) -> Result<Tensor> {
        let mut out = self.head(0, &feats[0])?;
        let (_, _, h, w) = out.dims4()?;
        for (i, f) in feats.iter().enumerate().skip(1) {
            let mut y = self.head(i, f)?;
            if y.dims4()?.2 != h || y.dims4()?.3 != w {
                y = y.upsample_bilinear2d(h, w, false)?;
            }
            out = (out + y)?;
        }
        self.output_conv.forward(&out)
    }
}

pub struct EncoderOutput {
    /// PAN outputs, finest stride first.
    pub feats: Vec<Tensor>,
    /// `(b, num_prototypes, H/4, W/4)`, when the encoder has a mask branch.
    pub mask_feat: Option<Tensor>,
}

/// PP-DocLayoutV3's mask prototypes from the PAN outputs and the stride-4 backbone feature.
struct MaskBranch {
    feature_head: MaskFeatFpn,
    lateral: ConvNorm,
    out_conv: ConvNorm,
    out_proj: inference_tensor::nn::Conv2d,
}

impl MaskBranch {
    fn new(
        cfg: &PPDocLayoutV3Config,
        feat_c: usize,
        mask_c: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let vbo = vb.pp("encoder_mask_output");
        Ok(Self {
            feature_head: MaskFeatFpn::new(
                cfg.encoder_hidden_dim,
                &cfg.feat_strides,
                feat_c,
                mask_c,
                vb.pp("mask_feature_head"),
            )?,
            lateral: ConvNormSpec::new(cfg.x4_feat_dim, mask_c, 3)
                .act(Activation::Silu)
                .load(vb.pp("encoder_mask_lateral"))?,
            out_conv: ConvNormSpec::new(mask_c, mask_c, 3)
                .act(Activation::Silu)
                .load(vbo.pp("base_conv"))?,
            out_proj: inference_tensor::nn::conv2d(
                mask_c,
                cfg.num_prototypes,
                1,
                Default::default(),
                vbo.pp("conv"),
            )?,
        })
    }

    fn forward(&self, pan: &[Tensor], x4_feat: &Tensor) -> Result<Tensor> {
        let mask_feat = self.feature_head.forward(pan)?;
        let (_, _, mh, mw) = mask_feat.dims4()?;
        let mask_feat = mask_feat.upsample_bilinear2d(mh * 2, mw * 2, false)?;
        let mask_feat = (mask_feat + self.lateral.forward(x4_feat)?)?;
        self.out_proj.forward(&self.out_conv.forward(&mask_feat)?)
    }
}

pub struct HybridEncoder {
    aifi: Vec<(usize, Aifi)>,
    lateral_convs: Vec<ConvNorm>,
    fpn_blocks: Vec<CspRepLayer>,
    downsample_convs: Vec<ConvNorm>,
    pan_blocks: Vec<CspRepLayer>,
    mask: Option<MaskBranch>,
}

impl HybridEncoder {
    /// `aifi_hw` is the spatial size of each `encode_proj_layers` level, used to precompute its position embedding.
    pub fn new(
        cfg: &PPDocLayoutV3Config,
        aifi_hw: &[(usize, usize)],
        vb: VarBuilder,
    ) -> Result<Self> {
        let h = cfg.encoder_hidden_dim;
        let act = cfg.activation_function;
        let aifi = cfg
            .encode_proj_layers
            .iter()
            .zip(aifi_hw)
            .enumerate()
            .map(|(i, (&lvl, &(ah, aw)))| {
                let vb = vb.pp("encoder").pp(i).pp("layers");
                let layers = (0..cfg.encoder_layers)
                    .map(|j| EncoderLayer::new(cfg, vb.pp(j)))
                    .collect::<Result<Vec<_>>>()?;
                let pos =
                    sine_pos_embed_2d(ah, aw, h, cfg.positional_encoding_temperature, vb.device())?;
                Ok((lvl, Aifi { layers, pos }))
            })
            .collect::<Result<Vec<_>>>()?;
        let n = cfg.encoder_in_channels.len() - 1;
        let mut lateral_convs = Vec::with_capacity(n);
        let mut fpn_blocks = Vec::with_capacity(n);
        let mut downsample_convs = Vec::with_capacity(n);
        let mut pan_blocks = Vec::with_capacity(n);
        for i in 0..n {
            lateral_convs.push(
                ConvNormSpec::new(h, h, 1)
                    .act(act)
                    .names(RTDETR_CONV)
                    .eps(cfg.batch_norm_eps)
                    .load(vb.pp("lateral_convs").pp(i))?,
            );
            fpn_blocks.push(CspRepLayer::new(cfg, vb.pp("fpn_blocks").pp(i))?);
            downsample_convs.push(
                ConvNormSpec::new(h, h, 3)
                    .stride(2)
                    .act(act)
                    .names(RTDETR_CONV)
                    .eps(cfg.batch_norm_eps)
                    .load(vb.pp("downsample_convs").pp(i))?,
            );
            pan_blocks.push(CspRepLayer::new(cfg, vb.pp("pan_blocks").pp(i))?);
        }
        let mask = match cfg.mask_feature_channels[..] {
            [] => None,
            [feat_c, mask_c] => Some(MaskBranch::new(cfg, feat_c, mask_c, vb)?),
            _ => inference_tensor::bail!("mask_feature_channels must have two entries or none"),
        };
        Ok(Self {
            aifi,
            lateral_convs,
            fpn_blocks,
            downsample_convs,
            pan_blocks,
            mask,
        })
    }

    /// `x4_feat` is the stride-4 backbone feature the mask branch reads; `None` without one.
    pub fn forward(
        &self,
        mut feats: Vec<Tensor>,
        x4_feat: Option<&Tensor>,
    ) -> Result<EncoderOutput> {
        for (lvl, aifi) in &self.aifi {
            feats[*lvl] = aifi.forward(&feats[*lvl])?;
        }
        let n = self.lateral_convs.len();

        // top-down: `fpn` ends up coarsest first, like the reference before its reverse()
        let mut fpn = vec![feats[n].clone()];
        for i in 0..n {
            let top = self.lateral_convs[i].forward(fpn.last().unwrap())?;
            *fpn.last_mut().unwrap() = top.clone();
            let (_, _, th, tw) = top.dims4()?;
            let up = top.upsample_nearest2d(th * 2, tw * 2)?;
            let fused = Tensor::cat(&[&up, &feats[n - i - 1]], 1)?;
            fpn.push(self.fpn_blocks[i].forward(&fused)?);
        }
        fpn.reverse();

        let mut pan = vec![fpn[0].clone()];
        for i in 0..n {
            let down = self.downsample_convs[i].forward(pan.last().unwrap())?;
            let fused = Tensor::cat(&[&down, &fpn[i + 1]], 1)?;
            pan.push(self.pan_blocks[i].forward(&fused)?);
        }

        let mask_feat = match (&self.mask, x4_feat) {
            (Some(mask), Some(x4)) => Some(mask.forward(&pan, x4)?),
            (Some(_), None) => {
                inference_tensor::bail!("the mask branch needs the stride-4 feature")
            }
            (None, _) => None,
        };
        Ok(EncoderOutput {
            feats: pan,
            mask_feat,
        })
    }
}
