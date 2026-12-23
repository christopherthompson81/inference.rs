//! InternViT vision tower for InternVL 2.5 / 3 / 3.5:
//! - CLS token + learned position embeddings
//! - 300M variant (LayerNorm) and 6B variant (RMSNorm + QK norm)
//! - Fused `attn.qkv` with bias and per-block layer scale (`ls1` / `ls2`)
//! - Pixel shuffle (`downsample_ratio`, default 0.5 -> 4x token reduction)
//! - `mlp1` projector: `LayerNorm(eps 1e-5) -> Linear -> GELU -> Linear`

use inference_quant::{Convolution, ShardedVarBuilder};
use inference_tensor::nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module};
use inference_tensor::{D, Result, Tensor};

use crate::{
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    layers::{self, RmsNorm},
    utils::unvarbuilder::UnVarBuilder,
};

use super::config::InternVitConfig;

enum VitNorm {
    Layer(LayerNorm),
    Rms(RmsNorm),
}

impl VitNorm {
    fn new(size: usize, eps: f64, use_rms: bool, vb: ShardedVarBuilder) -> Result<Self> {
        if use_rms {
            Ok(Self::Rms(RmsNorm::new(size, eps, vb)?))
        } else {
            Ok(Self::Layer(layers::layer_norm(size, eps, vb)?))
        }
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Layer(l) => l.forward(xs),
            Self::Rms(r) => r.forward(xs),
        }
    }

    fn add_residual(&self, uvb: UnVarBuilder) {
        match self {
            Self::Layer(l) => uvb.add(l),
            Self::Rms(r) => uvb.add(r),
        }
    }
}

struct InternVitAttn {
    qkv: Linear,
    proj: Linear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl InternVitAttn {
    fn new(cfg: &InternVitConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        let (q_norm, k_norm) = if cfg.qk_normalization {
            (
                Some(RmsNorm::new(h, cfg.layer_norm_eps, vb.pp("q_norm"))?),
                Some(RmsNorm::new(h, cfg.layer_norm_eps, vb.pp("k_norm"))?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            qkv: layers::linear(h, h * 3, vb.pp("qkv"))?,
            proj: layers::linear(h, h, vb.pp("proj"))?,
            q_norm,
            k_norm,
            num_heads: cfg.num_attention_heads,
            head_dim,
            scale,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, h) = xs.dims3()?;
        let qkv = self.qkv.forward(xs)?;
        let mut q = qkv.narrow(D::Minus1, 0, h)?;
        let mut k = qkv.narrow(D::Minus1, h, h)?;
        let v = qkv.narrow(D::Minus1, h * 2, h)?;
        if let (Some(qn), Some(kn)) = (&self.q_norm, &self.k_norm) {
            q = qn.forward(&q)?;
            k = kn.forward(&k)?;
        }
        let q = q
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(
                &q,
                &k,
                &v,
                &AttentionMask::None,
                Some(&FlashParams::empty(false)),
                &params,
            )?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, h))?;
        self.proj.forward(&attn)
    }
}

struct InternVitLayer {
    norm1: VitNorm,
    attn: InternVitAttn,
    ls1: Tensor,
    norm2: VitNorm,
    fc1: Linear,
    fc2: Linear,
    ls2: Tensor,
}

impl InternVitLayer {
    fn new(cfg: &InternVitConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        Ok(Self {
            norm1: VitNorm::new(h, cfg.layer_norm_eps, cfg.use_rms_norm, vb.pp("norm1"))?,
            attn: InternVitAttn::new(cfg, vb.pp("attn"))?,
            ls1: vb.get(h, "ls1")?,
            norm2: VitNorm::new(h, cfg.layer_norm_eps, cfg.use_rms_norm, vb.pp("norm2"))?,
            fc1: layers::linear(h, cfg.intermediate_size, vb.pp("mlp").pp("fc1"))?,
            fc2: layers::linear(cfg.intermediate_size, h, vb.pp("mlp").pp("fc2"))?,
            ls2: vb.get(h, "ls2")?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let a = self
            .attn
            .forward(&self.norm1.forward(xs)?)?
            .broadcast_mul(&self.ls1)?;
        let h = (xs + a)?;
        let m = self
            .fc2
            .forward(&self.fc1.forward(&self.norm2.forward(&h)?)?.gelu()?)?
            .broadcast_mul(&self.ls2)?;
        h + m
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        self.norm1.add_residual(uvb.pp("norm1"));
        self.norm2.add_residual(uvb.pp("norm2"));
    }
}

pub struct InternVitModel {
    patch_embedding: Conv2d,
    class_embedding: Tensor,
    position_embedding: Tensor,
    layers: Vec<InternVitLayer>,
    mlp1_norm: LayerNorm,
    mlp1_fc1: Linear,
    mlp1_fc2: Linear,
    shuffle_factor: usize,
    hidden_size: usize,
}

impl InternVitModel {
    pub fn new(
        cfg: &InternVitConfig,
        text_hidden_size: usize,
        vb_vit: ShardedVarBuilder,
        vb_mlp1: ShardedVarBuilder,
    ) -> Result<Self> {
        let conv_cfg = Conv2dConfig {
            padding: 0,
            stride: cfg.patch_size,
            dilation: 1,
            groups: 1,
        };
        let vb_e = vb_vit.pp("embeddings");
        let patch_embedding = layers::conv2d(
            cfg.num_channels,
            cfg.hidden_size,
            cfg.patch_size,
            conv_cfg,
            vb_e.pp("patch_embedding"),
        )?;
        let side = cfg.grid_side();
        let num_pos = side * side + 1;
        let class_embedding = vb_e.get((1, 1, cfg.hidden_size), "class_embedding")?;
        let position_embedding = vb_e.get((1, num_pos, cfg.hidden_size), "position_embedding")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(InternVitLayer::new(
                cfg,
                vb_vit.pp("encoder").pp("layers").pp(i),
            )?);
        }
        let merged = cfg.merged_dim();
        Ok(Self {
            patch_embedding,
            class_embedding,
            position_embedding,
            layers,
            mlp1_norm: layers::layer_norm(merged, 1e-5, vb_mlp1.pp("0"))?,
            mlp1_fc1: layers::linear(merged, text_hidden_size, vb_mlp1.pp("1"))?,
            mlp1_fc2: layers::linear(text_hidden_size, text_hidden_size, vb_mlp1.pp("3"))?,
            shuffle_factor: cfg.shuffle_factor(),
            hidden_size: cfg.hidden_size,
        })
    }

    /// Forward tile batch `[batch, channels, height, width]` -> `[batch * merged_tokens, text_hidden_size]`.
    pub fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let conv = Convolution.forward_2d(&self.patch_embedding, pixel_values)?;
        let (b, c, gh, gw) = conv.dims4()?;
        let patches = conv
            .reshape((b, c, gh * gw))?
            .transpose(1, 2)?
            .contiguous()?;
        let dtype = patches.dtype();
        let cls = self
            .class_embedding
            .expand((b, 1, self.hidden_size))?
            .to_dtype(dtype)?;
        let mut xs = Tensor::cat(&[cls, patches], 1)?
            .broadcast_add(&self.position_embedding.to_dtype(dtype)?)?;
        for layer in &self.layers {
            xs = layer.forward(&xs)?;
        }
        // Drop CLS token and apply spatial pixel shuffle.
        let tok = xs.narrow(1, 1, gh * gw)?;
        let f = self.shuffle_factor;
        let mh = gh / f;
        let mw = gw / f;
        let shuffled = tok
            .reshape((b, mh, f, mw, f, self.hidden_size))?
            .permute((0, 1, 3, 2, 4, 5))?
            .contiguous()?
            .reshape((b * mh * mw, f * f * self.hidden_size))?;
        let h = self.mlp1_norm.forward(&shuffled)?;
        let h = self.mlp1_fc1.forward(&h)?.gelu()?;
        self.mlp1_fc2.forward(&h)
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(uvb.pp("encoder").pp("layers").pp(i));
        }
        uvb.to_safetensors()
    }
}
