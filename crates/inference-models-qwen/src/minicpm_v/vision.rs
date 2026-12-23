//! MiniCPM-V 4.6 / 4.7 / MiniCPM-OCR 1.0 vision encoder:
//! SigLIP body with an optional mid-layer 2x2 window self-attention + downsample MLP merger
//! (inserted after `insert_layer_id`, skipped in `"4x"` mode), followed by a final
//! `DownsampleMLP` merger with erf GELU.

use inference_quant::{Convolution, ShardedVarBuilder};
use inference_tensor::nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module};
use inference_tensor::{DType, Result, Tensor};

use crate::{
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    layers,
    utils::unvarbuilder::UnVarBuilder,
};

use super::config::MiniCpmVVisionConfig;

struct SiglipAttn {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl SiglipAttn {
    fn new(hidden: usize, num_heads: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let head_dim = hidden / num_heads;
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        Ok(Self {
            q_proj: layers::linear(hidden, hidden, vb.pp("q_proj"))?,
            k_proj: layers::linear(hidden, hidden, vb.pp("k_proj"))?,
            v_proj: layers::linear(hidden, hidden, vb.pp("v_proj"))?,
            out_proj: layers::linear(hidden, hidden, vb.pp("out_proj"))?,
            num_heads,
            head_dim,
            scale,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(xs)?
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
            .reshape((b, s, self.num_heads * self.head_dim))?;
        self.out_proj.forward(&attn)
    }
}

struct SiglipLayer {
    norm1: LayerNorm,
    attn: SiglipAttn,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl SiglipLayer {
    fn new(cfg: &MiniCpmVVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        Ok(Self {
            norm1: layers::layer_norm(h, cfg.layer_norm_eps, vb.pp("layer_norm1"))?,
            attn: SiglipAttn::new(h, cfg.num_attention_heads, vb.pp("self_attn"))?,
            norm2: layers::layer_norm(h, cfg.layer_norm_eps, vb.pp("layer_norm2"))?,
            fc1: layers::linear(h, cfg.intermediate_size, vb.pp("mlp").pp("fc1"))?,
            fc2: layers::linear(cfg.intermediate_size, h, vb.pp("mlp").pp("fc2"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = (xs + self.attn.forward(&self.norm1.forward(xs)?)?)?;
        let m = self
            .fc2
            .forward(&self.fc1.forward(&self.norm2.forward(&h)?)?.gelu_erf()?)?;
        h + m
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("layer_norm1").add(&self.norm1);
        uvb.pp("layer_norm2").add(&self.norm2);
    }
}

/// 2x2 spatial downsample MLP with erf GELU.
struct DownsampleMlp {
    norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    in_dim: usize,
}

impl DownsampleMlp {
    fn new(hidden: usize, out_dim: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        let merged = hidden * 4;
        Ok(Self {
            norm: layers::layer_norm(merged, eps, vb.pp("norm"))?,
            fc1: layers::linear(merged, out_dim, vb.pp("fc1"))?,
            fc2: layers::linear(out_dim, out_dim, vb.pp("fc2"))?,
            in_dim: hidden,
        })
    }

    /// `[b, gh * gw, c]` -> `[b, (gh/2) * (gw/2), out_dim]`, returning `(out, gh/2, gw/2)`.
    fn forward(&self, xs: &Tensor, gh: usize, gw: usize) -> Result<(Tensor, usize, usize)> {
        let b = xs.dim(0)?;
        let mh = gh / 2;
        let mw = gw / 2;
        let merged = xs
            .reshape((b, mh, 2, mw, 2, self.in_dim))?
            .permute((0, 1, 3, 2, 4, 5))?
            .contiguous()?
            .reshape((b, mh * mw, self.in_dim * 4))?;
        let h = self.fc1.forward(&self.norm.forward(&merged)?)?.gelu_erf()?;
        Ok((self.fc2.forward(&h)?, mh, mw))
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("norm").add(&self.norm);
    }
}

/// Mid-ViT merger: 2x2 window self-attention followed by a 2x2 downsample MLP.
struct MidVitMerger {
    norm: LayerNorm,
    attn: SiglipAttn,
    downsample: DownsampleMlp,
    hidden_size: usize,
}

impl MidVitMerger {
    fn new(cfg: &MiniCpmVVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            norm: layers::layer_norm(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("norm"))?,
            attn: SiglipAttn::new(cfg.hidden_size, cfg.num_attention_heads, vb.pp("attn"))?,
            downsample: DownsampleMlp::new(
                cfg.hidden_size,
                cfg.hidden_size,
                cfg.layer_norm_eps,
                vb.pp("downsample"),
            )?,
            hidden_size: cfg.hidden_size,
        })
    }

    fn forward(&self, xs: &Tensor, gh: usize, gw: usize) -> Result<(Tensor, usize, usize)> {
        let b = xs.dim(0)?;
        let mh = gh / 2;
        let mw = gw / 2;
        let windowed = xs
            .reshape((b, mh, 2, mw, 2, self.hidden_size))?
            .permute((0, 1, 3, 2, 4, 5))?
            .contiguous()?
            .reshape((b * mh * mw, 4, self.hidden_size))?;
        let w_out = (&windowed + self.attn.forward(&self.norm.forward(&windowed)?)?)?;
        let restored = w_out
            .reshape((b, mh, mw, 2, 2, self.hidden_size))?
            .permute((0, 1, 3, 2, 4, 5))?
            .contiguous()?
            .reshape((b, gh * gw, self.hidden_size))?;
        self.downsample.forward(&restored, gh, gw)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("norm").add(&self.norm);
        self.downsample.residual_tensors(uvb.pp("downsample"));
    }
}

pub struct MiniCpmV4VisionModel {
    patch_embed: Conv2d,
    pos_embed: Tensor,
    layers: Vec<SiglipLayer>,
    insert_layer_id: Option<usize>,
    mid_merger: Option<MidVitMerger>,
    final_merger: DownsampleMlp,
}

impl MiniCpmV4VisionModel {
    pub fn new(
        cfg: &MiniCpmVVisionConfig,
        text_hidden_size: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let conv_cfg = Conv2dConfig {
            padding: 0,
            stride: cfg.patch_size,
            dilation: 1,
            groups: 1,
        };
        let vb_e = vb.pp("embeddings");
        let patch_embed = layers::conv2d(
            cfg.num_channels,
            cfg.hidden_size,
            cfg.patch_size,
            conv_cfg,
            vb_e.pp("patch_embedding"),
        )?;
        let side = cfg.grid_side();
        let pos_embed = vb_e
            .pp("position_embedding")
            .get((1, side * side, cfg.hidden_size), "weight")?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(SiglipLayer::new(cfg, vb.pp("encoder").pp("layers").pp(i))?);
        }
        let mid_merger = if cfg.has_mid_merger() {
            Some(MidVitMerger::new(cfg, vb.pp("mid_merger"))?)
        } else {
            None
        };
        let final_merger = DownsampleMlp::new(
            cfg.hidden_size,
            text_hidden_size,
            cfg.layer_norm_eps,
            vb.pp("final_merger"),
        )?;
        Ok(Self {
            patch_embed,
            pos_embed,
            layers,
            insert_layer_id: cfg.insert_layer_id,
            mid_merger,
            final_merger,
        })
    }

    /// Forward `[batch, channels, height, width]` -> `[batch * merged_tokens, text_hidden_size]`.
    pub fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let conv = Convolution.forward_2d(&self.patch_embed, pixel_values)?;
        let (b, c, mut gh, mut gw) = conv.dims4()?;
        let mut xs =
            conv.reshape((b, c, gh * gw))?
                .transpose(1, 2)?
                .contiguous()?
                .broadcast_add(&self.pos_embed.to_dtype(
                    if pixel_values.dtype() == DType::F32 {
                        DType::F32
                    } else {
                        self.pos_embed.dtype()
                    },
                )?)?;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs)?;
            if self.insert_layer_id == Some(i)
                && let Some(mid) = &self.mid_merger
            {
                (xs, gh, gw) = mid.forward(&xs, gh, gw)?;
            }
        }
        let (out, _, _) = self.final_merger.forward(&xs, gh, gw)?;
        let (ob, os, od) = out.dims3()?;
        out.reshape((ob * os, od))
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(uvb.pp("encoder").pp("layers").pp(i));
        }
        if let Some(mid) = &self.mid_merger {
            mid.residual_tensors(uvb.pp("mid_merger"));
        }
        self.final_merger.residual_tensors(uvb.pp("final_merger"));
        uvb.to_safetensors()
    }
}
