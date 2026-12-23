//! SigLIP2 NaFlex vision tower for Phi-4-reasoning-vision:
//! - Linear patch embedding over flattened `(p, p, c)` patches
//! - Learned 2D position embeddings bilinearly resized to the target patch grid `(gh, gw)`
//! - Stops at `hidden_states[-2]` (last encoder block, `post_layernorm`, and attention-pool head unused)

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{LayerNorm, Linear, Module};
use inference_tensor::{DType, Result, Tensor};

use crate::{
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    layers,
    utils::unvarbuilder::UnVarBuilder,
};

use super::config::Siglip2VisionConfig;

/// Bilinearly resize a `[src_h * src_w, dim]` learned position embedding table to `[dst_h * dst_w, dim]`.
fn resize_pos_embed(
    table: &Tensor,
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Result<Tensor> {
    if src_h == dst_h && src_w == dst_w {
        return Ok(table.clone());
    }
    let dim = table.dim(1)?;
    let src = table.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let mut out = vec![0.0f32; dst_h * dst_w * dim];
    let sh_max = f64::from(u32::try_from(src_h.saturating_sub(1)).unwrap_or(0));
    let sw_max = f64::from(u32::try_from(src_w.saturating_sub(1)).unwrap_or(0));
    let dh_den = f64::from(u32::try_from(dst_h.saturating_sub(1).max(1)).unwrap_or(1));
    let dw_den = f64::from(u32::try_from(dst_w.saturating_sub(1).max(1)).unwrap_or(1));

    for r in 0..dst_h {
        let rf = f64::from(u32::try_from(r).unwrap_or(0)) * sh_max / dh_den;
        #[allow(clippy::cast_possible_truncation)]
        let r0 = (rf.floor() as usize).min(src_h - 1);
        let r1 = (r0 + 1).min(src_h - 1);
        #[allow(clippy::cast_possible_truncation)]
        let wy = (rf - f64::from(u32::try_from(r0).unwrap_or(0))) as f32;
        for c in 0..dst_w {
            let cf = f64::from(u32::try_from(c).unwrap_or(0)) * sw_max / dw_den;
            #[allow(clippy::cast_possible_truncation)]
            let c0 = (cf.floor() as usize).min(src_w - 1);
            let c1 = (c0 + 1).min(src_w - 1);
            #[allow(clippy::cast_possible_truncation)]
            let wx = (cf - f64::from(u32::try_from(c0).unwrap_or(0))) as f32;
            let p00 = &src[r0 * src_w + c0];
            let p01 = &src[r0 * src_w + c1];
            let p10 = &src[r1 * src_w + c0];
            let p11 = &src[r1 * src_w + c1];
            let dst_base = (r * dst_w + c) * dim;
            for d in 0..dim {
                let top = p00[d] * (1.0 - wx) + p01[d] * wx;
                let bot = p10[d] * (1.0 - wx) + p11[d] * wx;
                out[dst_base + d] = top * (1.0 - wy) + bot * wy;
            }
        }
    }
    Tensor::from_vec(out, (dst_h * dst_w, dim), table.device())?.to_dtype(table.dtype())
}

struct Siglip2Attn {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl Siglip2Attn {
    fn new(cfg: &Siglip2VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        Ok(Self {
            q_proj: layers::linear(h, h, vb.pp("q_proj"))?,
            k_proj: layers::linear(h, h, vb.pp("k_proj"))?,
            v_proj: layers::linear(h, h, vb.pp("v_proj"))?,
            out_proj: layers::linear(h, h, vb.pp("out_proj"))?,
            num_heads: cfg.num_attention_heads,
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

struct Siglip2Layer {
    layer_norm1: LayerNorm,
    self_attn: Siglip2Attn,
    layer_norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl Siglip2Layer {
    fn new(cfg: &Siglip2VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        Ok(Self {
            layer_norm1: layers::layer_norm(h, cfg.layer_norm_eps, vb.pp("layer_norm1"))?,
            self_attn: Siglip2Attn::new(cfg, vb.pp("self_attn"))?,
            layer_norm2: layers::layer_norm(h, cfg.layer_norm_eps, vb.pp("layer_norm2"))?,
            fc1: layers::linear(h, cfg.intermediate_size, vb.pp("mlp").pp("fc1"))?,
            fc2: layers::linear(cfg.intermediate_size, h, vb.pp("mlp").pp("fc2"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = (xs + self.self_attn.forward(&self.layer_norm1.forward(xs)?)?)?;
        let m = self
            .fc2
            .forward(&self.fc1.forward(&self.layer_norm2.forward(&h)?)?.gelu()?)?;
        h + m
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("layer_norm1").add(&self.layer_norm1);
        uvb.pp("layer_norm2").add(&self.layer_norm2);
    }
}

pub struct Siglip2NaflexVisionModel {
    patch_embedding: Linear,
    pos_embed: Tensor,
    base_grid_side: usize,
    layers: Vec<Siglip2Layer>,
}

impl Siglip2NaflexVisionModel {
    pub fn new(cfg: &Siglip2VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let vb_e = vb.pp("embeddings");
        let patch_embedding =
            layers::linear(cfg.patch_dim(), cfg.hidden_size, vb_e.pp("patch_embedding"))?;
        let num_pos = cfg.base_grid_side * cfg.base_grid_side;
        let pos_embed = vb_e
            .pp("position_embedding")
            .get((num_pos, cfg.hidden_size), "weight")?;
        // Load only active_layers() = num_hidden_layers - 1 to match hidden_states[-2].
        let n_active = cfg.active_layers();
        let mut layers = Vec::with_capacity(n_active);
        for i in 0..n_active {
            layers.push(Siglip2Layer::new(cfg, vb.pp("encoder").pp("layers").pp(i))?);
        }
        Ok(Self {
            patch_embedding,
            pos_embed,
            base_grid_side: cfg.base_grid_side,
            layers,
        })
    }

    /// Forward flattened patches `[batch, gh * gw, patch_dim]` -> `[batch * gh * gw, hidden_size]`.
    pub fn forward(&self, patches: &Tensor, gh: usize, gw: usize) -> Result<Tensor> {
        let mut xs = self.patch_embedding.forward(patches)?;
        let pos = resize_pos_embed(
            &self.pos_embed,
            self.base_grid_side,
            self.base_grid_side,
            gh,
            gw,
        )?
        .unsqueeze(0)?;
        xs = xs.broadcast_add(&pos)?;
        for layer in &self.layers {
            xs = layer.forward(&xs)?;
        }
        let (b, s, d) = xs.dims3()?;
        xs.reshape((b * s, d))
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(uvb.pp("encoder").pp("layers").pp(i));
        }
        uvb.to_safetensors()
    }
}
