//! Shared GLM-4V / GLM-5V (GLM-5.3-Flash) vision tower: Conv3d patch embedding, optional
//! post-conv norm and learned 2D position embeddings, axial 2D RoPE with optional per-head QK-norm,
//! clamped or standard SwiGLU MLP, Conv2d spatial downsample, and SwiGLU patch merger.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{LayerNorm, Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};

use super::moonvit::{PosInterpMode, interpolate_2d_pos_emb};
use crate::attention::{AttentionMask, FlashParams, SdpaParams};
use crate::layers::{
    Activation, RmsNorm, Sdpa, contains_tensor_or_weight_source, layer_norm, linear, linear_no_bias,
};
use crate::utils::unvarbuilder::UnVarBuilder;

const DEFAULT_ROPE_THETA: f64 = 10_000.0;
const DEFAULT_LAYER_NORM_EPS: f64 = 1e-5;

#[derive(Debug, Clone)]
pub struct Glm4vVisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
    pub projection_intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub layer_norm_eps: f64,
    pub swiglu_limit: Option<f64>,
    pub attention_bias: bool,
    pub attn_proj_bias: bool,
    pub mlp_bias: bool,
    pub rope_theta: f64,
    pub init_pos_emb_side: Option<usize>,
}

impl Glm4vVisionConfig {
    pub fn default_rope_theta() -> f64 {
        DEFAULT_ROPE_THETA
    }

    pub fn default_layer_norm_eps() -> f64 {
        DEFAULT_LAYER_NORM_EPS
    }

    /// Approximate weight element count for device-map sizing.
    pub fn weight_elems(&self) -> usize {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let out_h = self.out_hidden_size;
        let proj_inter = self.projection_intermediate_size;
        let m = self.spatial_merge_size;
        let patch_dim =
            self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size;
        let patch = h * patch_dim + h;
        let pos = self.init_pos_emb_side.map_or(0, |s| s * s * h);
        let head_dim = h / self.num_heads.max(1);
        let attn_bias =
            if self.attention_bias { 3 * h } else { 0 } + if self.attn_proj_bias { h } else { 0 };
        let mlp_bias = if self.mlp_bias { 2 * inter + h } else { 0 };
        let block = 2 * h + 4 * h * h + attn_bias + 2 * head_dim + 3 * h * inter + mlp_bias;
        let downsample = out_h * h * m * m + out_h;
        let merger = out_h * out_h + 2 * out_h + 3 * out_h * proj_inter;
        patch + pos + self.depth * block + h + downsample + merger
    }
}

fn load_linear(in_dim: usize, out_dim: usize, bias: bool, vb: ShardedVarBuilder) -> Result<Linear> {
    if bias {
        linear(in_dim, out_dim, vb)
    } else {
        linear_no_bias(in_dim, out_dim, vb)
    }
}

fn rotate_half(xs: &Tensor) -> Result<Tensor> {
    let last_dim = xs.dim(D::Minus1)?;
    let half = last_dim / 2;
    let x1 = xs.narrow(D::Minus1, 0, half)?;
    let x2 = xs.narrow(D::Minus1, half, last_dim - half)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

fn build_axial_rope(
    grid_thw: &[(usize, usize, usize)],
    merge: usize,
    head_dim: usize,
    theta: f64,
    dev: &Device,
) -> Result<(Tensor, Tensor)> {
    if !head_dim.is_multiple_of(4) {
        inference_tensor::bail!("GLM-4V vision head_dim ({head_dim}) must be divisible by 4");
    }
    let spatial_dim = head_dim / 2;
    let quarter = spatial_dim / 2;
    let inv_freq: Vec<f64> = (0..quarter)
        .map(|k| 1.0 / theta.powf((2 * k) as f64 / spatial_dim as f64))
        .collect();

    let total_patches: usize = grid_thw.iter().map(|&(t, h, w)| t * h * w).sum();
    let mut emb = Vec::with_capacity(total_patches * head_dim);
    for &(t, h, w) in grid_thw {
        if !h.is_multiple_of(merge) || !w.is_multiple_of(merge) {
            inference_tensor::bail!(
                "GLM-4V vision grid ({h}, {w}) must be divisible by spatial_merge_size={merge}"
            );
        }
        let mut frame_emb = Vec::with_capacity(h * w * head_dim);
        for hb in 0..(h / merge) {
            for wb in 0..(w / merge) {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let hp = (hb * merge + mh) as f64;
                        let wp = (wb * merge + mw) as f64;
                        let mut half = Vec::with_capacity(spatial_dim);
                        for &inv in &inv_freq {
                            half.push((hp * inv) as f32);
                        }
                        for &inv in &inv_freq {
                            half.push((wp * inv) as f32);
                        }
                        frame_emb.extend_from_slice(&half);
                        frame_emb.extend_from_slice(&half);
                    }
                }
            }
        }
        for _ in 0..t {
            emb.extend_from_slice(&frame_emb);
        }
    }
    let angles = Tensor::from_vec(emb, (total_patches, 1, head_dim), dev)?;
    Ok((angles.cos()?, angles.sin()?))
}

fn per_frame_cu_seqlens(grid_thw: &[(usize, usize, usize)]) -> Vec<usize> {
    let mut cu = vec![0usize];
    let mut running = 0usize;
    for &(t, h, w) in grid_thw {
        let frame = h * w;
        for _ in 0..t {
            running += frame;
            cu.push(running);
        }
    }
    cu
}

struct Glm4vVisionAttention {
    qkv: Linear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl Glm4vVisionAttention {
    fn load(vb: ShardedVarBuilder, cfg: &Glm4vVisionConfig) -> Result<Self> {
        let h = cfg.hidden_size;
        let head_dim = h / cfg.num_heads;
        let q_norm = contains_tensor_or_weight_source(&vb.pp("q_norm"), "weight")
            .then(|| RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("q_norm")))
            .transpose()?;
        let k_norm = contains_tensor_or_weight_source(&vb.pp("k_norm"), "weight")
            .then(|| RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("k_norm")))
            .transpose()?;
        Ok(Self {
            qkv: load_linear(h, 3 * h, cfg.attention_bias, vb.pp("qkv"))?,
            q_norm,
            k_norm,
            proj: load_linear(h, h, cfg.attn_proj_bias, vb.pp("proj"))?,
            num_heads: cfg.num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        cu_seqlens: &[usize],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let n = xs.dim(0)?;
        let h = self.num_heads * self.head_dim;
        let orig_dtype = xs.dtype();
        let qkv = self.qkv.forward(xs)?;
        let mut q = qkv
            .narrow(1, 0, h)?
            .reshape((n, self.num_heads, self.head_dim))?;
        let mut k = qkv
            .narrow(1, h, h)?
            .reshape((n, self.num_heads, self.head_dim))?;
        let v = qkv
            .narrow(1, 2 * h, h)?
            .reshape((n, self.num_heads, self.head_dim))?;

        if let Some(norm) = &self.q_norm {
            q = norm.forward(&q)?;
        }
        if let Some(norm) = &self.k_norm {
            k = norm.forward(&k)?;
        }

        let apply_rope = |t: &Tensor| -> Result<Tensor> {
            let tf = t.to_dtype(DType::F32)?;
            (tf.broadcast_mul(cos)? + rotate_half(&tf)?.broadcast_mul(sin)?)?.to_dtype(orig_dtype)
        };
        q = apply_rope(&q)?;
        k = apply_rope(&k)?;

        let sdpa_params = SdpaParams {
            n_kv_groups: 1,
            sliding_window: None,
            softcap: None,
            softmax_scale: self.scale,
            sinks: None,
            chunk: None,
        };
        let flash_params = FlashParams::empty(false);
        let mut chunks = Vec::with_capacity(cu_seqlens.len().saturating_sub(1));
        for span in cu_seqlens.windows(2) {
            let (start, end) = (span[0], span[1]);
            let len = end - start;
            let slice_heads = |t: &Tensor| -> Result<Tensor> {
                t.narrow(0, start, len)?
                    .transpose(0, 1)?
                    .contiguous()?
                    .unsqueeze(0)
            };
            let out = Sdpa.run_attention(
                &slice_heads(&q)?,
                &slice_heads(&k)?,
                &slice_heads(&v)?,
                &AttentionMask::None,
                Some(&flash_params),
                &sdpa_params,
            )?;
            chunks.push(
                out.squeeze(0)?
                    .transpose(0, 1)?
                    .contiguous()?
                    .reshape((len, h))?,
            );
        }
        let attn_out = if chunks.len() == 1 {
            chunks.pop().expect("single chunk")
        } else {
            Tensor::cat(&chunks, 0)?
        };
        self.proj.forward(&attn_out)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("qkv").add(&self.qkv);
        if let Some(norm) = &self.q_norm {
            uvb.pp("q_norm").add(norm);
        }
        if let Some(norm) = &self.k_norm {
            uvb.pp("k_norm").add(norm);
        }
        uvb.pp("proj").add(&self.proj);
    }
}

struct Glm4vVisionMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    act: Activation,
}

impl Glm4vVisionMlp {
    fn load(vb: ShardedVarBuilder, cfg: &Glm4vVisionConfig) -> Result<Self> {
        let act = cfg
            .swiglu_limit
            .map(Activation::silu_of_clamped)
            .unwrap_or(Activation::Silu);
        Ok(Self {
            gate_proj: load_linear(
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.mlp_bias,
                vb.pp("gate_proj"),
            )?,
            up_proj: load_linear(
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.mlp_bias,
                vb.pp("up_proj"),
            )?,
            down_proj: load_linear(
                cfg.intermediate_size,
                cfg.hidden_size,
                cfg.mlp_bias,
                vb.pp("down_proj"),
            )?,
            act,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(xs)?;
        let up = self.up_proj.forward(xs)?;
        let hidden = crate::ops::mul_and_act(&gate, &up, self.act)?;
        self.down_proj.forward(&hidden)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("gate_proj").add(&self.gate_proj);
        uvb.pp("up_proj").add(&self.up_proj);
        uvb.pp("down_proj").add(&self.down_proj);
    }
}

struct Glm4vVisionBlock {
    norm1: RmsNorm,
    norm2: RmsNorm,
    attn: Glm4vVisionAttention,
    mlp: Glm4vVisionMlp,
}

impl Glm4vVisionBlock {
    fn load(vb: ShardedVarBuilder, cfg: &Glm4vVisionConfig) -> Result<Self> {
        Ok(Self {
            norm1: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm1"))?,
            norm2: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm2"))?,
            attn: Glm4vVisionAttention::load(vb.pp("attn"), cfg)?,
            mlp: Glm4vVisionMlp::load(vb.pp("mlp"), cfg)?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        cu_seqlens: &[usize],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let h = (xs
            + self
                .attn
                .forward(&self.norm1.forward(xs)?, cu_seqlens, cos, sin)?)?;
        &h + self.mlp.forward(&self.norm2.forward(&h)?)?
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("norm1").add(&self.norm1);
        uvb.pp("norm2").add(&self.norm2);
        self.attn.add_residual(&uvb.pp("attn"));
        self.mlp.add_residual(&uvb.pp("mlp"));
    }
}

struct Glm4vPatchMerger {
    proj: Linear,
    post_projection_norm: LayerNorm,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    act: Activation,
}

impl Glm4vPatchMerger {
    fn load(vb: ShardedVarBuilder, cfg: &Glm4vVisionConfig) -> Result<Self> {
        let dim = cfg.out_hidden_size;
        let ctx_dim = cfg.projection_intermediate_size;
        let proj_bias = contains_tensor_or_weight_source(&vb.pp("proj"), "bias");
        let act = cfg
            .swiglu_limit
            .map(Activation::silu_of_clamped)
            .unwrap_or(Activation::Silu);
        Ok(Self {
            proj: load_linear(dim, dim, proj_bias, vb.pp("proj"))?,
            post_projection_norm: layer_norm(
                dim,
                cfg.layer_norm_eps,
                vb.pp("post_projection_norm"),
            )?,
            gate_proj: linear_no_bias(dim, ctx_dim, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(dim, ctx_dim, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(ctx_dim, dim, vb.pp("down_proj"))?,
            act,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.proj.forward(xs)?;
        let h = self.post_projection_norm.forward(&h)?.gelu_erf()?;
        let gate = self.gate_proj.forward(&h)?;
        let up = self.up_proj.forward(&h)?;
        let hidden = crate::ops::mul_and_act(&gate, &up, self.act)?;
        self.down_proj.forward(&hidden)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("proj").add(&self.proj);
        uvb.pp("post_projection_norm")
            .add(&self.post_projection_norm);
        uvb.pp("gate_proj").add(&self.gate_proj);
        uvb.pp("up_proj").add(&self.up_proj);
        uvb.pp("down_proj").add(&self.down_proj);
    }
}

pub struct Glm4vVisionModel {
    patch_weight: Tensor,
    patch_bias: Tensor,
    patch_linear: Linear,
    post_conv_layernorm: Option<RmsNorm>,
    position_embedding: Option<(Tensor, usize)>,
    blocks: Vec<Glm4vVisionBlock>,
    post_layernorm: RmsNorm,
    downsample_weight: Tensor,
    downsample_bias: Tensor,
    downsample_linear: Linear,
    merger: Glm4vPatchMerger,
    hidden_size: usize,
    head_dim: usize,
    spatial_merge_size: usize,
    rope_theta: f64,
    dtype: DType,
}

impl Glm4vVisionModel {
    pub fn load(vb: ShardedVarBuilder, cfg: &Glm4vVisionConfig) -> Result<Self> {
        if let Some(limit) = cfg.swiglu_limit
            && limit <= 0.0
        {
            inference_tensor::bail!("GLM-4V vision swiglu_limit must be positive, got {limit}");
        }
        let h = cfg.hidden_size;
        let p = cfg.patch_size;
        let t = cfg.temporal_patch_size;
        let c = cfg.in_channels;
        let m = cfg.spatial_merge_size;
        let out_h = cfg.out_hidden_size;
        let patch_dim = c * t * p * p;

        let patch_vb = vb.pp("patch_embed").pp("proj");
        let patch_weight = patch_vb.get((h, c, t, p, p), "weight")?;
        let patch_bias = patch_vb.get(h, "bias")?;
        let patch_linear = Linear::new(
            patch_weight.reshape((h, patch_dim))?,
            Some(patch_bias.clone()),
        );

        let post_conv_layernorm =
            contains_tensor_or_weight_source(&vb.pp("post_conv_layernorm"), "weight")
                .then(|| RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("post_conv_layernorm")))
                .transpose()?;

        let pos_vb = vb.pp("embeddings").pp("position_embedding");
        let position_embedding = if contains_tensor_or_weight_source(&pos_vb, "weight") {
            let side = if let Some(side) = cfg.init_pos_emb_side {
                side
            } else {
                let w = pos_vb.get_unchecked_dtype("weight", vb.dtype())?;
                let rows = w.dim(0)?;
                let side = (rows as f64).sqrt().round() as usize;
                if side * side != rows {
                    inference_tensor::bail!(
                        "GLM-4V vision position_embedding rows ({rows}) is not a square"
                    );
                }
                side
            };
            let table = pos_vb.get((side * side, h), "weight")?;
            Some((table, side))
        } else {
            None
        };

        let blocks = (0..cfg.depth)
            .map(|i| Glm4vVisionBlock::load(vb.pp("blocks").pp(i), cfg))
            .collect::<Result<Vec<_>>>()?;

        let post_layernorm = RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("post_layernorm"))?;

        let ds_vb = vb.pp("downsample");
        let downsample_weight = ds_vb.get((out_h, h, m, m), "weight")?;
        let downsample_bias = ds_vb.get(out_h, "bias")?;
        let downsample_linear = Linear::new(
            downsample_weight.reshape((out_h, h * m * m))?,
            Some(downsample_bias.clone()),
        );

        let merger = Glm4vPatchMerger::load(vb.pp("merger"), cfg)?;
        let dtype = patch_weight.dtype();

        Ok(Self {
            patch_weight,
            patch_bias,
            patch_linear,
            post_conv_layernorm,
            position_embedding,
            blocks,
            post_layernorm,
            downsample_weight,
            downsample_bias,
            downsample_linear,
            merger,
            hidden_size: h,
            head_dim: h / cfg.num_heads,
            spatial_merge_size: m,
            rope_theta: cfg.rope_theta,
            dtype,
        })
    }

    pub fn forward_clip(
        &self,
        pixel_values: &Tensor,
        grid: (usize, usize, usize),
    ) -> Result<Tensor> {
        self.forward(pixel_values, &[grid])
    }

    pub fn forward(
        &self,
        pixel_values: &Tensor,
        grid_thw: &[(usize, usize, usize)],
    ) -> Result<Tensor> {
        let mut h = self
            .patch_linear
            .forward(&pixel_values.to_dtype(self.dtype)?)?;
        if let Some(norm) = &self.post_conv_layernorm {
            h = norm.forward(&h)?;
        }
        if let Some((pos_table, side)) = &self.position_embedding {
            let table = pos_table.reshape((*side, *side, self.hidden_size))?;
            let m = self.spatial_merge_size;
            let mut pos_parts = Vec::with_capacity(grid_thw.len());
            for &(t, gh, gw) in grid_thw {
                let resized = interpolate_2d_pos_emb(&table, gh, gw, PosInterpMode::Bicubic)?;
                let blocked = resized
                    .reshape((gh / m, m, gw / m, m, self.hidden_size))?
                    .permute((0, 2, 1, 3, 4))?
                    .contiguous()?
                    .reshape((gh * gw, self.hidden_size))?;
                let repeated = if t > 1 {
                    blocked.repeat((t, 1))?
                } else {
                    blocked
                };
                pos_parts.push(repeated);
            }
            let pos = if pos_parts.len() == 1 {
                pos_parts.pop().expect("single pos")
            } else {
                Tensor::cat(&pos_parts, 0)?
            };
            let pos = pos.to_dtype(h.dtype())?;
            h = (h + pos)?;
        }

        let (cos, sin) = build_axial_rope(
            grid_thw,
            self.spatial_merge_size,
            self.head_dim,
            self.rope_theta,
            h.device(),
        )?;
        let cu_seqlens = per_frame_cu_seqlens(grid_thw);
        for block in &self.blocks {
            h = block.forward(&h, &cu_seqlens, &cos, &sin)?;
        }
        h = self.post_layernorm.forward(&h)?;

        let m = self.spatial_merge_size;
        let merge_unit = m * m;
        let n = h.dim(0)?;
        let ds_in = h
            .reshape((n / merge_unit, m, m, self.hidden_size))?
            .permute((0, 3, 1, 2))?
            .contiguous()?
            .reshape((n / merge_unit, self.hidden_size * merge_unit))?;
        let down = self.downsample_linear.forward(&ds_in)?;
        self.merger.forward(&down)
    }

    pub fn residual_tensors(&self, root: &str) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let r = uvb.pp(root);
        let patch = r.pp("patch_embed").pp("proj");
        patch.add_tensor("weight", self.patch_weight.clone());
        patch.add_tensor("bias", self.patch_bias.clone());
        if let Some(norm) = &self.post_conv_layernorm {
            r.pp("post_conv_layernorm").add(norm);
        }
        if let Some((pos, _)) = &self.position_embedding {
            r.pp("embeddings")
                .pp("position_embedding")
                .add_tensor("weight", pos.clone());
        }
        let blocks = r.pp("blocks");
        for (i, block) in self.blocks.iter().enumerate() {
            block.add_residual(&blocks.pp(i));
        }
        r.pp("post_layernorm").add(&self.post_layernorm);
        let ds = r.pp("downsample");
        ds.add_tensor("weight", self.downsample_weight.clone());
        ds.add_tensor("bias", self.downsample_bias.clone());
        self.merger.add_residual(&r.pp("merger"));
        uvb.to_safetensors()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::*;

    fn make_weights(
        cfg: &Glm4vVisionConfig,
        with_qk_norm: bool,
        with_glm4v_extras: bool,
    ) -> Result<(HashMap<String, Tensor>, HashSet<String>)> {
        let dev = &Device::Cpu;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let out_h = cfg.out_hidden_size;
        let proj_inter = cfg.projection_intermediate_size;
        let m = cfg.spatial_merge_size;
        let head_dim = h / cfg.num_heads;
        let mut map = HashMap::new();
        let mut add = |name: String, shape: Vec<usize>| -> Result<()> {
            let t = Tensor::randn(0f32, 0.05, shape, dev)?;
            map.insert(name, t);
            Ok(())
        };
        add(
            "visual.patch_embed.proj.weight".into(),
            vec![
                h,
                cfg.in_channels,
                cfg.temporal_patch_size,
                cfg.patch_size,
                cfg.patch_size,
            ],
        )?;
        add("visual.patch_embed.proj.bias".into(), vec![h])?;
        if with_glm4v_extras {
            add("visual.post_conv_layernorm.weight".into(), vec![h])?;
            let side = cfg.init_pos_emb_side.unwrap();
            add(
                "visual.embeddings.position_embedding.weight".into(),
                vec![side * side, h],
            )?;
        }
        for i in 0..cfg.depth {
            let p = format!("visual.blocks.{i}");
            add(format!("{p}.norm1.weight"), vec![h])?;
            add(format!("{p}.norm2.weight"), vec![h])?;
            add(format!("{p}.attn.qkv.weight"), vec![3 * h, h])?;
            if cfg.attention_bias {
                add(format!("{p}.attn.qkv.bias"), vec![3 * h])?;
            }
            if with_qk_norm {
                add(format!("{p}.attn.q_norm.weight"), vec![head_dim])?;
                add(format!("{p}.attn.k_norm.weight"), vec![head_dim])?;
            }
            add(format!("{p}.attn.proj.weight"), vec![h, h])?;
            if cfg.attn_proj_bias {
                add(format!("{p}.attn.proj.bias"), vec![h])?;
            }
            add(format!("{p}.mlp.gate_proj.weight"), vec![inter, h])?;
            add(format!("{p}.mlp.up_proj.weight"), vec![inter, h])?;
            add(format!("{p}.mlp.down_proj.weight"), vec![h, inter])?;
            if cfg.mlp_bias {
                add(format!("{p}.mlp.gate_proj.bias"), vec![inter])?;
                add(format!("{p}.mlp.up_proj.bias"), vec![inter])?;
                add(format!("{p}.mlp.down_proj.bias"), vec![h])?;
            }
        }
        add("visual.post_layernorm.weight".into(), vec![h])?;
        add("visual.downsample.weight".into(), vec![out_h, h, m, m])?;
        add("visual.downsample.bias".into(), vec![out_h])?;
        add("visual.merger.proj.weight".into(), vec![out_h, out_h])?;
        add(
            "visual.merger.post_projection_norm.weight".into(),
            vec![out_h],
        )?;
        add(
            "visual.merger.post_projection_norm.bias".into(),
            vec![out_h],
        )?;
        add(
            "visual.merger.gate_proj.weight".into(),
            vec![proj_inter, out_h],
        )?;
        add(
            "visual.merger.up_proj.weight".into(),
            vec![proj_inter, out_h],
        )?;
        add(
            "visual.merger.down_proj.weight".into(),
            vec![out_h, proj_inter],
        )?;
        let keys = map.keys().cloned().collect();
        Ok((map, keys))
    }

    #[test]
    fn glm5_next_layout_residuals_and_multiframe_forward() -> Result<()> {
        let cfg = Glm4vVisionConfig {
            depth: 2,
            hidden_size: 16,
            intermediate_size: 32,
            num_heads: 2,
            in_channels: 3,
            patch_size: 2,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            out_hidden_size: 24,
            projection_intermediate_size: 32,
            rms_norm_eps: 1e-5,
            layer_norm_eps: 1e-5,
            swiglu_limit: Some(10.0),
            attention_bias: true,
            attn_proj_bias: true,
            mlp_bias: true,
            rope_theta: DEFAULT_ROPE_THETA,
            init_pos_emb_side: None,
        };
        let (weights, expected) = make_weights(&cfg, true, false)?;
        let vb = inference_quant::ShardedSafeTensors::wrap(weights, DType::F32, Device::Cpu);
        let model = Glm4vVisionModel::load(vb.pp("visual"), &cfg)?;
        let actual: HashSet<String> = model
            .residual_tensors("visual")
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert_eq!(actual, expected);

        let patch_dim = 3 * 2 * 2 * 2;
        let pv = Tensor::randn(0f32, 1.0, (32, patch_dim), &Device::Cpu)?;
        let out = model.forward(&pv, &[(2, 4, 4)])?;
        assert_eq!(out.dims2()?, (8, 24));
        assert!(
            out.to_vec2::<f32>()?
                .into_iter()
                .flatten()
                .all(f32::is_finite)
        );
        Ok(())
    }

    #[test]
    fn glm4v_layout_with_post_conv_norm_and_pos_emb() -> Result<()> {
        let cfg = Glm4vVisionConfig {
            depth: 1,
            hidden_size: 16,
            intermediate_size: 32,
            num_heads: 2,
            in_channels: 3,
            patch_size: 2,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            out_hidden_size: 24,
            projection_intermediate_size: 32,
            rms_norm_eps: 1e-5,
            layer_norm_eps: 1e-5,
            swiglu_limit: None,
            attention_bias: true,
            attn_proj_bias: true,
            mlp_bias: true,
            rope_theta: DEFAULT_ROPE_THETA,
            init_pos_emb_side: Some(4),
        };
        let (weights, expected) = make_weights(&cfg, false, true)?;
        let vb = inference_quant::ShardedSafeTensors::wrap(weights, DType::F32, Device::Cpu);
        let model = Glm4vVisionModel::load(vb.pp("visual"), &cfg)?;
        let actual: HashSet<String> = model
            .residual_tensors("visual")
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert_eq!(actual, expected);

        let patch_dim = 3 * 2 * 2 * 2;
        let pv = Tensor::randn(0f32, 1.0, (24, patch_dim), &Device::Cpu)?;
        let out = model.forward(&pv, &[(1, 4, 6)])?;
        assert_eq!(out.dims2()?, (6, 24));
        assert!(
            out.to_vec2::<f32>()?
                .into_iter()
                .flatten()
                .all(f32::is_finite)
        );
        Ok(())
    }
}
