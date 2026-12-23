//! HunyuanVL native-resolution ViT with bilinearly interpolated 2D learned position embeddings
//! and a conv patch merger (2x2 stride-2 conv -> 1x1 conv -> linear) with `image_newline`,
//! `image_begin`, and `image_end` embeddings.

use inference_quant::{Convolution, ShardedVarBuilder};
use inference_tensor::nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module};
use inference_tensor::{D, DType, IndexOp, Result, Tensor};

use crate::{
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    layers::{self, Activation},
    utils::unvarbuilder::UnVarBuilder,
};

use super::config::HunYuanVLVisionConfig;

struct VisionAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl VisionAttention {
    fn new(cfg: &HunYuanVLVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let h = cfg.hidden_size;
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
        let sdpa_params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::None,
            Some(&FlashParams::empty(false)),
            &sdpa_params,
        )?;
        let attn =
            attn.transpose(1, 2)?
                .contiguous()?
                .reshape((b, s, self.num_heads * self.head_dim))?;
        self.out_proj.forward(&attn)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("q_proj").add(&self.q_proj);
        uvb.pp("k_proj").add(&self.k_proj);
        uvb.pp("v_proj").add(&self.v_proj);
        uvb.pp("out_proj").add(&self.out_proj);
    }
}

struct VisionMlp {
    fc1: Linear,
    fc2: Linear,
    act: Activation,
}

impl VisionMlp {
    fn new(cfg: &HunYuanVLVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            fc1: layers::linear(cfg.hidden_size, cfg.intermediate_size, vb.pp("fc1"))?,
            fc2: layers::linear(cfg.intermediate_size, cfg.hidden_size, vb.pp("fc2"))?,
            act: Activation::Gelu,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.fc2.forward(&self.fc1.forward(xs)?.apply(&self.act)?)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("fc1").add(&self.fc1);
        uvb.pp("fc2").add(&self.fc2);
    }
}

struct VisionBlock {
    ln1: LayerNorm,
    attn: VisionAttention,
    ln2: LayerNorm,
    mlp: VisionMlp,
}

impl VisionBlock {
    fn new(cfg: &HunYuanVLVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            ln1: layers::layer_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("layer_norm1"))?,
            attn: VisionAttention::new(cfg, vb.pp("self_attn"))?,
            ln2: layers::layer_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("layer_norm2"))?,
            mlp: VisionMlp::new(cfg, vb.pp("mlp"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = (xs + self.attn.forward(&self.ln1.forward(xs)?)?)?;
        &h + self.mlp.forward(&self.ln2.forward(&h)?)?
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("layer_norm1").add(&self.ln1);
        self.attn.residual_tensors(uvb.pp("self_attn"));
        uvb.pp("layer_norm2").add(&self.ln2);
        self.mlp.residual_tensors(uvb.pp("mlp"));
    }
}

/// Conv patch merger: 2x2 stride-2 conv -> GELU -> 1x1 conv -> linear -> newline / begin / end.
struct PatchMerger {
    before_conv: Conv2d,
    after_conv: Conv2d,
    proj: Linear,
    image_newline: Tensor,
    image_begin: Tensor,
    image_end: Tensor,
    merge: usize,
    add_newline: bool,
}

impl PatchMerger {
    fn new(
        cfg: &HunYuanVLVisionConfig,
        out_hidden_size: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let merge = cfg.spatial_merge_size.max(1);
        let conv1_cfg = Conv2dConfig {
            stride: merge,
            ..Default::default()
        };
        let before_conv = layers::conv2d(h, h, merge, conv1_cfg, vb.pp("before_conv"))?;
        let after_conv = layers::conv2d(h, h, 1, Conv2dConfig::default(), vb.pp("after_conv"))?;
        let proj = layers::linear(h, out_hidden_size, vb.pp("proj"))?;
        let image_newline = vb.get(out_hidden_size, "image_newline")?;
        let image_begin = vb.get(out_hidden_size, "image_begin")?;
        let image_end = vb.get(out_hidden_size, "image_end")?;
        Ok(Self {
            before_conv,
            after_conv,
            proj,
            image_newline,
            image_begin,
            image_end,
            merge,
            add_newline: cfg.add_newline != 0,
        })
    }

    /// Expects `xs` shaped `[grid_h * grid_w, hidden]`, returns `[merged_tokens, out_hidden]`.
    fn forward(&self, xs: &Tensor, grid_h: usize, grid_w: usize) -> Result<Tensor> {
        let d = xs.dim(D::Minus1)?;
        let feat = xs
            .reshape((1, grid_h, grid_w, d))?
            .permute((0, 3, 1, 2))?
            .contiguous()?;
        let x = Convolution.forward_2d(&self.before_conv, &feat)?;
        let x = x.gelu()?;
        let x = Convolution.forward_2d(&self.after_conv, &x)?;
        let (_, c, mh, mw) = x.dims4()?;
        let tokens = x.permute((0, 2, 3, 1))?.reshape((mh, mw, c))?;
        let projected = self.proj.forward(&tokens)?;
        let out_d = projected.dim(D::Minus1)?;
        let dtype = projected.dtype();
        let newline = self.image_newline.to_dtype(dtype)?.reshape((1, out_d))?;
        let begin = self.image_begin.to_dtype(dtype)?.reshape((1, out_d))?;
        let end = self.image_end.to_dtype(dtype)?.reshape((1, out_d))?;
        let _ = self.merge;

        let mut parts = Vec::with_capacity(mh * 2 + 2);
        parts.push(begin);
        for row in 0..mh {
            parts.push(projected.i(row)?);
            if self.add_newline {
                parts.push(newline.clone());
            }
        }
        parts.push(end);
        Tensor::cat(&parts, 0)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("before_conv").add(&self.before_conv);
        uvb.pp("after_conv").add(&self.after_conv);
        uvb.pp("proj").add(&self.proj);
        uvb.add_tensor("image_newline", self.image_newline.clone());
        uvb.add_tensor("image_begin", self.image_begin.clone());
        uvb.add_tensor("image_end", self.image_end.clone());
    }
}

pub struct HunYuanVLVisionModel {
    patch_embedding: Conv2d,
    position_embedding: Tensor,
    base_grid: usize,
    blocks: Vec<VisionBlock>,
    post_layernorm: LayerNorm,
    merger: PatchMerger,
    patch_size: usize,
}

impl HunYuanVLVisionModel {
    pub fn new(
        cfg: &HunYuanVLVisionConfig,
        out_hidden_size: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let base_grid = cfg.grid_size();
        let patch_cfg = Conv2dConfig {
            stride: cfg.patch_size,
            ..Default::default()
        };
        let patch_embedding = layers::conv2d(
            cfg.num_channels,
            h,
            cfg.patch_size,
            patch_cfg,
            vb.pp("patch_embedding"),
        )?;
        let position_embedding = vb.get((base_grid * base_grid, h), "position_embedding")?;
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        let layers_vb = vb.pp("layers");
        for i in 0..cfg.num_hidden_layers {
            blocks.push(VisionBlock::new(cfg, layers_vb.pp(i))?);
        }
        let post_layernorm = layers::layer_norm(h, cfg.rms_norm_eps, vb.pp("post_layernorm"))?;
        let merger = PatchMerger::new(cfg, out_hidden_size, vb.pp("merger"))?;
        Ok(Self {
            patch_embedding,
            position_embedding,
            base_grid,
            blocks,
            post_layernorm,
            merger,
            patch_size: cfg.patch_size,
        })
    }

    fn interpolated_pos_embed(&self, grid_h: usize, grid_w: usize, dtype: DType) -> Result<Tensor> {
        let pos = self.position_embedding.to_dtype(dtype)?;
        if grid_h == self.base_grid && grid_w == self.base_grid {
            return pos.unsqueeze(0);
        }
        let d = pos.dim(D::Minus1)?;
        let grid = pos
            .reshape((1, self.base_grid, self.base_grid, d))?
            .permute((0, 3, 1, 2))?
            .contiguous()?;
        let interp = grid.upsample_bilinear2d(grid_h, grid_w, false)?;
        interp
            .permute((0, 2, 3, 1))?
            .reshape((1, grid_h * grid_w, d))
    }

    /// Encodes a batch of images shaped `[batch, 3, height, width]`, concatenating all merged tokens.
    pub fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let (batch, _, height, width) = pixel_values.dims4()?;
        let grid_h = height / self.patch_size;
        let grid_w = width / self.patch_size;
        let patches = Convolution.forward_2d(&self.patch_embedding, pixel_values)?;
        let dtype = patches.dtype();
        let (_, c, _, _) = patches.dims4()?;
        let tokens = patches
            .permute((0, 2, 3, 1))?
            .reshape((batch, grid_h * grid_w, c))?;
        let pos = self.interpolated_pos_embed(grid_h, grid_w, dtype)?;
        let mut h = tokens.broadcast_add(&pos)?;
        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        h = self.post_layernorm.forward(&h)?;
        let mut out = Vec::with_capacity(batch);
        for b in 0..batch {
            out.push(self.merger.forward(&h.i(b)?, grid_h, grid_w)?);
        }
        if out.len() == 1 {
            Ok(out.pop().expect("single image"))
        } else {
            Tensor::cat(&out, 0)
        }
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp("patch_embedding").add(&self.patch_embedding);
        uvb.add_tensor("position_embedding", self.position_embedding.clone());
        for (i, block) in self.blocks.iter().enumerate() {
            block.residual_tensors(uvb.pp("layers").pp(i));
        }
        uvb.pp("post_layernorm").add(&self.post_layernorm);
        self.merger.residual_tensors(uvb.pp("merger"));
        uvb.to_safetensors()
    }
}
