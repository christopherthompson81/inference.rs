//! DeepSeek-V4-Flash-Vision encoder: native-resolution ViT with 2D axial NeoX RoPE
//! and a 3x3 unfold aligner followed by N-layout sentinel token block assembly.

use std::sync::Arc;

use inference_nn::{
    layers::{RmsNorm, contains_tensor_or_uqff},
    utils::unvarbuilder::UnVarBuilder,
};
use inference_quant::{QuantMethod, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

use super::config::{DeepseekV4VisionConfig, VISION_RMS_NORM_EPS};
use super::preprocess::block_indices;

struct VitMlp {
    fused_w1: Option<Arc<dyn QuantMethod>>,
    gate_proj: Option<Arc<dyn QuantMethod>>,
    up_proj: Option<Arc<dyn QuantMethod>>,
    w2: Arc<dyn QuantMethod>,
}

impl VitMlp {
    fn load(cfg: &DeepseekV4VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let w2 = inference_quant::linear_no_bias(
            cfg.vision_inter_dim,
            cfg.vision_dim,
            &None,
            vb.pp("w2"),
        )?;
        if contains_tensor_or_uqff(&vb, "w1.weight") {
            let fused = inference_quant::linear_no_bias(
                cfg.vision_dim,
                2 * cfg.vision_inter_dim,
                &None,
                vb.pp("w1"),
            )?;
            Ok(Self {
                fused_w1: Some(fused),
                gate_proj: None,
                up_proj: None,
                w2,
            })
        } else {
            let gate = inference_quant::linear_no_bias(
                cfg.vision_dim,
                cfg.vision_inter_dim,
                &None,
                vb.pp("w1_gate"),
            )?;
            let up = inference_quant::linear_no_bias(
                cfg.vision_dim,
                cfg.vision_inter_dim,
                &None,
                vb.pp("w1_up"),
            )?;
            Ok(Self {
                fused_w1: None,
                gate_proj: Some(gate),
                up_proj: Some(up),
                w2,
            })
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (gate, up) = if let Some(w1) = &self.fused_w1 {
            let gu = w1.forward(x)?;
            let half = gu.dim(D::Minus1)? / 2;
            (
                gu.narrow(D::Minus1, 0, half)?,
                gu.narrow(D::Minus1, half, half)?,
            )
        } else {
            let gate = self.gate_proj.as_ref().expect("gate_proj").forward(x)?;
            let up = self.up_proj.as_ref().expect("up_proj").forward(x)?;
            (gate, up)
        };
        let hidden = (inference_tensor::nn::ops::silu(&gate)? * up)?;
        self.w2.forward(&hidden)
    }
}

struct VitAttention {
    n_heads: usize,
    head_dim: usize,
    scaling: f64,
    wqkv: Arc<dyn QuantMethod>,
    wo: Arc<dyn QuantMethod>,
}

impl VitAttention {
    fn load(cfg: &DeepseekV4VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let wqkv =
            inference_quant::linear(cfg.vision_dim, 3 * cfg.vision_dim, &None, vb.pp("wqkv"))?;
        let wo = inference_quant::linear(cfg.vision_dim, cfg.vision_dim, &None, vb.pp("wo"))?;
        let head_dim = cfg.head_dim();
        #[allow(clippy::cast_precision_loss)]
        let scaling = (head_dim as f64).powf(-0.5);
        Ok(Self {
            n_heads: cfg.vision_n_heads,
            head_dim,
            scaling,
            wqkv,
            wo,
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let n = x.dim(0)?;
        let qkv = self.wqkv.forward(x)?;
        let dim = self.n_heads * self.head_dim;
        let q = qkv
            .narrow(1, 0, dim)?
            .reshape((n, self.n_heads, self.head_dim))?;
        let k = qkv
            .narrow(1, dim, dim)?
            .reshape((n, self.n_heads, self.head_dim))?;
        let v = qkv
            .narrow(1, 2 * dim, dim)?
            .reshape((n, self.n_heads, self.head_dim))?;

        let q = apply_rotary_half_split(&q, cos, sin)?;
        let k = apply_rotary_half_split(&k, cos, sin)?;

        let dtype = q.dtype();
        let q = q.transpose(0, 1)?.to_dtype(DType::F32)?.contiguous()?;
        let k = k.transpose(0, 1)?.to_dtype(DType::F32)?.contiguous()?;
        let v = v.transpose(0, 1)?.to_dtype(DType::F32)?.contiguous()?;
        let scores = (q.matmul(&k.t()?.contiguous()?)? * self.scaling)?;
        let probs = inference_tensor::nn::ops::softmax_last_dim(&scores)?;
        let out = probs
            .matmul(&v)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((n, dim))?
            .to_dtype(dtype)?;
        self.wo.forward(&out)
    }
}

struct VitBlock {
    norm1: RmsNorm,
    attn: VitAttention,
    norm2: RmsNorm,
    mlp: VitMlp,
}

impl VitBlock {
    fn load(cfg: &DeepseekV4VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let eps = if cfg.vision_rms_norm_eps > 0.0 {
            cfg.vision_rms_norm_eps
        } else {
            VISION_RMS_NORM_EPS
        };
        Ok(Self {
            norm1: RmsNorm::new(cfg.vision_dim, eps, vb.pp("norm1"))?,
            attn: VitAttention::load(cfg, vb.pp("attn"))?,
            norm2: RmsNorm::new(cfg.vision_dim, eps, vb.pp("norm2"))?,
            mlp: VitMlp::load(cfg, vb.pp("mlp"))?,
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let h = (x + self.attn.forward(&self.norm1.forward(x)?, cos, sin)?)?;
        &h + self.mlp.forward(&self.norm2.forward(&h)?)?
    }
}

pub struct DeepseekV4VisionTower {
    patch_embed: Arc<dyn QuantMethod>,
    blocks: Vec<VitBlock>,
    norm: RmsNorm,
    aligner_w1: Arc<dyn QuantMethod>,
    aligner_w2: Arc<dyn QuantMethod>,
    image_start: Tensor,
    image_end: Tensor,
    image_newline: Tensor,
    // none in V4.1, whose rows follow one another
    image_pad: Option<Tensor>,
    rope_dim: usize,
    rope_theta: f64,
    downsample_ratio: usize,
    dtype: DType,
}

impl DeepseekV4VisionTower {
    pub fn load(cfg: &DeepseekV4VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let vb_vis = vb.pp("vision");
        let patch_embed = inference_quant::linear(
            cfg.patch_features(),
            cfg.vision_dim,
            &None,
            vb_vis.pp("patch_embed").pp("proj"),
        )?;
        let mut blocks = Vec::with_capacity(cfg.vision_n_layers);
        let vb_blocks = vb_vis.pp("blocks");
        for i in 0..cfg.vision_n_layers {
            blocks.push(VitBlock::load(cfg, vb_blocks.pp(i))?);
        }
        let eps = if cfg.vision_rms_norm_eps > 0.0 {
            cfg.vision_rms_norm_eps
        } else {
            VISION_RMS_NORM_EPS
        };
        let norm = RmsNorm::new(cfg.vision_dim, eps, vb_vis.pp("norm"))?;

        let vb_align = vb.pp("aligner");
        let aligner_w1 = inference_quant::linear(
            cfg.aligner_in_dim(),
            cfg.hidden_size,
            &None,
            vb_align.pp("w1"),
        )?;
        let aligner_w2 =
            inference_quant::linear(cfg.hidden_size, cfg.hidden_size, &None, vb_align.pp("w2"))?;

        let image_start = vb.get((cfg.hidden_size,), "image_start")?;
        let image_end = vb.get((cfg.hidden_size,), "image_end")?;
        let image_newline = vb.get((cfg.hidden_size,), "image_newline")?;
        let image_pad = (!cfg.raster)
            .then(|| vb.get((cfg.hidden_size,), "image_pad"))
            .transpose()?;

        let rope_dim = cfg.head_dim() / 2;
        let dtype = vb.dtype();
        Ok(Self {
            patch_embed,
            blocks,
            norm,
            aligner_w1,
            aligner_w2,
            image_start,
            image_end,
            image_newline,
            image_pad,
            rope_dim,
            rope_theta: cfg.vision_rope_theta,
            downsample_ratio: cfg.vision_downsample_ratio,
            dtype,
        })
    }

    pub(super) fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let vision = uvb.pp("vision");
        vision.pp("patch_embed").pp("proj").add(&self.patch_embed);
        vision.pp("norm").add(&self.norm);
        for (i, block) in self.blocks.iter().enumerate() {
            let uvb = vision.pp("blocks").pp(i);
            uvb.pp("norm1").add(&block.norm1);
            uvb.pp("norm2").add(&block.norm2);
            uvb.pp("attn").pp("wqkv").add(&block.attn.wqkv);
            uvb.pp("attn").pp("wo").add(&block.attn.wo);
            let mlp = uvb.pp("mlp");
            mlp.pp("w2").add(&block.mlp.w2);
            for (name, layer) in [
                ("w1", &block.mlp.fused_w1),
                ("w1_gate", &block.mlp.gate_proj),
                ("w1_up", &block.mlp.up_proj),
            ] {
                if let Some(layer) = layer {
                    mlp.pp(name).add(layer);
                }
            }
        }
        uvb.pp("aligner").pp("w1").add(&self.aligner_w1);
        uvb.pp("aligner").pp("w2").add(&self.aligner_w2);
        uvb.add_tensor("image_start", self.image_start.clone());
        uvb.add_tensor("image_end", self.image_end.clone());
        uvb.add_tensor("image_newline", self.image_newline.clone());
        if let Some(pad) = &self.image_pad {
            uvb.add_tensor("image_pad", pad.clone());
        }
        uvb.to_safetensors()
    }

    /// Encode patches `[n_vit_h * n_vit_w, 3 * p * p]` into aligner rows `[n_llm_h * n_llm_w, text_hidden]`.
    pub fn encode_aligner(
        &self,
        patches: &Tensor,
        n_vit_h: usize,
        n_vit_w: usize,
    ) -> Result<Tensor> {
        let device = patches.device();
        let mut x = self.patch_embed.forward(&patches.to_dtype(self.dtype)?)?;
        let (cos, sin) =
            get_vision_cos_sin(n_vit_h, n_vit_w, self.rope_dim, self.rope_theta, device)?;
        for block in &self.blocks {
            x = block.forward(&x, &cos, &sin)?;
        }
        let x = self.norm.forward(&x)?;

        let r = self.downsample_ratio;
        let c = x.dim(1)?;
        let n_llm_h = n_vit_h.div_ceil(r);
        let n_llm_w = n_vit_w.div_ceil(r);
        let pad_h = n_llm_h * r - n_vit_h;
        let pad_w = n_llm_w * r - n_vit_w;

        let mut grid = x.reshape((n_vit_h, n_vit_w, c))?;
        if pad_w > 0 {
            let z = Tensor::zeros((n_vit_h, pad_w, c), grid.dtype(), device)?;
            grid = Tensor::cat(&[&grid, &z], 1)?;
        }
        if pad_h > 0 {
            let z = Tensor::zeros((pad_h, n_llm_w * r, c), grid.dtype(), device)?;
            grid = Tensor::cat(&[&grid, &z], 0)?;
        }

        // Match `F.unfold` channel-major `(C, r, r)` ordering per `(n_llm_h, n_llm_w)` block.
        let unfolded = grid
            .reshape((n_llm_h, r, n_llm_w, r, c))?
            .permute((0, 2, 4, 1, 3))?
            .contiguous()?
            .reshape((n_llm_h * n_llm_w, c * r * r))?;
        let h = self.aligner_w1.forward(&unfolded)?.gelu_erf()?;
        self.aligner_w2.forward(&h)
    }

    /// Assemble the complete N-layout LLM token block including lead/tail pads and start/end/newline sentinels.
    pub fn assemble_block(
        &self,
        aligner_out: &Tensor,
        n_llm_h: usize,
        n_llm_w: usize,
        lead_pad: usize,
    ) -> Result<Tensor> {
        let dtype = aligner_out.dtype();
        let device = aligner_out.device();
        let sentinels = [&self.image_start, &self.image_end, &self.image_newline]
            .into_iter()
            .chain(&self.image_pad)
            .map(|sentinel| sentinel.to_device(device)?.to_dtype(dtype))
            .collect::<Result<Vec<_>>>()?;
        let sentinels = Tensor::stack(&sentinels, 0)?;
        let table = Tensor::cat(&[aligner_out, &sentinels], 0)?;
        let idx = block_indices(self.image_pad.is_none(), n_llm_w, n_llm_h, lead_pad);
        let idx_len = idx.len();
        let idx_t = Tensor::from_vec(idx, (idx_len,), device)?;
        table.index_select(&idx_t, 0)
    }
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn get_vision_cos_sin(
    n_h: usize,
    n_w: usize,
    rope_dim: usize,
    theta: f64,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = rope_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| (1.0 / theta.powf((2 * i) as f64 / rope_dim as f64)) as f32)
        .collect();
    let mut freqs = Vec::with_capacity(n_h * n_w * rope_dim);
    for y in 0..n_h {
        let yf = y as f32;
        for x in 0..n_w {
            let xf = x as f32;
            for &f in &inv_freq {
                freqs.push(yf * f);
            }
            for &f in &inv_freq {
                freqs.push(xf * f);
            }
        }
    }
    let freqs_t = Tensor::from_vec(freqs, (n_h * n_w, 1, rope_dim), device)?;
    Ok((freqs_t.cos()?, freqs_t.sin()?))
}

fn apply_rotary_half_split(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let dtype = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let half = xf.dim(D::Minus1)? / 2;
    let x1 = xf.narrow(D::Minus1, 0, half)?;
    let x2 = xf.narrow(D::Minus1, half, half)?;
    let o1 = (x1.broadcast_mul(cos)? - x2.broadcast_mul(sin)?)?;
    let o2 = (x2.broadcast_mul(cos)? + x1.broadcast_mul(sin)?)?;
    Tensor::cat(&[&o1, &o2], D::Minus1)?.to_dtype(dtype)
}
