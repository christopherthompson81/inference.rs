//! MiniMax-M3 vision tower (CLIP-style ViT with Conv3d patch embed, 3D axial RoPE, and
//! dual-stage GELU projector with 2x2 spatial patch merge).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use inference_nn::{
    attention::{AttentionMask, FlashParams, SdpaParams},
    layers::{Sdpa, contains_tensor_or_weight_source, layer_norm, linear},
    utils::unvarbuilder::UnVarBuilder,
};
use inference_quant::ShardedVarBuilder;
use inference_tensor::{
    D, DType, Device, Module, Result, Tensor,
    nn::{LayerNorm, Linear},
};

use super::config::Config;

#[derive(Clone, Copy)]
enum VisionLayout {
    Native,
    Transformers,
}

struct VisionAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl VisionAttention {
    fn load(
        hidden: usize,
        num_heads: usize,
        head_dim: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            q_proj: linear(hidden, hidden, vb.pp("q_proj"))?,
            k_proj: linear(hidden, hidden, vb.pp("k_proj"))?,
            v_proj: linear(hidden, hidden, vb.pp("v_proj"))?,
            out_proj: linear(hidden, hidden, vb.pp("out_proj"))?,
            num_heads,
            head_dim,
            sdpa_params: SdpaParams {
                n_kv_groups: 1,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
        })
    }

    fn apply_3d_rope(x: &Tensor, cos_half: &Tensor, sin_half: &Tensor) -> Result<Tensor> {
        // x: [1, H, N, D]; cos_half/sin_half: [1, 1, N, 3*ah]
        let head_dim = x.dim(3)?;
        let half = cos_half.dim(3)?;
        let rot_dim = 2 * half;
        let x1 = x.narrow(3, 0, half)?;
        let x2 = x.narrow(3, half, half)?;
        let r1 = (x1.broadcast_mul(cos_half)? - x2.broadcast_mul(sin_half)?)?;
        let r2 = (x2.broadcast_mul(cos_half)? + x1.broadcast_mul(sin_half)?)?;
        if rot_dim == head_dim {
            Tensor::cat(&[&r1, &r2], 3)
        } else {
            let tail = x.narrow(3, rot_dim, head_dim - rot_dim)?;
            Tensor::cat(&[&r1, &r2, &tail], 3)
        }
    }

    fn forward(&self, x: &Tensor, cos_half: &Tensor, sin_half: &Tensor) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, n, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, n, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, n, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = Self::apply_3d_rope(&q, cos_half, sin_half)?;
        let k = Self::apply_3d_rope(&k, cos_half, sin_half)?;
        let y = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::None,
            Some(&FlashParams::empty(false)),
            &self.sdpa_params,
        )?;
        let y = y
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, n, self.num_heads * self.head_dim))?;
        self.out_proj.forward(&y)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("q_proj").add(&self.q_proj);
        uvb.pp("k_proj").add(&self.k_proj);
        uvb.pp("v_proj").add(&self.v_proj);
        uvb.pp("out_proj").add(&self.out_proj);
    }
}

struct VisionMlp {
    fc1: Linear,
    fc2: Linear,
}

impl VisionMlp {
    fn load(hidden: usize, inter: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            fc1: linear(hidden, inter, vb.pp("fc1"))?,
            fc2: linear(inter, hidden, vb.pp("fc2"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.fc2.forward(&self.fc1.forward(x)?.gelu_erf()?)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("fc1").add(&self.fc1);
        uvb.pp("fc2").add(&self.fc2);
    }
}

struct VisionEncoderLayer {
    layer_norm1: LayerNorm,
    self_attn: VisionAttention,
    layer_norm2: LayerNorm,
    mlp: VisionMlp,
}

impl VisionEncoderLayer {
    fn load(
        hidden: usize,
        inter: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f64,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            layer_norm1: layer_norm(hidden, eps, vb.pp("layer_norm1"))?,
            self_attn: VisionAttention::load(hidden, num_heads, head_dim, vb.pp("self_attn"))?,
            layer_norm2: layer_norm(hidden, eps, vb.pp("layer_norm2"))?,
            mlp: VisionMlp::load(hidden, inter, vb.pp("mlp"))?,
        })
    }

    fn forward(&self, x: &Tensor, cos_half: &Tensor, sin_half: &Tensor) -> Result<Tensor> {
        let attn = self
            .self_attn
            .forward(&self.layer_norm1.forward(x)?, cos_half, sin_half)?;
        let x = (x + attn)?;
        let mlp = self.mlp.forward(&self.layer_norm2.forward(&x)?)?;
        x + mlp
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("layer_norm1").add(&self.layer_norm1);
        self.self_attn.add_residual(&uvb.pp("self_attn"));
        uvb.pp("layer_norm2").add(&self.layer_norm2);
        self.mlp.add_residual(&uvb.pp("mlp"));
    }
}

pub struct MiniMaxM3VisionModel {
    patch_weight: Tensor,
    patch_weight_flat: Tensor,
    pre_layrnorm: LayerNorm,
    layers: Vec<VisionEncoderLayer>,
    linear_1: Linear,
    linear_2: Linear,
    merge_linear_1: Linear,
    merge_linear_2: Linear,
    inv_freq: Vec<f64>,
    merge_size: usize,
    layout: VisionLayout,
    dtype: DType,
    device: Device,
}

impl MiniMaxM3VisionModel {
    pub fn load(vb: ShardedVarBuilder, cfg: &Config) -> Result<Self> {
        let v = &cfg.vision_config;
        let hidden = v.hidden_size;
        let inter = v.intermediate_size;
        let num_heads = v.num_attention_heads;
        let head_dim = v.head_dim();
        let kt = cfg.effective_temporal_patch_size();
        let p = v.patch_size;
        let merge_size = cfg.effective_spatial_merge_size();
        let text_hidden = cfg.text_config.hidden_size;
        let proj_hidden = cfg.effective_projector_hidden_size();
        let merged_hidden = text_hidden * merge_size * merge_size;
        let ah = (head_dim / 3) / 2;
        if ah == 0 {
            inference_tensor::bail!(
                "MiniMax-M3 vision head_dim ({head_dim}) is too small for 3D axial RoPE"
            );
        }
        let spatial_dim = 2 * ah;
        let theta = v.effective_rope_theta();
        let inv_freq = (0..ah)
            .map(|k| 1.0_f64 / theta.powf((2 * k) as f64 / spatial_dim as f64))
            .collect();

        let layout = if contains_tensor_or_weight_source(
            &vb.pp("vision_tower").pp("vision_model").pp("embeddings"),
            "patch_embedding.weight",
        ) {
            VisionLayout::Native
        } else {
            VisionLayout::Transformers
        };

        let (patch_weight, vb_tower, vb_layers, vb_proj1, vb_proj2, p1_names, p2_names) =
            match layout {
                VisionLayout::Native => {
                    let tower = vb.pp("vision_tower").pp("vision_model");
                    let pw = tower
                        .pp("embeddings")
                        .get((hidden, v.num_channels, kt, p, p), "patch_embedding.weight")?;
                    (
                        pw,
                        tower.clone(),
                        tower.pp("encoder").pp("layers"),
                        vb.pp("multi_modal_projector"),
                        vb.pp("patch_merge_mlp"),
                        ("linear_1", "linear_2"),
                        ("linear_1", "linear_2"),
                    )
                }
                VisionLayout::Transformers => {
                    let tower = vb.pp("model").pp("vision_tower");
                    let pw = tower
                        .pp("embeddings")
                        .get((hidden, v.num_channels, kt, p, p), "proj.weight")?;
                    let proj = vb.pp("model").pp("multi_modal_projector");
                    (
                        pw,
                        tower.clone(),
                        tower.pp("layers"),
                        proj.clone(),
                        proj,
                        ("linear_1", "linear_2"),
                        ("merge_linear_1", "merge_linear_2"),
                    )
                }
            };

        let patch_dim = v.num_channels * kt * p * p;
        let patch_weight_flat = patch_weight
            .reshape((hidden, patch_dim))?
            .t()?
            .contiguous()?;
        let pre_layrnorm = layer_norm(hidden, v.layer_norm_eps, vb_tower.pp("pre_layrnorm"))?;
        let mut layers = Vec::with_capacity(v.num_hidden_layers);
        for i in 0..v.num_hidden_layers {
            layers.push(VisionEncoderLayer::load(
                hidden,
                inter,
                num_heads,
                head_dim,
                v.layer_norm_eps,
                vb_layers.pp(i),
            )?);
        }
        let linear_1 = linear(hidden, proj_hidden, vb_proj1.pp(p1_names.0))?;
        let linear_2 = linear(proj_hidden, text_hidden, vb_proj1.pp(p1_names.1))?;
        let merge_linear_1 = linear(merged_hidden, proj_hidden, vb_proj2.pp(p2_names.0))?;
        let merge_linear_2 = linear(proj_hidden, text_hidden, vb_proj2.pp(p2_names.1))?;
        let dtype = patch_weight.dtype();
        let device = patch_weight.device().clone();
        Ok(Self {
            patch_weight,
            patch_weight_flat,
            pre_layrnorm,
            layers,
            linear_1,
            linear_2,
            merge_linear_1,
            merge_linear_2,
            inv_freq,
            merge_size,
            layout,
            dtype,
            device,
        })
    }

    fn build_rope_tables(&self, grid_thw: (usize, usize, usize)) -> Result<(Tensor, Tensor)> {
        let (t, h, w) = grid_thw;
        let m = self.merge_size;
        if !h.is_multiple_of(m) || !w.is_multiple_of(m) {
            inference_tensor::bail!(
                "MiniMax-M3 vision grid ({t}, {h}, {w}) is not divisible by spatial_merge_size {m}"
            );
        }
        let ah = self.inv_freq.len();
        let half = 3 * ah;
        let n = t * h * w;
        let mut cos_vals = Vec::with_capacity(n * half);
        let mut sin_vals = Vec::with_capacity(n * half);
        for ti in 0..t {
            for bh in 0..(h / m) {
                for bw in 0..(w / m) {
                    for mh in 0..m {
                        for mw in 0..m {
                            let coords = [ti as f64, (bh * m + mh) as f64, (bw * m + mw) as f64];
                            for &pos in &coords {
                                for &freq in &self.inv_freq {
                                    let angle = pos * freq;
                                    cos_vals.push(angle.cos() as f32);
                                }
                            }
                            for &pos in &coords {
                                for &freq in &self.inv_freq {
                                    let angle = pos * freq;
                                    sin_vals.push(angle.sin() as f32);
                                }
                            }
                        }
                    }
                }
            }
        }
        let cos = Tensor::from_vec(cos_vals, (1, 1, n, half), &Device::Cpu)?
            .to_device(&self.device)?
            .to_dtype(self.dtype)?;
        let sin = Tensor::from_vec(sin_vals, (1, 1, n, half), &Device::Cpu)?
            .to_device(&self.device)?
            .to_dtype(self.dtype)?;
        Ok((cos, sin))
    }

    /// Encodes one flattened clip `[t*h*w, C*kt*p*p]` into merged tokens `[t*h*w/(m*m), text_hidden]`.
    pub fn forward_clip(
        &self,
        pixel_values: &Tensor,
        grid_thw: (usize, usize, usize),
    ) -> Result<Tensor> {
        let pv = pixel_values.to_device(&self.device)?.to_dtype(self.dtype)?;
        let embeds = pv.matmul(&self.patch_weight_flat)?;
        let mut x = self.pre_layrnorm.forward(&embeds)?.unsqueeze(0)?;
        let (cos_half, sin_half) = self.build_rope_tables(grid_thw)?;
        for layer in &self.layers {
            x = layer.forward(&x, &cos_half, &sin_half)?;
        }
        let vit = x.squeeze(0)?;
        let h1 = self
            .linear_2
            .forward(&self.linear_1.forward(&vit)?.gelu_erf()?)?;
        let n = h1.dim(0)?;
        let merge_sq = self.merge_size * self.merge_size;
        let text_hidden = h1.dim(D::Minus1)?;
        let merged = h1.reshape((n / merge_sq, text_hidden * merge_sq))?;
        self.merge_linear_2
            .forward(&self.merge_linear_1.forward(&merged)?.gelu_erf()?)
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        match self.layout {
            VisionLayout::Native => {
                let tower = uvb.pp("vision_tower").pp("vision_model");
                tower
                    .pp("embeddings")
                    .add_tensor("patch_embedding.weight", self.patch_weight.clone());
                tower.pp("pre_layrnorm").add(&self.pre_layrnorm);
                for (i, layer) in self.layers.iter().enumerate() {
                    layer.add_residual(&tower.pp("encoder").pp("layers").pp(i));
                }
                let p1 = uvb.pp("multi_modal_projector");
                p1.pp("linear_1").add(&self.linear_1);
                p1.pp("linear_2").add(&self.linear_2);
                let p2 = uvb.pp("patch_merge_mlp");
                p2.pp("linear_1").add(&self.merge_linear_1);
                p2.pp("linear_2").add(&self.merge_linear_2);
            }
            VisionLayout::Transformers => {
                let tower = uvb.pp("model").pp("vision_tower");
                tower
                    .pp("embeddings")
                    .add_tensor("proj.weight", self.patch_weight.clone());
                tower.pp("pre_layrnorm").add(&self.pre_layrnorm);
                for (i, layer) in self.layers.iter().enumerate() {
                    layer.add_residual(&tower.pp("layers").pp(i));
                }
                let p = uvb.pp("model").pp("multi_modal_projector");
                p.pp("linear_1").add(&self.linear_1);
                p.pp("linear_2").add(&self.linear_2);
                p.pp("merge_linear_1").add(&self.merge_linear_1);
                p.pp("merge_linear_2").add(&self.merge_linear_2);
            }
        }
        uvb.to_safetensors()
    }
}
