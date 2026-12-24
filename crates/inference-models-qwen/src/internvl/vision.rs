//! InternViT, whose tiles see only themselves, with the pixel shuffle and projector into the text model.

use inference_quant::{Convolution, ShardedVarBuilder};
use inference_tensor::nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::{
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    layers::{self, RmsNorm},
    media_inputs::image_prompt::PromptImage,
    utils::unvarbuilder::UnVarBuilder,
    vision::image_text::ImageTower,
};

use super::config::{InternVitConfig, InternVlConfig, VitNormType};

const PROJECTOR_NORM_EPS: f64 = 1e-5;

/// Where a layout keeps the tower's tensors.
struct Names {
    patch: &'static str,
    class: &'static str,
    positions: &'static str,
    layers: &'static str,
    attention: &'static str,
    output: &'static str,
    norms: [&'static str; 2],
    scales: [&'static str; 2],
    /// norm, then the two linears
    projector: [&'static str; 3],
}

/// The published repositories', with q, k and v fused.
const CHAT: Names = Names {
    patch: "vision_model.embeddings.patch_embedding",
    class: "vision_model.embeddings.class_embedding",
    positions: "vision_model.embeddings.position_embedding",
    layers: "vision_model.encoder.layers",
    attention: "attn",
    output: "proj",
    norms: ["norm1", "norm2"],
    scales: ["ls1", "ls2"],
    projector: ["mlp1.0", "mlp1.1", "mlp1.3"],
};

const TRANSFORMERS: Names = Names {
    patch: "vision_tower.embeddings.patch_embeddings.projection",
    class: "vision_tower.embeddings.cls_token",
    positions: "vision_tower.embeddings.position_embeddings",
    layers: "vision_tower.encoder.layer",
    attention: "attention",
    output: "projection_layer",
    norms: ["layernorm_before", "layernorm_after"],
    scales: ["lambda_1", "lambda_2"],
    projector: [
        "multi_modal_projector.layer_norm",
        "multi_modal_projector.linear_1",
        "multi_modal_projector.linear_2",
    ],
};

enum VitNorm {
    Layer(LayerNorm),
    Rms(RmsNorm),
}

impl VitNorm {
    fn new(cfg: &InternVitConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let (size, eps) = (cfg.hidden_size, cfg.layer_norm_eps);
        Ok(match cfg.norm_type {
            VitNormType::LayerNorm => Self::Layer(layers::layer_norm(size, eps, vb)?),
            VitNormType::RmsNorm => Self::Rms(RmsNorm::new(size, eps, vb)?),
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Layer(norm) => norm.forward(xs),
            Self::Rms(norm) => norm.forward(xs),
        }
    }

    fn add_residual(&self, uvb: UnVarBuilder) {
        match self {
            Self::Layer(norm) => uvb.add(norm),
            Self::Rms(norm) => uvb.add(norm),
        }
    }
}

enum Qkv {
    Fused(Linear),
    Split([Linear; 3]),
}

const SPLIT: [&str; 3] = ["q_proj", "k_proj", "v_proj"];

impl Qkv {
    fn new(cfg: &InternVitConfig, fused: bool, vb: &ShardedVarBuilder) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let linear = |out, name| layers::linear_b(hidden, out, cfg.qkv_bias, vb.pp(name));
        Ok(if fused {
            Self::Fused(linear(3 * hidden, "qkv")?)
        } else {
            let [q, k, v] = SPLIT;
            Self::Split([linear(hidden, q)?, linear(hidden, k)?, linear(hidden, v)?])
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<[Tensor; 3]> {
        match self {
            Self::Fused(qkv) => {
                let hidden = xs.dim(D::Minus1)?;
                let qkv = qkv.forward(xs)?;
                let part = |i| qkv.narrow(D::Minus1, i * hidden, hidden);
                Ok([part(0)?, part(1)?, part(2)?])
            }
            Self::Split([q, k, v]) => Ok([q.forward(xs)?, k.forward(xs)?, v.forward(xs)?]),
        }
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        match self {
            Self::Fused(qkv) => uvb.pp("qkv").add(qkv),
            Self::Split(qkv) => {
                for (name, linear) in SPLIT.into_iter().zip(qkv) {
                    uvb.pp(name).add(linear);
                }
            }
        }
    }
}

struct Layer {
    norms: [VitNorm; 2],
    scales: [Tensor; 2],
    qkv: Qkv,
    /// q's and k's, over every head at once
    qk_norms: Option<[RmsNorm; 2]>,
    output: Linear,
    fc1: Linear,
    fc2: Linear,
    heads: usize,
}

impl Layer {
    fn new(cfg: &InternVitConfig, names: &Names, vb: &ShardedVarBuilder) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let attention = vb.pp(names.attention);
        let fused = attention.contains_tensor("qkv.weight");
        let norm = |name| RmsNorm::new(hidden, cfg.layer_norm_eps, attention.pp(name));
        let mlp = vb.pp("mlp");
        Ok(Self {
            norms: [
                VitNorm::new(cfg, vb.pp(names.norms[0]))?,
                VitNorm::new(cfg, vb.pp(names.norms[1]))?,
            ],
            scales: [
                vb.get(hidden, names.scales[0])?,
                vb.get(hidden, names.scales[1])?,
            ],
            qkv: Qkv::new(cfg, fused, &attention)?,
            qk_norms: match cfg.qk_normalization {
                true => Some([norm("q_norm")?, norm("k_norm")?]),
                false => None,
            },
            output: layers::linear(hidden, hidden, attention.pp(names.output))?,
            fc1: layers::linear(hidden, cfg.intermediate_size, mlp.pp("fc1"))?,
            fc2: layers::linear(cfg.intermediate_size, hidden, mlp.pp("fc2"))?,
            heads: cfg.num_attention_heads,
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn attend(&self, xs: &Tensor) -> Result<Tensor> {
        let (tiles, tokens, hidden) = xs.dims3()?;
        let head_dim = hidden / self.heads;
        let [mut q, mut k, v] = self.qkv.forward(xs)?;
        if let Some([q_norm, k_norm]) = &self.qk_norms {
            q = q_norm.forward(&q)?;
            k = k_norm.forward(&k)?;
        }
        let heads = |xs: Tensor| {
            xs.reshape((tiles, tokens, self.heads, head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let attended = Sdpa.run_attention(
            &heads(q)?,
            &heads(k)?,
            &heads(v)?,
            &AttentionMask::None,
            Some(&FlashParams::empty(false)),
            &SdpaParams {
                n_kv_groups: 1,
                softcap: None,
                softmax_scale: 1. / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
        )?;
        let attended = attended.transpose(1, 2)?.contiguous()?;
        self.output.forward(&attended.reshape(xs.shape())?)
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let attended = self.attend(&self.norms[0].forward(xs)?)?;
        let xs = (xs + attended.broadcast_mul(&self.scales[0])?)?;
        let hidden = self.fc1.forward(&self.norms[1].forward(&xs)?)?.gelu_erf()?;
        let hidden = self.fc2.forward(&hidden)?;
        xs + hidden.broadcast_mul(&self.scales[1])?
    }

    fn add_residual(&self, names: &Names, uvb: &UnVarBuilder) {
        for (name, norm) in names.norms.into_iter().zip(&self.norms) {
            norm.add_residual(uvb.pp(name));
        }
        for (name, scale) in names.scales.into_iter().zip(&self.scales) {
            uvb.add_tensor(name, scale.clone());
        }
        let attention = uvb.pp(names.attention);
        self.qkv.add_residual(&attention);
        attention.pp(names.output).add(&self.output);
        if let Some([q_norm, k_norm]) = &self.qk_norms {
            attention.pp("q_norm").add(q_norm);
            attention.pp("k_norm").add(k_norm);
        }
        uvb.pp("mlp").pp("fc1").add(&self.fc1);
        uvb.pp("mlp").pp("fc2").add(&self.fc2);
    }
}

pub struct InternVlTower {
    names: &'static Names,
    patch: Conv2d,
    class: Tensor,
    positions: Tensor,
    layers: Vec<Layer>,
    projector_norm: LayerNorm,
    projector: [Linear; 2],
    merge: usize,
    device: Device,
    dtype: DType,
}

impl InternVlTower {
    pub fn new(cfg: &InternVlConfig, text_hidden: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let vision = &cfg.vision_config;
        let names = match vb.contains_tensor(TRANSFORMERS.class) {
            true => &TRANSFORMERS,
            false => &CHAT,
        };
        let hidden = vision.hidden_size;
        let stride = Conv2dConfig {
            stride: vision.patch_size.get(),
            ..Default::default()
        };
        let merged = hidden * cfg.merge().pow(2);
        let [norm, first, second] = names.projector.map(|name| vb.pp(name));
        Ok(Self {
            patch: layers::conv2d(3, hidden, stride.stride, stride, vb.pp(names.patch))?,
            class: vb.get((1, 1, hidden), names.class)?,
            positions: vb.get(
                (1, vision.patches_per_side().pow(2) + 1, hidden),
                names.positions,
            )?,
            layers: (0..vision.num_hidden_layers)
                .map(|layer| Layer::new(vision, names, &vb.pp(names.layers).pp(layer)))
                .collect::<Result<_>>()?,
            projector_norm: layers::layer_norm(merged, PROJECTOR_NORM_EPS, norm)?,
            projector: [
                layers::linear(merged, text_hidden, first)?,
                layers::linear(text_hidden, text_hidden, second)?,
            ],
            merge: cfg.merge(),
            names,
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }
}

impl ImageTower for InternVlTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let pixels = image.pixels.to_device(&self.device)?.to_dtype(self.dtype)?;
        let patches = Convolution.forward_2d(&self.patch, &pixels)?;
        let (tiles, hidden, rows, cols) = patches.dims4()?;
        let patches = patches.flatten_from(2)?.transpose(1, 2)?;
        let class = self.class.expand((tiles, 1, hidden))?;
        let mut xs = Tensor::cat(&[class, patches], 1)?.broadcast_add(&self.positions)?;
        for layer in &self.layers {
            xs = layer.forward(&xs)?;
        }
        let merge = self.merge;
        let merged = xs
            .narrow(1, 1, rows * cols)?
            .reshape((tiles, rows / merge, merge, cols / merge, merge, hidden))?
            .permute((0, 1, 3, 2, 4, 5))?
            .reshape(((), merge * merge * hidden))?;
        let [first, second] = &self.projector;
        let projected = first.forward(&self.projector_norm.forward(&merged)?)?;
        second.forward(&projected.gelu_erf()?)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let names = self.names;
        uvb.pp(names.patch).add(&self.patch);
        uvb.add_tensor(names.class, self.class.clone());
        uvb.add_tensor(names.positions, self.positions.clone());
        for (i, layer) in self.layers.iter().enumerate() {
            layer.add_residual(names, &uvb.pp(names.layers).pp(i));
        }
        let [norm, first, second] = names.projector;
        uvb.pp(norm).add(&self.projector_norm);
        uvb.pp(first).add(&self.projector[0]);
        uvb.pp(second).add(&self.projector[1]);
        uvb.to_safetensors()
    }
}
