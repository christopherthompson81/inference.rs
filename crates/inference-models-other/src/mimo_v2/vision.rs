//! MiMo-V2.5 vision encoder (`mimovl`): Qwen2.5-VL-shaped ViT with GQA, per-head learned
//! `attention_sinks` on windowed layers, per-layer row/column banded 1D window masks,
//! per-block MLP biases, and spatial patch-merger projector.

use inference_quant::{Convolution, ShardedVarBuilder};
use inference_tensor::nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module};
use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    layers, serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
};

serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_merge_size, 2);
serde_default_fn!(usize, default_window_size, 16);
serde_default_fn!(f64, default_ln_eps, 1e-6);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MimoVlVisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default = "default_channels")]
    pub num_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_window_size")]
    pub window_size: usize,
    /// Per-layer window mode: `"full"`, `"row"`, or `"col"`.
    #[serde(default)]
    pub window_modes: Option<Vec<String>>,
    #[serde(default = "default_ln_eps")]
    pub layer_norm_eps: f64,
}

impl MimoVlVisionConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn window_mode(&self, layer_idx: usize) -> &str {
        self.window_modes
            .as_ref()
            .and_then(|m| m.get(layer_idx))
            .map_or("full", String::as_str)
    }
}

/// Banded 1D window mask in row or column order over a `gh x gw` patch grid.
fn banded_window_mask(
    gh: usize,
    gw: usize,
    mode: &str,
    window_size: usize,
    dtype: DType,
    device: &Device,
) -> Result<Option<Tensor>> {
    if mode == "full" || window_size == 0 {
        return Ok(None);
    }
    let n = gh * gw;
    let mut data = vec![f32::NEG_INFINITY; n * n];
    for r in 0..n {
        let rr = r / gw;
        let rc = r % gw;
        for c in 0..n {
            let cr = c / gw;
            let cc = c % gw;
            let ok = match mode {
                "row" => rr == cr && rc.abs_diff(cc) <= window_size,
                "col" => rc == cc && rr.abs_diff(cr) <= window_size,
                _ => true,
            };
            if ok {
                data[r * n + c] = 0.0;
            }
        }
    }
    Ok(Some(
        Tensor::from_vec(data, (1, 1, n, n), device)?.to_dtype(dtype)?,
    ))
}

struct MimoVlAttn {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    sinks: Option<Tensor>,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    window_mode: String,
    window_size: usize,
    scale: f32,
}

impl MimoVlAttn {
    fn new(cfg: &MimoVlVisionConfig, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let num_q_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.kv_heads();
        let head_dim = cfg.head_dim();
        let kv_dim = num_kv_heads * head_dim;
        let window_mode = cfg.window_mode(layer_idx).to_string();
        let sinks = if window_mode != "full"
            && layers::contains_tensor_or_weight_source(&vb, "attention_sinks")
        {
            Some(
                vb.clone()
                    .set_dtype(DType::F32)
                    .get(num_q_heads, "attention_sinks")?,
            )
        } else {
            None
        };
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        Ok(Self {
            q_proj: layers::linear(h, h, vb.pp("q_proj"))?,
            k_proj: layers::linear(h, kv_dim, vb.pp("k_proj"))?,
            v_proj: layers::linear(h, kv_dim, vb.pp("v_proj"))?,
            o_proj: layers::linear(h, h, vb.pp("o_proj"))?,
            sinks,
            num_q_heads,
            num_kv_heads,
            head_dim,
            window_mode,
            window_size: cfg.window_size,
            scale,
        })
    }

    fn forward(&self, xs: &Tensor, gh: usize, gw: usize) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, s, self.num_q_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let mask = match banded_window_mask(
            gh,
            gw,
            &self.window_mode,
            self.window_size,
            q.dtype(),
            q.device(),
        )? {
            Some(m) => AttentionMask::Custom(m),
            None => AttentionMask::None,
        };
        let params = SdpaParams {
            n_kv_groups: (self.num_q_heads / self.num_kv_heads).max(1),
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: self.sinks.clone(),
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(&q, &k, &v, &mask, Some(&FlashParams::empty(false)), &params)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_q_heads * self.head_dim))?;
        self.o_proj.forward(&attn)
    }
}

struct MimoVlMlp {
    fc1: Linear,
    fc2: Linear,
}

impl MimoVlMlp {
    fn new(hidden: usize, inter: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            fc1: layers::linear(hidden, inter, vb.pp("fc1"))?,
            fc2: layers::linear(inter, hidden, vb.pp("fc2"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.fc2.forward(&self.fc1.forward(xs)?.gelu()?)
    }
}

struct MimoVlBlock {
    norm1: LayerNorm,
    attn: MimoVlAttn,
    norm2: LayerNorm,
    mlp: MimoVlMlp,
}

impl MimoVlBlock {
    fn new(cfg: &MimoVlVisionConfig, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            norm1: layers::layer_norm(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("norm1"))?,
            attn: MimoVlAttn::new(cfg, layer_idx, vb.pp("attn"))?,
            norm2: layers::layer_norm(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("norm2"))?,
            mlp: MimoVlMlp::new(cfg.hidden_size, cfg.intermediate_size, vb.pp("mlp"))?,
        })
    }

    fn forward(&self, xs: &Tensor, gh: usize, gw: usize) -> Result<Tensor> {
        let h = (xs + self.attn.forward(&self.norm1.forward(xs)?, gh, gw)?)?;
        &h + self.mlp.forward(&self.norm2.forward(&h)?)?
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("norm1").add(&self.norm1);
        uvb.pp("norm2").add(&self.norm2);
    }
}

pub struct MimoVlVisionModel {
    patch_embed: Conv2d,
    blocks: Vec<MimoVlBlock>,
    merger_norm: LayerNorm,
    merger_fc1: Linear,
    merger_fc2: Linear,
    merge_size: usize,
    hidden_size: usize,
}

impl MimoVlVisionModel {
    pub fn new(
        cfg: &MimoVlVisionConfig,
        text_hidden_size: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let conv_cfg = Conv2dConfig {
            padding: 0,
            stride: cfg.patch_size,
            dilation: 1,
            groups: 1,
        };
        let patch_embed = layers::conv2d_no_bias(
            cfg.num_channels,
            cfg.hidden_size,
            cfg.patch_size,
            conv_cfg,
            vb.pp("patch_embed"),
        )?;
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            blocks.push(MimoVlBlock::new(cfg, i, vb.pp("blocks").pp(i))?);
        }
        let merge_dim = cfg.hidden_size * cfg.spatial_merge_size * cfg.spatial_merge_size;
        let vb_m = vb.pp("merger");
        Ok(Self {
            patch_embed,
            blocks,
            merger_norm: layers::layer_norm(cfg.hidden_size, cfg.layer_norm_eps, vb_m.pp("norm"))?,
            merger_fc1: layers::linear(merge_dim, merge_dim, vb_m.pp("fc1"))?,
            merger_fc2: layers::linear(merge_dim, text_hidden_size, vb_m.pp("fc2"))?,
            merge_size: cfg.spatial_merge_size.max(1),
            hidden_size: cfg.hidden_size,
        })
    }

    /// Forward `[batch, channels, height, width]` -> `[batch * merged_tokens, text_hidden_size]`.
    pub fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let conv = Convolution.forward_2d(&self.patch_embed, pixel_values)?;
        let (b, c, gh, gw) = conv.dims4()?;
        let mut xs = conv
            .reshape((b, c, gh * gw))?
            .transpose(1, 2)?
            .contiguous()?;
        for block in &self.blocks {
            xs = block.forward(&xs, gh, gw)?;
        }
        let xs = self.merger_norm.forward(&xs)?;
        let m = self.merge_size;
        let mh = gh / m;
        let mw = gw / m;
        let merged = xs
            .reshape((b, mh, m, mw, m, self.hidden_size))?
            .permute((0, 1, 3, 2, 4, 5))?
            .contiguous()?
            .reshape((b * mh * mw, m * m * self.hidden_size))?;
        let h = self.merger_fc1.forward(&merged)?.gelu()?;
        self.merger_fc2.forward(&h)
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        for (i, block) in self.blocks.iter().enumerate() {
            block.residual_tensors(uvb.pp("blocks").pp(i));
        }
        uvb.pp("merger").pp("norm").add(&self.merger_norm);
        uvb.to_safetensors()
    }
}
