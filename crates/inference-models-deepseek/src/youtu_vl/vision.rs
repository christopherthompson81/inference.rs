//! Youtu-VL's tower: SigLIP2's layers with Qwen2.5-VL's rotary positions and windowed attention.

use inference_quant::ShardedVarBuilder;
use inference_tensor::{
    D, DType, Device, Result, Tensor,
    nn::{LayerNorm, Linear, Module},
};

use crate::{
    attention::{AttentionMask, FlashParams, SdpaParams},
    layers::{Activation, Sdpa, layer_norm, linear},
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
    vision::qwen_vl::{TowerShape, VisionRotaryEmbedding, apply_rotary_pos_emb_vision},
};

serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(f64, default_layer_norm_eps, 1e-6);
serde_default_fn!(Activation, default_hidden_act, Activation::GeluPytorchTanh);

/// Patches on a side of a merged cell.
pub const MERGE: usize = 2;
// the published code takes both from its own constants, not the config
const WINDOW_CELLS: usize = 8;
const GLOBAL_EVERY: usize = 8;

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct YoutuVisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_channels")]
    pub num_channels: usize,
    pub patch_size: usize,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
}

impl YoutuVisionConfig {
    pub fn weight_elems(&self) -> usize {
        let (hidden, ff) = (self.hidden_size, self.intermediate_size);
        let patch = (self.num_channels * self.patch_size.pow(2) + 1) * hidden;
        let layer = 4 * (hidden + 1) * hidden + (hidden + 1) * ff + (ff + 1) * hidden + 4 * hidden;
        patch + self.num_hidden_layers * layer + 2 * hidden
    }

    fn attends_globally(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(GLOBAL_EVERY) || layer + 1 == self.num_hidden_layers
    }
}

/// The windows of a grid of merged cells, equal ones together so that each size runs as one batch.
struct Windows {
    order: Vec<u32>,
    /// windows and the cells in each
    batches: Vec<(usize, usize)>,
}

impl Windows {
    fn new(rows: usize, columns: usize) -> Self {
        let spans = |cells: usize| {
            let whole = cells / WINDOW_CELLS * WINDOW_CELLS;
            [(0..whole, WINDOW_CELLS), (whole..cells, cells - whole)]
                .into_iter()
                .filter(|(range, _)| !range.is_empty())
        };
        let mut windows = Self {
            order: Vec::with_capacity(rows * columns),
            batches: Vec::new(),
        };
        for (tops, height) in spans(rows) {
            for (lefts, width) in spans(columns) {
                let cells = height * width;
                windows
                    .batches
                    .push((tops.len() * lefts.len() / cells, cells));
                for top in tops.clone().step_by(height) {
                    for left in lefts.clone().step_by(width) {
                        for row in top..top + height {
                            let cell = |column| row * columns + column;
                            let row = (left..left + width).map(cell);
                            windows.order.extend(row.map(to_u32));
                        }
                    }
                }
            }
        }
        windows
    }

    fn inverse(&self) -> Vec<u32> {
        let mut inverse = vec![0; self.order.len()];
        for (at, &cell) in self.order.iter().enumerate() {
            inverse[cell as usize] = to_u32(at);
        }
        inverse
    }
}

fn to_u32(value: usize) -> u32 {
    u32::try_from(value).expect("an image's cells fit u32")
}

struct Layer {
    norm1: LayerNorm,
    norm2: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    fc1: Linear,
    fc2: Linear,
    act: Activation,
    global: bool,
    heads: usize,
}

impl Layer {
    fn new(cfg: &YoutuVisionConfig, layer: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let (hidden, ff) = (cfg.hidden_size, cfg.intermediate_size);
        let attention = vb.pp("self_attn");
        Ok(Self {
            norm1: layer_norm(hidden, cfg.layer_norm_eps, vb.pp("layer_norm1"))?,
            norm2: layer_norm(hidden, cfg.layer_norm_eps, vb.pp("layer_norm2"))?,
            q: linear(hidden, hidden, attention.pp("q_proj"))?,
            k: linear(hidden, hidden, attention.pp("k_proj"))?,
            v: linear(hidden, hidden, attention.pp("v_proj"))?,
            out: linear(hidden, hidden, attention.pp("out_proj"))?,
            fc1: linear(hidden, ff, vb.pp("mlp.fc1"))?,
            fc2: linear(ff, hidden, vb.pp("mlp.fc2"))?,
            act: cfg.hidden_act,
            global: cfg.attends_globally(layer),
            heads: cfg.num_attention_heads,
        })
    }

    fn attend(&self, xs: &Tensor, angles: &Tensor, batches: &[(usize, usize)]) -> Result<Tensor> {
        let (patches, hidden) = xs.dims2()?;
        let head_dim = hidden / self.heads;
        let heads = |xs: Tensor| xs.reshape((patches, self.heads, head_dim));
        let q = apply_rotary_pos_emb_vision(&heads(self.q.forward(xs)?)?, angles)?;
        let k = apply_rotary_pos_emb_vision(&heads(self.k.forward(xs)?)?, angles)?;
        let v = heads(self.v.forward(xs)?)?;
        #[allow(clippy::cast_precision_loss)]
        let params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: 1.0 / (head_dim as f32).sqrt(),
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let mut start = 0;
        let mut attended = Vec::with_capacity(batches.len());
        for &(windows, len) in batches {
            let batch = |xs: &Tensor| {
                xs.narrow(0, start, windows * len)?
                    .reshape((windows, len, self.heads, head_dim))?
                    .transpose(1, 2)?
                    .contiguous()
            };
            let out = Sdpa.run_attention(
                &batch(&q)?,
                &batch(&k)?,
                &batch(&v)?,
                &AttentionMask::None,
                Some(&FlashParams::empty(false)),
                &params,
            )?;
            attended.push(out.transpose(1, 2)?.reshape((windows * len, hidden))?);
            start += windows * len;
        }
        self.out.forward(&Tensor::cat(&attended, 0)?)
    }

    fn forward(&self, xs: &Tensor, angles: &Tensor, windows: &[(usize, usize)]) -> Result<Tensor> {
        let whole = [(1, xs.dim(0)?)];
        let batches = if self.global { &whole[..] } else { windows };
        let xs = (xs + self.attend(&self.norm1.forward(xs)?, angles, batches)?)?;
        let ff = self.fc1.forward(&self.norm2.forward(&xs)?)?;
        &xs + self.fc2.forward(&self.act.forward(&ff)?)?
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp("layer_norm1").add(&self.norm1);
        uvb.pp("layer_norm2").add(&self.norm2);
        let attention = uvb.pp("self_attn");
        attention.pp("q_proj").add(&self.q);
        attention.pp("k_proj").add(&self.k);
        attention.pp("v_proj").add(&self.v);
        attention.pp("out_proj").add(&self.out);
        uvb.pp("mlp").pp("fc1").add(&self.fc1);
        uvb.pp("mlp").pp("fc2").add(&self.fc2);
        uvb.to_safetensors()
    }
}

pub struct YoutuVisionModel {
    patch_embedding: Linear,
    layers: Vec<Layer>,
    post_layernorm: LayerNorm,
    rotary: VisionRotaryEmbedding,
}

impl YoutuVisionModel {
    pub fn new(cfg: &YoutuVisionConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let shape = TowerShape {
            in_channels: cfg.num_channels,
            hidden_size: cfg.hidden_size,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_attention_heads,
            head_dim: cfg.hidden_size / cfg.num_attention_heads,
            patch_size: cfg.patch_size,
            temporal_patch_size: 1,
            spatial_merge_size: MERGE,
        };
        Ok(Self {
            patch_embedding: linear(
                cfg.num_channels * cfg.patch_size.pow(2),
                cfg.hidden_size,
                vb.pp("embeddings.patch_embedding"),
            )?,
            layers: (0..cfg.num_hidden_layers)
                .map(|layer| Layer::new(cfg, layer, &vb.pp("encoder.layers").pp(layer)))
                .collect::<Result<_>>()?,
            post_layernorm: layer_norm(
                cfg.hidden_size,
                cfg.layer_norm_eps,
                vb.pp("post_layernorm"),
            )?,
            rotary: VisionRotaryEmbedding::new(shape, vb.device())?,
        })
    }

    pub fn device(&self) -> &Device {
        self.patch_embedding.weight().device()
    }

    pub fn dtype(&self) -> DType {
        self.patch_embedding.weight().dtype()
    }

    /// `(patches, hidden)` for one image's patches, the four of each merged cell together.
    pub fn forward(&self, patches: &Tensor, (rows, columns): (usize, usize)) -> Result<Tensor> {
        let device = patches.device();
        let grid = Tensor::new(&[[1, to_u32(rows), to_u32(columns)]], &Device::Cpu)?;
        let angles = self.rotary.angles(&grid, device)?;
        let angles = Tensor::cat(&[&angles; 2], D::Minus1)?;
        let windows = Windows::new(rows / MERGE, columns / MERGE);
        let cells = windows.order.len();
        let reorder = |xs: &Tensor, order: Vec<u32>| -> Result<Tensor> {
            let width = xs.dim(1)?;
            let order = Tensor::from_vec(order, cells, device)?;
            xs.reshape((cells, MERGE.pow(2) * width))?
                .index_select(&order, 0)?
                .reshape(((), width))
        };
        let mut xs = reorder(
            &self.patch_embedding.forward(patches)?,
            windows.order.clone(),
        )?;
        let angles = reorder(&angles, windows.order.clone())?;
        let batches = windows
            .batches
            .iter()
            .map(|&(windows, cells)| (windows, cells * MERGE.pow(2)))
            .collect::<Vec<_>>();
        for layer in &self.layers {
            xs = layer.forward(&xs, &angles, &batches)?;
        }
        self.post_layernorm
            .forward(&reorder(&xs, windows.inverse())?)
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp("embeddings")
            .pp("patch_embedding")
            .add(&self.patch_embedding);
        for (i, layer) in self.layers.iter().enumerate() {
            uvb.pp("encoder")
                .pp("layers")
                .pp(i)
                .extend(layer.residual_tensors());
        }
        uvb.pp("post_layernorm").add(&self.post_layernorm);
        uvb.to_safetensors()
    }
}

#[cfg(test)]
mod tests {
    use super::Windows;

    #[test]
    fn equal_windows_run_together_and_every_cell_once() {
        let windows = Windows::new(17, 10);
        assert_eq!(windows.batches, [(2, 64), (2, 16), (1, 8), (1, 2)]);
        // the second window starts where the first ends, eight rows down
        assert_eq!(windows.order[..2], [0, 1]);
        assert_eq!(windows.order[8], 10);
        assert_eq!(windows.order[64], 80);
        let inverse = windows.inverse();
        for (at, &cell) in windows.order.iter().enumerate() {
            assert_eq!(inverse[cell as usize] as usize, at);
        }
        assert_eq!(Windows::new(3, 5).batches, [(1, 15)]);
    }
}
