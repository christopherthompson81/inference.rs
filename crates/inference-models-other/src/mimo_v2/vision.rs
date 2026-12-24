//! MiMo's vision tower: Qwen2.5-VL's blocks with fewer key heads, whose windowed layers attend along the rows or the
//! columns of the image and give the first patch a learned bias.

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    attention::{AttentionMask, FlashParams, SdpaParams},
    layers::{Activation, Sdpa, apply_rotary_preselected_qk, linear},
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
    vision::qwen_vl::{
        MlpKind, NormKind, PatchEmbed, PatchMerger, TowerShape, VisionMlp, VisionNorm,
        VisionRotaryEmbedding,
    },
};

// the published code's defaults
serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(usize, default_head_dim, 64);
serde_default_fn!(usize, default_merge, 2);
serde_default_fn!(usize, default_temporal, 2);

/// `vit_window_attn_types`' mark of a layer that reads the image by columns.
const BY_COLUMN: i64 = 1;
/// A windowed query's keys lie in its own block and the ones beside it.
const BLOCKS_SEEN: usize = 3;

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MimoVisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub out_hidden_size: usize,
    pub num_heads: usize,
    pub num_key_value_heads: Option<usize>,
    #[serde(default = "default_head_dim")]
    pub qk_channels: usize,
    pub hidden_act: Activation,
    #[serde(default = "default_channels")]
    pub in_chans: usize,
    pub patch_size: usize,
    #[serde(default = "default_temporal")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_merge")]
    pub spatial_merge_size: usize,
    #[serde(default)]
    pub fullatt_block_indexes: Vec<usize>,
    #[serde(default)]
    pub vit_window_attn_types: Vec<i64>,
    #[serde(default)]
    pub use_sink: bool,
    /// The patches a windowed layer's query sees on either side; every one where it is not positive.
    #[serde(default)]
    pub visual_token_window_size: i64,
}

impl MimoVisionConfig {
    fn shape(&self) -> TowerShape {
        TowerShape {
            in_channels: self.in_chans,
            hidden_size: self.hidden_size,
            num_heads: self.num_heads,
            num_kv_heads: self.num_key_value_heads.unwrap_or(self.num_heads),
            head_dim: self.qk_channels,
            patch_size: self.patch_size,
            temporal_patch_size: self.temporal_patch_size,
            spatial_merge_size: self.spatial_merge_size,
        }
    }

    fn window(&self) -> Option<usize> {
        usize::try_from(self.visual_token_window_size)
            .ok()
            .filter(|&window| window > 0)
    }

    fn by_column(&self, layer: usize) -> bool {
        self.vit_window_attn_types.get(layer) == Some(&BY_COLUMN)
    }

    pub(crate) fn tower_elems(&self) -> usize {
        let shape = self.shape();
        let (hidden, ff) = (self.hidden_size, self.intermediate_size);
        let attention = (2 * shape.num_heads + 2 * shape.num_kv_heads) * shape.head_dim * hidden;
        let merged = hidden * self.spatial_merge_size.pow(2);
        hidden * self.in_chans * self.temporal_patch_size * self.patch_size.pow(2)
            + self.depth * (attention + 3 * hidden * ff)
            + merged * (merged + self.out_hidden_size)
    }

    /// The most values the layers hold at once for `pixels` of an image.
    pub(crate) fn tower_act_elems(&self, pixels: usize) -> usize {
        let patches = pixels / self.patch_size.pow(2);
        let shape = self.shape();
        let seen = BLOCKS_SEEN * self.window().unwrap_or(patches);
        patches * (3 * self.intermediate_size + shape.num_heads * seen)
    }
}

struct Attention {
    qkv: Linear,
    proj: Linear,
    sinks: Option<Tensor>,
    shape: TowerShape,
    window: Option<usize>,
}

/// The masks of one image's windowed layers, whose queries go in blocks as long as the window.
struct Windows {
    block: usize,
    blocks: usize,
    /// `(blocks, 1, block, 3 * block)`
    mask: Tensor,
    /// Where the first patch is a key of the first two blocks, for their sinks.
    first_key: Tensor,
}

impl Windows {
    fn new(patches: usize, block: usize, dtype: DType, device: &Device) -> Result<Self> {
        let blocks = patches.div_ceil(block);
        let mut mask = Vec::with_capacity(blocks * block * BLOCKS_SEEN * block);
        let mut first_key = Vec::new();
        for of_block in 0..blocks {
            for query in 0..block {
                for key in 0..BLOCKS_SEEN * block {
                    // counted from a block in front of the first
                    let at = of_block * block + key;
                    let near = key.abs_diff(query + block) <= block;
                    let there = (block..block + patches).contains(&at);
                    // the queries that fill up the last block see whatever is there
                    let filler = of_block * block + query >= patches;
                    mask.push(if there && (near || filler) {
                        0f32
                    } else {
                        f32::NEG_INFINITY
                    });
                    if of_block < 2 {
                        first_key.push(if at == block { 1f32 } else { 0. });
                    }
                }
            }
        }
        let shape = |blocks| (blocks, 1, block, BLOCKS_SEEN * block);
        Ok(Self {
            block,
            blocks,
            mask: Tensor::from_vec(mask, shape(blocks), device)?.to_dtype(dtype)?,
            first_key: Tensor::from_vec(first_key, shape(blocks.min(2)), device)?
                .to_dtype(dtype)?,
        })
    }

    /// `(heads, patches, width)` as `(blocks, heads, block, width)`, filled up with zeros.
    fn queries(&self, xs: &Tensor) -> Result<Tensor> {
        let (heads, patches, width) = xs.dims3()?;
        xs.pad_with_zeros(1, 0, self.blocks * self.block - patches)?
            .reshape((heads, self.blocks, self.block, width))?
            .transpose(0, 1)?
            .contiguous()
    }

    /// Each block with the ones beside it, `(blocks, heads, 3 * block, width)`.
    fn keys(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.queries(xs)?.pad_with_zeros(0, 1, 1)?;
        let beside = (0..BLOCKS_SEEN).map(|from| xs.narrow(0, from, self.blocks));
        Tensor::cat(&beside.collect::<Result<Vec<_>>>()?, 2)
    }
}

impl Attention {
    fn new(cfg: &MimoVisionConfig, layer: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let shape = cfg.shape();
        let full = cfg.fullatt_block_indexes.contains(&layer);
        let q = shape.num_heads * shape.head_dim;
        let kv = shape.num_kv_heads * shape.head_dim;
        Ok(Self {
            qkv: linear(shape.hidden_size, q + 2 * kv, vb.pp("qkv"))?,
            proj: linear(q, shape.hidden_size, vb.pp("proj"))?,
            sinks: (cfg.use_sink && !full)
                .then(|| vb.get(shape.num_heads, "sinks"))
                .transpose()?,
            shape,
            window: cfg.window().filter(|_| !full),
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn attend(&self, q: &Tensor, k: &Tensor, v: &Tensor, mask: &AttentionMask) -> Result<Tensor> {
        let params = SdpaParams {
            n_kv_groups: self.shape.num_heads / self.shape.num_kv_heads,
            sliding_window: None,
            softcap: None,
            softmax_scale: (self.shape.head_dim as f32).powf(-0.5),
            sinks: None,
            chunk: None,
        };
        Sdpa.run_attention(q, k, v, mask, Some(&FlashParams::empty(false)), &params)
    }

    // `(heads, patches, head_dim)` attended within the window
    fn windowed(&self, q: &Tensor, k: &Tensor, v: &Tensor, windows: &Windows) -> Result<Tensor> {
        let (q, k, v) = (windows.queries(q)?, windows.keys(k)?, windows.keys(v)?);
        let near = |from: usize, len: usize, mask: Tensor| {
            let [q, k, v] = [&q, &k, &v].map(|xs| xs.narrow(0, from, len));
            self.attend(&q?, &k?, &v?, &AttentionMask::Custom(mask))
        };
        let blocks = windows.blocks;
        let out = match &self.sinks {
            Some(sinks) => {
                let first = blocks.min(2);
                let bias = windows
                    .first_key
                    .broadcast_mul(&sinks.reshape((1, (), 1, 1))?)?;
                let biased = windows.mask.narrow(0, 0, first)?.broadcast_add(&bias)?;
                let mut out = vec![near(0, first, biased)?];
                if blocks > first {
                    let rest = blocks - first;
                    out.push(near(first, rest, windows.mask.narrow(0, first, rest)?)?);
                }
                Tensor::cat(&out, 0)?
            }
            None => near(0, blocks, windows.mask.clone())?,
        };
        let out = out.transpose(0, 1)?.contiguous()?;
        let (heads, _, _, width) = out.dims4()?;
        out.reshape((heads, blocks * windows.block, width))
    }

    // every patch attended to, the first one's logit raised by the sinks
    fn whole(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let patches = q.dim(1)?;
        let mask = match &self.sinks {
            Some(sinks) => AttentionMask::Custom(
                sinks
                    .reshape((1, (), 1, 1))?
                    .pad_with_zeros(3, 0, patches - 1)?
                    .repeat((1, 1, patches, 1))?,
            ),
            None => AttentionMask::None,
        };
        let [q, k, v] = [q, k, v].map(|xs| xs.unsqueeze(0));
        self.attend(&q?, &k?, &v?, &mask)?.squeeze(0)
    }

    /// `xs` is `(patches, hidden)`.
    fn forward(
        &self,
        xs: &Tensor,
        (cos, sin): &(Tensor, Tensor),
        windows: Option<&Windows>,
    ) -> Result<Tensor> {
        let patches = xs.dim(0)?;
        let qkv = self.qkv.forward(xs)?;
        let mut start = 0;
        let mut heads = |heads: usize| -> Result<Tensor> {
            let width = heads * self.shape.head_dim;
            let part = qkv.narrow(1, start, width)?;
            start += width;
            part.reshape((1, patches, heads, self.shape.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let (q, k, v) = (
            heads(self.shape.num_heads)?,
            heads(self.shape.num_kv_heads)?,
            heads(self.shape.num_kv_heads)?,
        );
        let (q, k) = apply_rotary_preselected_qk(&q, &k, cos, sin, true)?;
        let (q, k, v) = (q.squeeze(0)?, k.squeeze(0)?, v.squeeze(0)?);
        let out = match windows.filter(|_| self.window.is_some()) {
            Some(windows) => self.windowed(&q, &k, &v, windows)?.narrow(1, 0, patches)?,
            None => self.whole(&q, &k, &v)?,
        };
        self.proj
            .forward(&out.transpose(0, 1)?.contiguous()?.flatten_from(1)?)
    }
}

struct Block {
    norms: [VisionNorm; 2],
    attn: Attention,
    mlp: VisionMlp,
}

pub(crate) struct MimoVisionTower {
    cfg: MimoVisionConfig,
    patch_embed: PatchEmbed,
    rope: VisionRotaryEmbedding,
    blocks: Vec<Block>,
    merger: PatchMerger,
}

impl MimoVisionTower {
    pub(crate) fn new(
        cfg: &MimoVisionConfig,
        vb: ShardedVarBuilder,
        comm: &std::sync::Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let shape = cfg.shape();
        let mlp = MlpKind::Gated {
            hidden_dim: cfg.intermediate_size,
            act: cfg.hidden_act,
        };
        let block = |layer: usize| {
            let vb = vb.pp("blocks").pp(layer);
            let norm = |name| VisionNorm::new(NormKind::Rms, cfg.hidden_size, vb.pp(name));
            Ok(Block {
                norms: [norm("norm1")?, norm("norm2")?],
                attn: Attention::new(cfg, layer, vb.pp("attn"))?,
                mlp: VisionMlp::new(mlp, cfg.hidden_size, vb.pp("mlp"), comm)?,
            })
        };
        Ok(Self {
            patch_embed: PatchEmbed::new(shape, vb.pp("patch_embed"))?,
            rope: VisionRotaryEmbedding::new(shape, vb.device())?,
            blocks: (0..cfg.depth).map(block).collect::<Result<_>>()?,
            merger: PatchMerger::without_bias(
                cfg.out_hidden_size,
                cfg.hidden_size,
                cfg.spatial_merge_size,
                vb.pp("merger"),
            )?,
            cfg: cfg.clone(),
        })
    }

    fn reordered(&self, xs: &Tensor, order: &Tensor) -> Result<Tensor> {
        let (patches, width) = xs.dims2()?;
        let unit = self.cfg.spatial_merge_size.pow(2);
        xs.reshape((patches / unit, unit, width))?
            .index_select(order, 0)?
            .reshape((patches, width))
    }

    /// The features of one grid of `(rows, columns)` patches, `(rows * columns / merge^2, out)`.
    fn see_grid(&self, xs: Tensor, (rows, columns): (u32, u32)) -> Result<Tensor> {
        let device = xs.device().clone();
        #[allow(clippy::cast_possible_truncation)]
        let merge = self.cfg.spatial_merge_size as u32;
        let (rows_merged, columns_merged) = (rows / merge, columns / merge);
        // where each merged patch goes, counted along the columns, and back
        let transposed = |of: u32, along: u32| {
            let order = (0..along).flat_map(|c| (0..of).map(move |r| r * along + c));
            Tensor::from_iter(order, &device)
        };
        let to_columns = transposed(rows_merged, columns_merged)?;
        let to_rows = transposed(columns_merged, rows_merged)?;

        let grid = Tensor::new(&[[1, rows, columns]], &device)?;
        let angles = self.rope.angles(&grid, &device)?;
        let dtype = xs.dtype();
        let table = |angles: Tensor| -> Result<(Tensor, Tensor)> {
            Ok((
                angles.cos()?.to_dtype(dtype)?,
                angles.sin()?.to_dtype(dtype)?,
            ))
        };
        let row_rope = table(angles.clone())?;
        let column_rope = table(self.reordered(&angles, &to_columns)?)?;
        let patches = xs.dim(0)?;
        let windows = self
            .cfg
            .window()
            .map(|window| Windows::new(patches, window, dtype, &device))
            .transpose()?;

        let mut xs = xs;
        let mut by_column = false;
        for (layer, block) in self.blocks.iter().enumerate() {
            let wants = self.cfg.by_column(layer);
            if wants != by_column {
                xs = self.reordered(&xs, if wants { &to_columns } else { &to_rows })?;
                by_column = wants;
            }
            let rope = if by_column { &column_rope } else { &row_rope };
            let normed = block.norms[0].forward(&xs)?;
            xs = (xs + block.attn.forward(&normed, rope, windows.as_ref())?)?;
            xs = (&xs + block.mlp.forward(&block.norms[1].forward(&xs)?)?)?;
        }
        self.merger.forward(&xs)
    }

    /// The features of `patches` on a `(time, rows, columns)` grid, each moment seen alone.
    pub(crate) fn forward(
        &self,
        patches: &Tensor,
        [time, rows, columns]: [u32; 3],
    ) -> Result<Tensor> {
        let of_grid = (rows * columns) as usize;
        let seen = (0..time as usize).map(|at| {
            let patches = patches.narrow(0, at * of_grid, of_grid)?;
            let xs = self
                .patch_embed
                .forward(&patches.to_dtype(self.merger.dtype())?)?;
            self.see_grid(xs, (rows, columns))
        });
        Tensor::cat(&seen.collect::<Result<Vec<_>>>()?, 0)
    }

    pub(crate) fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("patch_embed")
            .extend(self.patch_embed.residual_tensors());
        for (layer, block) in self.blocks.iter().enumerate() {
            let uvb = uvb.pp("blocks").pp(layer);
            for (name, norm) in ["norm1", "norm2"].into_iter().zip(&block.norms) {
                uvb.pp(name).add(norm);
            }
            let attn = uvb.pp("attn");
            attn.pp("qkv").add(&block.attn.qkv);
            attn.pp("proj").add(&block.attn.proj);
            if let Some(sinks) = &block.attn.sinks {
                attn.add_tensor("sinks", sinks.clone());
            }
            uvb.pp("mlp").extend(block.mlp.residual_tensors());
        }
        uvb.pp("merger").extend(self.merger.residual_tensors());
    }
}
