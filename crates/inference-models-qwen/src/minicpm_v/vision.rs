//! MiniCPM-V's SigLIP tower: patches of any grid, a merger of every 2x2 block among its layers and another behind them.

use inference_nn::vision::siglip::{
    Encoder, SiglipAttention, SiglipVisionConfig, nearest_positions,
};
use inference_quant::{Convolution, ShardedVarBuilder};
use inference_tensor::nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module};
use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    attention::AttentionMask,
    layers::{conv2d, layer_norm, linear},
    media_inputs::image_prompt::PromptImage,
    utils::unvarbuilder::UnVarBuilder,
    vision::image_text::ImageTower,
};

use super::config::{DownsampleMode, MiniCpmVConfig};

const BLOCK_SIDE: usize = 2;
const BLOCK: usize = BLOCK_SIDE * BLOCK_SIDE;
const PROJECTOR_NORM_EPS: f64 = 1e-6;

/// `(grids, rows * columns, channels)` as `(grids, blocks, BLOCK, channels)`.
fn blocks(xs: &Tensor, (rows, columns): (usize, usize)) -> Result<Tensor> {
    let (grids, _, channels) = xs.dims3()?;
    let side = BLOCK_SIDE;
    xs.reshape((grids, rows / side, side, columns / side, side, channels))?
        .permute((0, 1, 3, 2, 4, 5))?
        .reshape((grids, rows * columns / BLOCK, BLOCK, channels))
}

struct BlockMlp {
    pre_norm: LayerNorm,
    linear_1: Linear,
    linear_2: Linear,
}

impl BlockMlp {
    fn new(
        [channels, inner, out]: [usize; 3],
        norm_eps: f64,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let (l1_vb, l2_vb) = if vb.contains_tensor("mlp.0.weight") {
            (vb.pp("mlp").pp(0), vb.pp("mlp").pp(2))
        } else {
            (vb.pp("linear_1"), vb.pp("linear_2"))
        };
        Ok(Self {
            pre_norm: layer_norm(channels, norm_eps, vb.pp("pre_norm"))?,
            linear_1: linear(channels, inner, l1_vb)?,
            linear_2: linear(inner, out, l2_vb)?,
        })
    }

    fn forward(&self, xs: &Tensor, activation: fn(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
        let xs = self.linear_1.forward(&self.pre_norm.forward(xs)?)?;
        self.linear_2.forward(&activation(&xs)?)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("pre_norm").add(&self.pre_norm);
        uvb.pp("linear_1").add(&self.linear_1);
        uvb.pp("linear_2").add(&self.linear_2);
    }
}

/// Each block's patches attend to one another and become one.
struct WindowMerger {
    norm: LayerNorm,
    attention: SiglipAttention,
    mlp: BlockMlp,
}

impl WindowMerger {
    fn new(cfg: &MiniCpmVConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let vision = &cfg.vision_config;
        let (hidden, eps) = (vision.hidden_size, vision.layer_norm_eps);
        let sizes = [BLOCK * hidden, cfg.window_intermediate_size(), hidden];
        Ok(Self {
            norm: layer_norm(hidden, eps, vb.pp("layer_norm1"))?,
            attention: SiglipAttention::new(vision.clone(), vb.pp("self_attn"))?,
            mlp: BlockMlp::new(sizes, eps, vb)?,
        })
    }

    fn forward(&self, xs: &Tensor, grid: (usize, usize)) -> Result<Tensor> {
        let xs = blocks(xs, grid)?;
        let (grids, windows, _, hidden) = xs.dims4()?;
        let xs = xs.reshape((grids * windows, BLOCK, hidden))?;
        let attended = self
            .attention
            .forward(&self.norm.forward(&xs)?, &AttentionMask::None)?;
        let xs = (xs + attended)?;
        let merged = self
            .mlp
            .forward(&xs.reshape((grids, windows, BLOCK * hidden))?, Tensor::gelu)?;
        merged + xs.mean(1)?.reshape((grids, windows, hidden))?
    }
}

pub struct MiniCpmVTower {
    patch: Conv2d,
    positions: Tensor,
    side: usize,
    layers: Encoder,
    /// With the number of layers in front of it.
    window_merger: Option<(usize, WindowMerger)>,
    num_layers: usize,
    norm: LayerNorm,
    projector: BlockMlp,
    device: Device,
    dtype: DType,
    tower_prefix: Vec<&'static str>,
    projector_prefix: Vec<&'static str>,
}

impl MiniCpmVTower {
    /// `vb` is at the checkpoint's `model`.
    pub fn new(cfg: &MiniCpmVConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let tower = vb.pp("vision_tower");
        Self::new_with_prefixes(
            cfg,
            &tower,
            &tower.pp("vit_merger"),
            &vb.pp("merger").pp("mlp").pp(0),
            vec!["model", "vision_tower"],
            vec!["model", "merger", "mlp", "0"],
        )
    }

    pub fn new_with_prefixes(
        cfg: &MiniCpmVConfig,
        tower: &ShardedVarBuilder,
        merger: &ShardedVarBuilder,
        projector: &ShardedVarBuilder,
        tower_prefix: Vec<&'static str>,
        projector_prefix: Vec<&'static str>,
    ) -> Result<Self> {
        let vision: &SiglipVisionConfig = &cfg.vision_config;
        let (hidden, patch) = (vision.hidden_size, vision.patch_size);
        let embeddings = tower.pp("embeddings");
        let side = vision.image_size / patch;
        let stride = Conv2dConfig {
            stride: patch,
            ..Default::default()
        };
        let window_merger = match cfg.downsample_mode {
            DownsampleMode::Four => None,
            DownsampleMode::Sixteen => {
                Some((cfg.insert_layer_id + 1, WindowMerger::new(cfg, merger)?))
            }
        };
        let merged = BLOCK * hidden;
        Ok(Self {
            patch: conv2d(
                vision.num_channels,
                hidden,
                patch,
                stride,
                embeddings.pp("patch_embedding"),
            )?,
            positions: embeddings.get((side * side, hidden), "position_embedding.weight")?,
            side,
            layers: Encoder::new(vision, tower.pp("encoder"))?,
            window_merger,
            num_layers: vision.num_hidden_layers,
            norm: layer_norm(hidden, vision.layer_norm_eps, tower.pp("post_layernorm"))?,
            projector: BlockMlp::new(
                [merged, merged, cfg.text_config.hidden_size],
                PROJECTOR_NORM_EPS,
                projector,
            )?,
            device: tower.device().clone(),
            dtype: tower.dtype(),
            tower_prefix,
            projector_prefix,
        })
    }

    /// The tokens of `(grids * rows * columns, 3, patch, patch)`, one grid after another.
    fn encode_grids(&self, patches: &Tensor, grid: (usize, usize)) -> Result<Tensor> {
        let (rows, columns) = grid;
        let patches = patches.to_device(&self.device)?.to_dtype(self.dtype)?;
        let ids = nearest_positions(grid, self.side);
        let ids = Tensor::from_vec(ids, rows * columns, &self.device)?;
        let xs = Convolution
            .forward_2d(&self.patch, &patches)?
            .reshape(((), rows * columns, self.positions.dim(1)?))?
            .broadcast_add(&self.positions.index_select(&ids, 0)?)?;
        let run =
            |xs: &Tensor, layers| self.layers.forward_layers(xs, &AttentionMask::None, layers);
        let (xs, grid) = match &self.window_merger {
            None => (run(&xs, 0..self.num_layers)?, grid),
            Some((front, merger)) => {
                let merged = merger.forward(&run(&xs, 0..*front)?, grid)?;
                let grid = (rows / BLOCK_SIDE, columns / BLOCK_SIDE);
                (run(&merged, *front..self.num_layers)?, grid)
            }
        };
        let xs = blocks(&self.norm.forward(&xs)?, grid)?;
        let merged = xs.reshape(((), BLOCK * self.positions.dim(1)?))?;
        self.projector.forward(&merged, Tensor::gelu_erf)
    }
}

impl ImageTower for MiniCpmVTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let (rows, columns) = image.grid.whole;
        let whole = rows * columns;
        let overview = self.encode_grids(&image.pixels.narrow(0, 0, whole)?, image.grid.whole)?;
        let Some(slices) = image.grid.slices else {
            return Ok(overview);
        };
        let rest = image.pixels.dim(0)? - whole;
        let slices = self.encode_grids(&image.pixels.narrow(0, whole, rest)?, slices.patches)?;
        Tensor::cat(&[overview, slices], 0)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let mut tower = uvb.pp(self.tower_prefix[0]);
        for p in &self.tower_prefix[1..] {
            tower = tower.pp(*p);
        }
        let embeddings = tower.pp("embeddings");
        embeddings.pp("patch_embedding").add(&self.patch);
        embeddings
            .pp("position_embedding")
            .add_tensor("weight", self.positions.clone());
        tower.pp("encoder").extend(self.layers.residual_tensors());
        if let Some((_, merger)) = &self.window_merger {
            let uvb = tower.pp("vit_merger");
            uvb.pp("layer_norm1").add(&merger.norm);
            uvb.pp("self_attn")
                .extend(merger.attention.residual_tensors());
            merger.mlp.add_residual(&uvb);
        }
        tower.pp("post_layernorm").add(&self.norm);
        let mut proj = uvb.pp(self.projector_prefix[0]);
        for p in &self.projector_prefix[1..] {
            proj = proj.pp(*p);
        }
        self.projector.add_residual(&proj);
        uvb.to_safetensors()
    }
}
