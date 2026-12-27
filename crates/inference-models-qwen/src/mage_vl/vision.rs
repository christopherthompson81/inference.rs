use inference_quant::ShardedVarBuilder;
use inference_tensor::{
    Result, Tensor,
    nn::{LayerNorm, Linear, Module},
};

use crate::{
    layers::{Activation, layer_norm},
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
    vision::{
        plain_vit::{VitLayer, VitLayerNames, VitQkvNames, VitRope, VitShape},
        qwen_vl::{NormKind, PatchMerger},
    },
};

pub(super) const PATCH_EMBEDDING: &str = "embeddings.patch_embedding.weight";
const PRE_NORM: &str = "layernorm_pre";
const LAYERS: &str = "encoder.layers";
const MERGER: &str = "merger";
const LAYER: VitLayerNames = VitLayerNames {
    qkv: VitQkvNames::Fused {
        weight: "self_attn.qkv.weight",
        bias: "self_attn.qkv.bias",
    },
    output: "self_attn.proj",
    norms: ["layer_norm1", "layer_norm2"],
    mlp: ["mlp.fc1", "mlp.fc2"],
    layer_scales: None,
};
const LAYER_NORM: &str = "layer_norm";
/// The parts of half a head that time, height and width turn, of `ROPE_PARTS`.
const ROPE_SPLIT: [usize; 3] = [4, 6, 6];
const ROPE_PARTS: usize = 16;

serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(usize, default_merge_size, 2);
serde_default_fn!(f64, default_rope_theta, 10_000.);
serde_default_fn!(String, default_norm, LAYER_NORM.to_string());

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MageVlVisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_channels")]
    pub num_channels: usize,
    pub patch_size: usize,
    #[serde(default = "default_merge_size")]
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
    pub hidden_act: Activation,
    pub layer_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_norm")]
    pub layer_norm_type: String,
    #[serde(default)]
    pub use_head: bool,
    #[serde(default)]
    pub use_patch_position_encoding: bool,
}

impl MageVlVisionConfig {
    fn shape(&self) -> VitShape {
        VitShape {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            layer_norm_eps: self.layer_norm_eps,
            act: self.hidden_act,
        }
    }

    fn patch_elems(&self) -> usize {
        self.num_channels * self.patch_size.pow(2)
    }

    pub fn weight_elems(&self) -> usize {
        let merged = self.hidden_size * self.spatial_merge_size.pow(2);
        self.num_hidden_layers * self.shape().layer_elems()
            + self.hidden_size * (self.patch_elems() + 4)
            + (merged + 1) * (merged + self.out_hidden_size)
    }

    // options of the published code that no published checkpoint sets
    fn check(&self) -> Result<()> {
        if self.layer_norm_type != LAYER_NORM || self.use_head || self.use_patch_position_encoding {
            inference_tensor::bail!(
                "a Mage-VL tower with `layer_norm_type: {}`, `use_head: {}` and `use_patch_position_encoding: {}` is \
                 not supported",
                self.layer_norm_type,
                self.use_head,
                self.use_patch_position_encoding
            );
        }
        let head_dim = self.shape().head_dim();
        if !head_dim.is_multiple_of(2 * ROPE_PARTS) {
            inference_tensor::bail!("a Mage-VL tower's heads of {head_dim} do not split 4:6:6");
        }
        Ok(())
    }
}

pub struct MageVlTower {
    patch_embedding: Tensor,
    pre_norm: LayerNorm,
    layers: Vec<VitLayer>,
    merger: PatchMerger,
    cfg: MageVlVisionConfig,
}

impl MageVlTower {
    pub fn new(cfg: &MageVlVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        cfg.check()?;
        let (width, patch) = (cfg.hidden_size, cfg.patch_size);
        let layers = vb.pp(LAYERS);
        Ok(Self {
            patch_embedding: vb.get((width, cfg.num_channels, patch, patch), PATCH_EMBEDDING)?,
            pre_norm: layer_norm(width, cfg.layer_norm_eps, vb.pp(PRE_NORM))?,
            layers: (0..cfg.num_hidden_layers)
                .map(|layer| VitLayer::new(cfg.shape(), LAYER, &layers.pp(layer)))
                .collect::<Result<_>>()?,
            merger: PatchMerger::new(
                NormKind::Layer,
                cfg.out_hidden_size,
                width,
                cfg.spatial_merge_size,
                vb.pp(MERGER),
            )?,
            cfg: cfg.clone(),
        })
    }

    // the angles of each value; both halves of a head have the same, so a pair turns by two different ones
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn rope(&self, (rows, columns): (usize, usize), frame: usize) -> Result<VitRope> {
        let merge = self.cfg.spatial_merge_size;
        let head_dim = self.cfg.shape().head_dim();
        let unit = head_dim / 2 / ROPE_PARTS;
        let theta = self.cfg.rope_theta as f32;
        let mut angles = Vec::with_capacity(rows * columns * head_dim);
        for cell in 0..rows * columns {
            // patches come block by block, each block one token
            let (block, inner) = (cell / merge.pow(2), cell % merge.pow(2));
            let blocks = columns / merge;
            let row = block / blocks * merge + inner / merge;
            let column = block % blocks * merge + inner % merge;
            let start = angles.len();
            for (at, parts) in [frame, row, column].into_iter().zip(ROPE_SPLIT) {
                let size = parts * unit;
                angles.extend((0..size).map(|i| {
                    let frequency = 1. / theta.powf(i as f32 / size as f32);
                    at as f32 * frequency
                }));
            }
            angles.extend_from_within(start..);
        }
        let table = |of: fn(f32) -> f32| {
            let values = angles.iter().map(|&angle| of(angle)).collect::<Vec<_>>();
            Tensor::from_vec(
                values,
                (rows * columns, head_dim),
                self.patch_embedding.device(),
            )
        };
        Ok(VitRope::Values(table(f32::cos)?, table(f32::sin)?))
    }

    /// `(tokens, text hidden size)` of `(patches, channels * patch * patch)` pixels in merge-block order.
    pub fn forward(&self, pixels: &Tensor, grid: (usize, usize), frame: usize) -> Result<Tensor> {
        let weight = &self.patch_embedding;
        let pixels = pixels
            .to_device(weight.device())?
            .to_dtype(weight.dtype())?;
        let embed = Linear::new(
            weight.reshape((self.cfg.hidden_size, self.cfg.patch_elems()))?,
            None,
        );
        let mut xs = self
            .pre_norm
            .forward(&embed.forward(&pixels)?.unsqueeze(0)?)?;
        let rope = self.rope(grid, frame)?;
        for layer in &self.layers {
            xs = layer.forward(&xs, Some(&rope))?;
        }
        self.merger.forward(&xs.squeeze(0)?)
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.add_tensor(PATCH_EMBEDDING, self.patch_embedding.clone());
        uvb.pp(PRE_NORM).add(&self.pre_norm);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.add_residual(&uvb.pp(LAYERS).pp(i));
        }
        uvb.pp(MERGER).extend(self.merger.residual_tensors());
        uvb.to_safetensors()
    }
}
