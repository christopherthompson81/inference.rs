use inference_nn::vision::{
    image_text::ImageTower,
    plain_vit::{VitLayer, VitLayerNames, VitQkvNames, VitShape},
};
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Conv2d, Conv2dConfig, Module};
use inference_tensor::{Result, Tensor};

use crate::{
    layers::{Activation, RmsNorm, conv2d},
    media_inputs::image_prompt::PromptImage,
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
};

const TOWER: &str = "vit";
const PATCHES: &str = "embeddings.patch_embedding";
const POSITIONS: &str = "embeddings.position_embedding.weight";
const PROJECTOR: &str = "perceive";
const LAYER: VitLayerNames = VitLayerNames {
    qkv: VitQkvNames::Split(["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
    output: "self_attn.o_proj",
    norms: ["input_layernorm", "post_attention_layernorm"],
    mlp: ["mlp.dense_h_to_4h", "mlp.dense_4h_to_h"],
    layer_scales: None,
};
const RGB: usize = 3;

serde_default_fn!(usize, default_patch_size, 16);
serde_default_fn!(usize, default_merge_size, 2);
serde_default_fn!(usize, default_max_image_size, 2048);
serde_default_fn!(f64, default_eps, 1e-5);
serde_default_fn!(bool, default_class_position, true);
serde_default_fn!(Activation, default_act, Activation::Gelu);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Hy4FlashVisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_act")]
    pub hidden_act: Activation,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_merge_size")]
    pub spatial_merge_size: usize,
    /// Side length covered by the learned position embedding grid.
    #[serde(default = "default_max_image_size")]
    pub max_image_size: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f64,
    /// Row 0 of `position_embedding` is an unused CLS slot in HF checkpoints; GGUF mmproj drops it.
    #[serde(default = "default_class_position")]
    pub class_position: bool,
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
}

impl Hy4FlashVisionConfig {
    fn shape(&self) -> VitShape {
        VitShape {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            layer_norm_eps: self.rms_norm_eps,
            act: self.hidden_act,
        }
    }

    fn side(&self) -> usize {
        self.max_image_size / self.patch_size
    }

    pub(crate) fn tower_elems(&self, text_hidden_size: usize) -> usize {
        let hidden = self.hidden_size;
        let merge2 = self.spatial_merge_size.pow(2);
        let mid = hidden * merge2;
        hidden * RGB * self.patch_size.pow(2)
            + self.side().pow(2) * hidden
            + self.num_hidden_layers * self.shape().layer_elems()
            + mid * hidden * merge2
            + text_hidden_size * mid
    }

    pub(crate) fn tower_act_elems(&self) -> usize {
        2 * self.side().pow(2) * self.intermediate_size
    }
}

pub(super) struct Hy4FlashTower {
    cfg: Hy4FlashVisionConfig,
    patches: Conv2d,
    positions: Tensor,
    layers: Vec<VitLayer>,
    pre_norm: RmsNorm,
    merge: Conv2d,
    proj: Conv2d,
    newline: Tensor,
    vb: ShardedVarBuilder,
}

impl Hy4FlashTower {
    pub(super) fn new(
        cfg: &Hy4FlashVisionConfig,
        text_hidden_size: usize,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let vb = vb.pp(TOWER);
        let (hidden, side) = (cfg.hidden_size, cfg.side());
        let merge = cfg.spatial_merge_size;
        let mid = hidden * merge * merge;
        let strided = |stride: usize| Conv2dConfig {
            stride,
            ..Default::default()
        };
        let pos_rows = side * side + usize::from(cfg.class_position);
        let positions = vb.get((pos_rows, hidden), POSITIONS)?;
        let layers_vb = vb.pp("layers");
        let projector = vb.pp(PROJECTOR);
        Ok(Self {
            cfg: cfg.clone(),
            patches: conv2d(
                RGB,
                hidden,
                cfg.patch_size,
                strided(cfg.patch_size),
                vb.pp(PATCHES),
            )?,
            positions,
            layers: (0..cfg.num_hidden_layers)
                .map(|layer| VitLayer::new(cfg.shape(), LAYER, &layers_vb.pp(layer)))
                .collect::<Result<_>>()?,
            pre_norm: RmsNorm::new(hidden, cfg.rms_norm_eps, projector.pp("norm"))?,
            merge: conv2d(hidden, mid, merge, strided(merge), projector.pp("proj.0"))?,
            proj: conv2d(mid, text_hidden_size, 1, strided(1), projector.pp("proj.2"))?,
            newline: projector.get(text_hidden_size, "image_newline")?,
            vb,
        })
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn position_grid(&self, rows: usize, columns: usize) -> Result<Tensor> {
        let side = self.cfg.side();
        let grid = self
            .positions
            .narrow(0, usize::from(self.cfg.class_position), side * side)?
            .reshape((side, side, self.cfg.hidden_size))?;
        if rows == side && columns == side {
            return grid.reshape((rows * columns, self.cfg.hidden_size));
        }
        // Matches Hunyuan/Hy4-flash's `F.interpolate(..., scale_factor=(target + 0.1) / side, mode="bilinear", align_corners=False)`.
        let axis_mat = |src: usize, dst: usize| -> Vec<f32> {
            let scale = (dst as f32 + 0.1) / src as f32;
            let mut mat = vec![0f32; dst * src];
            for i in 0..dst {
                let f = (i as f32 + 0.5) / scale - 0.5;
                let lo = f.floor() as isize;
                let hi = lo + 1;
                let y0 = lo.clamp(0, src as isize - 1) as usize;
                let y1 = hi.clamp(0, src as isize - 1) as usize;
                let w1 = (f - y0 as f32).clamp(0.0, 1.0);
                let w0 = 1.0 - w1;
                mat[i * src + y0] += w0;
                mat[i * src + y1] += w1;
            }
            mat
        };
        let dev = grid.device();
        let dtype = grid.dtype();
        let c = self.cfg.hidden_size;
        let wh = Tensor::from_vec(axis_mat(side, rows), (rows, side), dev)?;
        let ww = Tensor::from_vec(axis_mat(side, columns), (columns, side), dev)?;
        let t_f32 = grid.to_dtype(inference_tensor::DType::F32)?;
        let after_h = wh
            .matmul(&t_f32.reshape((side, side * c))?)?
            .reshape((rows, side, c))?;
        let after_w = after_h
            .transpose(1, 2)?
            .contiguous()?
            .reshape((rows * c, side))?
            .matmul(&ww.t()?.contiguous()?)?
            .reshape((rows, c, columns))?
            .transpose(1, 2)?
            .contiguous()?;
        after_w.reshape((rows * columns, c))?.to_dtype(dtype)
    }
}

impl ImageTower for Hy4FlashTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let pixels = image
            .pixels
            .to_device(self.vb.device())?
            .to_dtype(self.vb.dtype())?;
        let xs = self.patches.forward(&pixels.unsqueeze(0)?)?;
        let (batch, hidden, rows, columns) = xs.dims4()?;
        let xs = xs.flatten_from(2)?.transpose(1, 2)?;
        let mut xs = xs.broadcast_add(&self.position_grid(rows, columns)?)?;
        for layer in &self.layers {
            xs = layer.forward(&xs, None)?;
        }
        let xs = self
            .pre_norm
            .forward(&xs)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, hidden, rows, columns))?;
        let xs = Activation::Gelu.forward(&self.merge.forward(&xs)?)?;
        let xs = self.proj.forward(&xs)?.squeeze(0)?;
        let (out_dim, oh, _) = xs.dims3()?;
        let newlines = self
            .newline
            .reshape((out_dim, 1, 1))?
            .broadcast_as((out_dim, oh, 1))?;
        let xs = Tensor::cat(&[&xs, &newlines], 2)?;
        xs.flatten_from(1)?.t()?.contiguous()
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let tower = uvb.pp(TOWER);
        tower.pp(PATCHES).add(&self.patches);
        tower.add_tensor(POSITIONS, self.positions.clone());
        let layers = tower.pp("layers");
        for (index, layer) in self.layers.iter().enumerate() {
            layer.add_residual(&layers.pp(index));
        }
        let projector = tower.pp(PROJECTOR);
        projector.pp("norm").add(&self.pre_norm);
        projector.pp("proj.0").add(&self.merge);
        projector.pp("proj.2").add(&self.proj);
        projector.add_tensor("image_newline", self.newline.clone());
        uvb.to_safetensors()
    }
}
