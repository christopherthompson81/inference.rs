use inference_nn::vision::{
    image_text::ImageTower,
    moonvit::{PosInterpMode, interpolate_2d_pos_emb},
    plain_vit::{VitLayer, VitLayerNames, VitQkvNames, VitShape},
};
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Conv2d, Conv2dConfig, Linear, Module};
use inference_tensor::{Result, Tensor};

use crate::{
    layers::{Activation, RmsNorm, conv2d, linear},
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

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct HunyuanVisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub hidden_act: Activation,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_merge_size")]
    pub spatial_merge_size: usize,
    /// The side the position table covers.
    #[serde(default = "default_max_image_size")]
    pub max_image_size: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f64,
    /// Whether the position table starts with a class token's row, which llama.cpp's files leave out.
    #[serde(default = "default_class_position")]
    pub class_position: bool,
    /// The preprocessor config's limits, where a GGUF has them instead.
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
}

impl HunyuanVisionConfig {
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
        hidden * RGB * self.patch_size.pow(2)
            + self.side().pow(2) * hidden
            + self.num_hidden_layers * self.shape().layer_elems()
            + 2 * hidden * hidden * self.spatial_merge_size.pow(2)
            + 8 * hidden * hidden
            + 4 * hidden * text_hidden_size
    }

    /// The MLP's values, in and out, over the largest image.
    pub(crate) fn tower_act_elems(&self) -> usize {
        2 * self.side().pow(2) * self.intermediate_size
    }
}

pub(super) struct HunyuanTower {
    cfg: HunyuanVisionConfig,
    patches: Conv2d,
    positions: Tensor,
    layers: Vec<VitLayer>,
    before: RmsNorm,
    merge: Conv2d,
    widen: Conv2d,
    newline: Tensor,
    projector: Linear,
    begin: Tensor,
    end: Tensor,
    /// In the checkpoint, and in no forward.
    separator: Tensor,
    after: RmsNorm,
    vb: ShardedVarBuilder,
}

impl HunyuanTower {
    pub(super) fn new(
        cfg: &HunyuanVisionConfig,
        text_hidden_size: usize,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let vb = vb.pp(TOWER);
        let (hidden, side) = (cfg.hidden_size, cfg.side());
        let strided = |stride: usize| Conv2dConfig {
            stride,
            ..Default::default()
        };
        let positions = side * side + usize::from(cfg.class_position);
        let positions = vb.get((positions, hidden), POSITIONS)?;
        let layers = vb.pp("layers");
        let projector = vb.pp(PROJECTOR);
        let mark = |name: &str| projector.get(text_hidden_size, name);
        let merge = cfg.spatial_merge_size;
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
                .map(|layer| VitLayer::new(cfg.shape(), LAYER, &layers.pp(layer)))
                .collect::<Result<_>>()?,
            before: RmsNorm::new(hidden, cfg.rms_norm_eps, projector.pp("before_rms"))?,
            merge: conv2d(
                hidden,
                2 * hidden,
                merge,
                strided(merge),
                projector.pp("proj.0"),
            )?,
            widen: conv2d(
                2 * hidden,
                4 * hidden,
                1,
                strided(1),
                projector.pp("proj.2"),
            )?,
            newline: projector.get(4 * hidden, "image_newline")?,
            projector: linear(4 * hidden, text_hidden_size, projector.pp("mlp"))?,
            begin: mark("image_begin")?,
            end: mark("image_end")?,
            separator: mark("image_sep")?,
            after: RmsNorm::new(
                text_hidden_size,
                cfg.rms_norm_eps,
                projector.pp("after_rms"),
            )?,
            vb,
        })
    }

    fn position_grid(&self, rows: usize, columns: usize) -> Result<Tensor> {
        let side = self.cfg.side();
        let grid = self
            .positions
            .narrow(0, usize::from(self.cfg.class_position), side * side)?
            .reshape((side, side, self.cfg.hidden_size))?;
        interpolate_2d_pos_emb(&grid, rows, columns, PosInterpMode::Bilinear)
    }
}

impl ImageTower for HunyuanTower {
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
            .before
            .forward(&xs)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, hidden, rows, columns))?;
        let xs = self.cfg.hidden_act.forward(&self.merge.forward(&xs)?)?;
        let xs = self.widen.forward(&xs)?.squeeze(0)?;
        let (wide, rows, _) = xs.dims3()?;
        let newlines = self
            .newline
            .reshape((wide, 1, 1))?
            .broadcast_as((wide, rows, 1))?;
        let xs = Tensor::cat(&[&xs, &newlines], 2)?;
        let xs = xs.flatten_from(1)?.t()?.contiguous()?;
        let xs = self.projector.forward(&xs)?;
        let xs = Tensor::cat(
            &[&self.begin.unsqueeze(0)?, &xs, &self.end.unsqueeze(0)?],
            0,
        )?;
        self.after.forward(&xs)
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
        projector.pp("before_rms").add(&self.before);
        projector.pp("proj.0").add(&self.merge);
        projector.pp("proj.2").add(&self.widen);
        projector.pp("mlp").add(&self.projector);
        projector.pp("after_rms").add(&self.after);
        for (name, tensor) in [
            ("image_newline", &self.newline),
            ("image_begin", &self.begin),
            ("image_end", &self.end),
            ("image_sep", &self.separator),
        ] {
            projector.add_tensor(name, tensor.clone());
        }
        uvb.to_safetensors()
    }
}
