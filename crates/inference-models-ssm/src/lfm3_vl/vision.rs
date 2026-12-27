//! LFM3-VL's tower: gated depthwise convolutions over the patch grid between layers of two-way grouped-query attention.

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::{
    attention::{AttentionMask, FlashParams, SdpaParams},
    layers::{
        Activation, RmsNorm, Sdpa, apply_rotary_preselected_qk, conv2d_no_bias, layer_norm,
        linear_b, linear_no_bias,
    },
    media_inputs::image_prompt::PromptImage,
    utils::unvarbuilder::UnVarBuilder,
    vision::{
        image_text::ImageTower,
        plain_vit::{FirstAxis, grid_rope},
        qwen3_vl::compute_dtype,
    },
};

use super::{Config, VisionConfig};

const FULL_ATTENTION: &str = "full_attention";
pub(super) const CONV: &str = "conv";
const AXIAL_ROPE: &str = "axial";
/// What a convolution's input projection gives: the two gates and the values.
const CONV_PARTS: usize = 3;
const MODEL: &str = "model";
const TOWER: &str = "vision_tower";
const PROJECTOR: &str = "multi_modal_projector";

struct Attention {
    projections: [Linear; 3],
    out_proj: Linear,
    q_layernorm: RmsNorm,
    k_layernorm: RmsNorm,
    heads: usize,
    kv_heads: usize,
}

const ATTENTION_PROJECTIONS: [&str; 3] = ["q_proj", "k_proj", "v_proj"];

impl Attention {
    fn new(cfg: &VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let (hidden, head_dim) = (cfg.hidden_size, cfg.head_dim());
        let kv = cfg.num_key_value_heads * head_dim;
        let projection =
            |i: usize, out| linear_no_bias(hidden, out, vb.pp(ATTENTION_PROJECTIONS[i]));
        Ok(Self {
            projections: [
                projection(0, hidden)?,
                projection(1, kv)?,
                projection(2, kv)?,
            ],
            out_proj: linear_no_bias(hidden, hidden, vb.pp("out_proj"))?,
            q_layernorm: RmsNorm::new(head_dim, cfg.norm_eps, vb.pp("q_layernorm"))?,
            k_layernorm: RmsNorm::new(head_dim, cfg.norm_eps, vb.pp("k_layernorm"))?,
            heads: cfg.num_attention_heads,
            kv_heads: cfg.num_key_value_heads,
        })
    }

    fn forward(&self, xs: &Tensor, (cos, sin): &(Tensor, Tensor)) -> Result<Tensor> {
        let (batch, tokens, hidden) = xs.dims3()?;
        let heads = |i: usize, heads| {
            let projected = self.projections[i].forward(xs)?;
            projected.reshape((batch, tokens, heads, ()))
        };
        let first = |xs: Tensor| xs.transpose(1, 2)?.contiguous();
        let q = first(self.q_layernorm.forward(&heads(0, self.heads)?)?)?;
        let k = first(self.k_layernorm.forward(&heads(1, self.kv_heads)?)?)?;
        let v = first(heads(2, self.kv_heads)?)?;
        let (q, k) = apply_rotary_preselected_qk(&q, &k, cos, sin, true)?;
        #[allow(clippy::cast_precision_loss)]
        let params = SdpaParams {
            n_kv_groups: self.heads / self.kv_heads,
            sliding_window: None,
            softcap: None,
            softmax_scale: ((hidden / self.heads) as f32).powf(-0.5),
            sinks: None,
            chunk: None,
        };
        let flash = FlashParams::empty(false);
        let out = Sdpa.run_attention(&q, &k, &v, &AttentionMask::None, Some(&flash), &params)?;
        self.out_proj
            .forward(&out.transpose(1, 2)?.reshape((batch, tokens, hidden))?)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        for (name, projection) in ATTENTION_PROJECTIONS.into_iter().zip(&self.projections) {
            uvb.pp(name).add(projection);
        }
        uvb.pp("out_proj").add(&self.out_proj);
        uvb.pp("q_layernorm").add(&self.q_layernorm);
        uvb.pp("k_layernorm").add(&self.k_layernorm);
    }
}

struct GridConv {
    in_proj: Linear,
    spatial_conv: Conv2d,
    out_proj: Linear,
}

impl GridConv {
    fn new(cfg: &VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let conv = Conv2dConfig {
            padding: cfg.conv_kernel_size / 2,
            groups: hidden,
            ..Default::default()
        };
        let vb_conv = vb.pp("spatial_conv");
        Ok(Self {
            in_proj: linear_no_bias(hidden, CONV_PARTS * hidden, vb.pp("in_proj"))?,
            spatial_conv: conv2d_no_bias(hidden, hidden, cfg.conv_kernel_size, conv, vb_conv)?,
            out_proj: linear_no_bias(hidden, hidden, vb.pp("out_proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor, (rows, columns): (usize, usize)) -> Result<Tensor> {
        let (batch, tokens, hidden) = xs.dims3()?;
        let parts = self.in_proj.forward(xs)?.chunk(CONV_PARTS, D::Minus1)?;
        let grid = (&parts[0] * &parts[2])?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, hidden, rows, columns))?;
        let seen = self.spatial_conv.forward(&grid)?;
        let seen = seen.reshape((batch, hidden, tokens))?.transpose(1, 2)?;
        self.out_proj.forward(&(&parts[1] * seen)?)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("in_proj").add(&self.in_proj);
        uvb.pp("spatial_conv").add(&self.spatial_conv);
        uvb.pp("out_proj").add(&self.out_proj);
    }
}

enum Operator {
    Attention(Attention),
    Conv(GridConv),
}

struct Layer {
    operator_norm: RmsNorm,
    operator: Operator,
    ffn_norm: RmsNorm,
    /// `w1`, `w2` and `w3`: the gate, the way down and the way up.
    feed_forward: [Linear; 3],
}

const FEED_FORWARD: [&str; 3] = ["w1", "w2", "w3"];

impl Layer {
    fn new(cfg: &VisionConfig, layer: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let (hidden, ff) = (cfg.hidden_size, cfg.intermediate_size);
        let operator = match cfg.layer_types.get(layer).map(String::as_str) {
            Some(FULL_ATTENTION) => Operator::Attention(Attention::new(cfg, vb.pp("self_attn"))?),
            Some(CONV) => Operator::Conv(GridConv::new(cfg, vb.pp(CONV))?),
            other => inference_tensor::bail!("LFM3-VL's vision layer {layer} is of type {other:?}"),
        };
        let vb_ff = vb.pp("feed_forward");
        let linear = |i: usize, from, to| linear_no_bias(from, to, vb_ff.pp(FEED_FORWARD[i]));
        Ok(Self {
            operator_norm: RmsNorm::new(hidden, cfg.norm_eps, vb.pp("operator_norm"))?,
            operator,
            ffn_norm: RmsNorm::new(hidden, cfg.norm_eps, vb.pp("ffn_norm"))?,
            feed_forward: [
                linear(0, hidden, ff)?,
                linear(1, ff, hidden)?,
                linear(2, hidden, ff)?,
            ],
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        grid: (usize, usize),
        rope: &(Tensor, Tensor),
    ) -> Result<Tensor> {
        let normed = self.operator_norm.forward(xs)?;
        let operated = match &self.operator {
            Operator::Attention(attention) => attention.forward(&normed, rope)?,
            Operator::Conv(conv) => conv.forward(&normed, grid)?,
        };
        let xs = (xs + operated)?;
        let normed = self.ffn_norm.forward(&xs)?;
        let [gate, down, up] = &self.feed_forward;
        let gated = (gate.forward(&normed)?.silu()? * up.forward(&normed)?)?;
        xs + down.forward(&gated)?
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("operator_norm").add(&self.operator_norm);
        uvb.pp("ffn_norm").add(&self.ffn_norm);
        match &self.operator {
            Operator::Attention(attention) => attention.add_residual(&uvb.pp("self_attn")),
            Operator::Conv(conv) => conv.add_residual(&uvb.pp(CONV)),
        }
        for (name, linear) in FEED_FORWARD.into_iter().zip(&self.feed_forward) {
            uvb.pp("feed_forward").pp(name).add(linear);
        }
    }
}

/// The merger of 2x2 cells into the text model.
struct Projector {
    layer_norm: LayerNorm,
    linear_1: Linear,
    act: Activation,
    linear_2: Linear,
}

impl Projector {
    fn new(cfg: &Config, vb: ShardedVarBuilder) -> Result<Self> {
        let width = cfg.vision_config.hidden_size;
        let (merged, hidden) = (
            width * cfg.downsample_factor.pow(2),
            cfg.projector_hidden_size,
        );
        let bias = cfg.projector_bias;
        let out = cfg.text_config.hidden_size;
        Ok(Self {
            layer_norm: layer_norm(width, cfg.projector_layer_norm_eps, vb.pp("layer_norm"))?,
            linear_1: linear_b(merged, hidden, bias, vb.pp("linear_1"))?,
            act: cfg.projector_hidden_act,
            linear_2: linear_b(hidden, out, bias, vb.pp("linear_2"))?,
        })
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("layer_norm").add(&self.layer_norm);
        uvb.pp("linear_1").add(&self.linear_1);
        uvb.pp("linear_2").add(&self.linear_2);
    }
}

pub struct VisionTower {
    patchifier: Linear,
    embedding_norm: RmsNorm,
    layers: Vec<Layer>,
    projector: Projector,
    merge: usize,
    head_dim: usize,
    rope_theta: f64,
    device: Device,
    output_dtype: DType,
}

impl VisionTower {
    /// `vb` is the checkpoint's root.
    pub fn new(cfg: &Config, vb: &ShardedVarBuilder) -> Result<Self> {
        let output_dtype = vb.dtype();
        let vb = vb
            .clone()
            .set_dtype(compute_dtype(vb.device(), output_dtype));
        let vision = &cfg.vision_config;
        if vision.rope_parameters.rope_type != AXIAL_ROPE {
            let rope = &vision.rope_parameters.rope_type;
            inference_tensor::bail!("LFM3-VL's vision rope type `{rope}` is not supported");
        }
        if vision.spatial_merge_size != cfg.downsample_factor {
            inference_tensor::bail!("LFM3-VL merges patches as they are grouped");
        }
        let vb_tower = vb.pp(MODEL).pp(TOWER);
        let layers = (0..vision.num_hidden_layers)
            .map(|layer| Layer::new(vision, layer, vb_tower.pp("layers").pp(layer)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            patchifier: linear_no_bias(
                vision.patch_dim(),
                vision.hidden_size,
                vb_tower.pp("patchifier"),
            )?,
            embedding_norm: RmsNorm::new(
                vision.hidden_size,
                vision.norm_eps,
                vb_tower.pp("embedding_norm"),
            )?,
            layers,
            projector: Projector::new(cfg, vb.pp(MODEL).pp(PROJECTOR))?,
            merge: vision.spatial_merge_size,
            head_dim: vision.head_dim(),
            rope_theta: vision.rope_parameters.rope_theta,
            device: vb.device().clone(),
            output_dtype,
        })
    }

    /// The tokens of a frame from cell by cell to row by row, or back.
    fn reorder(&self, xs: &Tensor, (rows, columns): (usize, usize), cells: bool) -> Result<Tensor> {
        let (merge, hidden) = (self.merge, xs.dim(D::Minus1)?);
        let (down, across) = (rows / merge, columns / merge);
        let split = match cells {
            true => (down, across, merge, merge, hidden),
            false => (down, merge, across, merge, hidden),
        };
        xs.reshape(split)?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?
            .reshape((1, rows * columns, hidden))
    }
}

impl ImageTower for VisionTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let grid = image.grid.whole;
        let dtype = self.patchifier.weight().dtype();
        let pixels = image.pixels.to_device(&self.device)?.to_dtype(dtype)?;
        let xs = self
            .embedding_norm
            .forward(&self.patchifier.forward(&pixels)?)?;
        let mut xs = self.reorder(&xs, grid, true)?;
        let rope = grid_rope(
            grid,
            FirstAxis::Row,
            self.head_dim,
            self.rope_theta,
            dtype,
            &self.device,
        )?;
        for layer in &self.layers {
            xs = layer.forward(&xs, grid, &rope)?;
        }
        let xs = self.projector.layer_norm.forward(&xs)?;
        let cells = grid.0 * grid.1 / (self.merge * self.merge);
        let xs = self.reorder(&xs, grid, false)?.reshape((cells, ()))?;
        let xs = self.projector.linear_1.forward(&xs)?;
        let xs = self
            .projector
            .linear_2
            .forward(&self.projector.act.forward(&xs)?)?;
        xs.to_dtype(self.output_dtype)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let tower = uvb.pp(MODEL).pp(TOWER);
        tower.pp("patchifier").add(&self.patchifier);
        tower.pp("embedding_norm").add(&self.embedding_norm);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.add_residual(&tower.pp("layers").pp(i));
        }
        self.projector.add_residual(&uvb.pp(MODEL).pp(PROJECTOR));
        uvb.to_safetensors()
    }
}
