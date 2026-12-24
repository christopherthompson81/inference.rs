//! HuBERT (transformers' `HubertModel`, the group-normed post-norm kind) as a feature extractor: 16 kHz samples to the mean
//! of every layer's hidden states.

use inference_nn::attention::{AttentionMask, FlashParams, SdpaParams};
use inference_nn::layers::Sdpa;
use inference_tensor::nn::{
    Conv1dConfig, GroupNorm, LayerNorm, Linear, Module, VarBuilder, layer_norm, linear,
};
use inference_tensor::{Result, Tensor};

const FEATURE_NORM_EPS: f64 = 1e-5;

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct HubertConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub layer_norm_eps: f64,
    pub conv_dim: Vec<usize>,
    pub conv_kernel: Vec<usize>,
    pub conv_stride: Vec<usize>,
    pub num_conv_pos_embeddings: usize,
    pub num_conv_pos_embedding_groups: usize,
    pub feat_extract_norm: String,
    pub do_stable_layer_norm: bool,
    pub conv_bias: bool,
    pub feat_proj_layer_norm: bool,
}

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    attention_norm: LayerNorm,
    ffn_in: Linear,
    ffn_out: Linear,
    ffn_norm: LayerNorm,
}

pub struct Hubert {
    // each convolution's weight and stride
    features: Vec<(Tensor, usize)>,
    first_norm: GroupNorm,
    features_norm: LayerNorm,
    projection: Linear,
    positions: Tensor,
    positions_bias: Tensor,
    positions_cfg: Conv1dConfig,
    norm: LayerNorm,
    layers: Vec<Layer>,
    heads: usize,
}

impl Hubert {
    pub fn new(cfg: &HubertConfig, vb: VarBuilder) -> Result<Self> {
        if cfg.feat_extract_norm != "group"
            || cfg.do_stable_layer_norm
            || cfg.conv_bias
            || !cfg.feat_proj_layer_norm
        {
            inference_tensor::bail!("only HuBERT base's layout is supported, got {cfg:?}");
        }
        let (width, eps) = (cfg.hidden_size, cfg.layer_norm_eps);
        let convs = vb.pp("feature_extractor").pp("conv_layers");
        let mut in_c = 1;
        let mut features = Vec::with_capacity(cfg.conv_dim.len());
        for (i, &out_c) in cfg.conv_dim.iter().enumerate() {
            let weight = convs
                .pp(i)
                .pp("conv")
                .get((out_c, in_c, cfg.conv_kernel[i]), "weight")?;
            features.push((weight, cfg.conv_stride[i]));
            in_c = out_c;
        }
        let first = cfg.conv_dim[0];
        let first_norm = convs.pp(0).pp("layer_norm");
        let first_norm = GroupNorm::new(
            first_norm.get(first, "weight")?,
            first_norm.get(first, "bias")?,
            first,
            first,
            FEATURE_NORM_EPS,
        )?;
        let encoder = vb.pp("encoder");
        let conv = encoder.pp("pos_conv_embed").pp("conv");
        let (kernel, groups) = (
            cfg.num_conv_pos_embeddings,
            cfg.num_conv_pos_embedding_groups,
        );
        // weight norm over dim 2: one norm per tap
        let folded = conv.pp("parametrizations").pp("weight");
        let g = folded.get((1, 1, kernel), "original0")?;
        let v = folded.get((width, width / groups, kernel), "original1")?;
        let norm = v.sqr()?.sum_keepdim((0, 1))?.sqrt()?;
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let vb = encoder.pp("layers").pp(i);
                let attention = vb.pp("attention");
                let ffn = vb.pp("feed_forward");
                Ok(Layer {
                    q: linear(width, width, attention.pp("q_proj"))?,
                    k: linear(width, width, attention.pp("k_proj"))?,
                    v: linear(width, width, attention.pp("v_proj"))?,
                    out: linear(width, width, attention.pp("out_proj"))?,
                    attention_norm: layer_norm(width, eps, vb.pp("layer_norm"))?,
                    ffn_in: linear(width, cfg.intermediate_size, ffn.pp("intermediate_dense"))?,
                    ffn_out: linear(cfg.intermediate_size, width, ffn.pp("output_dense"))?,
                    ffn_norm: layer_norm(width, eps, vb.pp("final_layer_norm"))?,
                })
            })
            .collect::<Result<_>>()?;
        let projection = vb.pp("feature_projection");
        Ok(Self {
            features,
            first_norm,
            features_norm: layer_norm(in_c, eps, projection.pp("layer_norm"))?,
            projection: linear(in_c, width, projection.pp("projection"))?,
            positions: v.broadcast_mul(&g.broadcast_div(&norm)?)?,
            positions_bias: conv.get(width, "bias")?.reshape((1, width, 1))?,
            positions_cfg: Conv1dConfig {
                padding: kernel / 2,
                groups,
                ..Default::default()
            },
            norm: layer_norm(width, eps, encoder.pp("layer_norm"))?,
            layers,
            heads: cfg.num_attention_heads,
        })
    }

    fn attend(&self, layer: &Layer, xs: &Tensor) -> Result<Tensor> {
        let (batch, len, width) = xs.dims3()?;
        let head_dim = width / self.heads;
        let heads = |xs: Tensor| {
            xs.reshape((batch, len, self.heads, head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        #[allow(clippy::cast_precision_loss)]
        let params = SdpaParams {
            n_kv_groups: 1,
            sliding_window: None,
            softcap: None,
            softmax_scale: 1.0 / (head_dim as f32).sqrt(),
            sinks: None,
            chunk: None,
        };
        let ys = Sdpa.run_attention(
            &heads(layer.q.forward(xs)?)?,
            &heads(layer.k.forward(xs)?)?,
            &heads(layer.v.forward(xs)?)?,
            &AttentionMask::None,
            Some(&FlashParams::empty(false)),
            &params,
        )?;
        layer
            .out
            .forward(&ys.transpose(1, 2)?.reshape((batch, len, width))?)
    }

    /// Samples `(1, n)` to `(1, frames, hidden)`: the mean of what enters the layers and of each layer's output.
    pub fn mean_hidden(&self, samples: &Tensor) -> Result<Tensor> {
        let mut xs = samples.unsqueeze(1)?;
        for (i, (weight, stride)) in self.features.iter().enumerate() {
            xs = xs.conv1d(weight, 0, *stride, 1, 1)?;
            if i == 0 {
                xs = self.first_norm.forward(&xs)?;
            }
            xs = xs.gelu_erf()?;
        }
        let xs = self.features_norm.forward(&xs.transpose(1, 2)?)?;
        let xs = self.projection.forward(&xs)?;
        let cfg = &self.positions_cfg;
        let len = xs.dim(1)?;
        // an even kernel makes one frame too many
        let positions = xs
            .transpose(1, 2)?
            .conv1d(&self.positions, cfg.padding, 1, 1, cfg.groups)?
            .broadcast_add(&self.positions_bias)?
            .narrow(2, 0, len)?
            .gelu_erf()?
            .transpose(1, 2)?;
        let mut xs = self.norm.forward(&(xs + positions)?)?;
        let mut sum = xs.clone();
        for layer in &self.layers {
            xs = layer
                .attention_norm
                .forward(&(&xs + self.attend(layer, &xs)?)?)?;
            let ffn = layer
                .ffn_out
                .forward(&layer.ffn_in.forward(&xs)?.gelu_erf()?)?;
            xs = layer.ffn_norm.forward(&(xs + ffn)?)?;
            sum = (sum + &xs)?;
        }
        #[allow(clippy::cast_precision_loss)]
        let states = (self.layers.len() + 1) as f64;
        sum / states
    }
}
