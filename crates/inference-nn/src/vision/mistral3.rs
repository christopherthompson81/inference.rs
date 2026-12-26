use std::sync::Arc;

use inference_quant::{Convolution, QuantMethod, ShardedVarBuilder, linear_b};
use inference_tensor::{D, DType, Device, IndexOp, Module, Result, Tensor};

use crate::attention::{AttentionMask, FlashParams, SdpaParams};
use crate::{
    layers::{self, GetFloatInfo, RmsNorm, Sdpa},
    model::NormalLoadingMetadata,
    utils::unvarbuilder::UnVarBuilder,
    vision::pixtral::PixtralResize,
};

fn default_act() -> inference_tensor::nn::Activation {
    inference_tensor::nn::Activation::Silu
}

fn default_hidden_size() -> usize {
    1024
}

fn default_intermediate_size() -> usize {
    4096
}

fn default_num_channels() -> usize {
    3
}

fn default_num_hidden_layers() -> usize {
    24
}

fn default_num_attention_heads() -> usize {
    16
}

fn default_rope_theta() -> f64 {
    10000.0
}

/// RoPE parameters for Mistral3 vision model
#[derive(inference_json::FromJson, Debug, Clone)]
pub struct Mistral3VisionRopeParameters {
    pub rope_theta: f64,
}

#[derive(inference_json::FromJson, Debug, Clone)]
pub struct Mistral3VisionConfig {
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    pub image_size: usize,
    pub patch_size: usize,
    // Support both flat rope_theta and nested rope_parameters
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_parameters: Option<Mistral3VisionRopeParameters>,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    pub head_dim: Option<usize>,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_act")]
    pub hidden_act: inference_tensor::nn::Activation,
}

impl Mistral3VisionConfig {
    fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Weight elements of the tower, for sizing.
    pub fn weight_elems(&self) -> usize {
        let h = self.hidden_size;
        let layer = 3 * h * self.intermediate_size + 4 * h * h + 2 * h;
        self.num_channels * h * self.patch_size.pow(2) + h + self.num_hidden_layers * layer
    }

    /// The most values the tower holds at once: the feed-forward's gate and up projections outgrow the rest.
    pub fn max_act_elems(&self) -> usize {
        2 * self.max_patches() * self.intermediate_size
    }

    /// The most patches an image has.
    pub fn max_patches(&self) -> usize {
        (self.image_size / self.patch_size).pow(2)
    }

    /// Get rope_theta from either flat field or rope_parameters
    pub fn get_rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .map(|p| p.rope_theta)
            .unwrap_or(self.rope_theta)
    }
}

/// What a checkpoint calls the tower's projections, and how its rotary pairs lie.
struct TowerNames {
    qkvo: [&'static str; 4],
    gate_up_down: [&'static str; 3],
    /// Pairs span the halves of a head, as Transformers permutes them, rather than neighbours.
    half_split: bool,
}

const TRANSFORMERS_TOWER: TowerNames = TowerNames {
    qkvo: ["q_proj", "k_proj", "v_proj", "o_proj"],
    gate_up_down: ["gate_proj", "up_proj", "down_proj"],
    half_split: true,
};
const MISTRAL_TOWER: TowerNames = TowerNames {
    qkvo: ["wq", "wk", "wv", "wo"],
    gate_up_down: ["w1", "w3", "w2"],
    half_split: false,
};

impl TowerNames {
    fn of(vb_first_layer: &ShardedVarBuilder) -> &'static Self {
        let native = vb_first_layer.pp("attention").pp(MISTRAL_TOWER.qkvo[0]);
        if layers::contains_tensor_or_weight_source(&native, "weight") {
            &MISTRAL_TOWER
        } else {
            &TRANSFORMERS_TOWER
        }
    }
}

#[derive(Debug, Clone)]
struct Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    scale: f64,
    num_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn new(cfg: &Mistral3VisionConfig, names: &TowerNames, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let [q, k, v, o] = names.qkvo;
        let num_heads = cfg.num_attention_heads;
        let head_dim = cfg.head_dim();
        let q_proj = linear_b(h, h, false, &None, vb.pp(q))?;
        let k_proj = linear_b(h, h, false, &None, vb.pp(k))?;
        let v_proj = linear_b(h, h, false, &None, vb.pp(v))?;
        let o_proj = linear_b(h, h, false, &None, vb.pp(o))?;
        let scale =
            f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).powf(-0.5);
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            scale,
            num_heads,
            head_dim,
        })
    }

    #[allow(clippy::cast_possible_truncation)]
    fn forward(
        &self,
        xs: &Tensor,
        emb: &RotaryEmbedding,
        subsampled_positions: Option<&Tensor>,
        attention_mask: &AttentionMask,
    ) -> Result<Tensor> {
        let (b, patches, _) = xs.dims3()?;
        let (query_states, key_states, value_states) =
            crate::ops::qkv_projections(xs, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;

        let shape = (b, patches, self.num_heads, self.head_dim);
        let query_states = query_states.reshape(shape)?.transpose(1, 2)?.contiguous()?;
        let key_states = key_states.reshape(shape)?.transpose(1, 2)?.contiguous()?;
        let value_states = value_states.reshape(shape)?.transpose(1, 2)?.contiguous()?;

        let (query_states, key_states) =
            emb.apply_rotary_emb_qkv(&query_states, &key_states, subsampled_positions)?;
        let attended = match attention_mask {
            AttentionMask::Custom(mask) => {
                let scores = (query_states.matmul(&key_states.t()?)? * self.scale)?;
                let scores = scores.broadcast_add(mask)?;
                inference_tensor::nn::ops::softmax_last_dim(&scores)?.matmul(&value_states)?
            }
            // one image's patches all see each other
            AttentionMask::None | AttentionMask::CausalFlash => Sdpa.run_attention(
                &query_states,
                &key_states,
                &value_states,
                &AttentionMask::None,
                Some(&FlashParams::empty(false)),
                &SdpaParams {
                    n_kv_groups: 1,
                    softcap: None,
                    softmax_scale: self.scale as f32,
                    sliding_window: None,
                    sinks: None,
                    chunk: None,
                },
            )?,
        };
        self.o_proj
            .forward(&attended.transpose(1, 2)?.reshape((b, patches, ()))?)
    }
}

#[derive(Debug, Clone)]
struct Mlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    act_fn: inference_tensor::nn::Activation,
}

impl Mlp {
    fn new(cfg: &Mistral3VisionConfig, names: &TowerNames, vb: ShardedVarBuilder) -> Result<Self> {
        let [gate, up, down] = names.gate_up_down;
        let (h, i) = (cfg.hidden_size, cfg.intermediate_size);
        let gate_proj = linear_b(h, i, false, &None, vb.pp(gate))?;
        let up_proj = linear_b(h, i, false, &None, vb.pp(up))?;
        let down_proj = linear_b(i, h, false, &None, vb.pp(down))?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            act_fn: cfg.hidden_act,
        })
    }
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let lhs = self.gate_proj.forward(xs)?;
        let rhs = self.up_proj.forward(xs)?;
        self.down_proj
            .forward(&crate::ops::mul_and_candle_act(&lhs, &rhs, self.act_fn)?)
    }
}

#[derive(Debug, Clone)]
struct AttentionLayer {
    attention_norm: RmsNorm,
    feed_forward: Mlp,
    attention: Attention,
    ffn_norm: RmsNorm,
}

impl AttentionLayer {
    fn new(
        cfg: &Mistral3VisionConfig,
        names: &TowerNames,
        vb: ShardedVarBuilder,
        normal_loading_metadata: &NormalLoadingMetadata,
    ) -> Result<Self> {
        let attention_norm = RmsNorm::new(
            cfg.hidden_size,
            1e-5,
            vb.pp("attention_norm")
                .set_device(normal_loading_metadata.real_device.clone()),
        )?;
        let feed_forward = Mlp::new(cfg, names, vb.pp("feed_forward"))?;
        let attention = Attention::new(cfg, names, vb.pp("attention"))?;
        let ffn_norm = RmsNorm::new(
            cfg.hidden_size,
            1e-5,
            vb.pp("ffn_norm")
                .set_device(normal_loading_metadata.real_device.clone()),
        )?;
        Ok(Self {
            attention_norm,
            feed_forward,
            attention,
            ffn_norm,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        emb: &RotaryEmbedding,
        subsampled_positions: Option<&Tensor>,
        attention_mask: &AttentionMask,
    ) -> Result<Tensor> {
        let residual = xs;
        let xs = self.attention.forward(
            &xs.apply(&self.attention_norm)?,
            emb,
            subsampled_positions,
            attention_mask,
        )?;
        let xs = (residual + xs)?;
        let residual = &xs;
        let xs = xs.apply(&self.ffn_norm)?.apply(&self.feed_forward)?;
        xs + residual
    }
}

#[derive(Debug, Clone)]
struct Transformer {
    layers: Vec<AttentionLayer>,
}

impl Transformer {
    fn new(
        cfg: &Mistral3VisionConfig,
        names: &TowerNames,
        vb: ShardedVarBuilder,
        normal_loading_metadata: &NormalLoadingMetadata,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let vb = vb.pp("layers");
        for layer_idx in 0..cfg.num_hidden_layers {
            let layer = AttentionLayer::new(cfg, names, vb.pp(layer_idx), normal_loading_metadata)?;
            layers.push(layer)
        }
        Ok(Self { layers })
    }

    fn forward(
        &self,
        xs: &Tensor,
        emb: &RotaryEmbedding,
        subsampled_positions: Option<&Tensor>,
        attention_mask: &AttentionMask,
    ) -> Result<Tensor> {
        let mut xs = xs.clone();
        for layer in self.layers.iter() {
            xs = layer.forward(&xs, emb, subsampled_positions, attention_mask)?
        }
        Ok(xs)
    }
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
    half_split: bool,
}

impl RotaryEmbedding {
    fn new(cfg: &Mistral3VisionConfig, half_split: bool, vb: ShardedVarBuilder) -> Result<Self> {
        let dtype = vb.dtype();
        let dev = vb.device();
        let dim = cfg.head_dim();
        let rope_theta = cfg.get_rope_theta();
        let max_patches_per_side = cfg.image_size / cfg.patch_size;
        let max_patches_u32 =
            u32::try_from(max_patches_per_side).map_err(inference_tensor::Error::wrap)?;
        let dim_f64 = f64::from(u32::try_from(dim).map_err(inference_tensor::Error::wrap)?);
        let freqs: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| {
                #[allow(clippy::cast_possible_truncation)]
                {
                    (1.0 / rope_theta.powf(
                        f64::from(u32::try_from(i).expect("head_dim index fits u32")) / dim_f64,
                    )) as f32
                }
            })
            .collect();
        let freqs_h = freqs.iter().step_by(2).copied().collect::<Vec<_>>();
        let freqs_h = Tensor::new(freqs_h, dev)?;
        let freqs_w = freqs.iter().skip(1).step_by(2).copied().collect::<Vec<_>>();
        let freqs_w = Tensor::new(freqs_w, dev)?;
        let h = Tensor::arange(0u32, max_patches_u32, dev)?.to_dtype(DType::F32)?;
        let w = Tensor::arange(0u32, max_patches_u32, dev)?.to_dtype(DType::F32)?;
        let freqs_h = h.unsqueeze(1)?.matmul(&freqs_h.unsqueeze(0)?)?;
        let freqs_w = w.unsqueeze(1)?.matmul(&freqs_w.unsqueeze(0)?)?;
        let inv_freq = Tensor::cat(
            &[
                freqs_h.unsqueeze(1)?.repeat((1, max_patches_per_side, 1))?,
                freqs_w.unsqueeze(0)?.repeat((max_patches_per_side, 1, 1))?,
            ],
            D::Minus1,
        )?
        .reshape(((), dim / 2))?;
        let cos = inv_freq.cos()?.to_dtype(dtype)?;
        let sin = inv_freq.sin()?.to_dtype(dtype)?;
        Ok(Self {
            cos,
            sin,
            half_split,
        })
    }

    fn apply_rotary_emb_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        subsampled_positions: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let (_b_sz, _h, _seq_len, _n_embd) = q.dims4()?;
        let (cos, sin) = match subsampled_positions {
            None => (&self.cos, &self.sin),
            Some(pos) => (
                &self.cos.index_select(pos, 0)?,
                &self.sin.index_select(pos, 0)?,
            ),
        };
        crate::layers::apply_rotary_preselected_qk(q, k, cos, sin, self.half_split)
    }
}

#[derive(Debug, Clone)]
pub struct Mistral3VisionModel {
    patch_conv: inference_tensor::nn::Conv2d,
    ln_pre: RmsNorm,
    transformer: Transformer,
    patch_positional_embedding: RotaryEmbedding,
    max_image_width: u32,
    patch_size: usize,
    dtype: DType,
}

impl Mistral3VisionModel {
    pub fn new(
        cfg: &Mistral3VisionConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: &NormalLoadingMetadata,
    ) -> Result<Self> {
        let conv2d_cfg = inference_tensor::nn::Conv2dConfig {
            stride: cfg.patch_size,
            ..Default::default()
        };
        let patch_conv = layers::conv2d_no_bias(
            cfg.num_channels,
            cfg.hidden_size,
            cfg.patch_size,
            conv2d_cfg,
            vb.pp("patch_conv")
                .set_device(normal_loading_metadata.real_device.clone()),
        )?;
        let ln_pre = RmsNorm::new(
            cfg.hidden_size,
            1e-5,
            vb.pp("ln_pre")
                .set_device(normal_loading_metadata.real_device.clone()),
        )?;
        let vb_transformer = vb.pp("transformer");
        let names = TowerNames::of(&vb_transformer.pp("layers").pp(0));
        let transformer = Transformer::new(cfg, names, vb_transformer, normal_loading_metadata)?;
        let patch_positional_embedding = RotaryEmbedding::new(
            cfg,
            names.half_split,
            vb.pp("patch_positional_embedding")
                .set_device(normal_loading_metadata.real_device.clone()),
        )?;
        let max_image_width = u32::try_from(cfg.image_size / cfg.patch_size)
            .map_err(inference_tensor::Error::wrap)?;
        Ok(Self {
            patch_conv,
            ln_pre,
            transformer,
            patch_positional_embedding,
            max_image_width,
            patch_size: cfg.patch_size,
            dtype: vb.dtype(),
        })
    }

    fn position_ids_in_meshgrid(
        &self,
        patch_embeds_list: &Vec<Tensor>,
        device: &Device,
    ) -> Result<Tensor> {
        let mut positions = Vec::new();
        for patch in patch_embeds_list {
            let (height, width) = (patch.dim(D::Minus2)?, patch.dim(D::Minus1)?);
            let height_u32 = u32::try_from(height).map_err(inference_tensor::Error::wrap)?;
            let width_u32 = u32::try_from(width).map_err(inference_tensor::Error::wrap)?;
            let idx = Tensor::arange(0, height_u32, device)?;
            let idy = Tensor::arange(0, width_u32, device)?;
            let mesh = Tensor::meshgrid(&[idx, idy], false)?;
            let ids = (&mesh[0] * (self.max_image_width as f64) + &mesh[1])?.flatten_all()?;
            positions.push(ids);
        }
        Tensor::cat(&positions, 0)
    }

    fn generate_block_attention_mask(
        &self,
        patch_embeds_list: Vec<usize>,
        patch_embeds: &Tensor,
    ) -> Result<Tensor> {
        let seq_len = patch_embeds.dim(1)?;
        let mut causal_mask = (Tensor::ones(
            (seq_len, seq_len),
            patch_embeds.dtype(),
            patch_embeds.device(),
        )? * patch_embeds.dtype().finfo()?.min)?;

        let block_end_idx: Vec<usize> = patch_embeds_list.iter().fold(Vec::new(), |mut acc, &x| {
            let new_sum = x + acc.last().copied().unwrap_or(0);
            acc.push(new_sum);
            acc
        });
        let block_start_idx: Vec<usize> = {
            let mut extended = vec![0];
            extended.extend_from_slice(&patch_embeds_list[..patch_embeds_list.len() - 1]);
            extended.into_iter().fold(Vec::new(), |mut acc, x| {
                let new_sum = x + acc.last().copied().unwrap_or(0);
                acc.push(new_sum);
                acc
            })
        };
        for (start, end) in block_start_idx.into_iter().zip(block_end_idx) {
            causal_mask = causal_mask.slice_assign(
                &[start..end, start..end],
                &Tensor::zeros(
                    (end - start, end - start),
                    causal_mask.dtype(),
                    causal_mask.device(),
                )?,
            )?;
        }

        causal_mask
            .reshape((1, 1, causal_mask.dim(0)?, causal_mask.dim(1)?))?
            .repeat((patch_embeds.dim(0)?, 1, 1, 1))
    }

    // the images' patches one after another, normed, with their table positions and each image's patch count
    fn embed_patches(
        &self,
        xs: &Tensor,
        image_sizes: &[(u32, u32)],
    ) -> Result<(Tensor, Tensor, Vec<usize>)> {
        let patch_embeds = Convolution.forward_2d(&self.patch_conv, xs)?;
        let patch_embeds_list = image_sizes
            .iter()
            .enumerate()
            .map(|(i, &size)| {
                patch_embeds
                    .i(i)?
                    .narrow(D::Minus2, 0, size.0 as usize / self.patch_size)?
                    .narrow(D::Minus1, 0, size.1 as usize / self.patch_size)
            })
            .collect::<Result<Vec<Tensor>>>()?;
        let patch_embeds = Tensor::cat(
            &patch_embeds_list
                .iter()
                .map(|p| p.flatten_from(1)?.t())
                .collect::<Result<Vec<Tensor>>>()?,
            0,
        )?
        .unsqueeze(0)?;
        let patch_embeds = patch_embeds.apply(&self.ln_pre)?;
        let positions = self.position_ids_in_meshgrid(&patch_embeds_list, patch_embeds.device())?;
        let counts = patch_embeds_list
            .iter()
            .map(|p| Ok(p.dim(D::Minus2)? * p.dim(D::Minus1)?))
            .collect::<Result<Vec<usize>>>()?;
        Ok((patch_embeds, positions, counts))
    }

    pub fn forward(&self, xs: &Tensor, image_sizes: Vec<(u32, u32)>) -> Result<Tensor> {
        let (patch_embeds, positions, counts) = self.embed_patches(xs, &image_sizes)?;
        let attention_mask = self.generate_block_attention_mask(counts, &patch_embeds)?;
        self.transformer.forward(
            &patch_embeds,
            &self.patch_positional_embedding,
            Some(&positions),
            &AttentionMask::Custom(attention_mask),
        )
    }

    /// As [`Self::forward`] for one unpadded image `(1, 3, height, width)`, without a mask the size of its scores.
    pub fn forward_image(&self, xs: &Tensor) -> Result<Tensor> {
        let (_, _, height, width) = xs.dims4()?;
        let size = (
            u32::try_from(height).map_err(inference_tensor::Error::wrap)?,
            u32::try_from(width).map_err(inference_tensor::Error::wrap)?,
        );
        let (patch_embeds, positions, _) = self.embed_patches(xs, &[size])?;
        self.transformer.forward(
            &patch_embeds,
            &self.patch_positional_embedding,
            Some(&positions),
            &AttentionMask::None,
        )
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> &Device {
        self.patch_conv.weight().device()
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();

        uvb.pp("patch_conv").add(&self.patch_conv);
        uvb.pp("ln_pre").add(&self.ln_pre);

        {
            let uvb_pos = uvb.pp("patch_positional_embedding");
            uvb_pos.add_tensor("cos", self.patch_positional_embedding.cos.clone());
            uvb_pos.add_tensor("sin", self.patch_positional_embedding.sin.clone());
        }

        for (layer_idx, layer) in self.transformer.layers.iter().enumerate() {
            let uvb_l = uvb.pp("transformer").pp("layers").pp(layer_idx);
            uvb_l.pp("attention_norm").add(&layer.attention_norm);
            uvb_l.pp("ffn_norm").add(&layer.ffn_norm);
        }

        uvb.to_safetensors()
    }
}

/// The `(height, width)` Pixtral's image processor resizes to: inside `max`, then each side up to whole patches.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn pixtral_resized_dimensions(
    (mut height, mut width): (usize, usize),
    (max_height, max_width): (usize, usize),
    resize: PixtralResize,
    patch_size: usize,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        inference_tensor::bail!("Mistral 3 image dimensions must be nonzero");
    }
    if max_height == 0 || max_width == 0 || patch_size == 0 {
        inference_tensor::bail!("Mistral 3 resize configuration must be nonzero");
    }
    let ratio = (height as f64 / max_height as f64).max(width as f64 / max_width as f64);
    if ratio > 1. {
        let round = match resize {
            PixtralResize::Pillow => f64::floor,
            PixtralResize::OpenCv => f64::round_ties_even,
        };
        height = (round(height as f64 / ratio) as usize).max(1);
        width = (round(width as f64 / ratio) as usize).max(1);
    }

    let num_height_tokens = height.div_ceil(patch_size);
    let num_width_tokens = width.div_ceil(patch_size);
    let height = num_height_tokens
        .checked_mul(patch_size)
        .ok_or_else(|| inference_tensor::Error::msg("Mistral 3 resized height overflow"))?;
    let width = num_width_tokens
        .checked_mul(patch_size)
        .ok_or_else(|| inference_tensor::Error::msg("Mistral 3 resized width overflow"))?;
    Ok((height, width))
}

/// Configuration for the Pixtral patch merger and multimodal projector.
#[derive(Debug, Clone)]
pub struct Mistral3ProjectorConfig {
    pub vision_hidden_size: usize,
    pub text_hidden_size: usize,
    pub rms_norm_eps: f64,
    pub projector_bias: bool,
    pub projector_hidden_act: crate::layers::Activation,
    pub spatial_merge_size: usize,
    pub patch_size: usize,
}

impl Mistral3ProjectorConfig {
    /// Weight elements of the projector, for sizing.
    pub fn weight_elems(&self) -> usize {
        let (vision, text) = (self.vision_hidden_size, self.text_hidden_size);
        vision + (vision * self.spatial_merge_size).pow(2) + (vision + text) * text
    }
}

/// What a checkpoint calls the projector's modules.
struct ProjectorNames {
    norm: &'static str,
    merger: &'static str,
    linear_1: &'static str,
    linear_2: &'static str,
}

const TRANSFORMERS_PROJECTOR: ProjectorNames = ProjectorNames {
    norm: "norm",
    merger: "patch_merger",
    linear_1: "linear_1",
    linear_2: "linear_2",
};
const MISTRAL_PROJECTOR: ProjectorNames = ProjectorNames {
    norm: "pre_mm_projector_norm",
    merger: "patch_merger",
    linear_1: "vision_language_adapter.w_in",
    linear_2: "vision_language_adapter.w_out",
};

impl ProjectorNames {
    fn of(vb: &ShardedVarBuilder) -> &'static Self {
        if vb.pp(MISTRAL_PROJECTOR.norm).contains_tensor("weight") {
            &MISTRAL_PROJECTOR
        } else {
            &TRANSFORMERS_PROJECTOR
        }
    }
}

struct Mistral3PatchMerger {
    merging_layer: inference_tensor::nn::Linear,
    spatial_merge_size: usize,
    patch_size: usize,
}

impl Mistral3PatchMerger {
    fn new(cfg: &Mistral3ProjectorConfig, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            merging_layer: layers::linear_no_bias(
                cfg.vision_hidden_size * cfg.spatial_merge_size.pow(2),
                cfg.vision_hidden_size,
                vb.pp("merging_layer"),
            )?,
            spatial_merge_size: cfg.spatial_merge_size,
            patch_size: cfg.patch_size,
        })
    }

    fn forward(&self, image_features: &Tensor, image_sizes: Vec<(u32, u32)>) -> Result<Tensor> {
        use crate::ops::SplitOp;
        let image_sizes: Vec<(usize, usize)> = image_sizes
            .iter()
            .map(|&(h, w)| (h as usize / self.patch_size, w as usize / self.patch_size))
            .collect();
        let tokens_per_image: Vec<usize> = image_sizes.iter().map(|&(h, w)| h * w).collect();
        let d = image_features.dim(D::Minus1)?;
        let mut permuted = Vec::with_capacity(image_sizes.len());
        for (idx, image_tokens) in image_features
            .split(&tokens_per_image, 0)?
            .iter()
            .enumerate()
        {
            let (h, w) = image_sizes[idx];
            let image_grid = image_tokens
                .reshape((h, w, d))?
                .permute((2, 0, 1))?
                .unsqueeze(0)?;
            let patches = image_grid
                .unfold(2, self.spatial_merge_size, self.spatial_merge_size)?
                .unfold(3, self.spatial_merge_size, self.spatial_merge_size)?
                .permute((0, 1, 4, 5, 2, 3))?;
            let grid = patches
                .contiguous()?
                .reshape((1, d * self.spatial_merge_size * self.spatial_merge_size, ()))?
                .reshape((d * self.spatial_merge_size.pow(2), ()))?
                .t()?;
            permuted.push(grid);
        }
        let image_features = Tensor::cat(&permuted, 0)?;
        self.merging_layer.forward(&image_features)
    }
}

/// Pixtral multimodal projector (`norm` + `patch_merger` + 2-layer MLP) shared by Mistral 3 and Mistral Small 4.
pub struct Mistral3Projector {
    names: &'static ProjectorNames,
    norm: RmsNorm,
    linear_1: inference_tensor::nn::Linear,
    linear_2: inference_tensor::nn::Linear,
    act: crate::layers::Activation,
    patch_merger: Mistral3PatchMerger,
}

impl Mistral3Projector {
    pub fn new(cfg: &Mistral3ProjectorConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let names = ProjectorNames::of(&vb);
        Ok(Self {
            names,
            norm: RmsNorm::new(cfg.vision_hidden_size, cfg.rms_norm_eps, vb.pp(names.norm))?,
            linear_1: layers::linear_b(
                cfg.vision_hidden_size,
                cfg.text_hidden_size,
                cfg.projector_bias,
                vb.pp(names.linear_1),
            )?,
            linear_2: layers::linear_b(
                cfg.text_hidden_size,
                cfg.text_hidden_size,
                cfg.projector_bias,
                vb.pp(names.linear_2),
            )?,
            act: cfg.projector_hidden_act,
            patch_merger: Mistral3PatchMerger::new(cfg, vb.pp(names.merger))?,
        })
    }

    pub fn forward(&self, image_features: &Tensor, image_sizes: Vec<(u32, u32)>) -> Result<Tensor> {
        let mut hidden_states = self.norm.forward(image_features)?;
        hidden_states = self.patch_merger.forward(&hidden_states, image_sizes)?;
        hidden_states = self.linear_1.forward(&hidden_states)?.apply(&self.act)?;
        self.linear_2.forward(&hidden_states)
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp(self.names.norm).add(&self.norm);
        uvb.pp(self.names.linear_1).add(&self.linear_1);
        uvb.pp(self.names.linear_2).add(&self.linear_2);
        uvb.pp(self.names.merger)
            .pp("merging_layer")
            .add(&self.patch_merger.merging_layer);
        uvb.to_safetensors()
    }
}

/// Vision metadata passed alongside `input_ids` for Mistral 3 and Mistral Small 4.
#[derive(Default)]
pub struct Mistral3SpecificArgs {
    pub image_sizes: Option<Vec<(u32, u32)>>,
    pub image_hashes: Vec<u64>,
    pub packed_layout: Option<super::multimodal_layout::PackedMultimodalLayout>,
}
