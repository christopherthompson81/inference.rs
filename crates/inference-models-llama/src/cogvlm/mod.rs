//! CogVLM and CogVLM2: an EVA2-CLIP tower in front of a Llama whose layers hold a second set of attention and MLP
//! weights for image tokens. The published configs do not say which generation they are; the vocabulary does.

use std::{collections::HashMap, sync::Arc};

use inference_nn::loaders::{DecoderLayerShape, MlpShape, TextLayerShape};
use inference_quant::{
    Convolution, QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder,
};
use inference_tensor::{
    D, DType, Device, DeviceLocation, Result, Tensor,
    nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module},
};

use crate::{
    attention::{AttentionDispatch, AttentionMask, FlashParams, Sdpa, SdpaParams},
    decoder::{
        CausalLm, DecoderStack, LayerAttention, LayerBuilder, LayerFfn, LayerLoad, MlpKind,
        ModuleNames, NormKind, NormNames, StackShape, build_layer,
    },
    device_map::per_layer_device,
    kv_cache::KvCache,
    layers::{
        Activation, Mlp, RopeSection, SectionedRotaryEmbedding, conv2d, layer_norm, linear,
        linear_no_bias,
    },
    media_inputs::image_prompt::PromptImage,
    model::{ModelForwardContext, NormalLoadingMetadata},
    paged_attention::{AttentionImplementation, ModelConfigMetadata, PagedAttention},
    utils::unvarbuilder::UnVarBuilder,
    vision::{
        image_text::{ImageTextModel, ImageTextNames, ImageTower},
        token_experts::TokenExperts,
    },
};

pub mod inputs_processor;

pub const MODEL: &str = "CogVLM";
pub(crate) const TEXT: &str = "model";
pub(crate) const LM_HEAD: &str = "lm_head";
const TOWER: &str = "vision";
const LLAMA3_VOCAB: usize = 128_256;
// what the published code fills in
const COGVLM2_KV_HEADS: usize = 8;
const COGVLM2_ROPE_THETA: f32 = 500_000.;
const COGVLM_ROPE_THETA: f32 = 10_000.;
const PROJECTOR_NORM_EPS: f64 = 1e-5;
// side of the patch squares CogVLM2's convolution merges
const COGVLM2_MERGE: usize = 2;
// a count, and whether the vision weights take the token
const POSITION_PLANES: usize = 2;

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct CogVlmVisionConfig {
    pub in_channels: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_heads: usize,
    pub num_positions: usize,
    pub image_size: usize,
    pub patch_size: usize,
    pub layer_norm_eps: f64,
    pub hidden_act: Activation,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct CogVlmConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_multi_query_heads: Option<usize>,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub hidden_act: Activation,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Stands for the image in the prompt.
    pub pad_token_id: u32,
    pub vision_config: CogVlmVisionConfig,
    pub quantization_config: Option<QuantizedConfig>,
}

impl CogVlmConfig {
    pub fn is_cogvlm2(&self) -> bool {
        self.num_multi_query_heads.is_some() || self.vocab_size == LLAMA3_VOCAB
    }

    pub(crate) fn num_kv_heads(&self) -> usize {
        match self.num_multi_query_heads {
            Some(heads) => heads,
            None if self.is_cogvlm2() => COGVLM2_KV_HEADS,
            None => self.num_attention_heads,
        }
    }

    pub(crate) fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub(crate) fn layer_shape(&self) -> ExpertLayerShape {
        ExpertLayerShape(DecoderLayerShape {
            hidden_size: self.hidden_size,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_kv_heads(),
            head_dim: self.head_dim(),
            qkv_bias: false,
            o_bias: false,
            qk_norm: false,
            norms: 1,
            mlp: MlpShape::Gated {
                intermediate_size: self.intermediate_size,
            },
        })
    }

    fn rope_theta(&self) -> f32 {
        match self.is_cogvlm2() {
            true => COGVLM2_ROPE_THETA,
            false => COGVLM_ROPE_THETA,
        }
    }

    /// `(rows, columns)` of features an image becomes, besides the two that enclose them.
    pub(crate) fn image_grid(&self) -> (usize, usize) {
        let vision = &self.vision_config;
        let merge = if self.is_cogvlm2() { COGVLM2_MERGE } else { 1 };
        let side = vision.image_size / vision.patch_size / merge;
        (side, side)
    }

    pub(crate) fn tower_elems(&self) -> usize {
        let vision = &self.vision_config;
        let (hidden, ff) = (vision.hidden_size, vision.intermediate_size);
        let patches = (vision.in_channels * vision.patch_size.pow(2) + 1) * hidden;
        let layer = 4 * hidden + 4 * hidden * (hidden + 1) + (hidden + 1) * ff + (ff + 1) * hidden;
        let merge = if self.is_cogvlm2() {
            (hidden * COGVLM2_MERGE.pow(2) + 1) * hidden
        } else {
            0
        };
        let projector = (hidden + 2 + 2 + 3 * self.intermediate_size) * self.hidden_size;
        patches
            + (vision.num_positions + 1) * hidden
            + vision.num_hidden_layers * layer
            + merge
            + projector
    }
}

/// One expert's share of a layer, which holds two.
pub(crate) struct ExpertLayerShape(DecoderLayerShape);

impl TextLayerShape for ExpertLayerShape {
    fn hidden_size(&self) -> usize {
        self.0.hidden_size
    }

    fn elems(&self, weight_pack_factor: inference_quant::PackFactor) -> usize {
        2 * self.0.elems(weight_pack_factor)
    }

    fn attention_projections(&self) -> &'static str {
        "(?:language|vision)_expert_(?:query_key_value|dense)"
    }

    fn mlp_projections(&self) -> &'static str {
        r"(?:language|vision)_mlp\.(?:gate_proj|up_proj|down_proj)"
    }

    fn model_config(&self, num_layers: usize, max_seq_len: usize) -> ModelConfigMetadata {
        self.0.model_config(num_layers, max_seq_len, None)
    }
}

struct TowerLayer {
    qkv: Linear,
    dense: Linear,
    fc1: Linear,
    fc2: Linear,
    attention_norm: LayerNorm,
    mlp_norm: LayerNorm,
    act: Activation,
    num_heads: usize,
}

impl TowerLayer {
    fn new(cfg: &CogVlmVisionConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let (hidden, ff) = (cfg.hidden_size, cfg.intermediate_size);
        let (attention, mlp) = (vb.pp("attention"), vb.pp("mlp"));
        let norm = |name| layer_norm(hidden, cfg.layer_norm_eps, vb.pp(name));
        Ok(Self {
            qkv: linear(hidden, 3 * hidden, attention.pp("query_key_value"))?,
            dense: linear(hidden, hidden, attention.pp("dense"))?,
            fc1: linear(hidden, ff, mlp.pp("fc1"))?,
            fc2: linear(ff, hidden, mlp.pp("fc2"))?,
            attention_norm: norm("input_layernorm")?,
            mlp_norm: norm("post_attention_layernorm")?,
            act: cfg.hidden_act,
            num_heads: cfg.num_heads,
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn attend(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch, tokens, hidden) = xs.dims3()?;
        let head_dim = hidden / self.num_heads;
        let qkv = self.qkv.forward(xs)?;
        let part = |i: usize| {
            qkv.narrow(D::Minus1, i * hidden, hidden)?
                .reshape((batch, tokens, self.num_heads, head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: 1. / (head_dim as f32).sqrt(),
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let out = Sdpa.run_attention(
            &part(0)?,
            &part(1)?,
            &part(2)?,
            &AttentionMask::None,
            Some(&FlashParams::empty(false)),
            &params,
        )?;
        self.dense
            .forward(&out.transpose(1, 2)?.reshape((batch, tokens, hidden))?)
    }

    // each half is normed after its weights, not before
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = (xs + self.attention_norm.forward(&self.attend(xs)?)?)?;
        let mlp = self
            .fc2
            .forward(&self.act.forward(&self.fc1.forward(&xs)?)?)?;
        xs + self.mlp_norm.forward(&mlp)?
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        let (attention, mlp) = (uvb.pp("attention"), uvb.pp("mlp"));
        attention.pp("query_key_value").add(&self.qkv);
        attention.pp("dense").add(&self.dense);
        mlp.pp("fc1").add(&self.fc1);
        mlp.pp("fc2").add(&self.fc2);
        uvb.pp("input_layernorm").add(&self.attention_norm);
        uvb.pp("post_attention_layernorm").add(&self.mlp_norm);
    }
}

struct Projector {
    linear_proj: Linear,
    norm: LayerNorm,
    up: Linear,
    gate: Linear,
    down: Linear,
}

impl Projector {
    fn new(cfg: &CogVlmConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let (hidden, ff) = (cfg.hidden_size, cfg.intermediate_size);
        let project = |from, to, name| linear_no_bias(from, to, vb.pp(name));
        Ok(Self {
            linear_proj: project(cfg.vision_config.hidden_size, hidden, "linear_proj")?,
            norm: layer_norm(hidden, PROJECTOR_NORM_EPS, vb.pp("norm1"))?,
            up: project(hidden, ff, "dense_h_to_4h")?,
            gate: project(hidden, ff, "gate_proj")?,
            down: project(ff, hidden, "dense_4h_to_h")?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.norm.forward(&self.linear_proj.forward(xs)?)?;
        let xs = Activation::Gelu.forward(&xs)?;
        let gate = self.gate.forward(&xs)?;
        let xs = crate::ops::mul_and_act(&gate, &self.up.forward(&xs)?, Activation::Silu)?;
        self.down.forward(&xs)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("linear_proj").add(&self.linear_proj);
        uvb.pp("norm1").add(&self.norm);
        uvb.pp("dense_h_to_4h").add(&self.up);
        uvb.pp("gate_proj").add(&self.gate);
        uvb.pp("dense_4h_to_h").add(&self.down);
    }
}

struct CogVlmTower {
    patches: Conv2d,
    // `(1, width)`
    class: Tensor,
    positions: Tensor,
    layers: Vec<TowerLayer>,
    merge: Option<Conv2d>,
    projector: Projector,
    // `(1, 1, text width)`
    start: Tensor,
    end: Tensor,
}

impl CogVlmTower {
    fn new(cfg: &CogVlmConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let vision = &cfg.vision_config;
        let width = vision.hidden_size;
        let embedding = vb.pp("patch_embedding");
        let conv = |channels, side, vb| {
            let config = Conv2dConfig {
                stride: side,
                ..Default::default()
            };
            conv2d(channels, width, side, config, vb)
        };
        let layers = vb.pp("transformer").pp("layers");
        let edge = |name| vb.get((1, 1, cfg.hidden_size), name);
        Ok(Self {
            patches: conv(vision.in_channels, vision.patch_size, embedding.pp("proj"))?,
            class: embedding.get((1, width), "cls_embedding")?,
            positions: embedding
                .pp("position_embedding")
                .get((vision.num_positions, width), "weight")?,
            layers: (0..vision.num_hidden_layers)
                .map(|layer| TowerLayer::new(vision, &layers.pp(layer)))
                .collect::<Result<_>>()?,
            merge: cfg
                .is_cogvlm2()
                .then(|| conv(width, COGVLM2_MERGE, vb.pp("conv")))
                .transpose()?,
            projector: Projector::new(cfg, &vb.pp("linear_proj"))?,
            start: edge("boi")?,
            end: edge("eoi")?,
        })
    }
}

impl ImageTower for CogVlmTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let pixels = image
            .pixels
            .unsqueeze(0)?
            .to_device(self.class.device())?
            .to_dtype(self.class.dtype())?;
        let patches = Convolution.forward_2d(&self.patches, &pixels)?;
        let (_, width, rows, cols) = patches.dims4()?;
        let patches = patches.flatten_from(2)?.transpose(1, 2)?;
        let class = self.class.unsqueeze(0)?;
        let mut xs = Tensor::cat(&[&class, &patches], 1)?.broadcast_add(&self.positions)?;
        for layer in &self.layers {
            xs = layer.forward(&xs)?;
        }
        let mut xs = xs.narrow(1, 1, rows * cols)?;
        if let Some(merge) = &self.merge {
            let grid = xs
                .transpose(1, 2)?
                .reshape((1, width, rows, cols))?
                .contiguous()?;
            xs = Convolution
                .forward_2d(merge, &grid)?
                .flatten_from(2)?
                .transpose(1, 2)?;
        }
        let xs = self.projector.forward(&xs.contiguous()?)?;
        Tensor::cat(&[&self.start, &xs, &self.end], 1)?.squeeze(0)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let root = UnVarBuilder::new();
        let uvb = root.pp(TEXT).pp(TOWER);
        let embedding = uvb.pp("patch_embedding");
        embedding.pp("proj").add(&self.patches);
        embedding.add_tensor("cls_embedding", self.class.clone());
        embedding
            .pp("position_embedding")
            .add_tensor("weight", self.positions.clone());
        for (i, layer) in self.layers.iter().enumerate() {
            layer.add_residual(&uvb.pp("transformer").pp("layers").pp(i));
        }
        if let Some(merge) = &self.merge {
            uvb.pp("conv").add(merge);
        }
        self.projector.add_residual(&uvb.pp("linear_proj"));
        uvb.add_tensor("boi", self.start.clone());
        uvb.add_tensor("eoi", self.end.clone());
        root.to_safetensors()
    }
}

fn routed(
    experts: Option<&TokenExperts>,
    xs: &Tensor,
    language: &dyn QuantMethod,
    vision: &dyn QuantMethod,
) -> Result<Tensor> {
    match experts {
        Some(experts) => experts.run(xs, &|xs| language.forward(xs), &|xs| vision.forward(xs)),
        None => language.forward(xs),
    }
}

struct ExpertProjections {
    qkv: Arc<dyn QuantMethod>,
    dense: Arc<dyn QuantMethod>,
}

pub struct ExpertAttention {
    language: ExpertProjections,
    vision: ExpertProjections,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope: Arc<SectionedRotaryEmbedding>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
}

impl ExpertAttention {
    #[allow(clippy::cast_precision_loss)]
    fn new(
        cfg: &CogVlmConfig,
        load: &LayerLoad<'_>,
        rope: Arc<SectionedRotaryEmbedding>,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let (hidden, head_dim) = (cfg.hidden_size, cfg.head_dim());
        let (num_heads, num_kv_heads) = (cfg.num_attention_heads, cfg.num_kv_heads());
        let qkv_size = (num_heads + 2 * num_kv_heads) * head_dim;
        let project = |to, bias, name: String| {
            let vb = load
                .mapper
                .set_device(load.layer_idx, vb.pp(name), load.loading_isq);
            ReplicatedLayer::new(hidden, to, &cfg.quantization_config, bias, vb)
        };
        let expert = |name: &str, bias: bool| -> Result<_> {
            Ok(ExpertProjections {
                qkv: project(qkv_size, bias, format!("{name}_expert_query_key_value"))?,
                dense: project(hidden, false, format!("{name}_expert_dense"))?,
            })
        };
        let paged_attn = match load.attention {
            AttentionImplementation::Eager => None,
            AttentionImplementation::PagedAttention => Some(PagedAttention::new(load.device)?),
        };
        Ok(Self {
            language: expert("language", false)?,
            vision: expert("vision", cfg.is_cogvlm2())?,
            num_heads,
            num_kv_heads,
            head_dim,
            rope,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: num_heads / num_kv_heads,
                softcap: None,
                softmax_scale: 1. / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
        })
    }
}

impl LayerAttention for ExpertAttention {
    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: &AttentionMask,
        kv_cache: Option<&mut KvCache>,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
        flash: Option<&FlashParams>,
    ) -> Result<Tensor> {
        let (batch, tokens, _) = xs.dims3()?;
        let (language, vision) = (&self.language, &self.vision);
        let qkv = routed(ctx.token_experts(), xs, &*language.qkv, &*vision.qkv)?;
        let heads = |from: usize, heads: usize| {
            qkv.narrow(D::Minus1, from * self.head_dim, heads * self.head_dim)?
                .reshape((batch, tokens, heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = heads(0, self.num_heads)?;
        let k = heads(self.num_heads, self.num_kv_heads)?;
        let v = heads(self.num_heads + self.num_kv_heads, self.num_kv_heads)?;
        let tables = ctx.rope_tables(xs.device())?;
        let (q, k) = (
            self.rope.forward(tables, &q)?,
            self.rope.forward(tables, &k)?,
        );
        let flash = flash.unwrap_or(ctx.flash_params());
        let out = match kv_cache {
            Some(kv_cache) => AttentionDispatch {
                paged_attn: self.paged_attn.as_ref(),
                paged_layer: ctx.paged_layer(layer_idx),
                kv_cache,
                sdpa_params: &self.sdpa_params,
                flash_params: flash,
            }
            .run(&q, &k, &v, attention_mask)?,
            None => {
                Sdpa.run_attention(&q, &k, &v, attention_mask, Some(flash), &self.sdpa_params)?
            }
        };
        let out = match attention_mask {
            AttentionMask::None => out,
            _ => out.transpose(1, 2)?,
        };
        let out = out.reshape((batch, tokens, ()))?;
        routed(ctx.token_experts(), &out, &*language.dense, &*vision.dense)
    }

    fn rope_tables(&self, planes: &Tensor, dtype: DType) -> Option<Result<(Tensor, Tensor)>> {
        Some(self.rope.compute_cos_sin(planes, dtype))
    }

    fn add_residual(&self, _uvb: &UnVarBuilder) {}
}

pub struct ExpertMlp {
    language: Mlp,
    vision: Mlp,
}

impl ExpertMlp {
    fn new(cfg: &CogVlmConfig, load: &LayerLoad<'_>, vb: &ShardedVarBuilder) -> Result<Self> {
        let mlp = |name| {
            let vb = load
                .mapper
                .set_device(load.layer_idx, vb.pp(name), load.loading_isq);
            Mlp::new(
                vb,
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                cfg.hidden_act,
                load.comm,
            )
        };
        Ok(Self {
            language: mlp("language_mlp")?,
            vision: mlp("vision_mlp")?,
        })
    }
}

impl LayerFfn for ExpertMlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.language.forward(xs)
    }

    fn forward_routed(&self, xs: &Tensor, experts: Option<&TokenExperts>) -> Result<Tensor> {
        match experts {
            Some(experts) => experts.run(xs, &|xs| self.language.forward(xs), &|xs| {
                self.vision.forward(xs)
            }),
            None => self.language.forward(xs),
        }
    }
}

struct ExpertLayers<'a> {
    cfg: &'a CogVlmConfig,
    ropes: HashMap<DeviceLocation, Arc<SectionedRotaryEmbedding>>,
}

impl LayerBuilder for ExpertLayers<'_> {
    type Attention = ExpertAttention;
    type Ffn = ExpertMlp;

    fn build(
        &self,
        load: &LayerLoad<'_>,
        vb: ShardedVarBuilder,
    ) -> Result<(ExpertAttention, ExpertMlp)> {
        let rope = self.ropes[&load.device.location()].clone();
        Ok((
            ExpertAttention::new(self.cfg, load, rope, &vb.pp("self_attn"))?,
            ExpertMlp::new(self.cfg, load, &vb.pp("mlp"))?,
        ))
    }
}

fn rope(cfg: &CogVlmConfig, device: &Device) -> Result<SectionedRotaryEmbedding> {
    let sections = [RopeSection {
        dim: cfg.head_dim(),
        theta: cfg.rope_theta(),
    }];
    SectionedRotaryEmbedding::new(&sections, device)
}

fn stack_shape<'a>(cfg: &'a CogVlmConfig, layer_windows: &'a [Option<usize>]) -> StackShape<'a> {
    StackShape {
        vocab_size: cfg.vocab_size,
        output_vocab_size: None,
        hidden_size: cfg.hidden_size,
        embed_dim: None,
        rms_norm_eps: cfg.rms_norm_eps,
        layer_windows,
        loops: Default::default(),
        window_keeps_prompt: false,
        tie_word_embeddings: cfg.tie_word_embeddings,
        quantization_config: &cfg.quantization_config,
        norm: NormKind::Rms,
        last_norm_kind: None,
        norm_names: NormNames::PRE,
        parallel_residual: false,
        learned_positions: None,
        module_names: ModuleNames::HF,
        embed_scale: None,
        embed_norm: None,
        gated_residuals: None,
        layer_gains: None,
        residual_mlp: None,
        final_logit_softcap: None,
        mlp: MlpKind::Gated,
        lm_head_bias: false,
        streams: None,
        head_weights: Default::default(),
    }
}

pub fn load(
    cfg: &CogVlmConfig,
    vb: ShardedVarBuilder,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel<ExpertAttention, ExpertMlp>> {
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let tower = CogVlmTower::new(cfg, &tower_vb.pp(TEXT).pp(TOWER))?;
    let layer_windows = vec![None; cfg.num_hidden_layers];
    let shape = stack_shape(cfg, &layer_windows);
    let loading_isq = normal_loading_metadata.loading_isq;
    let rebuild = {
        let cfg = cfg.clone();
        Box::new(move |load: &LayerLoad<'_>, vb: ShardedVarBuilder| {
            let rope = Arc::new(rope(&cfg, load.device)?);
            let builder = ExpertLayers {
                cfg: &cfg,
                ropes: HashMap::from([(load.device.location(), rope)]),
            };
            let layer_windows = vec![None; cfg.num_hidden_layers];
            build_layer(&builder, &stack_shape(&cfg, &layer_windows), load, vb)
        })
    };
    let stack = DecoderStack::new_rebuilding(
        shape,
        vb.pp(TEXT),
        None,
        normal_loading_metadata,
        &attention_mechanism,
        rebuild,
        |mapper, device| {
            Ok(ExpertLayers {
                cfg,
                ropes: per_layer_device(mapper, cfg.num_hidden_layers, device, |device| {
                    rope(cfg, device)
                })?,
            })
        },
    )?;
    let text = CausalLm::with_stack(
        stack,
        shape,
        vb.pp(LM_HEAD),
        loading_isq,
        cfg.max_position_embeddings,
        cfg.layer_shape()
            .model_config(cfg.num_hidden_layers, cfg.max_position_embeddings),
    )?;
    let names = ImageTextNames {
        model: MODEL,
        text: TEXT,
    };
    Ok(ImageTextModel::new(names, Box::new(tower), text)
        .with_position_planes(POSITION_PLANES)
        .with_token_experts())
}
