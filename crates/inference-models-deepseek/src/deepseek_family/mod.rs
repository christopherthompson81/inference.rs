//! The decoder DeepSeek-V2, DeepSeek-V3, GLM4-MoE and GLM4-MoE-Lite share: MoE block, layers and model, over an attention.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

mod mla;

use std::{collections::HashMap, sync::Arc};

use inference_nn::mhc::StreamSpec;
use inference_quant::{QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{DType, Device, DeviceLocation, Module, Result, Tensor};

pub use mla::{MlaAttention, MlaConfig, O_PROJ, VALUE_GATE, mla_softmax_scale};

use crate::model::{NormalLoadingMetadata, NormalModel};
use crate::{
    amoe::MlpLayer,
    decoder::{
        CausalLm, DecoderLayer, DecoderStack, LayerActs, LayerAttention, LayerBuilder, LayerFfn,
        LayerLoad, LayerNorms, MlpKind, MtpHead, MtpHeadParts, MtpPlace, MtpSpec, Norm, NormKind,
        NormNames, PreLayerHook, StackShape, StandardMtpBlock, build_layer,
    },
    device_map::{DeviceMapper, DummyDeviceMapper},
    layers::{Activation, Mlp, PlainMlp, RmsNorm},
    moe::{GroupedRouter, GroupedRouterConfig, MoEExperts, MoEExpertsConfig},
    paged_attention::{AttentionImplementation, ModelConfigMetadata, PagedAttention},
    utils::unvarbuilder::UnVarBuilder,
};

/// The normalised config of one family model; `A` is its attention's own config.
#[derive(Clone, Debug)]
pub struct FamilyConfig<A> {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub mtp_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub tie_word_embeddings: bool,
    pub embed_scale: Option<f64>,
    pub logit_scale: Option<f64>,
    /// Residual streams with independent hyper-connections.
    pub streams: Option<StreamSpec>,
    /// The draft layer's names where they are not DeepSeek's.
    pub mtp_names: Option<MtpSpec>,
    pub hidden_act: Activation,
    pub quantization_config: Option<QuantizedConfig>,
    pub moe: Option<MoeSpec>,
    pub attn: A,
    /// The sliding window these layers attend over.
    pub window: Option<usize>,
    pub windowed: Option<WindowedLayers<A>>,
}

/// The layers of a stack that attend over a window, in a geometry of their own.
#[derive(Clone, Debug)]
pub struct WindowedLayers<A> {
    /// One entry a layer, the draft layers after the stack's included.
    pub layers: Vec<bool>,
    /// The model's config as those layers read it.
    pub cfg: Box<FamilyConfig<A>>,
}

#[derive(Clone, Debug)]
pub struct MoeSpec {
    pub n_routed_experts: usize,
    // DeepSeek configs leave it optional and only unwrap it on a MoE layer
    pub num_experts_per_tok: Option<usize>,
    pub moe_intermediate_size: usize,
    pub first_k_dense_replace: usize,
    pub moe_layer_freq: Option<usize>,
    pub shared_expert: Option<SharedExpert>,
    pub router: GroupedRouterConfig,
    pub expert_proj_names: crate::moe::ExpertProjNames,
    /// When set (Kimi-K3 latent MoE), routed experts run in a down-projected latent space while the
    /// router and shared experts remain at `hidden_size`.
    pub latent_hidden_size: Option<usize>,
    /// The gate's tensor that noaux_tc adds to the scores it selects by.
    pub selection_bias: &'static str,
    /// The routed and shared experts' activations by layer; empty for the dense layers' own.
    pub layer_acts: Vec<LayerActs>,
}

/// The shared expert of a MoE layer and its intermediate size.
#[derive(Clone, Copy, Debug)]
pub enum SharedExpert {
    /// A tensor-parallel `Mlp` (DeepSeek-V2/V3).
    Sharded(usize),
    /// A replicated gate/up/down `Expert` (GLM4-MoE, GLM4-MoE-Lite).
    Replicated(usize),
}

impl<A> FamilyConfig<A> {
    /// The config layer `layer_idx` is built from.
    pub fn for_layer(&self, layer_idx: usize) -> &Self {
        match &self.windowed {
            Some(windowed) if windowed.layers.get(layer_idx) == Some(&true) => &windowed.cfg,
            _ => self,
        }
    }

    fn layer_windows(&self) -> Vec<Option<usize>> {
        (0..self.num_hidden_layers)
            .map(|layer| self.for_layer(layer).window)
            .collect()
    }

    pub fn kv_layer_count(&self) -> usize {
        self.num_hidden_layers + self.mtp_layers
    }

    fn moe_spec(&self) -> &MoeSpec {
        self.moe.as_ref().expect("MoE layer without a MoE spec")
    }

    pub(crate) fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.moe.as_ref().is_some_and(|moe| {
            layer_idx >= moe.first_k_dense_replace
                && moe
                    .moe_layer_freq
                    .is_none_or(|freq| layer_idx.is_multiple_of(freq))
        })
    }
}

/// What a decoder layer needs to build its attention.
pub struct LayerCtx<'a, A> {
    pub cfg: &'a FamilyConfig<A>,
    pub mapper: &'a dyn DeviceMapper,
    pub layer_idx: usize,
    pub loading_isq: bool,
    pub comm: &'a Arc<inference_quant::Comm>,
    /// Per-model shared DSA selection state connecting `"full"` and `"shared"` indexer layers.
    pub dsa_shared: Option<&'a Arc<crate::dsa::DsaSharedState>>,
    /// Explicit auxiliary paged layer index for hybrid stacks where not every layer holds a KV cache.
    pub dsa_aux_layer_idx: Option<usize>,
}

/// How a family's attention is built; it runs as the shared decoder's [`LayerAttention`].
pub trait FamilyAttention: LayerAttention + Sized + 'static {
    type Config: Clone + Send + Sync + 'static;
    type Rope: Send + Sync;

    fn rope(
        cfg: &FamilyConfig<Self::Config>,
        dtype: DType,
        device: &Device,
        is_gptx: bool,
    ) -> Result<Self::Rope>;

    fn paged_head_dim(cfg: &FamilyConfig<Self::Config>) -> usize;

    fn new(
        ctx: &LayerCtx<'_, Self::Config>,
        rotary_emb: Arc<Self::Rope>,
        vb: ShardedVarBuilder,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self>;

    fn new_mtp(
        ctx: &LayerCtx<'_, Self::Config>,
        rotary_emb: Arc<Self::Rope>,
        vb: ShardedVarBuilder,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self> {
        Self::new(ctx, rotary_emb, vb, paged_attn)
    }

    fn model_metadata(
        cfg: &FamilyConfig<Self::Config>,
        attention_mechanism: &AttentionImplementation,
        real_device: &Device,
        world_size: usize,
    ) -> ModelConfigMetadata;

    /// The layers a run that builds them one at a time keeps together, as one reads what another selected.
    fn layers_together(cfg: &FamilyConfig<Self::Config>) -> Vec<std::ops::Range<usize>> {
        (0..cfg.num_hidden_layers)
            .map(|layer| layer..layer + 1)
            .collect()
    }

    fn auxiliary_paged_layers(
        _cfg: &FamilyConfig<Self::Config>,
    ) -> Option<crate::paged_attention::AuxiliaryPagedLayers> {
        None
    }
}

struct Expert {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
    act: Activation,
}

impl Expert {
    fn new<A>(
        cfg: &FamilyConfig<A>,
        vb: ShardedVarBuilder,
        intermediate_size: usize,
    ) -> Result<Self> {
        let hidden_size = cfg.hidden_size;
        Ok(Self {
            gate: ReplicatedLayer::new(
                hidden_size,
                intermediate_size,
                &cfg.quantization_config,
                false,
                vb.pp("gate_proj"),
            )?,
            up: ReplicatedLayer::new(
                hidden_size,
                intermediate_size,
                &cfg.quantization_config,
                false,
                vb.pp("up_proj"),
            )?,
            down: ReplicatedLayer::new(
                intermediate_size,
                hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("down_proj"),
            )?,
            act: cfg.hidden_act,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let lhs = self.gate.forward(xs)?;
        let rhs = self.up.forward(xs)?;
        self.down
            .forward(&crate::ops::mul_and_act(&lhs, &rhs, self.act)?)
    }
}

enum SharedMlp {
    Sharded(Mlp),
    Replicated(Expert),
}

impl SharedMlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Sharded(mlp) => mlp.forward(xs),
            Self::Replicated(expert) => expert.forward(xs),
        }
    }
}

pub(crate) struct MoeGate {
    weight: Tensor,
    lora_site: Option<Arc<inference_quant::LoraSiteHandle>>,
    router: GroupedRouter,
    bias_name: &'static str,
}

impl MoeGate {
    pub fn new<A>(
        cfg: &FamilyConfig<A>,
        vb: ShardedVarBuilder,
        n_routed_experts: usize,
    ) -> Result<Self> {
        let spec = cfg.moe_spec();
        let weight = vb.get((n_routed_experts, cfg.hidden_size), "weight")?;
        let lora_site = inference_quant::register_dynamic_lora_site(
            &vb.clone().set_dtype(DType::F32),
            inference_quant::LoraLinearSpec::replicated(cfg.hidden_size, n_routed_experts),
        )?;
        let router = GroupedRouter::load(
            spec.router,
            spec.num_experts_per_tok.unwrap(),
            &vb,
            spec.selection_bias,
            n_routed_experts,
        )?;
        Ok(Self {
            weight,
            lora_site,
            router,
            bias_name: spec.selection_bias,
        })
    }

    /// (topk_idx, topk_weight)
    pub fn forward(&self, xs: &Tensor) -> Result<(Tensor, Tensor)> {
        let (_, _, h) = xs.dims3()?;
        let xs = xs.reshape(((), h))?.to_dtype(DType::F32)?;
        let logits = xs.broadcast_matmul(&self.weight.t()?.to_dtype(DType::F32)?)?;
        let logits = match &self.lora_site {
            Some(site) => inference_quant::apply_dynamic_lora_delta(site, &xs, logits)?,
            None => logits,
        };
        self.router.route(&logits)
    }
}

pub(crate) fn add_moe_gate_residual_tensors(
    uvb: &UnVarBuilder,
    weight: &Tensor,
    correction_bias: Option<(&str, &Tensor)>,
) {
    uvb.add_tensor("weight", weight.clone());
    if let Some((name, bias)) = correction_bias {
        uvb.add_tensor(name, bias.clone());
    }
}

pub struct Moe {
    experts: MoEExperts,
    shared_experts: Option<SharedMlp>,
    gate: MoeGate,
    routed_down: Option<Arc<dyn QuantMethod>>,
    routed_norm: Option<RmsNorm>,
    routed_up: Option<Arc<dyn QuantMethod>>,
    routed_hidden_size: usize,
}

impl Moe {
    pub(crate) fn new<A>(
        ctx: &LayerCtx<'_, A>,
        vb: ShardedVarBuilder,
        real_device: Device,
    ) -> Result<Self> {
        let LayerCtx {
            cfg,
            mapper,
            layer_idx,
            loading_isq,
            comm,
            ..
        } = *ctx;
        let spec = cfg.moe_spec();
        let acts = spec
            .layer_acts
            .get(layer_idx)
            .copied()
            .unwrap_or(LayerActs {
                experts: cfg.hidden_act,
                mlp: cfg.hidden_act,
            });
        let n_routed_experts = spec.n_routed_experts;
        let layer_device = mapper
            .device_for(layer_idx, false)
            .cloned()
            .unwrap_or(real_device);
        let routed_hidden_size = spec.latent_hidden_size.unwrap_or(cfg.hidden_size);

        let moe_cfg = MoEExpertsConfig {
            num_experts: n_routed_experts,
            num_experts_per_tok: spec.num_experts_per_tok.unwrap(),
            hidden_size: routed_hidden_size,
            moe_intermediate_size: spec.moe_intermediate_size,
            expert_proj_names: spec.expert_proj_names,
            gated: true,
        };

        let experts = MoEExperts::new(
            &moe_cfg,
            mapper.set_device(layer_idx, vb.clone(), loading_isq),
            layer_device,
            comm,
            loading_isq,
            &cfg.quantization_config,
            acts.experts,
        )?;

        let (routed_down, routed_norm, routed_up) = if let Some(latent) = spec.latent_hidden_size {
            let down = ReplicatedLayer::new(
                cfg.hidden_size,
                latent,
                &cfg.quantization_config,
                false,
                mapper.set_device(layer_idx, vb.pp("routed_expert_down_proj"), loading_isq),
            )?;
            let norm_vb = vb.pp("routed_expert_norm");
            let norm = if crate::layers::contains_tensor_or_weight_source(&norm_vb, "weight") {
                Some(RmsNorm::new(
                    latent,
                    cfg.rms_norm_eps,
                    mapper.set_device(layer_idx, norm_vb, false),
                )?)
            } else {
                None
            };
            let up = ReplicatedLayer::new(
                latent,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                mapper.set_device(layer_idx, vb.pp("routed_expert_up_proj"), loading_isq),
            )?;
            (Some(down), norm, Some(up))
        } else {
            (None, None, None)
        };

        let shared_vb = || mapper.set_device(layer_idx, vb.pp("shared_experts"), loading_isq);
        let shared_experts = match spec.shared_expert {
            Some(SharedExpert::Sharded(intermediate_size)) => Some(SharedMlp::Sharded(Mlp::new(
                shared_vb(),
                cfg.hidden_size,
                intermediate_size,
                &cfg.quantization_config,
                acts.mlp,
                comm,
            )?)),
            Some(SharedExpert::Replicated(intermediate_size)) => Some(SharedMlp::Replicated(
                Expert::new(cfg, shared_vb(), intermediate_size)?,
            )),
            None => None,
        };
        let gate = MoeGate::new(
            cfg,
            mapper.set_device(layer_idx, vb.pp("gate"), false),
            n_routed_experts,
        )?;
        Ok(Self {
            experts,
            shared_experts,
            gate,
            routed_down,
            routed_norm,
            routed_up,
            routed_hidden_size,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let identity = xs.clone();
        let (b_size, seq_len, _hidden_dim) = xs.dims3()?;

        let (topk_idx, topk_weight) = self.gate.forward(&identity)?;
        let routed_in = match &self.routed_down {
            Some(down) => down.forward(&identity)?,
            None => identity.clone(),
        };

        let mut y = self.experts.forward(&routed_in, topk_weight, &topk_idx)?;
        y = y.reshape((b_size, seq_len, self.routed_hidden_size))?;
        if let Some(norm) = &self.routed_norm {
            y = norm.forward(&y)?;
        }
        if let Some(up) = &self.routed_up {
            y = up.forward(&y)?;
        }

        if let Some(ref shared_experts) = self.shared_experts {
            y = (y + shared_experts.forward(&identity)?)?;
        }

        Ok(y)
    }
}

const PLAIN_UP_DOWN: [crate::amoe::AnyMoeLoraTarget; 2] = [
    crate::amoe::AnyMoeLoraTarget::up("up_proj"),
    crate::amoe::AnyMoeLoraTarget::down("down_proj"),
];

/// A family layer's feed-forward: a routed MoE block, or a dense MLP on the first dense layers.
pub enum MoeOrMlp {
    Moe(Box<Moe>),
    Mlp(Mlp),
    Plain(PlainMlp),
}

impl LayerFfn for MoeOrMlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Mlp(mlp) => mlp.forward(xs),
            Self::Plain(mlp) => mlp.forward(xs),
            Self::Moe(moe) => moe.forward(xs),
        }
    }

    fn moe_experts(&self) -> bool {
        matches!(self, Self::Moe(_))
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        if let Self::Moe(moe) = self {
            add_moe_gate_residual_tensors(
                &uvb.pp("gate"),
                &moe.gate.weight,
                moe.gate
                    .router
                    .e_score_correction_bias()
                    .map(|bias| (moe.gate.bias_name, bias)),
            );
            if let Some(norm) = &moe.routed_norm {
                uvb.pp("routed_expert_norm").add(norm);
            }
        }
    }
}

/// Optional factory producing a [`PreLayerHook`] for each decoder layer.
pub type PreHookFactory = Arc<
    dyn Fn(&LayerLoad<'_>, &ShardedVarBuilder) -> Result<Option<Arc<dyn PreLayerHook>>>
        + Send
        + Sync,
>;

/// The family attention `T` and its MoE or MLP, layer by layer.
struct FamilyLayers<'a, T: FamilyAttention> {
    cfg: &'a FamilyConfig<T::Config>,
    ropes: HashMap<DeviceLocation, Arc<T::Rope>>,
    windowed_ropes: HashMap<DeviceLocation, Arc<T::Rope>>,
    real_device: Device,
    dsa_shared: Arc<crate::dsa::DsaSharedState>,
    plain_mlp: bool,
    pre_hook: Option<PreHookFactory>,
}

impl<T: FamilyAttention> LayerBuilder for FamilyLayers<'_, T> {
    type Attention = T;
    type Ffn = MoeOrMlp;

    fn build(&self, load: &LayerLoad<'_>, vb: ShardedVarBuilder) -> Result<(T, MoeOrMlp)> {
        let cfg = self.cfg.for_layer(load.layer_idx);
        let ctx = LayerCtx {
            cfg,
            mapper: load.mapper,
            layer_idx: load.layer_idx,
            loading_isq: load.loading_isq,
            comm: load.comm,
            dsa_shared: Some(&self.dsa_shared),
            dsa_aux_layer_idx: None,
        };
        let ropes = match cfg.window {
            Some(_) => &self.windowed_ropes,
            None => &self.ropes,
        };
        let rotary_emb = ropes
            .get(&load.device.location())
            .expect("No RoPE for device location!")
            .clone();
        let paged_attn = match load.attention {
            AttentionImplementation::Eager => None,
            AttentionImplementation::PagedAttention => Some(PagedAttention::new(load.device)?),
        };
        let attn = T::new(&ctx, rotary_emb, vb.pp("self_attn"), paged_attn)?;
        let ffn = if cfg.is_moe_layer(load.layer_idx) {
            MoeOrMlp::Moe(Box::new(Moe::new(
                &ctx,
                vb.pp("mlp"),
                self.real_device.clone(),
            )?))
        } else if self.plain_mlp {
            MoeOrMlp::Plain(PlainMlp::new(
                load.mapper
                    .set_device(load.layer_idx, vb.pp("mlp"), load.loading_isq),
                &[cfg.hidden_size, cfg.intermediate_size],
                &PLAIN_UP_DOWN,
                false,
                &cfg.quantization_config,
                cfg.hidden_act,
                load.comm,
            )?)
        } else {
            MoeOrMlp::Mlp(Mlp::new(
                load.mapper
                    .set_device(load.layer_idx, vb.pp("mlp"), load.loading_isq),
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                cfg.hidden_act,
                load.comm,
            )?)
        };
        Ok((attn, ffn))
    }

    fn pre_hook(
        &self,
        load: &LayerLoad<'_>,
        vb: &ShardedVarBuilder,
    ) -> Result<Option<Arc<dyn PreLayerHook>>> {
        match &self.pre_hook {
            Some(factory) => factory(load, vb),
            None => Ok(None),
        }
    }
}

pub type FamilyModel<T> = CausalLm<T, MoeOrMlp>;

fn family_shape<'a, C>(
    cfg: &'a FamilyConfig<C>,
    layer_windows: &'a [Option<usize>],
    model_prefix: &'static str,
    norm_names: NormNames,
) -> StackShape<'a> {
    let module_names = crate::decoder::ModuleNames {
        model: model_prefix,
        ..crate::decoder::ModuleNames::HF
    };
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
        norm_names,
        parallel_residual: false,
        learned_positions: None,
        module_names,
        embed_scale: cfg.embed_scale,
        embed_norm: None,
        gated_residuals: None,
        layer_gains: None,
        residual_mlp: None,
        final_logit_softcap: None,
        mlp: MlpKind::Gated,
        lm_head_bias: false,
        streams: cfg.streams.as_ref(),
        head_weights: Default::default(),
    }
}

/// A family model over the attention `T`: the shared decoder with a MoE feed-forward past the dense layers.
pub fn new_family_model<T: FamilyAttention>(
    cfg: &FamilyConfig<T::Config>,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<FamilyModel<T>> {
    new_family_model_with_prefix(
        cfg,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
        "model",
    )
}

/// As [`new_family_model`], using an ungated `up_proj`/`down_proj` MLP (PLM).
pub fn new_family_model_plain_mlp<T: FamilyAttention>(
    cfg: &FamilyConfig<T::Config>,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<FamilyModel<T>> {
    new_family_model_inner(
        cfg,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
        "model",
        true,
        NormNames::PRE,
        None,
    )
}

/// As [`new_family_model`], with custom sandwich/post norm names and an optional per-layer pre-hook (Hy4-flash).
pub fn new_family_model_with_extras<T: FamilyAttention>(
    cfg: &FamilyConfig<T::Config>,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
    norm_names: NormNames,
    pre_hook: Option<PreHookFactory>,
) -> Result<FamilyModel<T>> {
    new_family_model_inner(
        cfg,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
        "model",
        false,
        norm_names,
        pre_hook,
    )
}

/// As [`new_family_model`], loading and reporting residual tensors under a dotted `model_prefix` (for example
/// `"model.language_model"` inside a multimodal checkpoint).
pub fn new_family_model_with_prefix<T: FamilyAttention>(
    cfg: &FamilyConfig<T::Config>,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
    model_prefix: &'static str,
) -> Result<FamilyModel<T>> {
    new_family_model_inner(
        cfg,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
        model_prefix,
        false,
        NormNames::PRE,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn new_family_model_inner<T: FamilyAttention>(
    cfg: &FamilyConfig<T::Config>,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
    model_prefix: &'static str,
    plain_mlp: bool,
    norm_names: NormNames,
    pre_hook: Option<PreHookFactory>,
) -> Result<FamilyModel<T>> {
    let layer_windows = cfg.layer_windows();
    let mut shape = family_shape(cfg, &layer_windows, model_prefix, norm_names);
    if plain_mlp {
        shape.mlp = MlpKind::Plain {
            projections: &PLAIN_UP_DOWN,
            bias: false,
        };
    }
    let loading_isq = normal_loading_metadata.loading_isq;
    let dtype = vb.dtype();
    let vb_model = model_prefix
        .split('.')
        .fold(vb.clone(), |builder, part| builder.pp(part));
    let rebuild = {
        let cfg = cfg.clone();
        let dsa_shared = Arc::new(crate::dsa::DsaSharedState::default());
        let pre_hook = pre_hook.clone();
        Box::new(move |load: &LayerLoad<'_>, vb: ShardedVarBuilder| {
            let rope = |cfg: &FamilyConfig<T::Config>| -> Result<_> {
                let rope = T::rope(cfg, dtype, load.device, is_gptx)?;
                Ok(HashMap::from([(load.device.location(), Arc::new(rope))]))
            };
            let windowed = cfg.windowed.as_ref().map(|windowed| rope(&windowed.cfg));
            let builder = FamilyLayers::<T> {
                cfg: &cfg,
                ropes: rope(&cfg)?,
                windowed_ropes: windowed.transpose()?.unwrap_or_default(),
                real_device: load.device.clone(),
                dsa_shared: dsa_shared.clone(),
                plain_mlp,
                pre_hook: pre_hook.clone(),
            };
            let layer_windows = cfg.layer_windows();
            let mut layer_shape = family_shape(&cfg, &layer_windows, model_prefix, norm_names);
            if plain_mlp {
                layer_shape.mlp = MlpKind::Plain {
                    projections: &PLAIN_UP_DOWN,
                    bias: false,
                };
            }
            build_layer(&builder, &layer_shape, load, vb)
        })
    };
    let mut stack = DecoderStack::new_rebuilding(
        shape,
        vb_model,
        Some(vb.pp("lm_head")),
        normal_loading_metadata,
        &attention_mechanism,
        rebuild,
        |mapper, real_device| {
            let ropes = |cfg: &FamilyConfig<T::Config>| {
                crate::device_map::per_layer_device(
                    mapper,
                    cfg.num_hidden_layers,
                    real_device,
                    |device| {
                        T::rope(
                            cfg,
                            mapper.activation_dtype_on(device).unwrap_or(dtype),
                            device,
                            is_gptx,
                        )
                    },
                )
            };
            let windowed = cfg.windowed.as_ref().map(|windowed| ropes(&windowed.cfg));
            Ok(FamilyLayers::<T> {
                cfg,
                ropes: ropes(cfg)?,
                windowed_ropes: windowed.transpose()?.unwrap_or_default(),
                real_device: real_device.clone(),
                dsa_shared: Arc::new(crate::dsa::DsaSharedState::default()),
                plain_mlp,
                pre_hook: pre_hook.clone(),
            })
        },
    )?;
    stack.stream_together(T::layers_together(cfg));
    let world_size = stack.mapper.get_comm_for(0)?.world_size();
    let metadata = T::model_metadata(cfg, &attention_mechanism, &stack.device, world_size);
    let mut model = CausalLm::with_stack(
        stack,
        shape,
        vb.pp("lm_head"),
        loading_isq,
        cfg.max_position_embeddings,
        metadata,
    )?
    .with_logit_scale(cfg.logit_scale);
    if let Some(windowed) = &cfg.windowed {
        let metadata = T::model_metadata(
            &windowed.cfg,
            &attention_mechanism,
            model.device(),
            world_size,
        );
        model = model.with_windowed_metadata(metadata);
    }
    if let Some(aux) = T::auxiliary_paged_layers(cfg) {
        model = model.with_auxiliary_paged_layers(aux);
    }
    if cfg.mtp_layers > 0 {
        let mtp = build_nextn_mtp_head::<T>(
            cfg,
            &vb,
            model.device(),
            dtype,
            is_gptx,
            loading_isq,
            &attention_mechanism,
            model.stack_mapper(),
            "self_attn",
        )?;
        let windowed = cfg.for_layer(cfg.num_hidden_layers).window.is_some();
        model = model.with_mtp(mtp).with_windowed_heads(windowed);
    }
    Ok(model)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_nextn_mtp_head<T: FamilyAttention>(
    cfg: &FamilyConfig<T::Config>,
    vb: &ShardedVarBuilder,
    device: &Device,
    dtype: DType,
    is_gptx: bool,
    loading_isq: bool,
    attention_mechanism: &AttentionImplementation,
    stack_mapper: &dyn DeviceMapper,
    attention: &'static str,
) -> Result<MtpHead<StandardMtpBlock<T, MoeOrMlp>>> {
    let mtp_idx = cfg.num_hidden_layers;
    let cfg = cfg.for_layer(mtp_idx);
    let vb_model = vb.pp("model");
    let names = cfg.mtp_names.unwrap_or(MtpSpec::DEEPSEEK);
    let vb_mtp = match names.place {
        MtpPlace::Numbered(layers) => vb_model.pp(layers).pp(0),
        _ => vb_model.pp("layers").pp(mtp_idx),
    };
    if !crate::layers::contains_tensor_or_weight_source(&vb_mtp.pp("eh_proj"), "weight") {
        inference_tensor::bail!(
            "MTP enabled but the NextN layer {}.eh_proj.weight is missing",
            vb_mtp.prefix()
        );
    }
    let mtp_mapper = DummyDeviceMapper::new(device.clone());
    let comm = stack_mapper.get_comm_for(0)?;
    let ctx = LayerCtx {
        cfg,
        mapper: &mtp_mapper,
        layer_idx: mtp_idx,
        loading_isq,
        comm: &comm,
        dsa_shared: None,
        dsa_aux_layer_idx: None,
    };
    let rope_dtype = stack_mapper.activation_dtype_on(device).unwrap_or(dtype);
    let rotary_emb = Arc::new(T::rope(cfg, rope_dtype, device, is_gptx)?);
    let paged_attn = match attention_mechanism {
        AttentionImplementation::Eager => None,
        AttentionImplementation::PagedAttention => Some(PagedAttention::new(device)?),
    };
    let self_attn = T::new_mtp(&ctx, rotary_emb, vb_mtp.pp(attention), paged_attn)?;
    let mlp = if cfg.is_moe_layer(mtp_idx) && !names.dense_block {
        MoeOrMlp::Moe(Box::new(Moe::new(&ctx, vb_mtp.pp("mlp"), device.clone())?))
    } else {
        MoeOrMlp::Mlp(Mlp::new(
            mtp_mapper.set_device(mtp_idx, vb_mtp.pp("mlp"), loading_isq),
            cfg.hidden_size,
            cfg.intermediate_size,
            &cfg.quantization_config,
            cfg.hidden_act,
            &comm,
        )?)
    };
    let norm = |vb: ShardedVarBuilder| {
        Norm::new(
            NormKind::Rms,
            cfg.hidden_size,
            cfg.rms_norm_eps,
            mtp_mapper.set_nm_device(vb, false),
        )
    };
    let layer = DecoderLayer {
        self_attn,
        mlp,
        norms: LayerNorms {
            input: Some(norm(vb_mtp.pp("input_layernorm"))?),
            pre_ffn: Some(norm(vb_mtp.pp("post_attention_layernorm"))?),
            post: None,
        },
        streams: None,
        pre_hook: None,
        gated_residuals: None,
        layer_gains: None,
        residual_mlp: None,
        parallel: false,
    };
    let shared_norm_vb = names
        .final_norm
        .iter()
        .flat_map(|name| name.split('.'))
        .fold(vb_mtp.clone(), |vb, part| vb.pp(part));
    let has_shared_norm =
        crate::layers::contains_tensor_or_weight_source(&shared_norm_vb, "weight");
    let final_norm = if has_shared_norm {
        norm(shared_norm_vb)?
    } else {
        norm(vb_model.pp("norm"))?
    };
    let eh_proj = ReplicatedLayer::new(
        2 * cfg.hidden_size,
        cfg.hidden_size,
        &cfg.quantization_config,
        false,
        mtp_mapper.set_nm_device(vb_mtp.pp("eh_proj"), loading_isq),
    )?;
    let embeddings = names.embeddings.map(|name| {
        let vb = name
            .split('.')
            .fold(vb_model.clone(), |vb, part| vb.pp(part));
        let vb = mtp_mapper.set_nm_device(vb, loading_isq);
        crate::layers::embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            vb,
            &cfg.quantization_config,
        )
    });
    let names = MtpSpec {
        final_norm: names.final_norm.filter(|_| has_shared_norm),
        ..names
    };
    Ok(MtpHead::from_parts(MtpHeadParts {
        embedding_norm: norm(vb_mtp.pp("enorm"))?,
        hidden_norm: norm(vb_mtp.pp("hnorm"))?,
        projection: eh_proj,
        block: StandardMtpBlock::new(layer, "", NormNames::PRE, attention, false),
        final_norm: Some(final_norm),
        names,
        lm_head: None,
        kv_layer_idx: mtp_idx,
        device: device.clone(),
        dtype,
    })
    .with_embeddings(embeddings.transpose()?))
}

/// A `moe_layer_freq` of 0 would make no layer past the first a MoE layer and divide by zero in the sizing.
pub(crate) fn nonzero_moe_layer_freq<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<usize, D::Error> {
    let freq = <usize as serde::Deserialize>::deserialize(deserializer)?;
    if freq == 0 {
        return Err(serde::de::Error::custom(
            "moe_layer_freq must be at least 1",
        ));
    }
    Ok(freq)
}
