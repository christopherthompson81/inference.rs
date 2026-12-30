#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use crate::attention::FlashParams;
use crate::paged_attention::PagedAttentionInputMetadata;
use inference_drafters::dflash::HyperTap;
use inference_nn::decision::JointLayout;
use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use inference_quant::{
    ActivationQuantizationScheme, ActivationScaleLayout, ColumnParallelLayer, PackedOutputLayout,
    QuantMethod, QuantMethodConfig, QuantizedActivation, QuantizedConfig, ReplicatedLayer,
    RowParallelLayer, ShardedVarBuilder, UnquantLinear,
};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

use super::{
    config::{HyperConnections, LayerType, PleHash, QsaCacheLayers, QsaConfig, TextConfig},
    feed_forward::FeedForward,
    hyper::{GatedResidual, HyperRead},
    mtp::Qwen3_5MtpHead,
    packed_gdn::{forward_packed_gdn, packed_gdn_layout},
    ple::{PleLayer, PleTokens},
    qsa::{QsaAttention, QsaIndexer, QsaLayerInput, QsaRow, QsaStep, QsaStepInput},
};
use crate::gdn::RecurrentBatchKind;
use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, SdpaParams},
    device_map::{DeviceMappedMask, DeviceMapper},
    gdn::{
        GatedDeltaNet, GdnConfig, GdnForwardContext, GdnForwardStash, GdnInputProjectionKind,
        GdnLayerCache, GdnSpeculativeStash, GdnTransitionCommitConfig, GdnTransitionStash,
        GdnVHeadLayout, PackedGdnLayout,
    },
    kv_cache::{EitherCache, KvCache},
    kv_cache::{
        HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, RecurrentLayerConfig,
    },
    layers::masker::{CausalMaskConfig, PastKvLenCache},
    layers::{self, CausalMasker, GemmaRmsNorm, Qwen3VLRotaryEmbedding, Sdpa, YarnRopeConfig},
    model::{ForwardMaskCache, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, AuxiliaryPagedKvCacheConfig, AuxiliaryPagedLayers,
        HybridPagedKvCacheConfig, ModelConfigLike, ModelConfigMetadata, PagedAttention,
        load_fp8_attention_scales,
    },
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
};

const CLASS_HEAD_WEIGHT: &str = "score.weight";
const GDN_PENDING_APPLY_MAX_LAYERS: usize = 32;

impl GdnConfig for TextConfig {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }
    fn rms_norm_eps(&self) -> f64 {
        self.rms_norm_eps
    }
    fn linear_conv_kernel_dim(&self) -> usize {
        self.linear_conv_kernel_dim
    }
    fn linear_key_head_dim(&self) -> usize {
        self.linear_key_head_dim
    }
    fn linear_value_head_dim(&self) -> usize {
        self.linear_value_head_dim
    }
    fn linear_num_key_heads(&self) -> usize {
        self.linear_num_key_heads
    }
    fn linear_num_value_heads(&self) -> usize {
        self.linear_num_value_heads
    }
    fn quantization_config(&self) -> &Option<QuantizedConfig> {
        &self.quantization_config
    }
    fn v_head_layout(&self) -> GdnVHeadLayout {
        self.gdn_v_head_layout
    }
    fn output_gate(&self) -> crate::gdn::GdnOutputGate {
        self.flash_next.output_gate_type.unwrap_or_default()
    }
}

// Full Attention layer with MRoPE

pub(super) struct FullAttention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    merged_qkv: Option<crate::ops::MergedDenseProjection>,
    o_proj: Arc<dyn QuantMethod>,
    pub(super) q_norm: GemmaRmsNorm,
    pub(super) k_norm: GemmaRmsNorm,
    num_heads: usize,
    head_dim: usize,
    q_gate_grouped: bool,
    pub(super) rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
    pub(super) indexer: Option<QsaIndexer>,
}

enum AttentionInput<'a> {
    Dense(&'a Tensor),
    Quantized(&'a QuantizedActivation),
}

impl FullAttention {
    #[allow(clippy::too_many_arguments)]
    fn load(
        vb: ShardedVarBuilder,
        cfg: &TextConfig,
        mapper: &dyn DeviceMapper,
        layer_idx: usize,
        loading_isq: bool,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        use_paged_attention: bool,
        qsa_cache_layers: QsaCacheLayers,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let vb_sa = mapper.set_device(layer_idx, vb.pp("self_attn"), loading_isq);
        let vb_sa_norms = mapper.set_device(layer_idx, vb.pp("self_attn"), false);
        let paged_attn = if use_paged_attention {
            Some(PagedAttention::new_with_fp8_attention_scales(
                vb_sa_norms.device(),
                load_fp8_attention_scales(&vb_sa_norms)?,
            )?)
        } else {
            None
        };
        let indexer = cfg
            .qsa()
            .map(|qsa| {
                QsaIndexer::load(
                    vb_sa.pp("indexer"),
                    vb_sa_norms.pp("indexer"),
                    cfg,
                    qsa,
                    qsa_cache_layers,
                )
            })
            .transpose()?;
        let mut attn = Self::load_with(vb_sa, vb_sa_norms, cfg, rotary_emb, paged_attn, comm)?;
        attn.indexer = indexer;
        Ok(attn)
    }

    /// `vb_sa` and `vb_sa_norms` are already placed on the layer's device.
    pub(super) fn load_with(
        vb_sa: ShardedVarBuilder,
        vb_sa_norms: ShardedVarBuilder,
        cfg: &TextConfig,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        paged_attn: Option<PagedAttention>,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;

        let kv_shard = inference_quant::compute_kv_shard(num_kv_heads, head_dim, comm)?;
        let q_shard = inference_quant::Shard::Simple {
            dim: 0,
            rank: comm.rank(),
            world_size: comm.world_size(),
        };
        let q_dim = num_heads * head_dim * 2;
        let kv_dim = num_kv_heads * head_dim;
        let q_layout = PackedOutputLayout::rank_local_interleaved_to_grouped(
            num_heads,
            &[head_dim, head_dim],
            comm.world_size(),
        )?;
        let output_layouts = [
            q_layout,
            PackedOutputLayout::identity(kv_dim),
            PackedOutputLayout::identity(kv_dim),
        ];
        let packed = ColumnParallelLayer::new_packed_with_output_layouts(
            cfg.hidden_size,
            &[q_dim, kv_dim, kv_dim],
            &["q_proj", "k_proj", "v_proj"],
            &output_layouts,
            &cfg.quantization_config,
            false,
            comm,
            Some(&[q_shard, kv_shard, kv_shard]),
            vb_sa.clone(),
        )?;
        let (q_proj, k_proj, v_proj, merged_qkv) = match &packed {
            Some(group) => (
                group.constituents[0].clone(),
                group.constituents[1].clone(),
                group.constituents[2].clone(),
                Some(crate::ops::MergedDenseProjection::from_packed(group)),
            ),
            None => (
                ColumnParallelLayer::new(
                    cfg.hidden_size,
                    q_dim,
                    &cfg.quantization_config,
                    false,
                    comm,
                    vb_sa.pp("q_proj"),
                )?,
                ColumnParallelLayer::new_with_shard(
                    cfg.hidden_size,
                    kv_dim,
                    &cfg.quantization_config,
                    false,
                    comm,
                    kv_shard,
                    vb_sa.pp("k_proj"),
                )?,
                ColumnParallelLayer::new_with_shard(
                    cfg.hidden_size,
                    kv_dim,
                    &cfg.quantization_config,
                    false,
                    comm,
                    kv_shard,
                    vb_sa.pp("v_proj"),
                )?,
                None,
            ),
        };
        let o_proj = RowParallelLayer::new(
            num_heads * head_dim,
            cfg.hidden_size,
            &cfg.quantization_config,
            false,
            comm,
            vb_sa.pp("o_proj"),
        )?;

        let q_norm = GemmaRmsNorm::new(head_dim, cfg.rms_norm_eps, vb_sa_norms.pp("q_norm"))?;
        let k_norm = GemmaRmsNorm::new(head_dim, cfg.rms_norm_eps, vb_sa_norms.pp("k_norm"))?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            merged_qkv,
            o_proj,
            q_norm,
            k_norm,
            num_heads: num_heads / comm.world_size(),
            head_dim,
            q_gate_grouped: packed.is_some(),
            rotary_emb,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: inference_quant::compute_n_kv_groups(num_kv_heads, num_heads, comm)?,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
            indexer: None,
        })
    }

    fn input_activation_quantization_scheme_for(
        &self,
        input: &Tensor,
    ) -> Option<ActivationQuantizationScheme> {
        self.merged_qkv
            .as_ref()?
            .activation_quantization_scheme_for(input)
    }

    fn preferred_input_activation_scale_layout_for(
        &self,
        input: &Tensor,
    ) -> Option<ActivationScaleLayout> {
        self.merged_qkv
            .as_ref()?
            .preferred_activation_scale_layout_for(input)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        input: AttentionInput<'_>,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: Option<&mut KvCache>,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
        qsa: Option<QsaLayerInput<'_>>,
    ) -> Result<Tensor> {
        let q_index = match (&self.indexer, qsa, &metadata, &self.paged_attn) {
            (Some(indexer), Some(qsa), Some((_, input_metadata)), Some(paged_attn)) => {
                let AttentionInput::Dense(x) = &input else {
                    inference_tensor::bail!("QSA's indexer reads the dense attention input");
                };
                indexer.prepare(x, cos_sin, qsa, paged_attn, input_metadata)?
            }
            _ => None,
        };
        let (b_sz, seq_len, _) = match input {
            AttentionInput::Dense(x) => x.dims3()?,
            AttentionInput::Quantized(activation) => {
                let [batch, seq_len, width]: [usize; 3] =
                    activation.source_shape().try_into().map_err(|_| {
                        inference_tensor::Error::msg("quantized QKV input must have rank 3")
                    })?;
                (batch, seq_len, width)
            }
        };
        let (q_gate, k, v) = match input {
            AttentionInput::Dense(x) => {
                if let Some(merged_qkv) = &self.merged_qkv {
                    let [q_gate, k, v]: [Tensor; 3] =
                        merged_qkv.forward(x)?.try_into().map_err(|_| {
                            inference_tensor::Error::msg(
                                "packed QKV returned the wrong output count",
                            )
                        })?;
                    (q_gate, k, v)
                } else {
                    crate::ops::qkv_projections(x, &*self.q_proj, &*self.k_proj, &*self.v_proj)?
                }
            }
            AttentionInput::Quantized(activation) => {
                let merged_qkv = self
                    .merged_qkv
                    .as_ref()
                    .expect("quantized QKV input requires a packed projection");
                let [q_gate, k, v]: [Tensor; 3] = merged_qkv
                    .forward_quantized(activation)?
                    .try_into()
                    .map_err(|_| {
                        inference_tensor::Error::msg("packed QKV returned the wrong output count")
                    })?;
                (q_gate, k, v)
            }
        };
        let q_width = self.num_heads * self.head_dim;
        let (q, gate) = if self.q_gate_grouped {
            (
                q_gate.narrow(D::Minus1, 0, q_width)?.unfold(
                    D::Minus1,
                    self.head_dim,
                    self.head_dim,
                )?,
                q_gate.narrow(D::Minus1, q_width, q_width)?,
            )
        } else {
            let q_gate = q_gate.reshape((b_sz, seq_len, self.num_heads, self.head_dim * 2))?;
            let q = q_gate.narrow(D::Minus1, 0, self.head_dim)?;
            let gate = q_gate
                .narrow(D::Minus1, self.head_dim, self.head_dim)?
                .reshape((b_sz, seq_len, q_width))?;
            (q, gate)
        };

        let mut q = q.transpose(1, 2)?;
        let mut k = k
            .unfold(D::Minus1, self.head_dim, self.head_dim)?
            .transpose(1, 2)?;
        let v = v
            .unfold(D::Minus1, self.head_dim, self.head_dim)?
            .transpose(1, 2)?;

        // a CPU layer beside the GPU runs in F32 (the mapper's cast), the table in the model dtype
        let here = |t: &Tensor| -> Result<Tensor> {
            let t = t.to_device(q.device())?;
            if q.dtype() == DType::F32 && t.dtype() != DType::F32 {
                t.to_dtype(DType::F32)
            } else {
                Ok(t)
            }
        };
        let cos_sin = &(here(&cos_sin.0)?, here(&cos_sin.1)?);
        let tokens_first = metadata
            .as_ref()
            .is_some_and(|(_, input_metadata)| input_metadata.is_decode_step());
        (q, k) = self.rotary_emb.forward_qk_norm_layout(
            cos_sin,
            &q,
            &k,
            self.q_norm.weight(),
            self.k_norm.weight(),
            self.q_norm.eps(),
            self.k_norm.eps(),
            tokens_first,
        )?;

        // Standard attention
        let mut y = match &self.paged_attn {
            Some(paged_attn) => match metadata {
                Some(((key_cache, value_cache), input_metadata))
                    if let (Some(q_index), Some(indexer), Some(qsa)) =
                        (&q_index, &self.indexer, qsa) =>
                {
                    let slots = input_metadata
                        .slot_mappings
                        .get(&q.device().location())
                        .ok_or_else(|| {
                            inference_tensor::Error::msg("paged attention has no slot mapping")
                        })?;
                    paged_attn.write_rows(&k, &v, &key_cache, &value_cache, slots)?;
                    let y = indexer.attend(QsaAttention {
                        q_index,
                        query: &q,
                        input: qsa,
                        key_cache: &key_cache,
                        value_cache: &value_cache,
                        paged_attn,
                        input_metadata,
                        sdpa_params: &self.sdpa_params,
                    })?;
                    // without a mask the output is read tokens first, as paged decode leaves it
                    if matches!(attention_mask, AttentionMask::None) {
                        y.transpose(1, 2)?
                    } else {
                        y
                    }
                }
                Some(((key_cache, value_cache), input_metadata))
                    if input_metadata.speculative_tree.is_some() =>
                {
                    let y = paged_attn.attend_tree(crate::paged_attention::TreeAttention {
                        query: &q,
                        key: &k,
                        value: &v,
                        key_cache: &key_cache,
                        value_cache: &value_cache,
                        input_metadata,
                        sdpa_params: &self.sdpa_params,
                    })?;
                    // read tokens first, as paged decode leaves it
                    if matches!(attention_mask, AttentionMask::None) {
                        y.transpose(1, 2)?
                    } else {
                        y
                    }
                }
                Some(((key_cache, value_cache), input_metadata)) => paged_attn.forward(
                    &q,
                    &k,
                    &v,
                    attention_mask,
                    Some(key_cache),
                    Some(value_cache),
                    input_metadata,
                    &self.sdpa_params,
                    Some(flash_params),
                )?,
                None => {
                    if matches!(attention_mask, AttentionMask::None) {
                        inference_tensor::bail!(
                            "paged attention without cache metadata needs a prompt attention mask"
                        );
                    }
                    let input_metadata = PagedAttentionInputMetadata::dummy(q.device())?;
                    paged_attn.forward(
                        &q,
                        &k,
                        &v,
                        attention_mask,
                        None,
                        None,
                        &input_metadata,
                        &self.sdpa_params,
                        Some(flash_params),
                    )?
                }
            },
            None => {
                let kv_cache = kv_cache.ok_or_else(|| {
                    inference_tensor::Error::msg(
                        "full attention without paged cache needs a KV cache",
                    )
                })?;
                let (cache_k, cache_v) = kv_cache.append(&k, &v)?;
                Sdpa.run_attention(
                    &q,
                    &cache_k,
                    &cache_v,
                    attention_mask,
                    Some(flash_params),
                    &self.sdpa_params,
                )?
            }
        };

        y = if !matches!(attention_mask, AttentionMask::None) {
            y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?
        } else {
            y.reshape((b_sz, seq_len, ()))?
        };

        // Apply output gate: y = y * sigmoid(gate)
        if let Some(res) = crate::ops::try_fused_gated_projection(
            &gate,
            &y,
            layers::Activation::Sigmoid,
            &*self.o_proj,
        )? {
            return Ok(res);
        }
        y = crate::ops::mul_and_act(&gate.to_dtype(y.dtype())?, &y, layers::Activation::Sigmoid)?;

        let res = self.o_proj.forward(&y)?;
        Ok(res)
    }
}

// Decoder Layer

pub(super) enum LayerImpl {
    FullAttention(FullAttention),
    LinearAttention(GatedDeltaNet),
}

pub(super) struct DecoderLayer {
    pub(super) layer_impl: LayerImpl,
    pub(super) norms: LayerNorms,
    pub(super) mlp: FeedForward,
    // Qwen3.8-Flash-Next's n-gram embeddings, added to this layer's input
    pub(super) ple: Option<PleLayer>,
}

/// What reads each sublayer's input: the two RMSNorms, or Qwen3.8-Flash-Next's hyper-connections.
pub(super) enum LayerNorms {
    Rms {
        input: GemmaRmsNorm,
        post_attention: GemmaRmsNorm,
    },
    Hyper {
        attention: GatedResidual,
        mlp: GatedResidual,
    },
}

impl LayerNorms {
    /// The norm a previous layer can fuse into its residual add, when there is one.
    fn input_norm(&self) -> Option<&GemmaRmsNorm> {
        match self {
            Self::Rms { input, .. } => Some(input),
            Self::Hyper { .. } => None,
        }
    }
}

/// The model's last read of its residual: the output norm, or the hyper-connection mixer.
pub(super) enum OutputNorm {
    Rms(GemmaRmsNorm),
    Mixer(GatedResidual),
}

impl OutputNorm {
    pub(super) fn residual_tensors(&self, uvb: &UnVarBuilder, rms_name: &str, mixer_name: &str) {
        match self {
            Self::Rms(norm) => uvb.pp(rms_name).add(norm),
            Self::Mixer(mixer) => mixer.residual_tensors(&uvb.pp(mixer_name)),
        }
    }

    fn rms(&self) -> Option<&GemmaRmsNorm> {
        match self {
            Self::Rms(norm) => Some(norm),
            Self::Mixer(_) => None,
        }
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Rms(norm) => norm.forward(x),
            Self::Mixer(mixer) => mixer.collapse(x),
        }
    }
}

struct DecoderLayerOutput {
    // None when the layer already wrote its branch into the residual (a hyper-connection write-back)
    branch: Option<Tensor>,
    residual: Tensor,
    // a hyper-connection write-back left to the next layer's read (its block's read and output): `residual` is the
    // streams before it
    pending: Option<(HyperRead, Tensor)>,
}

struct LayerInputQuantizationPlan {
    scheme: ActivationQuantizationScheme,
    scale_layout: ActivationScaleLayout,
    needs_dense: bool,
}

enum PreparedLayerInput {
    Dense(Tensor),
    Quantized {
        normalized: Option<Tensor>,
        activation: QuantizedActivation,
    },
    // a hyper-connection layer's attention read, made with the previous layer's write-back
    Hyper(HyperRead),
}

impl PreparedLayerInput {
    fn device(&self) -> &Device {
        match self {
            Self::Dense(tensor) => tensor.device(),
            Self::Hyper(read) => read.input.device(),
            Self::Quantized { activation, .. } => activation.quantized().device(),
        }
    }

    fn dense(&self) -> Option<&Tensor> {
        match self {
            Self::Dense(tensor) => Some(tensor),
            Self::Hyper(read) => Some(&read.input),
            Self::Quantized { normalized, .. } => normalized.as_ref(),
        }
    }
}

struct LinearForwardContext<'a> {
    x: &'a Tensor,
    normalized_x: Option<&'a PreparedLayerInput>,
    cache: &'a mut GdnLayerCache,
    batch_kind: RecurrentBatchKind,
    checkpoint_lanes: usize,
    transition_checkpoints: bool,
    packed_layout: Option<&'a PackedGdnLayout>,
    stash_out: Option<&'a mut Option<GdnSpeculativeStash>>,
    tree_parents: Option<&'a Tensor>,
}

impl DecoderLayerOutput {
    fn add(self) -> Result<Tensor> {
        if let Some((read, output)) = &self.pending {
            return read.write_back(&self.residual, output);
        }
        match self.branch {
            Some(branch) => branch + self.residual,
            None => Ok(self.residual),
        }
    }

    fn branch(&self) -> Result<&Tensor> {
        self.branch.as_ref().ok_or_else(|| {
            inference_tensor::Error::msg(
                "a hyper-connection layer's output has no separate branch to norm",
            )
        })
    }

    fn add_and_norm(self, norm: &GemmaRmsNorm) -> Result<(Tensor, Tensor)> {
        norm.forward_add_rms_norm(self.branch()?, &self.residual)
    }

    fn add_and_prepare(
        self,
        norm: &GemmaRmsNorm,
        plan: Option<LayerInputQuantizationPlan>,
    ) -> Result<(Tensor, PreparedLayerInput)> {
        let Some(plan) = plan else {
            let (residual, normalized) = self.add_and_norm(norm)?;
            return Ok((residual, PreparedLayerInput::Dense(normalized)));
        };
        if plan.needs_dense {
            let (fused, normalized) =
                inference_quant::fused_add_rms_norm_quantized_with_normalized(
                    self.branch()?,
                    &self.residual,
                    norm.weight(),
                    norm.eps() as f32,
                    plan.scheme,
                    plan.scale_layout,
                )?;
            let (residual, activation) = fused.into_parts();
            Ok((
                residual,
                PreparedLayerInput::Quantized {
                    normalized: Some(normalized),
                    activation,
                },
            ))
        } else {
            let fused = inference_quant::fused_add_rms_norm_quantized(
                self.branch()?,
                &self.residual,
                norm.weight(),
                norm.eps() as f32,
                plan.scheme,
                plan.scale_layout,
            )?;
            let (residual, activation) = fused.into_parts();
            Ok((
                residual,
                PreparedLayerInput::Quantized {
                    normalized: None,
                    activation,
                },
            ))
        }
    }
}

impl DecoderLayer {
    fn input_quantization_plan(&self, input: &Tensor) -> Option<LayerInputQuantizationPlan> {
        if input.dtype() != DType::BF16 || !input.device().is_cuda() {
            return None;
        }
        let (scheme, scale_layout, needs_dense) = match &self.layer_impl {
            LayerImpl::FullAttention(attention) => (
                attention.input_activation_quantization_scheme_for(input)?,
                attention.preferred_input_activation_scale_layout_for(input)?,
                false,
            ),
            LayerImpl::LinearAttention(gdn) => (
                gdn.input_activation_quantization_scheme_for(input)?,
                gdn.preferred_input_activation_scale_layout_for(input)?,
                true,
            ),
        };
        matches!(scale_layout, ActivationScaleLayout::GroupMajor { .. }).then_some(
            LayerInputQuantizationPlan {
                scheme,
                scale_layout,
                needs_dense,
            },
        )
    }

    /// A full-attention block; `vb_quant` places quantizable projections (ISQ-aware) and `vb_plain`
    /// places norms, both already on the layer's device.
    pub(super) fn load_full_attention(
        vb_quant: ShardedVarBuilder,
        vb_plain: ShardedVarBuilder,
        cfg: &TextConfig,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        paged_attn: Option<PagedAttention>,
        mlp: FeedForward,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let attn = FullAttention::load_with(
            vb_quant.pp("self_attn"),
            vb_plain.pp("self_attn"),
            cfg,
            rotary_emb,
            paged_attn,
            comm,
        )?;
        let input_layernorm = GemmaRmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb_plain.pp("input_layernorm"),
        )?;
        let post_attention_layernorm = GemmaRmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb_plain.pp("post_attention_layernorm"),
        )?;
        Ok(Self {
            layer_impl: LayerImpl::FullAttention(attn),
            norms: LayerNorms::Rms {
                input: input_layernorm,
                post_attention: post_attention_layernorm,
            },
            mlp,
            ple: None,
        })
    }

    /// A Flash-Next MTP block: QSA attention (its indexer keys in paged layers `qsa_cache_layers`) and the MoE, each
    /// read and written through its hyper-connection; the `vb`s are the block's prefix on the head's device.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_hyper_qsa(
        vb_quant: ShardedVarBuilder,
        vb_plain: ShardedVarBuilder,
        cfg: &TextConfig,
        hc: HyperConnections,
        qsa: QsaConfig,
        qsa_cache_layers: QsaCacheLayers,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        paged_attn: Option<PagedAttention>,
        mlp: FeedForward,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let mut attn = FullAttention::load_with(
            vb_quant.pp("self_attn"),
            vb_plain.pp("self_attn"),
            cfg,
            rotary_emb,
            paged_attn,
            comm,
        )?;
        attn.indexer = Some(QsaIndexer::load(
            vb_quant.pp("self_attn").pp("indexer"),
            vb_plain.pp("self_attn").pp("indexer"),
            cfg,
            qsa,
            qsa_cache_layers,
        )?);
        let load =
            |name: &str| GatedResidual::load(cfg, hc, vb_quant.pp(name), vb_plain.pp(name), true);
        Ok(Self {
            layer_impl: LayerImpl::FullAttention(attn),
            norms: LayerNorms::Hyper {
                attention: load("attn_hyper_connection")?,
                mlp: load("mlp_hyper_connection")?,
            },
            mlp,
            ple: None,
        })
    }

    /// Attention then the feed-forward over `x`, with QSA's selection where `qsa` is given.
    pub(super) fn forward_attention_qsa(
        &self,
        x: &Tensor,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
        qsa: Option<QsaLayerInput<'_>>,
    ) -> Result<Tensor> {
        self.forward_attention_output(
            x,
            None,
            attention_mask,
            cos_sin,
            None,
            metadata,
            flash_params,
            qsa,
        )?
        .add()
    }

    /// The QSA indexer's paged layers, on a QSA full-attention layer.
    pub(super) fn qsa_cache_layers(&self) -> Option<QsaCacheLayers> {
        match &self.layer_impl {
            LayerImpl::FullAttention(attn) => attn.indexer.as_ref().map(QsaIndexer::cache_layers),
            LayerImpl::LinearAttention(_) => None,
        }
    }

    pub(super) fn rotary_emb(&self) -> Option<&Arc<Qwen3VLRotaryEmbedding>> {
        match &self.layer_impl {
            LayerImpl::FullAttention(attn) => Some(&attn.rotary_emb),
            LayerImpl::LinearAttention(_) => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_attention_output(
        &self,
        x: &Tensor,
        normalized_x: Option<&PreparedLayerInput>,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: Option<&mut KvCache>,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
        qsa: Option<QsaLayerInput<'_>>,
    ) -> Result<DecoderLayerOutput> {
        let attn = match &self.layer_impl {
            LayerImpl::FullAttention(attn) => attn,
            _ => inference_tensor::bail!("Expected full attention layer"),
        };
        let residual = x;
        let normalized_storage;
        let (input, hyper) = match (&self.norms, normalized_x) {
            (_, Some(PreparedLayerInput::Hyper(read))) => {
                normalized_storage = read.input.clone();
                (
                    AttentionInput::Dense(&normalized_storage),
                    Some(read.clone()),
                )
            }
            (_, Some(PreparedLayerInput::Dense(normalized))) => {
                (AttentionInput::Dense(normalized), None)
            }
            (_, Some(PreparedLayerInput::Quantized { activation, .. })) => {
                (AttentionInput::Quantized(activation), None)
            }
            (LayerNorms::Rms { input, .. }, None) => {
                normalized_storage = input.forward(x)?;
                (AttentionInput::Dense(&normalized_storage), None)
            }
            (LayerNorms::Hyper { attention, .. }, None) => {
                let read = attention.read(x)?;
                normalized_storage = read.input.clone();
                (AttentionInput::Dense(&normalized_storage), Some(read))
            }
        };
        let attn_out = attn.forward(
            input,
            attention_mask,
            cos_sin,
            kv_cache,
            metadata,
            flash_params,
            qsa,
        )?;
        self.finish_with_mlp(&attn_out, residual, hyper)
    }

    /// Adds the mixer's output to the residual and runs the feed-forward on the result.
    fn finish_with_mlp(
        &self,
        mixer_out: &Tensor,
        residual: &Tensor,
        hyper: Option<HyperRead>,
    ) -> Result<DecoderLayerOutput> {
        match (&self.norms, hyper) {
            (LayerNorms::Rms { post_attention, .. }, None) => {
                let (x, ffn_out) =
                    self.mlp
                        .forward_with_add_rms_norm(mixer_out, residual, post_attention)?;
                Ok(DecoderLayerOutput {
                    branch: Some(ffn_out),
                    residual: x,
                    pending: None,
                })
            }
            (LayerNorms::Hyper { mlp, .. }, Some(read)) => {
                let (x, read) = mlp.read_written(&read, read.streams_in(), mixer_out)?;
                let ffn_out = self.mlp.forward(&read.input)?;
                if super::hyper::defers_write_back(&x) {
                    return Ok(DecoderLayerOutput {
                        branch: None,
                        residual: x,
                        pending: Some((read, ffn_out)),
                    });
                }
                Ok(DecoderLayerOutput {
                    branch: None,
                    residual: read.write_back(&x, &ffn_out)?,
                    pending: None,
                })
            }
            _ => inference_tensor::bail!(
                "a hyper-connection layer's input is read by the layer itself, not prepared"
            ),
        }
    }

    fn forward_linear_with_stash(
        &self,
        context: LinearForwardContext<'_>,
    ) -> Result<DecoderLayerOutput> {
        let LinearForwardContext {
            x,
            normalized_x,
            cache,
            batch_kind,
            checkpoint_lanes,
            transition_checkpoints,
            packed_layout,
            stash_out,
            tree_parents,
        } = context;
        let gdn = match &self.layer_impl {
            LayerImpl::LinearAttention(gdn) => gdn,
            _ => inference_tensor::bail!("Expected linear attention layer"),
        };
        let residual = x;
        let normalized_storage;
        let mut hyper = None;
        let (normalized_x, quantized_x) = match (&self.norms, normalized_x) {
            (_, Some(PreparedLayerInput::Hyper(read))) => {
                normalized_storage = read.input.clone();
                hyper = Some(read.clone());
                (&normalized_storage, None)
            }
            (_, Some(PreparedLayerInput::Dense(normalized))) => (normalized, None),
            (
                _,
                Some(PreparedLayerInput::Quantized {
                    normalized,
                    activation,
                }),
            ) => (
                normalized
                    .as_ref()
                    .expect("quantized GDN input requires dense normalized values"),
                Some(activation),
            ),
            (LayerNorms::Rms { input, .. }, None) => {
                normalized_storage = input.forward(x)?;
                (&normalized_storage, None)
            }
            (LayerNorms::Hyper { attention, .. }, None) => {
                let read = attention.read(x)?;
                normalized_storage = read.input.clone();
                hyper = Some(read);
                (&normalized_storage, None)
            }
        };
        let gdn_out = if let Some(layout) = packed_layout {
            forward_packed_gdn(gdn, normalized_x, cache, batch_kind, layout)?
        } else if let Some(quantized_x) = quantized_x {
            gdn.forward_quantized_with_context(
                normalized_x,
                quantized_x,
                cache,
                GdnForwardContext {
                    batch_kind,
                    checkpoint_lanes,
                    transition_checkpoints,
                    stash_out,
                    tree_parents,
                },
            )?
            .expect("prepared quantized GDN input must match its projection")
        } else {
            gdn.forward_with_context(
                normalized_x,
                cache,
                GdnForwardContext {
                    batch_kind,
                    checkpoint_lanes,
                    transition_checkpoints,
                    stash_out,
                    tree_parents,
                },
            )?
        };
        self.finish_with_mlp(&gdn_out, residual, hyper)
    }
}

// Text Model

#[derive(Clone, Copy)]
enum TextWeightPrefix {
    LanguageModelModel,
    ModelLanguageModel,
    Model,
}

/// Target activations captured for the MTP proposer: hidden states after the final norm (with hyper-connections
/// the streams before the mixer) and their text RoPE or MRoPE position ids, `[b, rows, hidden]` / `[b, rows]` or
/// `[3, b, rows]`.
#[derive(Clone)]
pub(super) struct SpecCapture {
    pub(super) hidden: Tensor,
    pub(super) positions: Tensor,
    // Hidden states after each DFlash tap layer, row-aligned with `hidden`; empty unless attached
    pub(super) taps: Vec<Tensor>,
}

/// Each PLE layer's decode rows `[ple layers, batch * heads, head_dim]` on a Vulkan device, per batch size; `armed`
/// while a step's forward reads them.
#[derive(Default)]
struct StagedPle {
    buffers: std::collections::HashMap<usize, Tensor>,
    armed: Option<Tensor>,
}

/// Per-GDN-layer inputs and pre-forward states of the last multi-token decode, so a rejected tail
/// can be undone by replaying only the accepted prefix.
#[derive(Clone)]
struct PleStash {
    indices: Tensor,
    history: Tensor,
}

#[derive(Clone)]
pub(super) struct GdnReplayStash {
    pub(super) slots: Vec<u32>,
    pub(super) layers: Vec<GdnLayerStash>,
}

#[derive(Clone)]
pub(super) struct GdnLayerStash {
    pub(super) layer_idx: usize,
    pub(super) state_layout: crate::kv_cache::RecurrentStateLayout,
    pub(super) rollback: GdnLayerRollback,
}

#[derive(Clone)]
pub(super) enum GdnLayerRollback {
    Replay {
        projected: GdnForwardStash,
        conv_state: Tensor,
        recurrent_state: Tensor,
    },
    Transition(GdnTransitionStash),
}

/// A tree commit's cache and transition moves, held until the drafter has launched.
pub(super) struct TreeMoves {
    step: Arc<inference_nn::speculative::SpeculativeTreeStep>,
    // each verify row's source row, flat over the batch, `[batch * rows]` u32
    flat: Tensor,
    moved: Vec<(usize, Vec<usize>)>,
    slots: Vec<u32>,
}

/// `t` with its `[batch, rows]` dims at `batch_dim` gathered from the rows `flat` names.
fn gather_tree_rows(t: &Tensor, batch_dim: usize, flat: &Tensor) -> Result<Tensor> {
    let dims = t.dims().to_vec();
    let mut merged = dims[..batch_dim].to_vec();
    merged.push(dims[batch_dim] * dims[batch_dim + 1]);
    merged.extend_from_slice(&dims[batch_dim + 2..]);
    t.contiguous()?
        .reshape(merged)?
        .index_select(&flat.to_device(t.device())?, batch_dim)?
        .reshape(dims)
}

struct GdnPendingApplyGroup {
    device: Device,
    config: GdnTransitionCommitConfig,
    layers: Vec<usize>,
}

#[derive(Debug, PartialEq, Eq)]
struct GdnReplayBatch {
    keep_rows: usize,
    batch_indices: Vec<u32>,
    slots: Vec<u32>,
}

struct GdnReplayIndices {
    batch_indices: Tensor,
    slots: Tensor,
}

struct GdnCommitIndices {
    keep_rows: Tensor,
    slots: Tensor,
}

fn index_select_replay_rows(source: &Tensor, indices: &Tensor) -> Result<Tensor> {
    if source.is_contiguous() {
        source.index_select(indices, 0)
    } else {
        source.contiguous()?.index_select(indices, 0)
    }
}

fn recurrent_checkpoint_devices_supported(devices: &[Device]) -> bool {
    cfg!(feature = "cuda") && !devices.is_empty() && devices.iter().all(Device::is_cuda)
}

fn should_stash_gdn_replay(
    native_speculative_commit: bool,
    store_spec_hidden: bool,
    query_len: usize,
    batch_kind: Option<RecurrentBatchKind>,
    continuation_without_cache: bool,
) -> bool {
    !native_speculative_commit
        && store_spec_hidden
        && query_len > 1
        && batch_kind == Some(RecurrentBatchKind::SpeculativeDecode)
        && continuation_without_cache
}

fn narrow_spec_graph_tensor(
    tensor: &Tensor,
    batch_dim: usize,
    captured_batch: usize,
    real_batch: usize,
    name: &str,
) -> Result<Tensor> {
    let tensor_batch = tensor.dim(batch_dim)?;
    if tensor_batch != captured_batch {
        inference_tensor::bail!(
            "speculative graph {name} has batch {tensor_batch}, expected {captured_batch}"
        );
    }
    if real_batch == captured_batch {
        Ok(tensor.clone())
    } else {
        tensor.narrow(batch_dim, 0, real_batch)
    }
}

fn narrow_spec_capture(capture: &mut SpecCapture, real_batch: usize) -> Result<()> {
    let captured_batch = capture.hidden.dim(0)?;
    if real_batch > captured_batch {
        inference_tensor::bail!(
            "speculative graph batch {real_batch} exceeds captured batch {captured_batch}"
        );
    }
    capture.hidden = narrow_spec_graph_tensor(
        &capture.hidden,
        0,
        captured_batch,
        real_batch,
        "hidden state",
    )?;
    let position_batch_dim = match capture.positions.rank() {
        2 => 0,
        3 => 1,
        rank => inference_tensor::bail!("unexpected speculative position rank {rank}"),
    };
    capture.positions = narrow_spec_graph_tensor(
        &capture.positions,
        position_batch_dim,
        captured_batch,
        real_batch,
        "positions",
    )?;
    for tap in &mut capture.taps {
        *tap = narrow_spec_graph_tensor(tap, 0, captured_batch, real_batch, "tap")?;
    }
    Ok(())
}

fn narrow_gdn_replay_stash(stash: &mut GdnReplayStash, real_batch: usize) -> Result<()> {
    let captured_batch = stash.slots.len();
    if real_batch > captured_batch {
        inference_tensor::bail!(
            "GDN replay batch {real_batch} exceeds captured batch {captured_batch}"
        );
    }
    for layer in &mut stash.layers {
        match &mut layer.rollback {
            GdnLayerRollback::Replay {
                projected,
                conv_state,
                recurrent_state,
            } => {
                projected.mixed_qkv = narrow_spec_graph_tensor(
                    &projected.mixed_qkv,
                    0,
                    captured_batch,
                    real_batch,
                    "mixed_qkv",
                )?;
                projected.convolved_qkv = narrow_spec_graph_tensor(
                    &projected.convolved_qkv,
                    0,
                    captured_batch,
                    real_batch,
                    "convolved_qkv",
                )?;
                projected.b =
                    narrow_spec_graph_tensor(&projected.b, 0, captured_batch, real_batch, "b")?;
                projected.a =
                    narrow_spec_graph_tensor(&projected.a, 0, captured_batch, real_batch, "a")?;
                *conv_state = narrow_spec_graph_tensor(
                    conv_state,
                    0,
                    captured_batch,
                    real_batch,
                    "conv_state",
                )?;
                *recurrent_state = narrow_spec_graph_tensor(
                    recurrent_state,
                    0,
                    captured_batch,
                    real_batch,
                    "recurrent_state",
                )?;
            }
            GdnLayerRollback::Transition(_) => {}
        }
    }
    stash.slots.truncate(real_batch);
    Ok(())
}

fn group_gdn_replay_batches(rows: &[(usize, usize)], slots: &[u32]) -> Result<Vec<GdnReplayBatch>> {
    let mut grouped = BTreeMap::<usize, Vec<(u32, u32)>>::new();
    for &(batch_idx, keep_rows) in rows {
        let tensor_idx = u32::try_from(batch_idx).map_err(|_| {
            inference_tensor::Error::msg(format!("GDN replay batch row {batch_idx} exceeds u32"))
        })?;
        let slot = *slots.get(batch_idx).ok_or_else(|| {
            inference_tensor::Error::msg(format!("GDN replay stash has no batch row {batch_idx}"))
        })?;
        grouped
            .entry(keep_rows)
            .or_default()
            .push((tensor_idx, slot));
    }
    Ok(grouped
        .into_iter()
        .map(|(keep_rows, rows)| GdnReplayBatch {
            keep_rows,
            batch_indices: rows.iter().map(|(batch_idx, _)| *batch_idx).collect(),
            slots: rows.into_iter().map(|(_, slot)| slot).collect(),
        })
        .collect())
}

fn refresh_gdn_stash_slots(stash: &mut GdnReplayStash, slots: &[u32]) -> Result<()> {
    let batch_size = stash.slots.len();
    if slots.len() < batch_size {
        inference_tensor::bail!(
            "GDN graph state has {batch_size} rows, but the live slot table has {}",
            slots.len()
        );
    }
    stash.slots.clear();
    stash.slots.extend_from_slice(&slots[..batch_size]);
    Ok(())
}

fn terminal_gdn_transition_slots(
    rows: &[crate::speculative::SpeculativeCommitRow],
    slots: &[u32],
) -> Result<Vec<u32>> {
    rows.iter()
        .filter(|row| row.terminal)
        .map(|row| {
            slots.get(row.batch_idx).copied().ok_or_else(|| {
                inference_tensor::Error::msg(format!(
                    "GDN transition stash has no terminal batch row {}",
                    row.batch_idx
                ))
            })
        })
        .collect()
}

fn gdn_transition_keep_rows(
    rows: &[crate::speculative::SpeculativeCommitRow],
    batch_size: usize,
    max_rows: usize,
) -> Result<Vec<u32>> {
    if rows.len() != batch_size {
        inference_tensor::bail!(
            "GDN transition commit has {} rows for a {batch_size}-row stash",
            rows.len()
        );
    }
    let mut keep_rows = vec![None; batch_size];
    for row in rows {
        if row.keep_rows == 0 || row.keep_rows > max_rows {
            inference_tensor::bail!(
                "GDN transition commit row {} keeps {}, expected 1..={max_rows}",
                row.batch_idx,
                row.keep_rows
            );
        }
        let destination = keep_rows.get_mut(row.batch_idx).ok_or_else(|| {
            inference_tensor::Error::msg(format!(
                "GDN transition stash has no batch row {}",
                row.batch_idx
            ))
        })?;
        if destination.is_some() {
            inference_tensor::bail!(
                "GDN transition commit contains batch row {} more than once",
                row.batch_idx
            );
        }
        *destination = Some(u32::try_from(row.keep_rows).map_err(|_| {
            inference_tensor::Error::msg(format!(
                "GDN transition row count {} exceeds u32",
                row.keep_rows
            ))
        })?);
    }
    keep_rows
        .into_iter()
        .enumerate()
        .map(|(batch_idx, rows)| {
            rows.ok_or_else(|| {
                inference_tensor::Error::msg(format!(
                    "GDN transition commit is missing batch row {batch_idx}"
                ))
            })
        })
        .collect()
}

/// Snapshot of the proposer-facing outputs of one target forward (see `SpeculativeGraphState`).
#[derive(Clone)]
pub(super) struct SpecGraphState {
    spec_capture: Option<SpecCapture>,
    full_capture: Option<SpecCapture>,
    gdn_stash: Option<GdnReplayStash>,
    // PLE's conv history a verify commits from; its indices are the graph's slot buffer, which a replay refreshes
    ple_stash: Option<PleStash>,
    // a tree verify's step, whose recorded K/V rows are the graph's own buffers
    tree_step: Option<Arc<inference_nn::speculative::SpeculativeTreeStep>>,
}

impl crate::speculative::SpeculativeGraphState for SpecGraphState {
    fn tensors(&self) -> Vec<Tensor> {
        let mut out = Vec::new();
        for capture in [&self.spec_capture, &self.full_capture]
            .into_iter()
            .flatten()
        {
            out.push(capture.hidden.clone());
            out.push(capture.positions.clone());
            out.extend(capture.taps.iter().cloned());
        }
        if let Some(stash) = &self.gdn_stash {
            for layer in &stash.layers {
                match &layer.rollback {
                    GdnLayerRollback::Replay {
                        projected,
                        conv_state,
                        recurrent_state,
                    } => {
                        out.push(projected.mixed_qkv.clone());
                        out.push(projected.convolved_qkv.clone());
                        out.push(projected.b.clone());
                        out.push(projected.a.clone());
                        out.push(conv_state.clone());
                        out.push(recurrent_state.clone());
                    }
                    GdnLayerRollback::Transition(_) => {}
                }
            }
        }
        if let Some(stash) = &self.ple_stash {
            out.push(stash.history.clone());
        }
        out
    }

    fn with_tensors(
        &self,
        tensors: Vec<Tensor>,
    ) -> Result<Box<dyn crate::speculative::SpeculativeGraphState>> {
        let mut tensors = tensors.into_iter();
        let mut next = || {
            tensors.next().ok_or_else(|| {
                inference_tensor::Error::msg("speculative graph state tensor list is short")
            })
        };
        let mut state = self.clone();
        for capture in [&mut state.spec_capture, &mut state.full_capture]
            .into_iter()
            .flatten()
        {
            capture.hidden = next()?;
            capture.positions = next()?;
            for tap in capture.taps.iter_mut() {
                *tap = next()?;
            }
        }
        if let Some(stash) = state.gdn_stash.as_mut() {
            for layer in stash.layers.iter_mut() {
                match &mut layer.rollback {
                    GdnLayerRollback::Replay {
                        projected,
                        conv_state,
                        recurrent_state,
                    } => {
                        projected.mixed_qkv = next()?;
                        projected.convolved_qkv = next()?;
                        projected.b = next()?;
                        projected.a = next()?;
                        *conv_state = next()?;
                        *recurrent_state = next()?;
                    }
                    GdnLayerRollback::Transition(_) => {}
                }
            }
        }
        if let Some(stash) = state.ple_stash.as_mut() {
            stash.history = next()?;
        }
        Ok(Box::new(state))
    }

    fn for_real_batch(
        &self,
        real_batch: usize,
    ) -> Result<Box<dyn crate::speculative::SpeculativeGraphState>> {
        let mut state = self.clone();
        for capture in [&mut state.spec_capture, &mut state.full_capture]
            .into_iter()
            .flatten()
        {
            narrow_spec_capture(capture, real_batch)?;
        }
        if let Some(stash) = state.gdn_stash.as_mut() {
            narrow_gdn_replay_stash(stash, real_batch)?;
        }
        if let Some(stash) = state.ple_stash.as_mut() {
            let captured_batch = stash.history.dim(0)?;
            stash.history = narrow_spec_graph_tensor(
                &stash.history,
                0,
                captured_batch,
                real_batch,
                "PLE history",
            )?;
            stash.indices = narrow_spec_graph_tensor(
                &stash.indices,
                0,
                captured_batch,
                real_batch,
                "PLE indices",
            )?;
        }
        Ok(Box::new(state))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub struct Qwen3_5TextModel {
    embed_tokens: Arc<dyn QuantMethod>,
    pub(super) norm: OutputNorm,
    // the residual's hyper-connection streams, 1 without them
    hyper_streams: usize,
    // the full-attention layers read a prompt bidirectionally (decision checkpoints)
    bidirectional_prompt: bool,
    layers: Vec<DecoderLayer>,
    pub(super) layer_types: Vec<LayerType>,
    pub(super) mapper: Box<dyn DeviceMapper + Send + Sync>,
    lm_head: Arc<dyn QuantMethod>,
    // `lm_head` is a class head, which ISQ leaves as it is
    class_head: bool,
    pub(super) vocab_size: usize,
    pub(super) cache: EitherCache,
    pub(super) cfg: ModelConfigMetadata,
    pub(super) device: Device,
    pub(super) dtype: DType,
    pub(super) max_seq_len: usize,
    // QSA's sparse selection, where it runs (paged attention); past its budget the context is capped without
    qsa: Option<QsaConfig>,
    // the indexer's auxiliary paged layers, declared whenever the model has QSA
    qsa_layers: Option<AuxiliaryPagedLayers>,
    weight_prefix: TextWeightPrefix,
    pub(super) mtp: Option<Qwen3_5MtpHead>,
    store_spec_hidden: AtomicBool,
    // Rows the logits were reduced to (decode: all rows, prompt: the last one)
    last_spec_capture: Mutex<Option<SpecCapture>>,
    // Every row of the last forward, so a proposer can catch up over a prompt chunk
    last_full_capture: Mutex<Option<SpecCapture>>,
    gdn_replay_stash: Mutex<Option<GdnReplayStash>>,
    // the last tree verify step, whose rows a commit moves onto the accepted path
    pub(super) last_tree_step:
        Mutex<Option<std::sync::Arc<inference_nn::speculative::SpeculativeTreeStep>>>,
    // a tree commit's moves that wait for the drafter's launch
    deferred_tree_moves: Mutex<Option<TreeMoves>>,
    // PLE's conv history over the last multi-token decode, which a speculative commit narrows to the kept rows
    ple_stash: Mutex<Option<PleStash>>,
    // a Vulkan decode step's n-gram rows for every PLE layer, gathered before the step into a buffer a batch size
    ple_staged: Mutex<StagedPle>,
    // the gather thread a gated decode step's rows come from, started by the first gated step
    ple_gather: Mutex<Option<Arc<super::ple::DecodeGather>>>,
    // Target layers whose outputs a DFlash drafter consumes; empty when none is attached
    dflash_tap_layers: Mutex<Vec<usize>>,
    dflash_hyper_tap: Mutex<HyperTap>,
    pub(super) yarn_rope_config: Option<YarnRopeConfig>,
    // Draft tokens per speculative step; 0 while no proposer is attached
    pub(super) mtp_n_predict: std::sync::atomic::AtomicUsize,
    // With an autotuned depth, each step drafts one of the candidates up to mtp_n_predict; the primary depth is
    // the one graphed at every batch size
    pub(super) mtp_auto_depth: AtomicBool,
    pub(super) mtp_primary_depth: std::sync::atomic::AtomicUsize,
    // Draft-only lm_head at the base ISQ type; the target verifies with the promoted head
    pub(super) draft_lm_head: Mutex<Option<Arc<dyn QuantMethod>>>,
    joint_head: Option<super::joint_head::JointHead>,
    // External DFlash block-diffusion drafter, replacing the built-in MTP head when attached
    pub(super) dflash: Mutex<Option<Arc<inference_drafters::host::ExternalDrafter>>>,
    pub(super) eagle3: Mutex<Option<Arc<crate::decoder::Eagle3Drafter>>>,
    pub(super) pending_prompt_tails:
        Mutex<std::collections::HashMap<usize, super::speculative::PendingPromptTail>>,
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    pub(super) mtp_graphs: crate::speculative::mtp_graph::MtpGraphs,
    // a plain stack's layers one at a time on any device, for a converter streaming the model
    rebuild: Option<LayerRebuild>,
}

// the MRoPE embedding on `device` (rot_dim wide, not head_dim)
fn rotary_on(
    cfg: &TextConfig,
    yarn: Option<&YarnRopeConfig>,
    device: &Device,
) -> Result<Qwen3VLRotaryEmbedding> {
    match yarn {
        Some(yarn) => Qwen3VLRotaryEmbedding::new_yarn(yarn, device, cfg.mrope_section()),
        None => Qwen3VLRotaryEmbedding::new(
            cfg.rope_theta() as f32,
            cfg.rot_dim(),
            device,
            cfg.mrope_section(),
        ),
    }
}

// what rebuilds one layer of the stack on any device, for a converter streaming it
pub(super) struct LayerRebuild {
    cfg: TextConfig,
    ple: Option<(super::config::PleConfig, PleHash)>,
    // the stack's root, for the final norm rebuilt beside the streamed states (a host load keeps its own on the host)
    vb_m: ShardedVarBuilder,
    device_norm: Mutex<Option<(inference_tensor::DeviceLocation, Arc<OutputNorm>)>>,
    vb_l: ShardedVarBuilder,
    // the embedding's path, the head's when untied, and the embedding's dtype, for a converter building them from
    // another checkpoint
    embed_prefix: String,
    head_prefix: Option<String>,
    dtype: DType,
    layer_types: Vec<LayerType>,
    mtp: bool,
    yarn: Option<YarnRopeConfig>,
}

impl LayerRebuild {
    // the final norm on `device`, built there once
    fn norm_on(&self, device: &Device) -> Result<Arc<OutputNorm>> {
        let mut cached = self.device_norm.lock().expect("device norm poisoned");
        if let Some((location, norm)) = cached.as_ref()
            && *location == device.location()
        {
            return Ok(norm.clone());
        }
        let vb = self.vb_m.clone().set_device(device.clone());
        let norm = Arc::new(match self.cfg.hyper_connections() {
            Some(hc) => {
                let vb = vb.pp("hyper_connection_mixer");
                OutputNorm::Mixer(GatedResidual::load(&self.cfg, hc, vb.clone(), vb, false)?)
            }
            None => OutputNorm::Rms(GemmaRmsNorm::new(
                self.cfg.hidden_size,
                self.cfg.rms_norm_eps,
                vb.pp("norm"),
            )?),
        });
        *cached = Some((device.location(), norm.clone()));
        Ok(norm)
    }

    // layer `layer_idx` on `device` from `vb_l` (the stack's own, or another checkpoint's under the same path), with
    // the modules it added to its tracker taken back out of it
    fn layer(
        &self,
        layer_idx: usize,
        device: &Device,
        vb_l: &ShardedVarBuilder,
    ) -> Result<StreamedQwenLayer> {
        let mapper = crate::device_map::DummyDeviceMapper::new(device.clone());
        let vb_l = vb_l.clone().set_device(device.clone());
        let ropes = HashMap::from([(
            device.location(),
            Arc::new(rotary_on(&self.cfg, self.yarn.as_ref(), device)?),
        )]);
        let before = vb_l.tracker().get().len();
        let layer = LayerBuild {
            cfg: &self.cfg,
            vb_l: &vb_l,
            mapper: &mapper,
            real_device: device,
            loading_isq: false,
            ropes: &ropes,
            layer_types: &self.layer_types,
            // paged attention runs a lone prompt from its mask, where the plain path needs a KV cache
            paged: true,
            mtp: self.mtp,
            ple: self.ple.as_ref(),
        }
        .layer(layer_idx)?;
        let modules = vb_l.tracker().get().split_off(before);
        Ok(StreamedQwenLayer {
            layer,
            cfg: self.cfg.clone(),
            modules,
        })
    }
}

struct StreamedQwenLayer {
    layer: DecoderLayer,
    cfg: TextConfig,
    modules: Vec<inference_quant::TrackedModule>,
}

impl crate::model::StreamedLayer for StreamedQwenLayer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        if self.layer.ple.is_some() {
            inference_tensor::bail!("a PLE layer streams with its token ids");
        }
        self.forward_body(xs)
    }

    fn forward_tokens(&self, xs: &Tensor, tokens: &[&[u32]]) -> Result<Tensor> {
        let Some(ple) = &self.layer.ple else {
            return self.forward_body(xs);
        };
        let window = crate::model::TokenWindow {
            rows: tokens
                .iter()
                .map(|ids| crate::model::TokenWindowRow {
                    tokens: ids.to_vec(),
                    preceding: 0,
                })
                .collect(),
        };
        self.forward_body(&(xs + ple.forward_alone(xs, &window)?)?)
    }

    fn modules(&self) -> &[inference_quant::TrackedModule] {
        &self.modules
    }
}

impl StreamedQwenLayer {
    fn forward_body(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch, tokens) = (xs.dim(0)?, xs.dim(1)?);
        let _span = inference_tensor::profile::span(
            match &self.layer.layer_impl {
                LayerImpl::FullAttention(_) => "layer.attention",
                LayerImpl::LinearAttention(_) => "layer.gdn",
            },
            Some(xs.device()),
        );
        match &self.layer.layer_impl {
            LayerImpl::FullAttention(attn) => {
                let positions = Tensor::arange(0u32, tokens as u32, xs.device())?
                    .reshape((1, tokens))?
                    .repeat((batch, 1))?;
                let cos_sin = attn
                    .rotary_emb
                    .compute_text_cos_sin(&positions, xs.dtype())?;
                let ids = Tensor::zeros((batch, tokens), DType::U32, xs.device())?;
                let mask = CausalMasker.make_causal_mask(
                    &ids,
                    &crate::layers::masker::NotACache,
                    xs.dtype(),
                    &CausalMaskConfig::default(),
                )?;
                let flash = FlashParams::empty(true);
                self.layer
                    .forward_attention_output(xs, None, &mask, &cos_sin, None, None, &flash, None)?
                    .add()
            }
            LayerImpl::LinearAttention(_) => {
                let mut cache = GdnLayerCache::with_batch(
                    &self.cfg as &dyn GdnConfig,
                    xs.dim(0)?,
                    xs.dtype(),
                    xs.device(),
                )?;
                self.layer
                    .forward_linear_with_stash(LinearForwardContext {
                        x: xs,
                        normalized_x: None,
                        cache: &mut cache,
                        batch_kind: RecurrentBatchKind::Prefill,
                        checkpoint_lanes: 1,
                        transition_checkpoints: false,
                        packed_layout: None,
                        stash_out: None,
                        tree_parents: None,
                    })?
                    .add()
            }
        }
    }
}

impl crate::model::LayerStream for Qwen3_5TextModel {
    fn num_layers(&self) -> usize {
        self.layer_types.len()
    }

    fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens(ids)?.repeat((1, 1, self.hyper_streams))
    }

    fn build_layer(
        &self,
        layer: usize,
        device: &Device,
    ) -> Result<Box<dyn crate::model::StreamedLayer>> {
        let Some(rebuild) = &self.rebuild else {
            inference_tensor::bail!("this Qwen3.5 stack does not rebuild its layers");
        };
        Ok(Box::new(rebuild.layer(layer, device, &rebuild.vb_l)?))
    }

    fn build_layer_from(
        &self,
        layer: usize,
        device: &Device,
        weights: &ShardedVarBuilder,
    ) -> Result<Box<dyn crate::model::StreamedLayer>> {
        let Some(rebuild) = &self.rebuild else {
            inference_tensor::bail!("this Qwen3.5 stack does not rebuild its layers");
        };
        Ok(Box::new(rebuild.layer(
            layer,
            device,
            &weights.pp(rebuild.vb_l.prefix()),
        )?))
    }

    fn embed_from(&self, ids: &[Tensor], weights: &ShardedVarBuilder) -> Result<Vec<Tensor>> {
        let Some(rebuild) = &self.rebuild else {
            inference_tensor::bail!("this Qwen3.5 stack does not rebuild its layers");
        };
        let cfg = &rebuild.cfg;
        let embedding = layers::embedding_with_legacy_tied_uqff(
            cfg.vocab_size,
            cfg.hidden_size,
            weights.pp(&rebuild.embed_prefix),
            None,
            &cfg.quantization_config,
        )?;
        let streams = cfg.hyper_connections().map_or(1, |hc| hc.streams);
        ids.iter()
            .map(|ids| {
                embedding
                    .embedding_forward(ids, rebuild.dtype)?
                    .repeat((1, 1, streams))
            })
            .collect()
    }

    fn head_from(
        &self,
        device: &Device,
        weights: &ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let Some(rebuild) = &self.rebuild else {
            inference_tensor::bail!("this Qwen3.5 stack does not rebuild its layers");
        };
        let cfg = &rebuild.cfg;
        if cfg.decision_head_size.is_some() {
            inference_tensor::bail!("a decision head is not rebuilt from other weights");
        }
        let vb = weights.clone().set_device(device.clone());
        match &rebuild.head_prefix {
            Some(prefix) => ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                vb.pp(prefix),
            ),
            None => layers::embedding_with_legacy_tied_uqff(
                cfg.vocab_size,
                cfg.hidden_size,
                vb.pp(&rebuild.embed_prefix),
                None,
                &cfg.quantization_config,
            ),
        }
    }

    fn final_norm(&self, xs: &Tensor) -> Result<Tensor> {
        match &self.rebuild {
            // streamed states stay on their device rather than crossing to a host load's norm
            Some(rebuild) if xs.device().is_cuda() && !self.device.same_device(xs.device()) => {
                rebuild.norm_on(xs.device())?.forward(xs)
            }
            _ => self.norm.forward(&xs.to_device(&self.device)?),
        }
    }

    fn head(&self) -> Arc<dyn QuantMethod> {
        self.lm_head.clone()
    }
}

// what builds one decoder layer: the constructor's loop, and a converter rebuilding a layer on its own device
struct LayerBuild<'a> {
    cfg: &'a TextConfig,
    vb_l: &'a ShardedVarBuilder,
    mapper: &'a (dyn DeviceMapper + Send + Sync),
    real_device: &'a Device,
    loading_isq: bool,
    ropes: &'a HashMap<inference_tensor::DeviceLocation, Arc<Qwen3VLRotaryEmbedding>>,
    layer_types: &'a [LayerType],
    paged: bool,
    mtp: bool,
    ple: Option<&'a (super::config::PleConfig, PleHash)>,
}

impl LayerBuild<'_> {
    fn layer(&self, layer_idx: usize) -> Result<DecoderLayer> {
        let comm = self.mapper.get_comm_for(layer_idx)?;

        let layer_impl = match self.layer_types[layer_idx] {
            LayerType::FullAttention => {
                let device = self
                    .mapper
                    .device_for(layer_idx, false)
                    .unwrap_or(self.real_device);
                let rotary_emb = self
                    .ropes
                    .get(&device.location())
                    .expect("No RoPE for device location!")
                    .clone();
                LayerImpl::FullAttention(FullAttention::load(
                    self.vb_l.pp(layer_idx),
                    self.cfg,
                    self.mapper,
                    layer_idx,
                    self.loading_isq,
                    rotary_emb,
                    self.paged,
                    self.cfg.qsa_cache_layers(layer_idx, self.mtp),
                    &comm,
                )?)
            }
            LayerType::LinearAttention => LayerImpl::LinearAttention(GatedDeltaNet::load(
                self.vb_l.pp(layer_idx),
                self.cfg as &dyn GdnConfig,
                self.mapper,
                layer_idx,
                self.loading_isq,
                &comm,
                GdnInputProjectionKind::Split,
            )?),
        };

        let norms = match self.cfg.hyper_connections() {
            Some(hc) => {
                let load = |name: &str| {
                    GatedResidual::load(
                        self.cfg,
                        hc,
                        self.mapper.set_device(
                            layer_idx,
                            self.vb_l.pp(layer_idx).pp(name),
                            self.loading_isq,
                        ),
                        self.mapper
                            .set_device(layer_idx, self.vb_l.pp(layer_idx).pp(name), false),
                        true,
                    )
                };
                LayerNorms::Hyper {
                    attention: load("attn_hyper_connection")?,
                    mlp: load("mlp_hyper_connection")?,
                }
            }
            None => LayerNorms::Rms {
                input: GemmaRmsNorm::new(
                    self.cfg.hidden_size,
                    self.cfg.rms_norm_eps,
                    self.mapper.set_device(
                        layer_idx,
                        self.vb_l.pp(layer_idx).pp("input_layernorm"),
                        false,
                    ),
                )?,
                post_attention: GemmaRmsNorm::new(
                    self.cfg.hidden_size,
                    self.cfg.rms_norm_eps,
                    self.mapper.set_device(
                        layer_idx,
                        self.vb_l.pp(layer_idx).pp("post_attention_layernorm"),
                        false,
                    ),
                )?,
            },
        };

        let mlp = FeedForward::load(
            self.cfg,
            self.mapper.set_device(
                layer_idx,
                self.vb_l.pp(layer_idx).pp("mlp"),
                self.loading_isq,
            ),
            self.mapper
                .device_for(layer_idx, false)
                .cloned()
                .unwrap_or_else(|| self.real_device.clone()),
            self.loading_isq,
            &comm,
        )?;

        let ple = match (self.ple, self.cfg.hyper_connections()) {
            (Some((ple, hash)), Some(hc)) if ple.layer == layer_idx => Some(PleLayer::load(
                self.cfg,
                *ple,
                hash.clone(),
                hc.streams,
                self.mapper.set_device(
                    layer_idx,
                    self.vb_l.pp(layer_idx).pp("ple"),
                    self.loading_isq,
                ),
                self.mapper
                    .set_device(layer_idx, self.vb_l.pp(layer_idx).pp("ple"), false),
                self.vb_l.pp(layer_idx).pp("ple").set_device(Device::Cpu),
            )?),
            _ => None,
        };

        Ok(DecoderLayer {
            layer_impl,
            norms,
            mlp,
            ple,
        })
    }
}

impl Qwen3_5TextModel {
    pub fn new(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        tie: bool,
        mtp: bool,
        mtp_checkpoint: Option<&std::path::Path>,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        cfg.validate()?;
        let yarn_rope_config = cfg.yarn_rope_config()?;
        if let Some(yarn) = &yarn_rope_config {
            tracing::info!(
                factor = yarn.factor,
                original_max_position_embeddings = yarn.original_max_position_embeddings,
                max_position_embeddings = yarn.max_position_embeddings,
                "Using Qwen3.5 YaRN rotary embeddings"
            );
        }
        let mtp = (mtp || mtp_checkpoint.is_some())
            .then(|| match mtp_checkpoint {
                Some(dir) => Qwen3_5MtpHead::load_from_checkpoint(
                    dir,
                    vb.dtype(),
                    cfg,
                    &*normal_loading_metadata.mapper,
                    &normal_loading_metadata,
                    &attention_mechanism,
                ),
                None => Qwen3_5MtpHead::load(
                    vb.clone(),
                    cfg,
                    &*normal_loading_metadata.mapper,
                    &normal_loading_metadata,
                    &attention_mechanism,
                ),
            })
            .transpose()?;
        let mapper = normal_loading_metadata.mapper;
        // an EXL3 checkpoint stores its embedding as rings (`trellis`, `signs`) in place of the weight; only it is asked,
        // since a recording checkpoint holds every name it is asked about
        let exl3 = matches!(cfg.quantization_config, Some(QuantizedConfig::Exl3 { .. }));
        let names: &[&str] = if exl3 {
            &["weight", "trellis"]
        } else {
            &["weight"]
        };
        let embedding_under = |prefix: &str| {
            names.iter().any(|name| {
                layers::contains_tensor_or_uqff(&vb, &format!("{prefix}.embed_tokens.{name}"))
            })
        };
        let (vb_m, weight_prefix) = if embedding_under("language_model.model") {
            (
                vb.pp("language_model").pp("model"),
                TextWeightPrefix::LanguageModelModel,
            )
        } else if embedding_under("model.language_model") {
            (
                vb.pp("model").pp("language_model"),
                TextWeightPrefix::ModelLanguageModel,
            )
        } else {
            (vb.pp("model"), TextWeightPrefix::Model)
        };

        let embed_tokens = layers::embedding_with_legacy_tied_uqff(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(vb_m.pp("embed_tokens"), normal_loading_metadata.loading_isq),
            tie.then(|| {
                mapper.set_nm_device(vb.pp("lm_head"), normal_loading_metadata.loading_isq)
            }),
            &cfg.quantization_config,
        )?;

        let layer_types = cfg.layer_types();

        // Create MRoPE embeddings (one per device, using rot_dim not head_dim)
        let mut ropes = HashMap::new();
        for (layer_idx, layer_type) in layer_types.iter().enumerate() {
            if *layer_type != LayerType::FullAttention {
                continue;
            }
            let device = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&normal_loading_metadata.real_device);
            ropes.entry(device.location()).or_insert_with(|| {
                Arc::new(
                    rotary_on(cfg, yarn_rope_config.as_ref(), device)
                        .expect("Failed to create rotary embedding"),
                )
            });
        }

        let ple = cfg.ple()?.map(|ple| {
            let hash = cfg
                .flash_next
                .ple_hash
                .clone()
                .unwrap_or_else(|| PleHash::derive(cfg, &ple, 0));
            (ple, hash)
        });
        let ple = ple.as_ref();
        let device = &normal_loading_metadata.real_device;
        let qsa = cfg
            .qsa()
            .filter(|_| matches!(attention_mechanism, AttentionImplementation::PagedAttention));
        if cfg.supported_context_len(qsa.is_some()) < cfg.max_position_embeddings {
            tracing::warn!(
                "QSA's sparse attention needs paged attention; without it on {:?} the context is capped at {} \
                 tokens, where it equals dense attention (the model's window is {})",
                device.location(),
                cfg.supported_context_len(false),
                cfg.max_position_embeddings
            );
        }
        let vb_l = vb_m.pp("layers");
        let build = LayerBuild {
            cfg,
            vb_l: &vb_l,
            mapper: &*mapper,
            real_device: &normal_loading_metadata.real_device,
            loading_isq: normal_loading_metadata.loading_isq,
            ropes: &ropes,
            layer_types: &layer_types,
            paged: matches!(attention_mechanism, AttentionImplementation::PagedAttention),
            mtp: mtp.is_some(),
            ple,
        };
        // QSA runs dense in a streamed layer: it attends one chunk with no cache
        let rebuild = Some(LayerRebuild {
            cfg: cfg.clone(),
            ple: ple.cloned(),
            vb_m: vb_m.clone(),
            device_norm: Mutex::new(None),
            vb_l: vb_l.clone(),
            embed_prefix: vb_m.pp("embed_tokens").prefix(),
            head_prefix: (!tie).then(|| vb.pp("lm_head").prefix()),
            dtype: vb.dtype(),
            layer_types: layer_types.clone(),
            mtp: mtp.is_some(),
            yarn: yarn_rope_config.clone(),
        });
        // a converter streaming the model rebuilds each layer on its device, so the host load builds none
        let streamed = inference_nn::decoder::layers_streamed();
        let layers = if streamed {
            Vec::new()
        } else {
            NiceProgressBar::<_, 'b'>(
                0..cfg.num_hidden_layers,
                "Loading repeating layers",
                &normal_loading_metadata.multi_progress,
            )
            .par_iter_if_isq(|layer_idx| build.layer(layer_idx))?
        };

        let norm = match cfg.hyper_connections() {
            Some(hc) => OutputNorm::Mixer(GatedResidual::load(
                cfg,
                hc,
                mapper.set_nm_device(
                    vb_m.pp("hyper_connection_mixer"),
                    normal_loading_metadata.loading_isq,
                ),
                mapper.set_nm_device(vb_m.pp("hyper_connection_mixer"), false),
                false,
            )?),
            None => OutputNorm::Rms(GemmaRmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                mapper.set_nm_device(vb_m.pp("norm"), false),
            )?),
        };
        // a sequence classifier (MiniCPM-OCR-Jev) keeps Transformers' name, and has no bias
        let class_head = cfg.decision_head_size.is_some() && vb.contains_tensor(CLASS_HEAD_WEIGHT);
        let lm_head = if let Some(size) = cfg.decision_head_size {
            let name = match class_head {
                true => inference_nn::decision::CLASS_HEAD,
                false => inference_nn::decision::DECISION_HEAD,
            };
            let head_vb = mapper.set_nm_device(
                vb.pp(name),
                normal_loading_metadata.loading_isq && !class_head,
            );
            match class_head {
                // a row a class: quantized checkpoints keep it as it is too
                true => Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                    inference_tensor::nn::Linear::new(
                        head_vb.get((size, cfg.hidden_size), "weight")?,
                        None,
                    ),
                ))?) as Arc<dyn QuantMethod>,
                false => ReplicatedLayer::new(
                    cfg.hidden_size,
                    size,
                    &cfg.quantization_config,
                    head_vb.contains_tensor("bias"),
                    head_vb,
                )?,
            }
        } else if !tie {
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                mapper.set_nm_device(vb.pp("lm_head"), normal_loading_metadata.loading_isq),
            )?
        } else {
            embed_tokens.clone()
        };

        let joint_head = cfg
            .joint_head
            .as_ref()
            .map(|head| {
                super::joint_head::JointHead::new(
                    head,
                    cfg.hidden_size,
                    mapper.set_nm_device(vb.clone(), false),
                )
            })
            .transpose()?;

        // Create pipeline hybrid cache
        let pipeline_layer_types: Vec<HybridLayerType> = layer_types
            .iter()
            .map(|lt| match lt {
                LayerType::FullAttention => HybridLayerType::Attention,
                LayerType::LinearAttention => HybridLayerType::Recurrent,
            })
            .collect();

        let hybrid_cache_config = HybridCacheConfig {
            initial_capacity: None,
            layer_types: pipeline_layer_types,
            max_seq_len: cfg.max_position_embeddings,
            recurrent: RecurrentLayerConfig {
                conv_dim: cfg.linear_conv_dim(),
                conv_width: cfg.linear_conv_kernel_dim,
                state: crate::kv_cache::RecurrentStateSpec::Gdn {
                    heads: cfg.linear_num_value_heads,
                    key_dim: cfg.linear_key_head_dim,
                    value_dim: cfg.linear_value_head_dim,
                },
                recurrent_dtype: Some(cfg.mamba_ssm_dtype.dtype()),
            },
            auxiliary: layers
                .iter()
                .enumerate()
                .filter_map(|(layer, decoder)| {
                    decoder
                        .ple
                        .as_ref()
                        .map(|ple| crate::kv_cache::AuxiliaryRecurrent {
                            layer,
                            config: ple.state_config(),
                        })
                })
                .collect(),
        };
        let layer_devices = (0..hybrid_cache_config.layer_types.len())
            .map(|layer_idx| {
                mapper
                    .device_for(layer_idx, false)
                    .unwrap_or(&normal_loading_metadata.real_device)
                    .clone()
            })
            .collect::<Vec<_>>();

        let pipeline_cache = Arc::new(Mutex::new(
            HybridCache::new(hybrid_cache_config, vb_m.dtype(), &layer_devices).map_err(|e| {
                inference_tensor::Error::Msg(format!("Failed to create hybrid cache: {}", e))
            })?,
        ));

        Ok(Self {
            embed_tokens,
            norm,
            hyper_streams: cfg.hyper_connections().map_or(1, |hc| hc.streams),
            bidirectional_prompt: !cfg.is_causal,
            layers,
            layer_types: layer_types.clone(),
            lm_head,
            class_head,
            vocab_size: cfg.vocab_size,
            cache: EitherCache::Hybrid(pipeline_cache),
            max_seq_len: cfg.supported_context_len(qsa.is_some()),
            qsa,
            qsa_layers: cfg.qsa_auxiliary_layers(mtp.is_some()),
            cfg: ModelConfigMetadata {
                max_seq_len: cfg.supported_context_len(qsa.is_some()),
                num_layers: cfg.num_hidden_layers + cfg.mtp_layers(mtp.is_some()),
                hidden_size: cfg.hidden_size,
                num_attn_heads: cfg.num_attention_heads / mapper.get_comm_for(0)?.world_size(),
                num_kv_heads: (cfg.num_key_value_heads / mapper.get_comm_for(0)?.world_size())
                    .max(1),
                sliding_window: None,
                k_head_dim: cfg.head_dim,
                v_head_dim: cfg.head_dim,
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
            device: normal_loading_metadata.real_device.clone(),
            dtype: vb.dtype(),
            mapper,
            weight_prefix,
            mtp,
            mtp_n_predict: std::sync::atomic::AtomicUsize::new(0),
            mtp_auto_depth: AtomicBool::new(false),
            mtp_primary_depth: std::sync::atomic::AtomicUsize::new(0),
            draft_lm_head: Mutex::new(None),
            joint_head,
            dflash: Mutex::new(None),
            eagle3: Mutex::new(None),
            pending_prompt_tails: Mutex::new(std::collections::HashMap::new()),
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            mtp_graphs: Default::default(),
            store_spec_hidden: AtomicBool::new(false),
            last_spec_capture: Mutex::new(None),
            last_full_capture: Mutex::new(None),
            gdn_replay_stash: Mutex::new(None),
            last_tree_step: Mutex::new(None),
            deferred_tree_moves: Mutex::new(None),
            ple_stash: Mutex::new(None),
            ple_staged: Mutex::new(StagedPle::default()),
            ple_gather: Mutex::new(None),
            dflash_tap_layers: Mutex::new(Vec::new()),
            dflash_hyper_tap: Mutex::new(HyperTap::default()),
            rebuild,
            yarn_rope_config,
        })
    }

    pub(super) fn set_store_spec_hidden(&self, store: bool) {
        self.store_spec_hidden.store(store, Ordering::Relaxed);
        if !store {
            *self
                .last_spec_capture
                .lock()
                .expect("spec capture poisoned") = None;
            *self
                .last_full_capture
                .lock()
                .expect("spec capture poisoned") = None;
            *self.gdn_replay_stash.lock().expect("gdn stash poisoned") = None;
            *self.ple_stash.lock().expect("ple stash poisoned") = None;
        }
    }

    pub(super) fn reserve_recurrent_transition_storage(&self) -> Result<bool> {
        let mut cache = self.cache.hybrid();
        if !cache.uses_recurrent_transition_log() {
            return Ok(false);
        }
        let max_rows = cache.checkpoint_lanes();
        let mut spec = None;
        for (layer_idx, layer_type) in self.layer_types.iter().enumerate() {
            if *layer_type != LayerType::LinearAttention {
                continue;
            }
            let (LayerImpl::LinearAttention(gdn), Some(HybridLayerCache::Recurrent(pool))) =
                (&self.layers[layer_idx].layer_impl, cache.get(layer_idx))
            else {
                inference_tensor::bail!("Qwen3.5 GDN layer has no recurrent state pool");
            };
            if !gdn.speculative_transitions_supported(pool, self.dtype) {
                return Ok(false);
            }
            let layer_spec = gdn.pending_transition_spec(max_rows);
            if spec
                .replace(layer_spec)
                .is_some_and(|spec| spec != layer_spec)
            {
                inference_tensor::bail!("Qwen3.5 GDN transition dimensions diverge across layers");
            }
        }
        let Some(spec) = spec else {
            return Ok(false);
        };
        cache.reserve_gdn_pending_transitions(spec)
    }

    // The GDN deferred-state shape every linear-attention layer shares, or None when a layer cannot defer.
    pub(super) fn gdn_deferred_state_spec(
        &self,
    ) -> Result<Option<crate::kv_cache::GdnDeferredStateSpec>> {
        // a stack loaded to stream its layers holds none, and never decodes
        if self.layers.is_empty() {
            return Ok(None);
        }
        let cache = self.cache.hybrid();
        let mut spec = None;
        for (layer_idx, layer_type) in self.layer_types.iter().enumerate() {
            if *layer_type != LayerType::LinearAttention {
                continue;
            }
            let (LayerImpl::LinearAttention(gdn), Some(HybridLayerCache::Recurrent(pool))) =
                (&self.layers[layer_idx].layer_impl, cache.get(layer_idx))
            else {
                inference_tensor::bail!("Qwen3.5 GDN layer has no recurrent state pool");
            };
            if !gdn.deferred_decode_supported(pool, self.dtype) {
                return Ok(None);
            }
            let layer_spec = gdn.deferred_state_spec();
            if spec
                .replace(layer_spec)
                .is_some_and(|spec| spec != layer_spec)
            {
                inference_tensor::bail!(
                    "Qwen3.5 GDN deferred-state dimensions diverge across layers"
                );
            }
        }
        Ok(spec)
    }

    pub(super) fn reserve_recurrent_decode_deferred_storage(&self) -> Result<bool> {
        let Some(spec) = self.gdn_deferred_state_spec()? else {
            return Ok(false);
        };
        self.cache.hybrid().reserve_gdn_deferred_state(spec)
    }

    pub(super) fn disable_recurrent_decode_deferred_storage(&self) -> Result<bool> {
        self.cache.hybrid().disable_gdn_deferred_state()
    }

    fn apply_pending_recurrent_transitions_with_cache(
        &self,
        cache: &HybridCache,
        slots: &[u32],
    ) -> Result<bool> {
        let mut slots = slots
            .iter()
            .copied()
            .filter(|slot| *slot != crate::cuda::gdn::GDN_PAD_SLOT)
            .collect::<Vec<_>>();
        slots.sort_unstable();
        slots.dedup();
        if slots.is_empty() {
            return Ok(true);
        }
        if !cache.uses_recurrent_transition_log() {
            return Ok(false);
        }
        let active_slots = Tensor::from_vec(slots.clone(), (slots.len(),), &self.device)?;
        self.apply_pending_recurrent_transitions(cache, &active_slots, false)
    }

    fn apply_pending_recurrent_transitions_for_current_batch(
        &self,
        cache: &HybridCache,
    ) -> Result<bool> {
        let Some(active_slots) = cache.state_indices() else {
            return Ok(false);
        };
        self.apply_pending_recurrent_transitions(cache, active_slots, true)
    }

    pub(super) fn apply_current_recurrent_transitions(&self) -> Result<bool> {
        let cache = self.cache.hybrid();
        self.apply_pending_recurrent_transitions_for_current_batch(&cache)
    }

    fn apply_pending_recurrent_transitions(
        &self,
        cache: &HybridCache,
        active_slots: &Tensor,
        use_cached_device_slots: bool,
    ) -> Result<bool> {
        if active_slots.elem_count() == 0 {
            return Ok(true);
        }
        if !cache.uses_recurrent_transition_log() {
            return Ok(false);
        }
        let mut groups = Vec::<GdnPendingApplyGroup>::new();
        for (layer_idx, layer_type) in self.layer_types.iter().enumerate() {
            if *layer_type != LayerType::LinearAttention {
                continue;
            }
            let (LayerImpl::LinearAttention(gdn), Some(HybridLayerCache::Recurrent(pool))) =
                (&self.layers[layer_idx].layer_impl, cache.get(layer_idx))
            else {
                return Ok(false);
            };
            if !gdn.speculative_transitions_supported(pool, self.dtype)
                || pool.pending_transitions().is_none()
            {
                return Ok(false);
            }
            let config = gdn.transition_commit_config(pool);
            let device = pool.device();
            if let Some(group) = groups
                .iter_mut()
                .find(|group| group.config == config && group.device.same_device(device))
            {
                group.layers.push(layer_idx);
            } else {
                groups.push(GdnPendingApplyGroup {
                    device: device.clone(),
                    config,
                    layers: vec![layer_idx],
                });
            }
        }
        if groups.is_empty() {
            return Ok(false);
        }

        for group in groups {
            let active_slots = if use_cached_device_slots {
                cache
                    .state_indices_for_device(&group.device)
                    .ok_or_else(|| {
                        inference_tensor::Error::msg(
                            "GDN transition batch has no device-local state slots",
                        )
                    })?
            } else {
                active_slots.to_device(&group.device)?
            };
            for layer_indices in group.layers.chunks(GDN_PENDING_APPLY_MAX_LAYERS) {
                let mut layers = Vec::with_capacity(layer_indices.len());
                for &layer_idx in layer_indices {
                    let Some(HybridLayerCache::Recurrent(pool)) = cache.get(layer_idx) else {
                        unreachable!("GDN transition pool was validated above")
                    };
                    let pending = pool
                        .pending_transitions()
                        .expect("GDN pending transition pool was validated above");
                    layers.push(crate::cuda::gdn::GdnPendingTransitionApplyLayer {
                        pending_conv_input: &pending.conv_input,
                        pending_key_banks: &pending.key_banks,
                        pending_key_bank: &pending.key_bank,
                        pending_delta: &pending.delta,
                        pending_decay: &pending.decay,
                        pending_keep_rows: &pending.keep_rows,
                        pending_epochs: &pending.pending_epochs,
                        conv_applied_epochs: &pending.conv_applied_epochs,
                        recurrent_applied_epochs: &pending.recurrent_applied_epochs,
                        conv_state: &pool.conv_state,
                        recurrent_state: &pool.recurrent_state,
                    });
                }
                crate::cuda::gdn::pending_transition_apply_batched_cuda(
                    crate::cuda::gdn::GdnPendingTransitionApply {
                        layers: &layers,
                        active_slots: &active_slots,
                        num_k_heads: group.config.num_k_heads,
                        num_v_heads: group.config.num_v_heads,
                        head_k_dim: group.config.head_k_dim,
                        head_v_dim: group.config.head_v_dim,
                        conv_dim: group.config.conv_dim,
                        conv_width: group.config.conv_width,
                        tiled_v_heads: group.config.tiled_v_heads,
                        state_layout: group.config.state_layout,
                    },
                )?;
            }
        }
        Ok(true)
    }

    fn flush_deferred_recurrent_state(
        &self,
        cache: &HybridCache,
        slots: Option<&[u32]>,
    ) -> Result<bool> {
        if !cache.uses_gdn_deferred_state() {
            return Ok(false);
        }
        let host_slots = slots.map(|slots| {
            let mut slots = slots
                .iter()
                .copied()
                .filter(|slot| *slot != crate::cuda::gdn::GDN_PAD_SLOT)
                .collect::<Vec<_>>();
            slots.sort_unstable();
            slots.dedup();
            slots
        });
        if host_slots.as_ref().is_some_and(Vec::is_empty) {
            return Ok(true);
        }
        let mut flushed = false;
        for (layer_idx, layer_type) in self.layer_types.iter().enumerate() {
            if *layer_type != LayerType::LinearAttention {
                continue;
            }
            let (LayerImpl::LinearAttention(gdn), Some(HybridLayerCache::Recurrent(pool))) =
                (&self.layers[layer_idx].layer_impl, cache.get(layer_idx))
            else {
                return Ok(false);
            };
            let active_slots = match &host_slots {
                Some(slots) => Tensor::from_vec(slots.clone(), (slots.len(),), pool.device())?,
                None => cache
                    .state_indices_for_device(pool.device())
                    .ok_or_else(|| {
                        inference_tensor::Error::msg(
                            "GDN deferred-state flush has no device-local state slots",
                        )
                    })?,
            };
            if !gdn.flush_deferred_state(pool, &active_slots, self.dtype)? {
                return Ok(false);
            }
            flushed = true;
        }
        Ok(flushed)
    }

    pub(super) fn flush_current_recurrent_state(&self) -> Result<()> {
        let cache = self.cache.hybrid();
        let has_slots = cache
            .state_indices()
            .is_some_and(|slots| slots.elem_count() != 0);
        if !has_slots {
            return Ok(());
        }
        if cache.uses_recurrent_transition_log()
            && !self.apply_pending_recurrent_transitions_for_current_batch(&cache)?
        {
            inference_tensor::bail!("Qwen3.5 pending recurrent transitions cannot be applied");
        }
        if cache.uses_gdn_deferred_state() && !self.flush_deferred_recurrent_state(&cache, None)? {
            inference_tensor::bail!("Qwen3.5 deferred recurrent state cannot be materialized");
        }
        Ok(())
    }

    pub(super) fn flush_recurrent_transitions_for_sequences(
        &self,
        sequence_ids: &[usize],
    ) -> Result<()> {
        let cache = self.cache.hybrid();
        let slots = cache.recurrent_slots_for_sequences(sequence_ids);
        if cache.uses_recurrent_transition_log()
            && !self.apply_pending_recurrent_transitions_with_cache(&cache, &slots)?
            && !slots.is_empty()
        {
            inference_tensor::bail!("Qwen3.5 pending recurrent transitions cannot be applied");
        }
        if cache.uses_gdn_deferred_state()
            && !self.flush_deferred_recurrent_state(&cache, Some(&slots))?
            && !slots.is_empty()
        {
            inference_tensor::bail!("Qwen3.5 deferred recurrent state cannot be materialized");
        }
        Ok(())
    }

    /// Moves each sequence's accepted tree path to the front of the last step's verify rows: the full-attention
    /// layers' cache rows, the drafter's capture, and the GDN layers' pending transitions.
    /// Moves each sequence's accepted tree path to the front of the last step's verify rows: the drafter's capture
    /// now, the full-attention layers' cache rows and the GDN layers' pending transitions now or, with `defer`, at
    /// [`Self::flush_tree_moves`] (after the drafter's launch, so their launches overlap its work).
    pub(super) fn commit_tree_paths(
        &self,
        paths: &[(usize, Vec<usize>)],
        defer: bool,
    ) -> Result<()> {
        let step = self
            .last_tree_step
            .lock()
            .expect("tree step poisoned")
            .take()
            .ok_or_else(|| inference_tensor::Error::msg("no tree verify step to commit"))?;
        let rows = step.rows();
        let moved = paths
            .iter()
            .filter(|(_, path)| path.iter().enumerate().any(|(k, &row)| k != row))
            .cloned()
            .collect::<Vec<_>>();
        if moved.is_empty() {
            return Ok(());
        }
        // every verify row's source row, flat over the batch: a moved sequence's path, then its own rows
        let batch = step.batch();
        let mut flat = (0..batch * rows).map(|row| row as u32).collect::<Vec<_>>();
        for (seq, path) in &moved {
            for (k, &row) in path.iter().enumerate() {
                flat[seq * rows + k] = (seq * rows + row) as u32;
            }
        }
        let flat = Tensor::new(flat.as_slice(), &self.device)?;
        if let Some(capture) = self
            .last_spec_capture
            .lock()
            .expect("spec capture poisoned")
            .as_mut()
        {
            let gather = |t: &Tensor, batch_dim: usize| gather_tree_rows(t, batch_dim, &flat);
            capture.hidden = gather(&capture.hidden, 0)?;
            capture.positions = match capture.positions.rank() {
                3 => gather(&capture.positions, 1)?,
                _ => gather(&capture.positions, 0)?,
            };
            for tap in &mut capture.taps {
                *tap = gather(tap, 0)?;
            }
        }
        let slots = self
            .gdn_replay_stash
            .lock()
            .expect("gdn stash poisoned")
            .as_ref()
            .map(|stash| stash.slots.clone())
            .ok_or_else(|| inference_tensor::Error::msg("a tree commit has no GDN slots"))?;
        let moves = TreeMoves {
            step,
            flat,
            moved,
            slots,
        };
        if defer {
            *self
                .deferred_tree_moves
                .lock()
                .expect("tree moves poisoned") = Some(moves);
            Ok(())
        } else {
            self.apply_tree_moves(moves)
        }
    }

    /// Applies a deferred tree commit's cache and transition moves.
    pub(super) fn flush_tree_moves(&self) -> Result<()> {
        let moves = self
            .deferred_tree_moves
            .lock()
            .expect("tree moves poisoned")
            .take();
        match moves {
            Some(moves) => self.apply_tree_moves(moves),
            None => Ok(()),
        }
    }

    fn apply_tree_moves(&self, moves: TreeMoves) -> Result<()> {
        let TreeMoves {
            step,
            flat,
            moved,
            slots,
        } = moves;
        let attention = self
            .layers
            .iter()
            .filter_map(|layer| match &layer.layer_impl {
                LayerImpl::FullAttention(attn) => attn.paged_attn.as_ref(),
                LayerImpl::LinearAttention(_) => None,
            });
        for (kv, paged_attn) in step.kv().iter().zip(attention) {
            // `(b, heads, rows, head_dim)` rows, gathered tokens first
            let rows_first = |t: &Tensor| -> Result<Tensor> {
                gather_tree_rows(&t.transpose(1, 2)?, 0, &flat)?.transpose(1, 2)
            };
            paged_attn.write_rows(
                &rows_first(&kv.key)?,
                &rows_first(&kv.value)?,
                &kv.key_cache,
                &kv.value_cache,
                &kv.slots,
            )?;
        }

        let cache = self.cache.hybrid();
        let pools = self
            .layer_types
            .iter()
            .enumerate()
            .filter(|(_, layer_type)| **layer_type == LayerType::LinearAttention)
            .filter_map(|(layer_idx, _)| match cache.get(layer_idx) {
                Some(HybridLayerCache::Recurrent(pool)) => Some(pool),
                _ => None,
            })
            .map(|pool| {
                pool.pending_transitions().ok_or_else(|| {
                    inference_tensor::Error::msg("a tree commit needs the GDN transition log")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let Some(first) = pools.first() else {
            return Ok(());
        };
        let max_rows = first.delta.dim(1)?;
        // every sequence's source rows (its path, then its own rows) and path length; one launch for every layer,
        // which reorders both key banks: the step logged its keys in one, and the other's rows were applied by this
        // step's forward, so which one the commit published does not matter
        let mut source_rows = Vec::with_capacity(slots.len() * max_rows);
        let mut lengths = vec![1u32; slots.len()];
        for (batch, length) in lengths.iter_mut().enumerate() {
            let start = source_rows.len();
            source_rows.extend((0..max_rows).map(|row| row as u32));
            if let Some((_, path)) = moved.iter().find(|(b, _)| *b == batch) {
                for (k, &row) in path.iter().enumerate() {
                    source_rows[start + k] = row as u32;
                }
                *length = path.len() as u32;
            }
        }
        let device = first.delta.device();
        let batch = slots.len();
        let layers = pools
            .iter()
            .map(
                |pending| crate::cuda::gdn::GdnPendingTransitionReorderLayer {
                    conv_input: &pending.conv_input,
                    key_banks: &pending.key_banks,
                    delta: &pending.delta,
                    decay: &pending.decay,
                },
            )
            .collect::<Vec<_>>();
        crate::cuda::gdn::pending_transition_reorder_batched_cuda(
            crate::cuda::gdn::GdnPendingTransitionReorder {
                layers: &layers,
                source_rows: &Tensor::from_vec(source_rows, (batch, max_rows), device)?,
                lengths: &Tensor::from_vec(lengths, (batch,), device)?,
                slots: &Tensor::from_vec(slots, (batch,), device)?,
            },
        )?;
        Ok(())
    }

    pub(super) fn stage_recurrent_prefixes(
        &self,
        rows: &[crate::speculative::SpeculativeCommitRow],
    ) -> Result<bool> {
        if rows.is_empty() {
            return Ok(true);
        }
        let Some(stash) = self
            .gdn_replay_stash
            .lock()
            .expect("gdn stash poisoned")
            .clone()
        else {
            inference_tensor::bail!("no GDN transition stash for speculative commit");
        };
        if stash.layers.is_empty()
            || stash
                .layers
                .iter()
                .any(|layer| !matches!(layer.rollback, GdnLayerRollback::Transition(_)))
        {
            return Ok(false);
        }

        let max_rows = self.cache.hybrid().checkpoint_lanes();
        let keep_rows_host = gdn_transition_keep_rows(rows, stash.slots.len(), max_rows)?;
        let mut live_slots = stash
            .slots
            .iter()
            .copied()
            .filter(|slot| *slot != crate::cuda::gdn::GDN_PAD_SLOT)
            .collect::<Vec<_>>();
        live_slots.sort_unstable();
        if live_slots.windows(2).any(|slots| slots[0] == slots[1]) {
            inference_tensor::bail!("GDN transition batch contains duplicate recurrent slots");
        }

        struct PublishGroup {
            device: Device,
            capacity: usize,
            max_rows: usize,
            layers: Vec<usize>,
        }
        let cache = self.cache.hybrid();
        if !cache.uses_recurrent_transition_log() {
            return Ok(false);
        }
        let mut groups = Vec::<PublishGroup>::new();
        for (stash_idx, layer) in stash.layers.iter().enumerate() {
            let GdnLayerRollback::Transition(_) = &layer.rollback else {
                unreachable!("transition stash was validated above")
            };
            let (LayerImpl::LinearAttention(gdn), Some(HybridLayerCache::Recurrent(pool))) = (
                &self.layers[layer.layer_idx].layer_impl,
                cache.get(layer.layer_idx),
            ) else {
                return Ok(false);
            };
            let Some(pending) = pool.pending_transitions() else {
                return Ok(false);
            };
            if !gdn.speculative_transitions_supported(pool, self.dtype)
                || pool.state_layout() != layer.state_layout
                || pending.capacity() != cache.recurrent_capacity()
                || pending.spec().num_k_heads != gdn.transition_commit_config(pool).num_k_heads
                || pending.spec().max_rows != max_rows
            {
                return Ok(false);
            }
            let device = pool.device();
            if let Some(group) = groups.iter_mut().find(|group| {
                group.capacity == pending.capacity()
                    && group.max_rows == pending.spec().max_rows
                    && group.device.same_device(device)
            }) {
                group.layers.push(stash_idx);
            } else {
                groups.push(PublishGroup {
                    device: device.clone(),
                    capacity: pending.capacity(),
                    max_rows: pending.spec().max_rows,
                    layers: vec![stash_idx],
                });
            }
        }

        for group in groups {
            if live_slots
                .iter()
                .any(|slot| *slot as usize >= group.capacity)
            {
                inference_tensor::bail!("GDN transition slot exceeds recurrent capacity");
            }
            let keep_rows = Tensor::from_vec(
                keep_rows_host.clone(),
                (keep_rows_host.len(),),
                &group.device,
            )?;
            let slots = Tensor::from_vec(stash.slots.clone(), (stash.slots.len(),), &group.device)?;
            let mut layers = Vec::with_capacity(group.layers.len());
            for stash_idx in group.layers {
                let layer = &stash.layers[stash_idx];
                let GdnLayerRollback::Transition(_) = &layer.rollback else {
                    unreachable!("transition stash was validated above")
                };
                let Some(HybridLayerCache::Recurrent(pool)) = cache.get(layer.layer_idx) else {
                    unreachable!("transition pool was validated above")
                };
                let pending = pool
                    .pending_transitions()
                    .expect("pending transition pool was validated above");
                layers.push(crate::cuda::gdn::GdnPendingTransitionPublishLayer {
                    pending_keep_rows: &pending.keep_rows,
                    pending_epochs: &pending.pending_epochs,
                    pending_key_bank: &pending.key_bank,
                });
            }
            crate::cuda::gdn::pending_transition_publish_batched_cuda(
                crate::cuda::gdn::GdnPendingTransitionPublish {
                    layers: &layers,
                    keep_rows: &keep_rows,
                    destination_slots: &slots,
                    max_rows: group.max_rows,
                    destination_capacity: group.capacity,
                },
            )?;
        }
        let terminal_slots = terminal_gdn_transition_slots(rows, &stash.slots)?;
        if !terminal_slots.is_empty()
            && !self.apply_pending_recurrent_transitions_with_cache(&cache, &terminal_slots)?
        {
            inference_tensor::bail!("Qwen3.5 terminal recurrent transitions cannot be applied");
        }
        Ok(true)
    }

    pub(super) fn replay_recurrent_prefixes(&self, rows: &[(usize, usize)]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let Some(stash) = self
            .gdn_replay_stash
            .lock()
            .expect("gdn stash poisoned")
            .clone()
        else {
            inference_tensor::bail!("no GDN replay stash for speculative rollback");
        };
        let transition_layers = stash
            .layers
            .iter()
            .filter(|layer| matches!(layer.rollback, GdnLayerRollback::Transition(_)))
            .count();
        if transition_layers != 0 && transition_layers != stash.layers.len() {
            inference_tensor::bail!("GDN speculative stash mixes replay and transition layers");
        }
        if transition_layers == stash.layers.len() && !stash.layers.is_empty() {
            inference_tensor::bail!(
                "GDN direct transitions must be published before replay fallback"
            );
        }

        let devices = stash.layers.iter().fold(Vec::new(), |mut devices, layer| {
            let GdnLayerRollback::Replay { projected, .. } = &layer.rollback else {
                unreachable!("transition layers were handled above")
            };
            let device = projected.mixed_qkv.device();
            if !devices
                .iter()
                .any(|cached: &Device| cached.same_device(device))
            {
                devices.push(device.clone());
            }
            devices
        });
        let fused_commit_supported = !stash.layers.is_empty()
            && stash.layers.iter().all(|layer| match &layer.rollback {
                GdnLayerRollback::Replay { projected, .. } => {
                    projected.mixed_qkv.device().is_cuda()
                }
                GdnLayerRollback::Transition(_) => false,
            })
            && {
                let hybrid_cache = self.cache.hybrid();
                stash.layers.iter().all(|layer| {
                    let (LayerImpl::LinearAttention(gdn), Some(HybridLayerCache::Recurrent(pool))) =
                        (&self.layers[layer.layer_idx].layer_impl, hybrid_cache.get(layer.layer_idx))
                    else {
                        return false;
                    };
                    let GdnLayerRollback::Replay {
                        projected,
                        conv_state,
                        recurrent_state,
                    } = &layer.rollback
                    else {
                        return false;
                    };
                    pool.state_layout() == layer.state_layout
                        && gdn.speculative_state_commit_supported(
                            projected,
                            conv_state,
                            recurrent_state,
                            pool,
                        )
                })
            };
        if fused_commit_supported {
            let mut keep_rows_host = vec![0u32; stash.slots.len()];
            for &(batch_idx, rows) in rows {
                let keep_rows = u32::try_from(rows).map_err(|_| {
                    inference_tensor::Error::msg(format!("GDN commit row count {rows} exceeds u32"))
                })?;
                *keep_rows_host.get_mut(batch_idx).ok_or_else(|| {
                    inference_tensor::Error::msg(format!(
                        "GDN replay stash has no batch row {batch_idx}"
                    ))
                })? = keep_rows;
            }
            let commit_indices = devices
                .iter()
                .map(|device| {
                    Ok(GdnCommitIndices {
                        keep_rows: Tensor::from_vec(
                            keep_rows_host.clone(),
                            (keep_rows_host.len(),),
                            device,
                        )?,
                        slots: Tensor::from_vec(stash.slots.clone(), (stash.slots.len(),), device)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let mut hybrid_cache = self.cache.hybrid();
            for layer in &stash.layers {
                let GdnLayerRollback::Replay {
                    projected,
                    conv_state,
                    recurrent_state,
                } = &layer.rollback
                else {
                    unreachable!("transition layers were handled above")
                };
                let gdn = match &self.layers[layer.layer_idx].layer_impl {
                    LayerImpl::LinearAttention(gdn) => gdn,
                    LayerImpl::FullAttention(_) => {
                        inference_tensor::bail!("GDN replay stash points at a full-attention layer")
                    }
                };
                let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(layer.layer_idx)
                else {
                    inference_tensor::bail!(
                        "GDN replay stash layer {} has no recurrent state pool",
                        layer.layer_idx
                    );
                };
                if pool.state_layout() != layer.state_layout {
                    inference_tensor::bail!(
                        "GDN replay state layout mismatch: stash {:?}, pool {:?}",
                        layer.state_layout,
                        pool.state_layout()
                    );
                }
                let device_idx = devices
                    .iter()
                    .position(|device| device.same_device(projected.mixed_qkv.device()))
                    .expect("stashed GDN layer device was collected above");
                let indices = &commit_indices[device_idx];
                if !gdn.commit_state_batch_from_stash_cuda(
                    projected,
                    conv_state,
                    recurrent_state,
                    &indices.keep_rows,
                    &indices.slots,
                    pool,
                )? {
                    inference_tensor::bail!("CUDA GDN speculative state commit was unavailable");
                }
            }
            return Ok(());
        }

        let batches = group_gdn_replay_batches(rows, &stash.slots)?;
        let replay_indices = batches
            .iter()
            .map(|batch| {
                devices
                    .iter()
                    .map(|device| {
                        Ok(GdnReplayIndices {
                            batch_indices: Tensor::from_vec(
                                batch.batch_indices.clone(),
                                (batch.batch_indices.len(),),
                                device,
                            )?,
                            slots: Tensor::from_vec(
                                batch.slots.clone(),
                                (batch.slots.len(),),
                                device,
                            )?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;

        let mut hybrid_cache = self.cache.hybrid();
        for layer in &stash.layers {
            let GdnLayerRollback::Replay {
                projected,
                conv_state,
                recurrent_state,
            } = &layer.rollback
            else {
                unreachable!("transition layers were handled above")
            };
            let gdn = match &self.layers[layer.layer_idx].layer_impl {
                LayerImpl::LinearAttention(gdn) => gdn,
                LayerImpl::FullAttention(_) => {
                    inference_tensor::bail!("GDN replay stash points at a full-attention layer")
                }
            };
            let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(layer.layer_idx)
            else {
                inference_tensor::bail!(
                    "GDN replay stash layer {} has no recurrent state pool",
                    layer.layer_idx
                );
            };
            if pool.state_layout() != layer.state_layout {
                inference_tensor::bail!(
                    "GDN replay state layout mismatch: stash {:?}, pool {:?}",
                    layer.state_layout,
                    pool.state_layout()
                );
            }
            let device_idx = devices
                .iter()
                .position(|device| device.same_device(projected.mixed_qkv.device()))
                .expect("stashed GDN layer device was collected above");
            for (group_idx, batch) in batches.iter().enumerate() {
                let indices = &replay_indices[group_idx][device_idx];
                let mut cache = GdnLayerCache::gathered(
                    index_select_replay_rows(conv_state, &indices.batch_indices)?,
                    index_select_replay_rows(recurrent_state, &indices.batch_indices)?,
                    layer.state_layout,
                );
                gdn.advance_state_batch_from_stash(
                    projected,
                    &indices.batch_indices,
                    batch.keep_rows,
                    &mut cache,
                )?;
                pool.scatter_conv_state(&indices.slots, &cache.conv_state)?;
                pool.scatter_recurrent_state(&indices.slots, &cache.recurrent_state)?;
            }
        }
        Ok(())
    }

    pub(super) fn clear_gdn_replay_stash(&self) {
        *self.gdn_replay_stash.lock().expect("gdn stash poisoned") = None;
    }

    /// After a verify step, PLE's conv state of each `(batch row, kept rows)` from the stashed history: the forward
    /// wrote the state past every drafted row, rejected ones included.
    pub(super) fn commit_ple_prefixes(&self, rows: &[(usize, usize)]) -> Result<()> {
        let Some(stash) = self.ple_stash.lock().expect("ple stash poisoned").take() else {
            return Ok(());
        };
        let Some(ple) = self.layers.iter().find_map(|layer| layer.ple.as_ref()) else {
            return Ok(());
        };
        let mut cache = self.cache.hybrid();
        let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(self.layer_types.len()) else {
            inference_tensor::bail!("PLE state is missing from the hybrid cache");
        };
        ple.commit_kept_rows(&stash.history, &stash.indices, rows, pool)
    }

    // a drafter's feature from completed layer `layer`: the residual, or with hyper-connections the mean of its
    // streams or what the next layer's attention (the final mixer after the last) reads from them
    fn dflash_tap(&self, layer: usize, xs: &Tensor) -> Result<Tensor> {
        if self.hyper_streams == 1 {
            return Ok(xs.clone());
        }
        if *self.dflash_hyper_tap.lock().expect("dflash taps poisoned") == HyperTap::NextLayerRead {
            return match self.layers.get(layer + 1).map(|next| &next.norms) {
                Some(LayerNorms::Hyper { attention, .. }) => attention.collapse(xs),
                Some(LayerNorms::Rms { .. }) => {
                    inference_tensor::bail!(
                        "a hyper-connection layer reads its streams without a mixer"
                    )
                }
                None => self.norm.forward(xs),
            };
        }
        let (b, s, width) = xs.dims3()?;
        xs.to_dtype(DType::F32)?
            .reshape((b, s, self.hyper_streams, width / self.hyper_streams))?
            .mean(2)?
            .to_dtype(xs.dtype())
    }

    pub(super) fn set_dflash_tap_layers(&self, layers: Vec<usize>, tap: HyperTap) {
        *self.dflash_tap_layers.lock().expect("dflash taps poisoned") = layers;
        *self.dflash_hyper_tap.lock().expect("dflash taps poisoned") = tap;
    }

    pub(super) fn supports_recurrent_speculative_checkpoints(&self) -> bool {
        self.supports_recurrent_speculative_checkpoints_with_cache(&self.cache.hybrid())
    }

    pub(super) fn supports_recurrent_speculative_transitions(&self) -> bool {
        self.supports_recurrent_speculative_transitions_with_cache(&self.cache.hybrid())
    }

    pub(super) fn supports_recurrent_speculative_transitions_with_cache(
        &self,
        cache: &HybridCache,
    ) -> bool {
        let recurrent_devices = cache.recurrent_devices();
        if !recurrent_checkpoint_devices_supported(&recurrent_devices) {
            return false;
        }
        let mut found_gdn = false;
        for (layer_idx, layer_type) in self.layer_types.iter().enumerate() {
            if *layer_type != LayerType::LinearAttention {
                continue;
            }
            found_gdn = true;
            let (LayerImpl::LinearAttention(gdn), Some(HybridLayerCache::Recurrent(pool))) =
                (&self.layers[layer_idx].layer_impl, cache.get(layer_idx))
            else {
                return false;
            };
            if !gdn.speculative_transitions_supported(pool, self.dtype) {
                return false;
            }
        }
        found_gdn
    }

    pub(super) fn supports_recurrent_speculative_checkpoints_with_cache(
        &self,
        cache: &HybridCache,
    ) -> bool {
        let recurrent_devices = cache.recurrent_devices();
        if !recurrent_checkpoint_devices_supported(&recurrent_devices) {
            return false;
        }
        let mut found_gdn = false;
        for (layer_idx, layer_type) in self.layer_types.iter().enumerate() {
            if *layer_type != LayerType::LinearAttention {
                continue;
            }
            found_gdn = true;
            let (LayerImpl::LinearAttention(gdn), Some(HybridLayerCache::Recurrent(pool))) =
                (&self.layers[layer_idx].layer_impl, cache.get(layer_idx))
            else {
                return false;
            };
            if !gdn.speculative_checkpoints_supported(pool, self.dtype) {
                return false;
            }
        }
        found_gdn
    }

    pub(super) fn take_spec_graph_state(&self) -> Option<SpecGraphState> {
        if !self.store_spec_hidden.load(Ordering::Relaxed) {
            return None;
        }
        Some(SpecGraphState {
            spec_capture: self
                .last_spec_capture
                .lock()
                .expect("spec capture poisoned")
                .take(),
            full_capture: self
                .last_full_capture
                .lock()
                .expect("spec capture poisoned")
                .take(),
            gdn_stash: self
                .gdn_replay_stash
                .lock()
                .expect("gdn stash poisoned")
                .take(),
            ple_stash: self.ple_stash.lock().expect("ple stash poisoned").take(),
            tree_step: self
                .last_tree_step
                .lock()
                .expect("tree step poisoned")
                .take(),
        })
    }

    pub(super) fn install_spec_graph_state(&self, state: &SpecGraphState) -> Result<()> {
        let spec_capture = state.spec_capture.clone();
        let full_capture = state.full_capture.clone();
        let mut gdn_stash = state.gdn_stash.clone();
        let slots = self
            .cache
            .hybrid()
            .state_indices_host()
            .map(ToOwned::to_owned);
        if let (Some(stash), Some(slots)) = (gdn_stash.as_mut(), slots.as_deref()) {
            refresh_gdn_stash_slots(stash, slots)?;
        }
        *self
            .last_spec_capture
            .lock()
            .expect("spec capture poisoned") = spec_capture;
        *self
            .last_full_capture
            .lock()
            .expect("spec capture poisoned") = full_capture;
        *self.gdn_replay_stash.lock().expect("gdn stash poisoned") = gdn_stash;
        *self.ple_stash.lock().expect("ple stash poisoned") = state.ple_stash.clone();
        *self.last_tree_step.lock().expect("tree step poisoned") = state.tree_step.clone();
        Ok(())
    }

    /// Whether any layer's MoE experts live in host memory.
    pub(super) fn experts_offloaded(&self) -> bool {
        self.layers.iter().any(|layer| layer.mlp.is_offloaded())
    }

    pub(super) fn last_spec_capture(&self) -> Option<SpecCapture> {
        self.last_spec_capture
            .lock()
            .expect("spec capture poisoned")
            .clone()
    }

    pub(super) fn last_full_capture(&self) -> Option<SpecCapture> {
        self.last_full_capture
            .lock()
            .expect("spec capture poisoned")
            .clone()
    }

    pub(super) fn has_ple(&self) -> bool {
        self.layers.iter().any(|layer| layer.ple.is_some())
    }

    pub(super) fn lm_head(&self) -> &Arc<dyn QuantMethod> {
        &self.lm_head
    }

    pub(super) fn token_embedding(&self) -> &Arc<dyn QuantMethod> {
        &self.embed_tokens
    }

    /// Paged KV of the MTP head's own attention layer.
    pub(super) fn paged_kv_layers(&self) -> Vec<bool> {
        let mut layers = self
            .layer_types
            .iter()
            .map(|ty| *ty == LayerType::FullAttention)
            .collect::<Vec<_>>();
        layers.extend(std::iter::repeat_n(true, usize::from(self.mtp.is_some())));
        layers
    }

    /// Paged KV only for the full-attention layers and the MTP head's layer.
    pub(super) fn paged_kv_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        let config = Arc::new(
            HybridPagedKvCacheConfig::new(self.cfg.clone(), self.paged_kv_layers())
                .with_uniform_prefix_prefill_attention_features(Default::default()),
        );
        match self.qsa_layers {
            Some(layers) => Arc::new(AuxiliaryPagedKvCacheConfig::new(config, layers)),
            None => config,
        }
    }

    // The step's QSA plan, shared by its QSA layers; none where QSA's selection does not run.
    fn qsa_step(&self, xs: &Tensor, ctx: &ModelForwardContext<'_>) -> Result<Option<QsaStep>> {
        let (Some(cfg), Some(input_metadata)) = (self.qsa, ctx.paged_input_metadata()) else {
            return Ok(None);
        };
        // a decode step's plan reads only the device's tables, so it needs no window (a captured step has none)
        if xs.dim(1)? == 1 {
            let rows = ctx
                .seqlen_offsets()
                .iter()
                .map(|&start| QsaRow { start, len: 1 })
                .collect::<Vec<_>>();
            return QsaStep::new(QsaStepInput {
                cfg,
                rows: &rows,
                query_len: 1,
                input_metadata,
                device: xs.device(),
            })
            .map(Some);
        }
        let query_len = xs.dim(1)?;
        let offsets = ctx.seqlen_offsets();
        // a captured verify step has no window; its rows are full, as the graph's fixed width makes them
        let Some(window) = ctx.token_window() else {
            if ctx.decode_token_window().is_none() {
                inference_tensor::bail!("QSA reads the batch's token window");
            }
            let rows = offsets
                .iter()
                .map(|&start| QsaRow {
                    start,
                    len: query_len,
                })
                .collect::<Vec<_>>();
            return QsaStep::new(QsaStepInput {
                cfg,
                rows: &rows,
                query_len,
                input_metadata,
                device: xs.device(),
            })
            .map(Some);
        };
        if offsets.len() != window.rows.len() {
            inference_tensor::bail!(
                "QSA has {} sequence offsets for {} batch rows",
                offsets.len(),
                window.rows.len()
            );
        }
        let rows = offsets
            .iter()
            .zip(&window.rows)
            .map(|(&start, row)| QsaRow {
                start,
                len: row.tokens.len() - row.preceding,
            })
            .collect::<Vec<_>>();
        QsaStep::new(QsaStepInput {
            cfg,
            rows: &rows,
            query_len,
            input_metadata,
            device: xs.device(),
        })
        .map(Some)
    }

    pub fn embed_tokens(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    /// Gathers a one-token decode step's n-gram rows for every PLE layer on the host and copies them into a device
    /// buffer kept per batch size, which the forwards until [`Self::unstage_ple_rows`] read in place of their own
    /// upload; false when the model has no PLE or the device is not Vulkan.
    pub fn stage_ple_rows(&self, window: &crate::model::TokenWindow) -> Result<bool> {
        let ples: Vec<&PleLayer> = self.layers.iter().filter_map(|l| l.ple.as_ref()).collect();
        if ples.is_empty() || !self.device.is_vulkan() {
            return Ok(false);
        }
        let rows = ples
            .iter()
            .map(|ple| ple.decode_rows(window))
            .collect::<Result<Vec<_>>>()?;
        let rows = Tensor::stack(&rows, 0)?;
        let mut staged = self.ple_staged.lock().expect("staged PLE rows poisoned");
        let batch = window.rows.len();
        let buffer = match staged.buffers.get(&batch) {
            Some(buffer) => buffer.clone(),
            None => {
                let buffer = Tensor::zeros(rows.shape(), rows.dtype(), &self.device)?;
                staged.buffers.insert(batch, buffer.clone());
                buffer
            }
        };
        // rows gathered on the host go in by one staged write, not an upload and a copy
        if rows.device().is_cpu() {
            inference_tensor::vulkan::write_from_host(&[(&buffer, &rows)])?;
        } else {
            buffer.slice_set(&rows, 0, 0)?;
        }
        staged.armed = Some(buffer);
        Ok(true)
    }

    /// As [`Self::stage_ple_rows`] for `window` (none: the window the last gated step left) advanced by `tokens`,
    /// which the device holds once the work recorded so far runs: gathered on a thread once they are read back, behind a
    /// wait on the device, so the step can be submitted before they exist. False where the ungated staging never ran.
    pub fn stage_ple_rows_after(
        &self,
        window: Option<&crate::model::TokenWindow>,
        tokens: &Tensor,
    ) -> Result<bool> {
        let ples: Vec<&PleLayer> = self.layers.iter().filter_map(|l| l.ple.as_ref()).collect();
        if ples.is_empty() || !self.device.is_vulkan() {
            return Ok(false);
        }
        let Some(staged) = self
            .ple_staged
            .lock()
            .expect("staged PLE rows poisoned")
            .buffers
            .get(&tokens.elem_count())
            .cloned()
        else {
            return Ok(false);
        };
        let gather = {
            let mut gather = self.ple_gather.lock().expect("PLE gather poisoned");
            match &*gather {
                Some(gather) => gather.clone(),
                None => {
                    let lookups = ples.iter().map(|ple| ple.lookup()).collect();
                    let started = Arc::new(super::ple::DecodeGather::new(
                        lookups,
                        ples[0].preceding_tokens(),
                    )?);
                    *gather = Some(started.clone());
                    started
                }
            }
        };
        gather.stage(window, tokens, &staged)?;
        Ok(true)
    }

    pub fn unstage_ple_rows(&self) {
        self.ple_staged
            .lock()
            .expect("staged PLE rows poisoned")
            .armed = None;
    }

    /// `input_ids` whose embeddings are `input_embeds`, at `positions` where they are not a running count.
    pub fn forward_prompt(
        &self,
        input_ids: &Tensor,
        input_embeds: Tensor,
        positions: Option<Tensor>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let hidden = self.prompt_hidden(input_ids, input_embeds, positions, ctx)?;
        self.score(&hidden, ctx)
    }

    fn prompt_hidden(
        &self,
        input_ids: &Tensor,
        input_embeds: Tensor,
        positions: Option<Tensor>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        // later chunks attend through the paged cache, so only the first needs a mask
        let attention_mask = if ctx.is_first_prompt_chunk() {
            if ctx.is_paged() {
                CausalMasker.make_causal_mask(
                    input_ids,
                    &ForwardMaskCache::Paged(ctx.seqlen_offsets()),
                    self.dtype,
                    &CausalMaskConfig::default(),
                )?
            } else {
                let hybrid_cache = self.cache.hybrid();
                CausalMasker.make_causal_mask(
                    input_ids,
                    &*hybrid_cache as &dyn PastKvLenCache,
                    self.dtype,
                    &CausalMaskConfig::default(),
                )?
            }
        } else {
            AttentionMask::None
        };
        let position_ids = match positions {
            Some(positions) => positions,
            None => {
                let (batch_size, seq_len) = input_ids.dims2()?;
                ctx.text_positions(input_ids.device(), seq_len)?
                    .ok_or_else(|| {
                        inference_tensor::Error::msg("Qwen3.5 is missing text positions")
                    })?
                    .reshape((batch_size, seq_len))?
            }
        };
        self.hidden(
            input_embeds,
            &attention_mask,
            &position_ids,
            ctx.seqlen_offsets(),
            ctx,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_embeds(
        &self,
        xs: Tensor,
        attention_mask: &AttentionMask,
        position_ids: &Tensor,
        seqlen_offsets: &[usize],
        ctx: &ModelForwardContext<'_>,
        visual_pos_masks: Option<&Tensor>,
        deepstack_visual_embeds: Option<&[Tensor]>,
    ) -> Result<Tensor> {
        let hidden = self.hidden(
            xs,
            attention_mask,
            position_ids,
            seqlen_offsets,
            ctx,
            visual_pos_masks,
            deepstack_visual_embeds,
        )?;
        self.score(&hidden, ctx)
    }

    // a joint head reads the hidden states later, with its options
    fn score(&self, hidden: &Tensor, ctx: &ModelForwardContext<'_>) -> Result<Tensor> {
        match self.joint_head {
            Some(_) => Ok(hidden.clone()),
            None => ctx.lm_head_scoring(&*self.lm_head, hidden, None),
        }
    }

    // the normed hidden states of the rows whose logits `ctx` asks for
    #[allow(clippy::too_many_arguments)]
    fn hidden(
        &self,
        mut xs: Tensor,
        attention_mask: &AttentionMask,
        position_ids: &Tensor,
        seqlen_offsets: &[usize],
        ctx: &ModelForwardContext<'_>,
        visual_pos_masks: Option<&Tensor>,
        deepstack_visual_embeds: Option<&[Tensor]>,
    ) -> Result<Tensor> {
        if self.hyper_streams > 1 {
            xs = xs.repeat((1, 1, self.hyper_streams))?;
        }
        let mut hybrid_cache = self.cache.hybrid();
        let checkpoint_lanes = hybrid_cache.checkpoint_lanes();
        let batch_size = xs.dim(0)?;
        let query_len = xs.dim(1)?;
        let recurrent_metadata = ctx.recurrent_metadata().cloned();
        let has_linear_attention = self
            .layer_types
            .iter()
            .any(|lt| matches!(lt, LayerType::LinearAttention));
        if has_linear_attention && recurrent_metadata.is_none() {
            inference_tensor::bail!(
                "Hybrid recurrent metadata is required for linear-attention layers."
            );
        }
        let packed_layout = if has_linear_attention {
            packed_gdn_layout(&xs, ctx)?
        } else {
            None
        };

        // Compute MRoPE cos/sin using first full-attention layer's rotary embedding, on that layer's device
        let cos_sin = {
            let first_attn_idx = self
                .layer_types
                .iter()
                .position(|lt| *lt == LayerType::FullAttention)
                .expect("No full attention layer found");
            let position_ids = &self.mapper.map(position_ids.clone(), first_attn_idx)?;
            match &self.layers[first_attn_idx].layer_impl {
                LayerImpl::FullAttention(attn) => match position_ids.rank() {
                    2 => attn
                        .rotary_emb
                        .compute_text_cos_sin(position_ids, xs.dtype())?,
                    3 => attn.rotary_emb.compute_cos_sin(position_ids, xs.dtype())?,
                    rank => {
                        inference_tensor::bail!("unexpected Qwen3.5 position rank {rank}")
                    }
                },
                _ => unreachable!(),
            }
        };

        let bidirectional = self.bidirectional_prompt && query_len > 1;
        let attention_mask = if bidirectional {
            // every row sees the whole prompt, which must then arrive in one pass with nothing cached before it
            if !ctx.is_first_prompt_chunk() || seqlen_offsets.iter().any(|&offset| offset > 0) {
                inference_tensor::bail!(
                    "a bidirectional Qwen3.5 prompt runs in one pass, without a cached prefix or chunks"
                );
            }
            AttentionMask::Custom(Tensor::zeros(
                (query_len, query_len),
                xs.dtype(),
                xs.device(),
            )?)
        } else {
            attention_mask.clone()
        };
        let bidirectional_flash = bidirectional.then(|| FlashParams {
            causal: false,
            ..ctx.flash_params().clone()
        });
        let flash_params = bidirectional_flash.as_ref().unwrap_or(ctx.flash_params());
        let attention_mask = DeviceMappedMask::new(attention_mask, &*self.mapper)?;
        let qsa_step = self.qsa_step(&xs, ctx)?;

        let speculative_gdn = checkpoint_lanes > 1
            && (1..=checkpoint_lanes).contains(&query_len)
            && recurrent_metadata.as_ref().is_some_and(|metadata| {
                metadata.batch_kind() == RecurrentBatchKind::SpeculativeDecode
            });
        let transition_gdn = speculative_gdn
            && hybrid_cache.uses_recurrent_transition_log()
            && query_len <= crate::cuda::gdn::GDN_SPEC_FUSED_MAX_TOKENS
            && self.supports_recurrent_speculative_transitions_with_cache(&hybrid_cache);
        if !transition_gdn && hybrid_cache.uses_recurrent_transition_log() {
            let has_slots = hybrid_cache
                .state_indices()
                .is_some_and(|slots| slots.elem_count() != 0);
            if !self.apply_pending_recurrent_transitions_for_current_batch(&hybrid_cache)?
                && has_slots
            {
                inference_tensor::bail!("Qwen3.5 pending recurrent transitions cannot be applied");
            }
        }
        let deferred_gdn = query_len == 1
            && crate::cuda::gdn::deferred_decode_batch_supported(batch_size)
            && packed_layout.is_none()
            && recurrent_metadata
                .as_ref()
                .is_some_and(|metadata| metadata.batch_kind() == RecurrentBatchKind::Decode)
            && hybrid_cache.uses_gdn_deferred_state();
        if !deferred_gdn && hybrid_cache.uses_gdn_deferred_state() {
            let has_slots = hybrid_cache
                .state_indices()
                .is_some_and(|slots| slots.elem_count() != 0);
            if has_slots && !self.flush_deferred_recurrent_state(&hybrid_cache, None)? {
                inference_tensor::bail!("Qwen3.5 deferred recurrent state cannot be materialized");
            }
        }
        let tree = ctx
            .paged_input_metadata()
            .and_then(|metadata| metadata.speculative_tree.clone());
        if tree.is_some() && has_linear_attention && !transition_gdn {
            inference_tensor::bail!("a Qwen3.5 tree verify needs the GDN transition log");
        }
        if let Some(tree) = &tree {
            tree.clear_kv();
        }
        let tree_parents_on = |device: &Device| -> Result<Option<Tensor>> {
            tree.as_ref()
                .map(|tree| tree.parents_on(device).cloned())
                .transpose()
        };
        let checkpoint_gdn = speculative_gdn
            && !transition_gdn
            && self.supports_recurrent_speculative_checkpoints_with_cache(&hybrid_cache);
        let gdn_checkpoint_lanes = if checkpoint_gdn { checkpoint_lanes } else { 1 };
        let store_spec_hidden = self.store_spec_hidden.load(Ordering::Relaxed);
        let stash_replay = should_stash_gdn_replay(
            checkpoint_gdn || transition_gdn,
            store_spec_hidden,
            query_len,
            recurrent_metadata
                .as_ref()
                .map(|metadata| metadata.batch_kind()),
            ctx.paged_input_metadata().is_some_and(|meta| {
                !meta.is_first_prompt_chunk && meta.num_cached_tokens.is_none()
            }),
        );
        let stash_gdn = stash_replay || (transition_gdn && store_spec_hidden);
        let mut gdn_stash = stash_gdn.then(|| GdnReplayStash {
            slots: recurrent_metadata
                .as_ref()
                .and_then(|meta| meta.state_indices_host())
                .map(|slots| slots.to_vec())
                .unwrap_or_default(),
            layers: Vec::new(),
        });

        let tap_layers = self
            .dflash_tap_layers
            .lock()
            .expect("dflash taps poisoned")
            .clone();
        let capture_taps = self.store_spec_hidden.load(Ordering::Relaxed) && !tap_layers.is_empty();
        let mut taps_all: Vec<Tensor> = Vec::with_capacity(tap_layers.len());

        // Precompute deepstack index tensors once to avoid repeated CPU-GPU syncs
        let deepstack_indices = if let Some(visual_pos_masks) = visual_pos_masks {
            let mask_flat: Vec<f32> = visual_pos_masks
                .to_device(&self.device)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1()?;
            let indices: Vec<u32> = mask_flat
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v > 0.0)
                .map(|(i, _)| {
                    u32::try_from(i).map_err(|_| {
                        inference_tensor::Error::msg(format!(
                            "visual position index {i} exceeds u32"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            if indices.is_empty() {
                None
            } else {
                let hidden = xs.dim(inference_tensor::D::Minus1)?;
                let n = indices.len();
                let idx = Tensor::from_vec(indices, (n,), &self.device)?;
                Some(idx.unsqueeze(1)?.repeat((1, hidden))?)
            }
        } else {
            None
        };

        let staged = self
            .ple_staged
            .lock()
            .expect("staged PLE rows poisoned")
            .armed
            .clone();
        let ple_tokens =
            |ple_layer: usize| match (&staged, ctx.decode_token_window(), ctx.token_window()) {
                (Some(rows), _, _) => Ok(PleTokens::Staged(rows.get(ple_layer)?)),
                (None, Some(window), _) => Ok(PleTokens::Device(window)),
                (None, None, Some(window)) => Ok(PleTokens::Host(window)),
                (None, None, None) => inference_tensor::bail!("PLE needs the batch's token window"),
            };
        if let Some(ple) = self.layers.iter().find_map(|layer| layer.ple.as_ref()) {
            let (batch, len, _) = xs.dims3()?;
            ple.gather_prompt_ahead(ple_tokens(0)?, len);
            #[cfg(feature = "cuda")]
            ple.gather_ahead(ple_tokens(0)?, batch, len)?;
            #[cfg(not(feature = "cuda"))]
            let _ = batch;
        }

        (|| -> Result<Tensor> {
            let mut normalized_x = None;
            let mut ple_layer = 0;
            for (i, layer) in self.layers.iter().enumerate() {
                xs = self.mapper.map(xs, i)?;
                if normalized_x
                    .as_ref()
                    .is_some_and(|prepared: &PreparedLayerInput| {
                        !prepared.device().same_device(xs.device())
                    })
                {
                    normalized_x = None;
                }
                if let Some(ple) = &layer.ple {
                    let tokens = ple_tokens(ple_layer)?;
                    ple_layer += 1;
                    // the one PLE state follows the layers' caches
                    let state = self.layer_types.len();
                    let indices =
                        hybrid_cache
                            .state_indices_for_layer(state)?
                            .ok_or_else(|| {
                                inference_tensor::Error::msg("PLE state has no recurrent slots")
                            })?;
                    let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(state)
                    else {
                        inference_tensor::bail!("PLE state is missing from the hybrid cache");
                    };
                    let keep_history =
                        self.store_spec_hidden.load(Ordering::Relaxed) && xs.dim(1)? > 1;
                    let (added, history) =
                        ple.forward(&xs, tokens, pool, &indices, keep_history)?;
                    if let Some(history) = history {
                        *self.ple_stash.lock().expect("ple stash poisoned") = Some(PleStash {
                            indices: indices.clone(),
                            history,
                        });
                    }
                    xs = (&xs + added)?;
                    normalized_x = None;
                }

                let layer_output = match &self.layer_types[i] {
                    LayerType::FullAttention => {
                        let Some(HybridLayerCache::Attention(kv_cache)) = hybrid_cache.get_mut(i)
                        else {
                            inference_tensor::bail!(
                                "Hybrid cache layer {i} is not attention for a full-attention layer."
                            );
                        };
                        let qsa_cache = match (&qsa_step, &layer.layer_impl) {
                            (Some(_), LayerImpl::FullAttention(attn)) => {
                                attn.indexer.as_ref().and_then(|indexer| {
                                    let layers = indexer.cache_layers();
                                    ctx.paged_layer(layers.raw)
                                        .zip(ctx.paged_layer(layers.pooled))
                                })
                            }
                            _ => None,
                        };
                        let qsa = qsa_step.as_ref().zip(qsa_cache.as_ref()).map(
                            |(step, (((k_cache, v_cache), _), ((pooled_k, pooled_v), _)))| {
                                QsaLayerInput {
                                    step,
                                    cache: (k_cache, v_cache),
                                    pooled: (pooled_k, pooled_v),
                                }
                            },
                        );
                        layer.forward_attention_output(
                            &xs,
                            normalized_x.as_ref(),
                            &attention_mask.get(xs.device()),
                            &cos_sin,
                            Some(kv_cache),
                            ctx.paged_layer(i),
                            flash_params,
                            qsa,
                        )?
                    }
                    LayerType::LinearAttention => {
                        let recurrent_metadata = recurrent_metadata.as_ref().expect(
                            "checked above: linear-attention layers require recurrent metadata",
                        );
                        let indices =
                            hybrid_cache.state_indices_for_layer(i)?.ok_or_else(|| {
                                inference_tensor::Error::msg(format!(
                                    "Hybrid cache layer {i} is missing recurrent state indices"
                                ))
                            })?;
                        let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(i)
                        else {
                            inference_tensor::bail!(
                                "Hybrid cache layer {i} is not recurrent for a linear-attention layer."
                            );
                        };
                        let stash_states = stash_replay
                            .then_some(())
                            .as_ref()
                            .map(|_| {
                                inference_tensor::Result::Ok((
                                    pool.gather_conv_state(&indices)?,
                                    pool.gather_recurrent_state(&indices)?,
                                ))
                            })
                            .transpose()?;

                        let mut gdn_cache = if packed_layout.is_some() {
                            GdnLayerCache::gathered(
                                pool.gather_conv_state(&indices)?,
                                pool.gather_recurrent_state(&indices)?,
                                pool.state_layout(),
                            )
                        } else {
                            GdnLayerCache::checkout(
                                pool,
                                &indices,
                                recurrent_metadata.state_indices_host(),
                            )?
                        };

                        let mut projected_stash = None;
                        let output = layer.forward_linear_with_stash(LinearForwardContext {
                            x: &xs,
                            normalized_x: normalized_x.as_ref(),
                            cache: &mut gdn_cache,
                            batch_kind: recurrent_metadata.batch_kind(),
                            checkpoint_lanes: if transition_gdn {
                                checkpoint_lanes
                            } else {
                                gdn_checkpoint_lanes
                            },
                            transition_checkpoints: transition_gdn,
                            packed_layout: packed_layout.as_ref(),
                            stash_out: gdn_stash.as_ref().map(|_| &mut projected_stash),
                            tree_parents: tree_parents_on(xs.device())?.as_ref(),
                        })?;
                        if let Some(stash) = gdn_stash.as_mut() {
                            let captured = projected_stash.ok_or_else(|| {
                                inference_tensor::Error::msg("GDN forward returned no stash")
                            })?;
                            let rollback = match (captured, stash_states) {
                                (
                                    GdnSpeculativeStash::Replay(projected),
                                    Some((conv_state, recurrent_state)),
                                ) => GdnLayerRollback::Replay {
                                    projected,
                                    conv_state,
                                    recurrent_state,
                                },
                                (GdnSpeculativeStash::Transition(transition), None) => {
                                    GdnLayerRollback::Transition(transition)
                                }
                                _ => inference_tensor::bail!(
                                    "GDN speculative capture mode does not match cache storage"
                                ),
                            };
                            stash.layers.push(GdnLayerStash {
                                layer_idx: i,
                                state_layout: pool.state_layout(),
                                rollback,
                            });
                        }

                        gdn_cache.commit(
                            pool,
                            &indices,
                            recurrent_metadata.state_indices_host(),
                        )?;
                        output
                    }
                };

                let deepstack = deepstack_indices
                    .as_ref()
                    .zip(deepstack_visual_embeds)
                    .filter(|(_, embeds)| i < embeds.len());
                if let Some((idx_expanded, embeds)) = deepstack {
                    xs = crate::decoder::qwen3_vl::deepstack_add(
                        layer_output.add()?,
                        idx_expanded,
                        &embeds[i],
                    )?;
                    normalized_x = None;
                } else if let Some(((read, output), next)) = layer_output.pending.as_ref().zip(
                    // a layer's n-gram embeddings join its input before the read, so it reads the written streams
                    self.layers
                        .get(i + 1)
                        .filter(|next| next.ple.is_none())
                        .and_then(|next| match &next.norms {
                            LayerNorms::Hyper { attention, .. } => Some(attention),
                            LayerNorms::Rms { .. } => None,
                        }),
                ) {
                    let (written, read) =
                        next.read_written(read, &layer_output.residual, output)?;
                    xs = written;
                    normalized_x = Some(PreparedLayerInput::Hyper(read));
                } else {
                    let next_layer = self.layers.get(i + 1);
                    let next_norm = match next_layer {
                        Some(next) => next.norms.input_norm(),
                        None => self.norm.rms(),
                    };
                    if let Some(next_norm) = next_norm.filter(|norm| {
                        norm.weight()
                            .device()
                            .same_device(layer_output.residual.device())
                    }) {
                        let plan = next_layer
                            .filter(|_| packed_layout.is_none())
                            .and_then(|next| next.input_quantization_plan(&layer_output.residual));
                        let (hidden, prepared) = layer_output.add_and_prepare(next_norm, plan)?;
                        xs = hidden;
                        normalized_x = Some(prepared);
                    } else {
                        xs = layer_output.add()?;
                        normalized_x = None;
                    }
                }
                if capture_taps && tap_layers.contains(&i) {
                    taps_all.push(
                        self.mapper
                            .cast_nm_device(&self.dflash_tap(i, &xs)?, false)?,
                    );
                }
            }
            if self.store_spec_hidden.load(Ordering::Relaxed) {
                *self.gdn_replay_stash.lock().expect("gdn stash poisoned") = gdn_stash;
            }
            let store_spec = self.store_spec_hidden.load(Ordering::Relaxed);
            // an MTP head over hyper-connections reads the streams before the mixer
            let streams = (store_spec && self.hyper_streams > 1)
                .then(|| self.mapper.cast_nm_device(&xs, false))
                .transpose()?;
            let xs = match normalized_x {
                Some(prepared) if prepared.device().same_device(&self.device) => prepared
                    .dense()
                    .expect("final normalized model input must remain dense")
                    .clone(),
                _ => self
                    .norm
                    .forward(&self.mapper.cast_nm_device(&xs, false)?)?,
            };
            if store_spec {
                let full_capture = if recurrent_metadata
                    .as_ref()
                    .is_some_and(|metadata| metadata.batch_kind() == RecurrentBatchKind::Prefill)
                {
                    let positions = position_ids.to_device(&self.device)?;
                    let positions = match positions.rank() {
                        2 | 3 => positions,
                        rank => inference_tensor::bail!("unexpected Qwen3.5 position rank {rank}"),
                    };
                    Some(SpecCapture {
                        hidden: streams.clone().unwrap_or_else(|| xs.clone()),
                        positions,
                        taps: taps_all.clone(),
                    })
                } else {
                    None
                };
                *self
                    .last_full_capture
                    .lock()
                    .expect("spec capture poisoned") = full_capture;
            }
            let xs = ctx.logits(&xs)?;
            if store_spec {
                let positions = position_ids.to_device(&self.device)?;
                let positions = match positions.rank() {
                    2 => ctx.logits(&positions.unsqueeze(D::Minus1)?)?.squeeze(2)?,
                    3 => {
                        let positions = positions.permute((1, 2, 0))?.contiguous()?;
                        ctx.logits(&positions)?.permute((2, 0, 1))?.contiguous()?
                    }
                    rank => inference_tensor::bail!("unexpected Qwen3.5 position rank {rank}"),
                };
                let taps = taps_all
                    .iter()
                    .map(|t| ctx.logits(t))
                    .collect::<Result<Vec<_>>>()?;
                let hidden = match &streams {
                    Some(streams) => ctx.logits(streams)?,
                    None => xs.clone(),
                };
                *self
                    .last_spec_capture
                    .lock()
                    .expect("spec capture poisoned") = Some(SpecCapture {
                    hidden,
                    positions,
                    taps,
                });
            }
            *self.last_tree_step.lock().expect("tree step poisoned") = tree.clone();
            Ok(xs)
        })()
    }
}

impl IsqModel for Qwen3_5TextModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_lm = match self.weight_prefix {
            TextWeightPrefix::LanguageModelModel => uvb.pp("language_model").pp("model"),
            TextWeightPrefix::ModelLanguageModel => uvb.pp("model").pp("language_model"),
            TextWeightPrefix::Model => uvb.pp("model"),
        };
        uvb_lm.pp("embed_tokens").add(&self.embed_tokens);
        match &self.norm {
            OutputNorm::Rms(norm) => uvb_lm.pp("norm").add(norm),
            OutputNorm::Mixer(mixer) => {
                mixer.residual_tensors(&uvb_lm.pp("hyper_connection_mixer"))
            }
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_lm.pp("layers").pp(layer_idx);
            match &layer.norms {
                LayerNorms::Rms {
                    input,
                    post_attention,
                } => {
                    uvb_l.pp("input_layernorm").add(input);
                    uvb_l.pp("post_attention_layernorm").add(post_attention);
                }
                LayerNorms::Hyper { attention, mlp } => {
                    attention.residual_tensors(&uvb_l.pp("attn_hyper_connection"));
                    mlp.residual_tensors(&uvb_l.pp("mlp_hyper_connection"));
                }
            }

            match &layer.layer_impl {
                LayerImpl::FullAttention(attn) => {
                    uvb_l.pp("self_attn").pp("q_norm").add(&attn.q_norm);
                    uvb_l.pp("self_attn").pp("k_norm").add(&attn.k_norm);
                    if let Some(indexer) = &attn.indexer {
                        indexer.residual_tensors(&uvb_l.pp("self_attn").pp("indexer"));
                    }
                }
                LayerImpl::LinearAttention(gdn) => {
                    uvb_l
                        .pp("linear_attn")
                        .add_tensor("conv1d.weight", gdn.conv1d_weight.clone());
                    uvb_l
                        .pp("linear_attn")
                        .add_tensor("dt_bias", gdn.dt_bias.clone());
                    uvb_l
                        .pp("linear_attn")
                        .add_tensor("A_log", gdn.a_log.clone());
                    uvb_l
                        .pp("linear_attn")
                        .pp("norm")
                        .add_tensor("weight", gdn.norm.weight.clone());
                }
            }
            layer.mlp.residual_tensors(&uvb_l.pp("mlp"));
            if let Some(ple) = &layer.ple {
                ple.residual_tensors(&uvb_l.pp("ple"));
            }
        }
        if let Some(mtp) = &self.mtp {
            mtp.residual_tensors(&uvb);
        }
        if self.class_head {
            uvb.pp(inference_nn::decision::CLASS_HEAD)
                .add(&self.lm_head);
        }

        uvb.to_safetensors()
    }
}

const SUPPORTS_DECODE_GRAPHS: bool = true;

impl crate::model::Backbone for Qwen3_5TextModel {
    fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens(ids)
    }

    fn hidden_rows(&self, rows: Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let (batch, len, _) = rows.dims3()?;
        let ids = Tensor::zeros((batch, len), DType::U32, rows.device())?;
        self.prompt_hidden(&ids, rows, None, ctx)
    }

    fn head(&self) -> &dyn QuantMethod {
        &*self.lm_head
    }
}

impl Qwen3_5TextModel {
    /// The joint head's option scores over the prompt's normed hidden states, with the output embeddings of the
    /// option tokens as its lexical input.
    fn run_joint_head(&self, hidden: &Tensor, layout: &JointLayout) -> Result<Vec<f32>> {
        let Some(head) = &self.joint_head else {
            inference_tensor::bail!("this model has no joint decision head");
        };
        let device = self.lm_head.dtype_and_device().1;
        let ids = layout
            .options
            .iter()
            .flat_map(|(_, span)| layout.tokens[span.clone()].iter().copied())
            .collect::<Vec<_>>();
        let ids = Tensor::new(ids, &device)?;
        let lexical = match self.lm_head.get_qtensor() {
            Some(qtensor) => qtensor.embedding(&ids)?,
            None => self.lm_head.dequantize_w()?.index_select(&ids, 0)?,
        };
        head.forward(&hidden.to_device(&device)?, &lexical, layout)
    }
}

impl NormalModel for Qwen3_5TextModel {
    fn joint_decision(&self, hidden: &Tensor, layout: &JointLayout) -> Result<Vec<f32>> {
        self.run_joint_head(hidden, layout)
    }

    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward_prompt(input_ids, self.embed_tokens(input_ids)?, None, ctx)
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn cache(&self) -> &EitherCache {
        &self.cache
    }

    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        self.rebuild
            .as_ref()
            .map(|_| self as &dyn crate::model::LayerStream)
    }

    fn backbone(&self) -> Option<&dyn crate::model::Backbone> {
        // those read more than embeddings, or are no language model
        let plain = !self.has_ple() && self.qsa.is_none() && self.joint_head.is_none();
        plain.then_some(self as &dyn crate::model::Backbone)
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.cfg
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.paged_kv_config()
    }

    fn supports_packed_prefill(&self) -> bool {
        // PLE pairs each batch row with its own token history; packed varlen attention is causal only
        !self.has_ple() && !self.bidirectional_prompt
    }

    fn bidirectional_prompt(&self) -> bool {
        self.bidirectional_prompt
    }

    fn supports_decode_graphs(&self) -> bool {
        SUPPORTS_DECODE_GRAPHS
    }

    fn stage_decode_window(&self, window: &crate::model::TokenWindow) -> Result<bool> {
        self.stage_ple_rows(window)
    }

    fn unstage_decode_window(&self) {
        self.unstage_ple_rows();
    }

    fn stage_decode_window_after(
        &self,
        window: Option<&crate::model::TokenWindow>,
        tokens: &Tensor,
    ) -> Result<bool> {
        self.stage_ple_rows_after(window, tokens)
    }

    fn token_window(&self) -> Option<usize> {
        let ple = self
            .layers
            .iter()
            .find_map(|layer| layer.ple.as_ref())
            .map(PleLayer::preceding_tokens);
        // QSA reads each row's start and length from the window too
        ple.or(self.qsa.is_some().then_some(0))
    }

    // Qwen4 and Flash-Next (QSA's models): measured and checked under replay
    fn replays_vulkan_decode(&self) -> bool {
        self.qsa.is_some()
    }

    fn before_vulkan_replay(&self) -> Result<()> {
        self.layers
            .iter()
            .try_for_each(|layer| layer.mlp.before_vulkan_replay())
    }

    fn after_vulkan_replay(&self, capture: u64) -> Result<()> {
        self.layers
            .iter()
            .try_for_each(|layer| layer.mlp.after_vulkan_replay(capture))
    }
}

impl AnyMoeBaseModelMixin for Qwen3_5TextModel {}

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda")]
    use inference_nn::skip_without_cuda;
    use inference_tensor::{DType, Device, Tensor};

    use super::{
        GdnLayerRollback, GdnLayerStash, GdnReplayBatch, GdnReplayStash, PleStash, SpecCapture,
        SpecGraphState, gdn_transition_keep_rows, group_gdn_replay_batches,
        recurrent_checkpoint_devices_supported, refresh_gdn_stash_slots, should_stash_gdn_replay,
        terminal_gdn_transition_slots,
    };
    use crate::{
        gdn::RecurrentBatchKind,
        gdn::{GdnForwardStash, GdnTransitionStash},
        kv_cache::RecurrentStateLayout,
        speculative::SpeculativeGraphState,
    };

    use super::SUPPORTS_DECODE_GRAPHS;

    #[test]
    fn gdn_replay_batches_group_by_prefix_and_preserve_row_order() {
        let batches =
            group_gdn_replay_batches(&[(3, 4), (0, 2), (2, 4), (1, 1)], &[40, 41, 42, 43]).unwrap();
        assert_eq!(
            batches,
            vec![
                GdnReplayBatch {
                    keep_rows: 1,
                    batch_indices: vec![1],
                    slots: vec![41],
                },
                GdnReplayBatch {
                    keep_rows: 2,
                    batch_indices: vec![0],
                    slots: vec![40],
                },
                GdnReplayBatch {
                    keep_rows: 4,
                    batch_indices: vec![3, 2],
                    slots: vec![43, 42],
                },
            ]
        );
    }

    #[test]
    fn gdn_replay_batches_allow_an_all_accepted_empty_set() {
        assert!(group_gdn_replay_batches(&[], &[10, 11]).unwrap().is_empty());
    }

    #[test]
    fn gdn_graph_stash_slot_refresh_preserves_real_batch() {
        let mut stash = GdnReplayStash {
            slots: vec![1, 2, 3],
            layers: Vec::new(),
        };

        refresh_gdn_stash_slots(&mut stash, &[10, 11, 12, u32::MAX, u32::MAX]).unwrap();
        assert_eq!(stash.slots, [10, 11, 12]);
        assert!(refresh_gdn_stash_slots(&mut stash, &[20, 21]).is_err());
        assert_eq!(stash.slots, [10, 11, 12]);
    }

    #[test]
    fn terminal_transition_rows_select_exact_slots() {
        use crate::speculative::SpeculativeCommitRow;

        let rows = [
            SpeculativeCommitRow {
                seq_id: 2,
                batch_idx: 2,
                keep_rows: 3,
                accepted_all: true,
                terminal: true,
            },
            SpeculativeCommitRow {
                seq_id: 0,
                batch_idx: 0,
                keep_rows: 1,
                accepted_all: false,
                terminal: false,
            },
            SpeculativeCommitRow {
                seq_id: 1,
                batch_idx: 1,
                keep_rows: 2,
                accepted_all: false,
                terminal: true,
            },
        ];
        assert_eq!(
            terminal_gdn_transition_slots(&rows, &[10, 11, 12]).unwrap(),
            vec![12, 11]
        );
        assert!(terminal_gdn_transition_slots(&rows, &[10, 11]).is_err());
    }

    #[test]
    fn transition_commit_rows_require_a_unique_exact_cover() {
        use crate::speculative::SpeculativeCommitRow;

        let row = |batch_idx, keep_rows| SpeculativeCommitRow {
            seq_id: batch_idx,
            batch_idx,
            keep_rows,
            accepted_all: false,
            terminal: false,
        };
        assert_eq!(
            gdn_transition_keep_rows(&[row(2, 3), row(0, 1), row(1, 2)], 3, 8).unwrap(),
            vec![1, 2, 3]
        );
        assert!(gdn_transition_keep_rows(&[row(0, 1), row(2, 3)], 3, 8).is_err());
        assert!(gdn_transition_keep_rows(&[row(0, 1), row(0, 2), row(2, 3)], 3, 8).is_err());
        assert!(gdn_transition_keep_rows(&[row(0, 0)], 1, 8).is_err());
        assert!(gdn_transition_keep_rows(&[row(0, 9)], 1, 8).is_err());
    }

    #[test]
    fn recurrent_checkpoint_device_gate_rejects_cpu_placement() {
        assert!(!recurrent_checkpoint_devices_supported(&[Device::Cpu]));
    }

    #[test]
    fn gdn_replay_stash_is_only_created_for_fallback_speculative_decode() {
        assert!(should_stash_gdn_replay(
            false,
            true,
            8,
            Some(RecurrentBatchKind::SpeculativeDecode),
            true,
        ));
        for (
            native_speculative_commit,
            store_spec_hidden,
            query_len,
            batch_kind,
            continuation_without_cache,
        ) in [
            (
                true,
                true,
                8,
                Some(RecurrentBatchKind::SpeculativeDecode),
                true,
            ),
            (
                false,
                false,
                8,
                Some(RecurrentBatchKind::SpeculativeDecode),
                true,
            ),
            (
                false,
                true,
                1,
                Some(RecurrentBatchKind::SpeculativeDecode),
                true,
            ),
            (false, true, 512, Some(RecurrentBatchKind::Prefill), true),
            (false, true, 8, Some(RecurrentBatchKind::Decode), true),
            (false, true, 8, None, true),
            (
                false,
                true,
                8,
                Some(RecurrentBatchKind::SpeculativeDecode),
                false,
            ),
        ] {
            assert!(!should_stash_gdn_replay(
                native_speculative_commit,
                store_spec_hidden,
                query_len,
                batch_kind,
                continuation_without_cache,
            ));
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn recurrent_checkpoint_device_gate_rejects_mixed_placement() -> inference_tensor::Result<()> {
        skip_without_cuda!();
        let cuda = Device::new_cuda(0)?;
        assert!(recurrent_checkpoint_devices_supported(
            std::slice::from_ref(&cuda)
        ));
        assert!(!recurrent_checkpoint_devices_supported(&[
            cuda,
            Device::Cpu
        ]));
        Ok(())
    }

    #[test]
    fn speculative_graph_state_narrows_a_bucket_to_the_live_batch() {
        let device = Device::Cpu;
        let mrope_capture = || SpecCapture {
            hidden: Tensor::zeros((16, 8, 32), DType::F32, &device).unwrap(),
            positions: Tensor::zeros((3, 16, 8), DType::U32, &device).unwrap(),
            taps: vec![Tensor::zeros((16, 8, 32), DType::F32, &device).unwrap()],
        };
        let text_capture = || SpecCapture {
            hidden: Tensor::zeros((16, 8, 32), DType::F32, &device).unwrap(),
            positions: Tensor::zeros((16, 8), DType::U32, &device).unwrap(),
            taps: vec![Tensor::zeros((16, 8, 32), DType::F32, &device).unwrap()],
        };
        let state = SpecGraphState {
            tree_step: None,
            spec_capture: Some(text_capture()),
            full_capture: Some(mrope_capture()),
            gdn_stash: Some(GdnReplayStash {
                slots: (0..16).collect(),
                layers: vec![GdnLayerStash {
                    layer_idx: 2,
                    rollback: GdnLayerRollback::Replay {
                        projected: GdnForwardStash {
                            mixed_qkv: Tensor::zeros((16, 8, 24), DType::F32, &device).unwrap(),
                            convolved_qkv: Tensor::zeros((16, 8, 24), DType::F32, &device).unwrap(),
                            b: Tensor::zeros((16, 8, 4), DType::F32, &device).unwrap(),
                            a: Tensor::zeros((16, 8, 4), DType::F32, &device).unwrap(),
                        },
                        conv_state: Tensor::zeros((16, 24, 4), DType::F32, &device).unwrap(),
                        recurrent_state: Tensor::zeros((16, 2, 3, 4), DType::F32, &device).unwrap(),
                    },
                    state_layout: RecurrentStateLayout::GdnValueMajor,
                }],
            }),
            ple_stash: Some(PleStash {
                indices: Tensor::zeros(16, DType::U32, &device).unwrap(),
                history: Tensor::zeros((16, 6, 8), DType::F32, &device).unwrap(),
            }),
        };

        let state = state.for_real_batch(9).unwrap();
        let state = state.as_any().downcast_ref::<SpecGraphState>().unwrap();

        let ple = state.ple_stash.as_ref().unwrap();
        assert_eq!(ple.indices.dims(), &[9]);
        assert_eq!(ple.history.dims(), &[9, 6, 8]);
        let text_capture = state.spec_capture.as_ref().unwrap();
        assert_eq!(text_capture.hidden.dims(), &[9, 8, 32]);
        assert_eq!(text_capture.positions.dims(), &[9, 8]);
        assert_eq!(text_capture.taps[0].dims(), &[9, 8, 32]);
        let mrope_capture = state.full_capture.as_ref().unwrap();
        assert_eq!(mrope_capture.hidden.dims(), &[9, 8, 32]);
        assert_eq!(mrope_capture.positions.dims(), &[3, 9, 8]);
        assert_eq!(mrope_capture.taps[0].dims(), &[9, 8, 32]);
        let stash = state.gdn_stash.as_ref().unwrap();
        assert_eq!(stash.slots, (0..9).collect::<Vec<_>>());
        let layer = &stash.layers[0];
        let GdnLayerRollback::Replay {
            projected,
            conv_state,
            recurrent_state,
        } = &layer.rollback
        else {
            panic!("expected replay stash")
        };
        assert_eq!(projected.mixed_qkv.dims(), &[9, 8, 24]);
        assert_eq!(projected.convolved_qkv.dims(), &[9, 8, 24]);
        assert_eq!(projected.b.dims(), &[9, 8, 4]);
        assert_eq!(projected.a.dims(), &[9, 8, 4]);
        assert_eq!(conv_state.dims(), &[9, 24, 4]);
        assert_eq!(recurrent_state.dims(), &[9, 2, 3, 4]);
    }

    #[test]
    fn speculative_graph_state_narrows_direct_transition_slots() {
        let state = SpecGraphState {
            tree_step: None,
            spec_capture: None,
            full_capture: None,
            gdn_stash: Some(GdnReplayStash {
                slots: (0..16).collect(),
                layers: vec![GdnLayerStash {
                    layer_idx: 2,
                    rollback: GdnLayerRollback::Transition(GdnTransitionStash),
                    state_layout: RecurrentStateLayout::GdnValueMajor,
                }],
            }),
            ple_stash: None,
        };

        let state = state.for_real_batch(9).unwrap();
        let state = state.as_any().downcast_ref::<SpecGraphState>().unwrap();
        let stash = state.gdn_stash.as_ref().unwrap();
        assert_eq!(stash.slots, (0..9).collect::<Vec<_>>());
        let GdnLayerRollback::Transition(_) = &stash.layers[0].rollback else {
            panic!("expected transition stash")
        };
        assert!(state.tensors().is_empty());
    }

    #[test]
    fn speculative_graph_state_rejects_a_larger_live_batch() {
        let state = SpecGraphState {
            tree_step: None,
            spec_capture: None,
            full_capture: None,
            gdn_stash: Some(GdnReplayStash {
                slots: vec![10],
                layers: Vec::new(),
            }),
            ple_stash: None,
        };
        assert!(state.for_real_batch(2).is_err());
    }

    #[test]
    fn text_architecture_supports_decode_graphs() {
        const _: () = assert!(SUPPORTS_DECODE_GRAPHS);
    }
}
