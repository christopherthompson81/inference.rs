use crate::attention::FlashParams;
use crate::paged_attention::PagedAttentionInputMetadata;
use std::{collections::HashMap, sync::Arc};

use inference_quant::{
    ColumnParallelLayer, QuantMethod, ReplicatedLayer, RowParallelLayer, ShardedVarBuilder, softcap,
};
use inference_tensor::{DType, Device, Module, Result, Tensor};

use super::config::{TextAttentionType, TextConfig};
use super::speculative::SpecState;
use crate::gdn::RecurrentBatchKind;
use crate::{
    amoe::{AnyMoeBaseModelMixin, AnyMoeLoraTarget, MlpLayer},
    attention::{AttentionMask, SdpaParams, flash_backend_supports},
    device_map::{DeviceMappedMask, DeviceMapper},
    kv_cache::{EitherCache, KvCache, NormalCache, NormalCacheType},
    layers::{
        CausalMaskConfig, CausalMasker, GemmaRmsNorm, Mlp, RotaryEmbedding, Sdpa,
        embedding_with_legacy_tied_uqff,
    },
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata},
    ops::rms_norm,
    paged_attention::{
        AttentionImplementation, ModelConfigLike, ModelConfigMetadata, PagedAttention,
        PrefixPrefillAttentionFeatures, WindowedModelConfig,
    },
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
};

// transformers' norms in f32; the fused kernel the model runs computes the same in f32 and rounds once
#[cfg(test)]
fn rms_norm_f32(xs: &Tensor, weight: Option<(&Tensor, bool)>, eps: f64) -> Result<Tensor> {
    let dtype = xs.dtype();
    let xs = xs.to_dtype(DType::F32)?;
    let variance = xs.sqr()?.mean_keepdim(inference_tensor::D::Minus1)?;
    let inv_rms = (&variance + eps)?.recip()?.sqrt()?;
    let mut xs = xs.broadcast_mul(&inv_rms)?;
    if let Some((weight, centered)) = weight {
        let weight = weight.to_dtype(DType::F32)?;
        xs = if centered {
            xs.broadcast_mul(&(&weight + 1.0)?)?
        } else {
            xs.broadcast_mul(&weight)?
        };
    }
    xs.to_dtype(dtype)
}

// a weightless norm through the fused kernel: its weight is all ones
fn unit_rms_norm(xs: &Tensor, unit: &Tensor, eps: f64) -> Result<Tensor> {
    if unit.device().same_device(xs.device()) {
        rms_norm(xs, unit, eps as f32)
    } else {
        rms_norm(xs, &unit.to_device(xs.device())?, eps as f32)
    }
}

fn transform_output_logits(logits: &Tensor, multiplier: f64, softcap_value: f64) -> Result<Tensor> {
    let dtype = logits.dtype();
    softcap(&(logits * multiplier)?, softcap_value as f32)?.to_dtype(dtype)
}

#[derive(Debug, Clone)]
struct MuseRmsNorm {
    weight: Tensor,
    eps: f64,
}

impl MuseRmsNorm {
    fn new(size: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(size, "weight")?,
            eps,
        })
    }

    fn original_weight(&self) -> &Tensor {
        &self.weight
    }
}

impl Module for MuseRmsNorm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        rms_norm(xs, &self.weight, self.eps as f32)
    }
}

fn cache_types(
    layer_types: &[TextAttentionType],
    sliding_window: usize,
    max_position_embeddings: usize,
) -> Vec<NormalCacheType> {
    layer_types
        .iter()
        .map(|layer_type| match layer_type {
            TextAttentionType::SlidingAttention => NormalCacheType::SlidingWindow {
                window: sliding_window,
            },
            TextAttentionType::FullAttention => NormalCacheType::Normal {
                max_seq_len: max_position_embeddings,
            },
        })
        .collect()
}

fn model_config_metadata(cfg: &TextConfig, world_size: usize) -> ModelConfigMetadata {
    ModelConfigMetadata {
        max_seq_len: cfg.max_position_embeddings,
        num_layers: cfg.num_hidden_layers,
        hidden_size: cfg.hidden_size,
        num_attn_heads: cfg.num_attention_heads / world_size,
        num_kv_heads: (cfg.num_key_value_heads / world_size).max(1),
        // the windowed layers' tables; the full-attention layers read `full_block_tables`
        sliding_window: Some(cfg.sliding_window),
        k_head_dim: cfg.head_dim,
        v_head_dim: cfg.head_dim,
        kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
    }
}

struct Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    gate_proj: Arc<dyn QuantMethod>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    qk_norm_eps: f64,
    qk_unit: Tensor,
    rotary_emb: Option<Arc<RotaryEmbedding>>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
}

struct AttentionForward<'a> {
    attention_mask: &'a AttentionMask,
    sliding_attention_mask: &'a AttentionMask,
    metadata: Option<((Tensor, Tensor), &'a PagedAttentionInputMetadata)>,
    flash_params: &'a FlashParams,
    positions: Option<Tensor>,
}

impl Attention {
    fn new(
        rotary_emb: Option<Arc<RotaryEmbedding>>,
        cfg: &TextConfig,
        layer_type: TextAttentionType,
        vb: ShardedVarBuilder,
        paged_attn: Option<PagedAttention>,
        comm: &Arc<inference_quant::Comm>,
        qk_unit: Tensor,
    ) -> Result<Self> {
        let hidden_size = cfg.hidden_size;
        let query_size = cfg.num_attention_heads * cfg.head_dim;
        let kv_size = cfg.num_key_value_heads * cfg.head_dim;
        let q_proj = ColumnParallelLayer::new(
            hidden_size,
            query_size,
            &cfg.quantization_config,
            cfg.attention_bias,
            comm,
            vb.pp("q_proj"),
        )?;
        let kv_shard =
            inference_quant::compute_kv_shard(cfg.num_key_value_heads, cfg.head_dim, comm)?;
        let k_proj = ColumnParallelLayer::new_with_shard(
            hidden_size,
            kv_size,
            &cfg.quantization_config,
            cfg.attention_bias,
            comm,
            kv_shard,
            vb.pp("k_proj"),
        )?;
        let v_proj = ColumnParallelLayer::new_with_shard(
            hidden_size,
            kv_size,
            &cfg.quantization_config,
            cfg.attention_bias,
            comm,
            kv_shard,
            vb.pp("v_proj"),
        )?;
        let o_proj = RowParallelLayer::new(
            query_size,
            hidden_size,
            &cfg.quantization_config,
            cfg.attention_bias,
            comm,
            vb.pp("o_proj"),
        )?;
        let gate_proj = ColumnParallelLayer::new(
            hidden_size,
            query_size,
            &cfg.quantization_config,
            false,
            comm,
            vb.pp("gate_proj"),
        )?;
        let sliding_window =
            (layer_type == TextAttentionType::SlidingAttention).then_some(cfg.sliding_window);
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            num_heads: cfg.num_attention_heads / comm.world_size(),
            num_kv_heads: (cfg.num_key_value_heads / comm.world_size()).max(1),
            head_dim: cfg.head_dim,
            qk_norm_eps: cfg.rms_norm_eps,
            qk_unit,
            rotary_emb,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: inference_quant::compute_n_kv_groups(
                    cfg.num_key_value_heads,
                    cfg.num_attention_heads,
                    comm,
                )?,
                softcap: None,
                // fold `qk_scale_factor` into softmax_scale (RoPE is linear and K is unscaled)
                softmax_scale: (cfg.qk_scale_factor as f32) / (cfg.head_dim as f32).sqrt(),
                sliding_window,
                sinks: None,
                chunk: None,
            },
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut KvCache,
        args: AttentionForward<'_>,
    ) -> Result<Tensor> {
        let AttentionForward {
            attention_mask,
            sliding_attention_mask,
            metadata,
            flash_params,
            positions,
        } = args;
        let (batch_size, query_len, _) = xs.dims3()?;
        let (q, k, v) =
            crate::ops::qkv_projections(xs, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;
        // norm on contiguous `(b, q_len, heads, head_dim)` before transposing to avoid per-layer copies
        let q = unit_rms_norm(
            &q.reshape((batch_size, query_len, self.num_heads, self.head_dim))?,
            &self.qk_unit,
            self.qk_norm_eps,
        )?;
        let k = unit_rms_norm(
            &k.reshape((batch_size, query_len, self.num_kv_heads, self.head_dim))?,
            &self.qk_unit,
            self.qk_norm_eps,
        )?;
        let (mut q, mut k, v) = if query_len == 1 {
            (
                q.reshape((batch_size, self.num_heads, query_len, self.head_dim))?,
                k.reshape((batch_size, self.num_kv_heads, query_len, self.head_dim))?,
                v.reshape((batch_size, self.num_kv_heads, query_len, self.head_dim))?,
            )
        } else {
            (
                q.transpose(1, 2)?,
                k.transpose(1, 2)?,
                v.reshape((batch_size, query_len, self.num_kv_heads, self.head_dim))?
                    .transpose(1, 2)?,
            )
        };
        if let Some(rotary_emb) = &self.rotary_emb {
            let positions = positions.as_ref().ok_or_else(|| {
                inference_tensor::Error::msg("missing Muse-Glimmer RoPE positions")
            })?;
            (q, k) = rotary_emb.forward(&q, &k, positions)?;
        }

        let mask = if self.sdpa_params.sliding_window.is_some() {
            sliding_attention_mask
        } else {
            attention_mask
        };
        let q = q.contiguous()?;
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        let mut attention_output = match &self.paged_attn {
            Some(paged_attn) => match metadata {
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
                    if matches!(mask, AttentionMask::None) {
                        y.transpose(1, 2)?
                    } else {
                        y
                    }
                }
                Some(((key_cache, value_cache), input_metadata)) => paged_attn.forward(
                    &q,
                    &k,
                    &v,
                    mask,
                    Some(key_cache),
                    Some(value_cache),
                    input_metadata,
                    &self.sdpa_params,
                    Some(flash_params),
                )?,
                None => {
                    let input_metadata = PagedAttentionInputMetadata::dummy(q.device())?;
                    assert!(!matches!(mask, AttentionMask::None));
                    paged_attn.forward(
                        &q,
                        &k,
                        &v,
                        mask,
                        None,
                        None,
                        &input_metadata,
                        &self.sdpa_params,
                        Some(flash_params),
                    )?
                }
            },
            None => {
                let (k, v) = kv_cache.append(&k, &v)?;
                Sdpa.run_attention(
                    &q,
                    &k.contiguous()?,
                    &v.contiguous()?,
                    mask,
                    Some(flash_params),
                    &self.sdpa_params,
                )?
            }
        };

        attention_output = if !matches!(mask, AttentionMask::None) {
            attention_output
                .transpose(1, 2)?
                .reshape((batch_size, query_len, ()))?
        } else {
            attention_output.reshape((batch_size, query_len, ()))?
        };
        let gate = inference_tensor::nn::ops::sigmoid(&self.gate_proj.forward(xs)?)?;
        self.o_proj.forward(&attention_output.broadcast_mul(&gate)?)
    }
}

struct DecoderLayer {
    self_attn: Attention,
    mlp: Box<dyn MlpLayer>,
    input_layernorm: GemmaRmsNorm,
    post_attention_layernorm: GemmaRmsNorm,
    pre_feedforward_layernorm: GemmaRmsNorm,
    post_feedforward_layernorm: GemmaRmsNorm,
}

struct DecoderLayerLoad<'a> {
    cfg: &'a TextConfig,
    mapper: &'a dyn DeviceMapper,
    layer_idx: usize,
    loading_isq: bool,
    paged_attn: Option<PagedAttention>,
    layer_type: TextAttentionType,
    comm: &'a Arc<inference_quant::Comm>,
}

impl DecoderLayer {
    fn new(
        rotary_emb: Option<Arc<RotaryEmbedding>>,
        vb: ShardedVarBuilder,
        args: DecoderLayerLoad<'_>,
    ) -> Result<Self> {
        let DecoderLayerLoad {
            cfg,
            mapper,
            layer_idx,
            loading_isq,
            paged_attn,
            layer_type,
            comm,
        } = args;
        // the norms' builder sits on the layer's device even while ISQ loads the projections on the host
        let norm_vb = mapper.set_device(layer_idx, vb.clone(), false);
        let qk_unit = Tensor::ones(cfg.head_dim, norm_vb.dtype(), norm_vb.device())?;
        let self_attn = Attention::new(
            rotary_emb,
            cfg,
            layer_type,
            mapper.set_device(layer_idx, vb.pp("self_attn"), loading_isq),
            paged_attn,
            comm,
            qk_unit,
        )?;
        let mlp = Mlp::new(
            mapper.set_device(layer_idx, vb.pp("mlp"), loading_isq),
            cfg.hidden_size,
            cfg.intermediate_size,
            &cfg.quantization_config,
            cfg.hidden_activation,
            comm,
        )?;
        let norm = |name: &str, eps| {
            GemmaRmsNorm::new(
                cfg.hidden_size,
                eps,
                mapper.set_device(layer_idx, vb.pp(name), false),
            )
        };
        Ok(Self {
            self_attn,
            mlp: Box::new(mlp),
            input_layernorm: norm("input_layernorm", cfg.rms_norm_eps)?,
            post_attention_layernorm: norm("post_attention_layernorm", cfg.post_norm_eps)?,
            pre_feedforward_layernorm: norm("pre_feedforward_layernorm", cfg.rms_norm_eps)?,
            post_feedforward_layernorm: norm("post_feedforward_layernorm", cfg.post_norm_eps)?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut KvCache,
        args: AttentionForward<'_>,
    ) -> Result<Tensor> {
        let attn = self
            .self_attn
            .forward(&self.input_layernorm.forward(xs)?, kv_cache, args)?;
        let (residual, xs) = self
            .post_attention_layernorm
            .forward_residual_then_rms_norm(&attn, xs, &self.pre_feedforward_layernorm)?;
        let xs = self.mlp.forward(&xs)?;
        self.post_feedforward_layernorm
            .forward_residual(&xs, &residual)
    }
}

pub(super) struct TextModel {
    pub(super) embed_tokens: Arc<dyn QuantMethod>,
    norm: MuseRmsNorm,
    embed_unit: Tensor,
    layers: Vec<DecoderLayer>,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    pub(super) lm_head: Arc<dyn QuantMethod>,
    pub(super) cache: EitherCache,
    pub(super) cfg: ModelConfigMetadata,
    layer_windows: Vec<Option<usize>>,
    pub(super) device: Device,
    pub(super) dtype: DType,
    pub(super) spec: SpecState,
    // the sequences the paged cache was planned for, which a drafter sizes its windows by
    pub(super) serving_capacity: Option<usize>,
    pub(super) max_seq_len: usize,
    sliding_window: usize,
    output_multiplier: f64,
    final_logit_softcapping: f64,
}

impl TextModel {
    pub(super) fn new(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        cfg.validate()?;
        let mapper = normal_loading_metadata.mapper;
        let serving_capacity = normal_loading_metadata
            .paged_kv
            .and_then(|layout| layout.serving_capacity);
        let vb_m = vb.pp("model").pp("language_model");
        let embed_tokens = embedding_with_legacy_tied_uqff(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(vb_m.pp("embed_tokens"), normal_loading_metadata.loading_isq),
            cfg.tie_word_embeddings.then(|| {
                mapper.set_nm_device(vb.pp("lm_head"), normal_loading_metadata.loading_isq)
            }),
            &cfg.quantization_config,
        )?;

        let layer_types = cfg.layer_types()?;
        let layer_rope_theta = cfg.layer_rope_theta()?;
        let mut ropes = HashMap::new();
        for (layer_idx, theta) in layer_rope_theta.iter().copied().enumerate() {
            if theta == 0.0 {
                continue;
            }
            let device = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&normal_loading_metadata.real_device);
            ropes
                .entry((device.location(), theta.to_bits()))
                .or_insert(Arc::new(RotaryEmbedding::new(
                    theta as f32,
                    cfg.head_dim,
                    cfg.max_position_embeddings,
                    device,
                    is_gptx,
                    vb.dtype(),
                )?));
        }

        let vb_layers = vb_m.pp("layers");
        let layers = NiceProgressBar::<_, 'b'>(
            0..cfg.num_hidden_layers,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer_idx| {
            let device = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&normal_loading_metadata.real_device);
            let rotary_emb = (layer_rope_theta[layer_idx] != 0.0).then(|| {
                ropes
                    .get(&(device.location(), layer_rope_theta[layer_idx].to_bits()))
                    .expect("missing Muse-Glimmer RoPE")
                    .clone()
            });
            let paged_attn = match attention_mechanism {
                AttentionImplementation::Eager => None,
                AttentionImplementation::PagedAttention => {
                    Some(PagedAttention::new(cfg.head_dim, device, None)?)
                }
            };
            let comm = mapper.get_comm_for(layer_idx)?;
            DecoderLayer::new(
                rotary_emb,
                vb_layers.pp(layer_idx),
                DecoderLayerLoad {
                    cfg,
                    mapper: &*mapper,
                    layer_idx,
                    loading_isq: normal_loading_metadata.loading_isq,
                    paged_attn,
                    layer_type: layer_types[layer_idx],
                    comm: &comm,
                },
            )
        })?;
        let norm = MuseRmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            mapper.set_nm_device(vb_m.pp("norm"), false),
        )?;
        let embed_unit = Tensor::ones(cfg.hidden_size, norm.weight.dtype(), norm.weight.device())?;
        let lm_head = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                mapper.set_nm_device(vb.pp("lm_head"), normal_loading_metadata.loading_isq),
            )?
        };
        let cache_types = cache_types(
            &layer_types,
            cfg.sliding_window,
            cfg.max_position_embeddings,
        );
        let world_size = mapper.get_comm_for(0)?.world_size();
        Ok(Self {
            embed_tokens,
            norm,
            embed_unit,
            layers,
            lm_head,
            cache: EitherCache::Normal(NormalCache::from_types(cache_types)),
            cfg: model_config_metadata(cfg, world_size),
            layer_windows: cfg.layer_windows()?,
            device: normal_loading_metadata.real_device,
            dtype: vb.dtype(),
            mapper,
            spec: SpecState::default(),
            serving_capacity,
            max_seq_len: cfg.max_position_embeddings,
            sliding_window: cfg.sliding_window,
            output_multiplier: cfg.output_multiplier,
            final_logit_softcapping: cfg.final_logit_softcapping,
        })
    }

    // the sliding layers keep only their window's K/V, in a pool apart from the full-attention layers'
    pub(super) fn model_config_like(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        Arc::new(WindowedModelConfig {
            windowed: None,
            windowed_tail: false,
            base: self.cfg.clone(),
            layer_windows: self.layer_windows.clone(),
            prefix_features: Some(PrefixPrefillAttentionFeatures::default()),
        })
    }

    pub(super) fn embed_tokens(&self, input_ids: &Tensor) -> Result<Tensor> {
        unit_rms_norm(
            &self.embed_tokens.embedding_forward(input_ids, self.dtype)?,
            &self.embed_unit,
            self.norm.eps,
        )
    }

    pub(super) fn supports_packed_prefill(&self) -> bool {
        self.layers
            .iter()
            .all(|layer| flash_backend_supports(layer.self_attn.head_dim, false))
    }

    pub(super) fn forward_embeds(
        &self,
        input_ids: &Tensor,
        mut xs: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let cache = &mut self.cache.normal().0;
        let flash_params = ctx.flash_params().clone();
        let mask_cache = ctx.mask_cache(cache);
        let attention_mask = CausalMasker.make_causal_mask(
            input_ids,
            &mask_cache,
            xs.dtype(),
            &CausalMaskConfig::default(),
        )?;
        let sliding_attention_mask = CausalMasker.make_causal_mask(
            input_ids,
            &mask_cache,
            xs.dtype(),
            &CausalMaskConfig {
                sliding_window: Some(self.sliding_window),
                ..Default::default()
            },
        )?;
        let keep_mask = ctx.is_first_prompt_chunk();
        let attention_mask = if keep_mask {
            attention_mask
        } else {
            AttentionMask::None
        };
        let sliding_attention_mask = if keep_mask {
            sliding_attention_mask
        } else {
            AttentionMask::None
        };
        let attention_mask = DeviceMappedMask::new(attention_mask, &*self.mapper)?;
        let sliding_attention_mask = DeviceMappedMask::new(sliding_attention_mask, &*self.mapper)?;

        let tree = ctx
            .paged_input_metadata()
            .and_then(|metadata| metadata.speculative_tree.clone());
        if let Some(tree) = &tree {
            tree.clear_kv();
        }
        let tap_layers = self.spec.tap_layers();
        let mut taps = Vec::with_capacity(tap_layers.len());
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            xs = self.mapper.map(xs, layer_idx)?;
            let positions = if layer.self_attn.rotary_emb.is_some() {
                ctx.text_positions(xs.device(), xs.dim(1)?)?.cloned()
            } else {
                None
            };
            xs = layer.forward(
                &xs,
                &mut cache[layer_idx],
                AttentionForward {
                    attention_mask: &attention_mask.get(xs.device()),
                    sliding_attention_mask: &sliding_attention_mask.get(xs.device()),
                    metadata: ctx.paged_layer(layer_idx),
                    flash_params: &flash_params,
                    positions,
                },
            )?;
            if tap_layers.contains(&layer_idx) {
                taps.push(xs.to_device(&self.device)?);
            }
        }
        self.spec.store(
            taps,
            ctx.recurrent_batch_kind() == Some(RecurrentBatchKind::Prefill),
            |tap| ctx.logits(tap),
        )?;
        self.spec.set_tree_step(tree);
        let xs = xs.to_device(&self.device)?.apply(&self.norm)?;
        let xs = ctx.logits(&xs)?;
        transform_output_logits(
            &ctx.lm_head(&*self.lm_head, &xs)?,
            self.output_multiplier,
            self.final_logit_softcapping,
        )
    }

    pub(super) fn supports_tree_verify(&self) -> bool {
        cfg!(feature = "cuda")
            && self
                .layers
                .iter()
                .all(|layer| layer.self_attn.paged_attn.is_some())
    }

    pub(super) fn commit_tree_paths(
        &self,
        paths: &[(usize, Vec<usize>)],
        defer: bool,
    ) -> Result<()> {
        let step = self
            .spec
            .take_tree_step()
            .ok_or_else(|| inference_tensor::Error::msg("no tree verify step to commit"))?;
        let rows = step.rows();
        let moved = paths
            .iter()
            .filter(|(_, path)| path.iter().enumerate().any(|(k, &row)| k != row))
            .collect::<Vec<_>>();
        if moved.is_empty() {
            return Ok(());
        }
        let batch = step.batch();
        let mut flat = (0..batch * rows).map(|row| row as u32).collect::<Vec<_>>();
        for (seq, path) in &moved {
            for (k, &row) in path.iter().enumerate() {
                flat[seq * rows + k] = (seq * rows + row) as u32;
            }
        }
        let flat = Tensor::new(flat.as_slice(), &self.device)?;
        self.spec.gather_spec_taps(&flat)?;
        if defer {
            self.spec.defer_tree_moves(step, flat);
            Ok(())
        } else {
            self.apply_tree_moves(step, flat)
        }
    }

    pub(super) fn flush_tree_moves(&self) -> Result<()> {
        match self.spec.take_deferred_tree_moves() {
            Some((step, flat)) => self.apply_tree_moves(step, flat),
            None => Ok(()),
        }
    }

    fn apply_tree_moves(
        &self,
        step: Arc<crate::speculative::SpeculativeTreeStep>,
        flat: Tensor,
    ) -> Result<()> {
        for (kv, layer) in step.kv().iter().zip(&self.layers) {
            let paged_attn = layer
                .self_attn
                .paged_attn
                .as_ref()
                .ok_or_else(|| inference_tensor::Error::msg("tree commit requires paged KV"))?;
            let rows_first = |t: &Tensor| -> Result<Tensor> {
                let dims = t.dims().to_vec();
                let transposed = t.transpose(1, 2)?.contiguous()?;
                let merged = vec![dims[0] * dims[2], dims[1], dims[3]];
                transposed
                    .reshape(merged)?
                    .index_select(&flat.to_device(t.device())?, 0)?
                    .reshape((dims[0], dims[2], dims[1], dims[3]))?
                    .transpose(1, 2)
            };
            paged_attn.write_rows(
                &rows_first(&kv.key)?,
                &rows_first(&kv.value)?,
                &kv.key_cache,
                &kv.value_cache,
                &kv.slots,
            )?;
        }
        Ok(())
    }

    pub(super) fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let model = uvb.pp("model").pp("language_model");
        model.pp("embed_tokens").add(&self.embed_tokens);
        model
            .pp("norm")
            .add_tensor("weight", self.norm.original_weight().clone());
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let layer_uvb = model.pp("layers").pp(layer_idx);
            for (name, norm) in [
                ("input_layernorm", &layer.input_layernorm),
                ("post_attention_layernorm", &layer.post_attention_layernorm),
                (
                    "pre_feedforward_layernorm",
                    &layer.pre_feedforward_layernorm,
                ),
                (
                    "post_feedforward_layernorm",
                    &layer.post_feedforward_layernorm,
                ),
            ] {
                layer_uvb
                    .pp(name)
                    .add_tensor("weight", norm.original_weight().clone());
            }
        }
        uvb.to_safetensors()
    }
}

impl IsqModel for TextModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        self.residual_tensors()
    }
}

impl AnyMoeBaseModelMixin for TextModel {
    fn get_mlps(&self) -> Vec<&dyn MlpLayer> {
        self.layers.iter().map(|layer| &*layer.mlp).collect()
    }

    fn get_mlps_mut(&mut self) -> Vec<&mut Box<dyn MlpLayer>> {
        self.layers.iter_mut().map(|layer| &mut layer.mlp).collect()
    }

    fn amoe_lora_targets(&self) -> &'static [AnyMoeLoraTarget] {
        const TARGETS: &[AnyMoeLoraTarget] = &[
            AnyMoeLoraTarget::up("gate_proj"),
            AnyMoeLoraTarget::up("up_proj"),
            AnyMoeLoraTarget::down("down_proj"),
        ];
        TARGETS
    }
    fn amoe_fine_tuned_expert(
        &self,
        layer: usize,
        base: &dyn MlpLayer,
        vb: ShardedVarBuilder,
    ) -> Result<Box<dyn MlpLayer>> {
        let (dtype, device) = base.dtype_device();
        Ok(Box::new(Mlp::replicate(
            base.get_params(),
            vb.set_dtype(dtype).set_device(device),
            base.hidden_act(),
            &self.mapper.get_comm_for(layer)?,
        )?))
    }

    fn amoe_supported(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_norms_match_the_f32_reference() -> Result<()> {
        let xs = Tensor::new(&[[1f32, -2., 3., -4.], [0.5, 0.25, -8., 2.]], &Device::Cpu)?;
        let weight = Tensor::new(&[0.25f32, -0.5, 1., -0.75], &Device::Cpu)?;
        let eps = 1e-5;
        let unit = Tensor::ones(4, DType::F32, &Device::Cpu)?;
        let centered = (&weight + 1.0)?;
        for (fused, reference) in [
            (
                unit_rms_norm(&xs, &unit, eps)?,
                rms_norm_f32(&xs, None, eps)?,
            ),
            (
                rms_norm(&xs, &centered, eps as f32)?,
                rms_norm_f32(&xs, Some((&weight, true)), eps)?,
            ),
            (
                rms_norm(&xs, &weight, eps as f32)?,
                rms_norm_f32(&xs, Some((&weight, false)), eps)?,
            ),
        ] {
            let diff = (fused - reference)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-6, "{diff}");
        }
        Ok(())
    }

    #[test]
    fn rms_norm_fixtures_match_transformers_ordering() -> Result<()> {
        let xs = Tensor::new(&[[1f32, -2., 3., -4.]], &Device::Cpu)?;
        let weight = Tensor::new(&[0.25f32, -0.5, 1., -0.75], &Device::Cpu)?;
        let scaleless = rms_norm_f32(&xs, None, 1e-5)?.to_vec2::<f32>()?;
        let centered = rms_norm_f32(&xs, Some((&weight, true)), 1e-5)?.to_vec2::<f32>()?;
        let scaled = rms_norm_f32(&xs, Some((&weight, false)), 1e-5)?.to_vec2::<f32>()?;
        let expected_scaleless = [0.365_148_13, -0.730_296_25, 1.095_444_4, -1.460_592_5];
        let expected_centered = [0.456_435_17, -0.365_148_13, 2.190_889, -0.365_148_13];
        let expected_scaled = [0.091_287_03, 0.365_148_13, 1.095_444_4, 1.095_444_4];
        for (actual, expected) in [
            (&scaleless[0], expected_scaleless),
            (&centered[0], expected_centered),
            (&scaled[0], expected_scaled),
        ] {
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(actual, expected)| (actual - expected).abs() < 1e-6)
            );
        }
        Ok(())
    }

    #[test]
    fn cache_layout_tracks_full_and_sliding_layers() {
        let types = cache_types(
            &[
                TextAttentionType::SlidingAttention,
                TextAttentionType::FullAttention,
            ],
            2048,
            131_072,
        );
        assert!(matches!(
            types[0],
            NormalCacheType::SlidingWindow { window: 2048 }
        ));
        assert!(matches!(
            types[1],
            NormalCacheType::Normal {
                max_seq_len: 131_072
            }
        ));
    }

    #[test]
    fn only_sliding_layers_are_windowed() {
        let config: TextConfig = serde_json::from_str("{}").unwrap();
        let windowed = WindowedModelConfig {
            windowed: None,
            windowed_tail: false,
            base: model_config_metadata(&config, 1),
            layer_windows: config.layer_windows().unwrap(),
            prefix_features: Some(PrefixPrefillAttentionFeatures::default()),
        };
        assert_eq!(windowed.max_seq_len(), 131_072);
        let layer_types = config.layer_types().unwrap();
        for (idx, layer_type) in layer_types.iter().enumerate() {
            let expected = (*layer_type == TextAttentionType::SlidingAttention)
                .then_some(config.sliding_window);
            assert_eq!(windowed.layer_sliding_window(idx), expected, "layer {idx}");
            let features = windowed.prefix_prefill_attention_features(idx).unwrap();
            assert_eq!(
                features.has_sliding_window,
                expected.is_some(),
                "layer {idx}"
            );
        }
        assert!(layer_types.contains(&TextAttentionType::FullAttention));
    }
}
