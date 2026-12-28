use std::sync::Arc;

use inference_quant::{
    ColumnParallelLayer, LoraSiteKey, QuantMethod, ReplicatedLayer, RowParallelLayer,
    ShardedVarBuilder,
};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

use super::{FamilyAttention, FamilyConfig, LayerCtx};
use crate::attention::{AttentionMask, SdpaParams};
use crate::decoder::{GateAct, GateShape, LayerAttention, LoadedGate, OutputGate};
use crate::dsa::{
    DsaConfig, DsaIndexer, DsaSharedSelection, DsaSharedState, loop_mla_paged_attend,
    loop_standard_paged_attend, sparse_mla_paged_attend, sparse_standard_paged_attend,
    swa_causal_additive_mask,
};
use crate::kv_cache::KvCache;
use crate::layers::{
    DeepSeekV2RopeConfig, DeepSeekV2RopeScaling, DeepSeekV2RotaryEmbedding, RmsNorm, Sdpa,
};
use crate::mla::{
    MlaKvBProjection, MlaWeights, mla_cache_forward, mla_decode_forward, should_use_mla_cache,
    should_use_mla_decode,
};
use crate::model::ModelForwardContext;
use crate::ops::SplitOp;
use crate::paged_attention::{
    AttentionImplementation, ModelConfigMetadata, PagedAttention, PagedAttentionInputMetadata,
};
use crate::utils::unvarbuilder::UnVarBuilder;

pub const O_PROJ: &str = "o_proj";

const KV_B_LORA_EXCLUDED: &str = "the MLA latent paged cache stores no per-head K/V; drop kv_b_proj (or k_b_proj/v_b_proj) \
     from the adapter, disable paged attention, or set INFERENCE_RS_NO_MLA=1";

#[derive(Clone, Debug)]
pub struct MlaConfig {
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub attention_bias: bool,
    pub softmax_scale: f32,
    pub rope_theta: f32,
    pub rope_scaling: Option<DeepSeekV2RopeScaling>,
    /// Rotates half against half as Llama does (MiniCPM3), not neighbours as DeepSeek does.
    pub half_split_rope: bool,
    /// Override epsilon for `q_a_layernorm` / `kv_a_layernorm` when distinct from `rms_norm_eps`.
    pub qk_norm_eps: Option<f64>,
    pub dsa: Option<DsaConfig>,
    /// Per-layer `"full"` (`true`) vs `"shared"` (`false`) DSA schedule, with the draft layer when that has an indexer; empty
    /// means every layer is full.
    pub dsa_full_layers: Vec<bool>,
    /// The sigmoid gate on the attention output before `o_proj`.
    pub output_gate: Option<OutputGate>,
    /// The `[heads]` tensor of logits for a key of no value that every query also attends to; needs the DSA indexer.
    pub sinks: Option<&'static str>,
    /// Scales each latent by `sqrt(hidden_size / rank)` after its norm.
    pub rescaled_latents: bool,
    /// Norms the rotated part of the key too (`k_rope_only_layernorm`), before its rotation.
    pub rope_key_norm: bool,
    /// Optional Llama 4 / Mistral 4 position-dependent query scaling.
    pub attention_temperature: Option<crate::decoder::AttentionTemperature>,
    /// The output projection's name, [`O_PROJ`] in most checkpoints.
    pub o_proj_name: &'static str,
    // names the model in load errors
    pub label: &'static str,
}

/// The usual sigmoid gate on what an attention's heads give, one a value.
pub const VALUE_GATE: OutputGate = OutputGate {
    proj: "g_proj",
    act: GateAct::Sigmoid,
    per_head: false,
    bias: None,
};

impl MlaConfig {
    fn q_head_dim(&self) -> usize {
        self.qk_rope_head_dim + self.qk_nope_head_dim
    }

    pub fn dsa_is_full_layer(&self, layer_idx: usize) -> bool {
        self.dsa.is_some() && self.dsa_full_layers.get(layer_idx).copied().unwrap_or(true)
    }

    pub fn dsa_full_layer_count(&self, num_layers: usize) -> usize {
        if self.dsa.is_none() {
            return 0;
        }
        if self.dsa_full_layers.is_empty() {
            num_layers
        } else {
            (0..num_layers)
                .filter(|&i| self.dsa_is_full_layer(i))
                .count()
        }
    }

    pub fn dsa_aux_offset(&self, layer_idx: usize) -> Option<usize> {
        if !self.dsa_is_full_layer(layer_idx) {
            return None;
        }
        Some(
            (0..layer_idx)
                .filter(|&i| self.dsa_is_full_layer(i))
                .count(),
        )
    }
}

/// `1/sqrt(q_head_dim)`, times the squared yarn mscale when the rope scaling is yarn.
pub fn mla_softmax_scale(q_head_dim: usize, rope_scaling: Option<&DeepSeekV2RopeScaling>) -> f32 {
    let mut softmax_scale = 1.0 / (q_head_dim as f32).sqrt();
    if let Some(DeepSeekV2RopeScaling::Yarn {
        mscale_all_dim,
        factor,
        ..
    }) = rope_scaling
    {
        let mscale = DeepSeekV2RotaryEmbedding::yarn_get_mscale(*factor, *mscale_all_dim);
        softmax_scale = softmax_scale * mscale * mscale;
    }
    softmax_scale
}

#[derive(Clone, Copy)]
struct MlaDims {
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
}

/// A latent's norm and the scale after it.
struct LatentNorm {
    norm: RmsNorm,
    scale: Option<f64>,
}

impl LatentNorm {
    fn new(cfg: &FamilyConfig<MlaConfig>, rank: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let eps = cfg.attn.qk_norm_eps.unwrap_or(cfg.rms_norm_eps);
        #[allow(clippy::cast_precision_loss)]
        let scale = (cfg.hidden_size as f64 / rank as f64).sqrt();
        Ok(Self {
            norm: RmsNorm::new(rank, eps, vb)?,
            scale: cfg.attn.rescaled_latents.then_some(scale),
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.norm.forward(xs)?;
        match self.scale {
            Some(scale) => xs * scale,
            None => Ok(xs),
        }
    }
}

enum QProj {
    Plain(Arc<dyn QuantMethod>),
    Lora {
        a: Arc<dyn QuantMethod>,
        norm: LatentNorm,
        b: Arc<dyn QuantMethod>,
    },
}

impl QProj {
    fn forward_with_latent(&self, xs: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        match self {
            Self::Lora { a, norm, b } => {
                let q_resid = norm.forward(&a.forward(xs)?)?;
                let q = b.forward(&q_resid)?;
                Ok((q, Some(q_resid)))
            }
            Self::Plain(lin) => Ok((lin.forward(xs)?, None)),
        }
    }
}

enum DsaLayer {
    Full {
        indexer: Box<DsaIndexer>,
        aux_layer_idx: usize,
        shared: Option<Arc<DsaSharedState>>,
    },
    Shared {
        shared: Arc<DsaSharedState>,
    },
}

/// Multi-head latent attention (DeepSeek-V2/V3/V3.2, GLM4-MoE-Lite, GLM-5).
pub struct MlaAttention {
    q: QProj,
    kv_a_proj_with_mqa: Arc<dyn QuantMethod>,
    kv_a_layernorm: LatentNorm,
    k_rope_only_layernorm: Option<RmsNorm>,
    kv_b_proj: MlaKvBProjection,
    output_gate: Option<LoadedGate>,
    o_proj: Arc<dyn QuantMethod>,
    o_proj_name: &'static str,
    // none for Kimi's MLA, whose rope part of the key carries no positions
    rotary_emb: Option<Arc<DeepSeekV2RotaryEmbedding>>,
    dsa: Option<DsaLayer>,
    dims: MlaDims,
    sinks_name: Option<&'static str>,
    q_head_dim: usize,
    attention_temperature: Option<crate::decoder::AttentionTemperature>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
    num_attention_heads: usize,
    mla_weights: MlaWeights,
}

impl LayerAttention for MlaAttention {
    fn needs_cache(&self) -> bool {
        true
    }

    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: &AttentionMask,
        kv_cache: Option<&mut KvCache>,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
        _flash: Option<&crate::attention::FlashParams>,
    ) -> Result<Tensor> {
        let Some(kv_cache) = kv_cache else {
            inference_tensor::bail!("MlaAttention needs a KV cache")
        };
        let (bs, seq_len, _) = xs.dims3()?;

        let (mut q, q_resid) = self.q.forward_with_latent(xs)?;
        q = q
            .reshape((bs, seq_len, self.num_attention_heads, self.q_head_dim))?
            .transpose(1, 2)?;
        let (mut q_nope, mut q_pe) = if self.dims.qk_rope_head_dim > 0 {
            let q_split = q.split(
                &[self.dims.qk_nope_head_dim, self.dims.qk_rope_head_dim],
                D::Minus1,
            )?;
            (q_split[0].clone(), Some(q_split[1].clone()))
        } else {
            (q, None)
        };

        let mut compressed_kv = self.kv_a_proj_with_mqa.forward(xs)?;
        let mut k_pe = if self.dims.qk_rope_head_dim > 0 {
            let ckv_split = compressed_kv.split(
                &[self.dims.kv_lora_rank, self.dims.qk_rope_head_dim],
                D::Minus1,
            )?;
            compressed_kv = ckv_split[0].clone();
            let rope_key = match &self.k_rope_only_layernorm {
                Some(norm) => norm.forward(&ckv_split[1])?,
                None => ckv_split[1].clone(),
            };
            Some(
                rope_key
                    .reshape((bs, seq_len, 1, self.dims.qk_rope_head_dim))?
                    .transpose(1, 2)?,
            )
        } else {
            None
        };

        let ckv = self.kv_a_layernorm.forward(&compressed_kv)?;

        let rope_positions = if self.rotary_emb.is_some()
            && self.dims.qk_rope_head_dim > 0
            && let Some(qp) = &q_pe
        {
            Some(
                ctx.text_positions(qp.device(), qp.dim(2)?)?
                    .ok_or_else(|| inference_tensor::Error::msg("missing RoPE positions"))?
                    .clone(),
            )
        } else {
            None
        };
        let layer_mrope = if let (Some(rotary_emb), Some(planes)) =
            (&self.rotary_emb, ctx.position_planes())
            && let Some(sections) = rotary_emb.mrope_sections()
            && self.dims.qk_rope_head_dim > 0
            && let Some(qp) = &q_pe
        {
            let tables = rotary_emb.mrope_interleaved_tables(planes, sections, qp.dtype())?;
            let rows = Tensor::arange(0u32, (bs * seq_len) as u32, qp.device())?;
            Some((tables, rows, planes.clone(), sections))
        } else {
            None
        };
        if let (Some(rotary_emb), Some(positions), Some(qp), Some(kp)) =
            (&self.rotary_emb, &rope_positions, &q_pe, &k_pe)
        {
            let (qp, kp) = if let Some((tables, rows, _, _)) = &layer_mrope {
                rotary_emb.forward_tables(qp, kp, tables, rows)?
            } else if ctx.has_rope_tables() {
                let rows = ctx.rope_table_rows(qp.device(), bs * seq_len)?;
                rotary_emb.forward_tables(qp, kp, ctx.rope_tables(qp.device())?, &rows)?
            } else {
                rotary_emb.forward(qp, kp, positions)?
            };
            q_pe = Some(qp);
            k_pe = Some(kp);
        }

        if let Some(crate::decoder::AttentionTemperature { scale, floor_scale }) =
            self.attention_temperature
        {
            let positions = match &rope_positions {
                Some(p) => p.clone(),
                None => ctx
                    .text_positions(q_nope.device(), q_nope.dim(2)?)?
                    .ok_or_else(|| inference_tensor::Error::msg("missing RoPE positions"))?
                    .clone(),
            };
            #[allow(clippy::cast_precision_loss)]
            let floor = (positions.to_dtype(DType::F32)? / floor_scale as f64)?.floor()?;
            let scales = ((((floor + 1.)?.log()? * f64::from(scale))? + 1.)?)
                .reshape((bs, 1, seq_len, 1))?;
            q_nope = q_nope
                .to_dtype(DType::F32)?
                .broadcast_mul(&scales)?
                .to_dtype(q_nope.dtype())?;
            if let Some(qp) = q_pe.take() {
                q_pe = Some(
                    qp.to_dtype(DType::F32)?
                        .broadcast_mul(&scales)?
                        .to_dtype(qp.dtype())?,
                );
            }
        }

        let dsa_step = if let Some(DsaLayer::Full { indexer, .. }) = &self.dsa {
            let q_resid = q_resid
                .as_ref()
                .ok_or_else(|| inference_tensor::Error::msg("DSA indexer requires q_lora_rank"))?;
            let mrope_tbl = layer_mrope.as_ref().map(|(t, r, _, _)| (t, r));
            let mrope_planes = layer_mrope.as_ref().map(|(_, _, p, s)| (p.clone(), *s));
            Some(indexer.project_and_rotate_mrope(
                xs,
                q_resid,
                self.rotary_emb.clone(),
                rope_positions.as_ref(),
                mrope_tbl,
                mrope_planes,
            )?)
        } else {
            None
        };

        let metadata = ctx.paged_layer(layer_idx);
        let aux_metadata = match &self.dsa {
            Some(DsaLayer::Full { aux_layer_idx, .. }) => ctx.paged_layer(*aux_layer_idx),
            _ => None,
        };

        // Paged DSA: full layers persist indexer keys (and pool gates) and select top-k.
        if let (
            Some(dsa_layer),
            Some(paged_attn),
            Some(((key_cache, value_cache), input_metadata)),
        ) = (&self.dsa, &self.paged_attn, &metadata)
        {
            let batch = DsaIndexer::paged_batch_layout(
                bs,
                seq_len,
                ctx.seqlen_offsets(),
                xs.device(),
                input_metadata,
            )?;
            let selected_topk = match dsa_layer {
                DsaLayer::Full {
                    indexer, shared, ..
                } => {
                    if let (Some(step), Some(((aux_key_cache, aux_value_cache), _))) =
                        (&dsa_step, &aux_metadata)
                    {
                        indexer.write_paged_keys(
                            &step.k,
                            step.gate.as_ref(),
                            aux_key_cache,
                            aux_value_cache,
                            paged_attn,
                            input_metadata,
                        )?;
                        // the dense kernels over the latents take no sinks, so those layers always read a selection
                        if self.sdpa_params.sinks.is_some()
                            || batch.max_total_len() > indexer.cfg().sparse_threshold()
                        {
                            let topk = indexer.select_topk_paged(
                                step,
                                aux_key_cache,
                                aux_value_cache,
                                &batch,
                            )?;
                            if let Some(shared) = shared {
                                shared.set(DsaSharedSelection::PagedTopk(topk.clone()));
                            }
                            Some(topk)
                        } else {
                            if let Some(shared) = shared {
                                shared.set(DsaSharedSelection::Dense);
                            }
                            None
                        }
                    } else {
                        None
                    }
                }
                DsaLayer::Shared { shared } => match shared.get()? {
                    DsaSharedSelection::Dense => None,
                    DsaSharedSelection::PagedTopk(topk) => Some(topk),
                    DsaSharedSelection::AdditiveMask(_) => {
                        inference_tensor::bail!(
                            "shared DSA layer expected paged top-k indices, found additive mask"
                        )
                    }
                },
            };

            if let Some(topk_per_seq) = selected_topk {
                let use_mla_cache = self.dims.qk_rope_head_dim > 0
                    && should_use_mla_cache(true, q_nope.device(), &self.kv_b_proj);
                let attn_out = if use_mla_cache {
                    let (qp, kp) = (
                        q_pe.as_ref().expect("MLA cache needs q_pe"),
                        k_pe.as_ref().expect("MLA cache needs k_pe"),
                    );
                    sparse_mla_paged_attend(
                        &q_nope,
                        qp,
                        &ckv,
                        kp,
                        &topk_per_seq,
                        key_cache,
                        value_cache,
                        input_metadata,
                        &batch,
                        &self.mla_weights,
                        &self.kv_b_proj,
                        self.dims.qk_nope_head_dim,
                        self.dims.v_head_dim,
                        self.sdpa_params.softmax_scale,
                        self.sdpa_params.sinks.as_ref(),
                    )?
                } else {
                    let (k_nope, v) = self.kv_b_proj.expanded_kv(
                        &ckv,
                        self.num_attention_heads,
                        self.dims.qk_nope_head_dim,
                        self.dims.v_head_dim,
                    )?;
                    let (q, k) = if let (Some(qp), Some(kp)) = (&q_pe, &k_pe) {
                        (
                            Tensor::cat(&[&q_nope, qp], D::Minus1)?.contiguous()?,
                            Tensor::cat(
                                &[&k_nope, &kp.repeat((1, self.num_attention_heads, 1, 1))?],
                                D::Minus1,
                            )?
                            .contiguous()?,
                        )
                    } else {
                        (q_nope.contiguous()?, k_nope.contiguous()?)
                    };
                    let v_padded = if self.q_head_dim > self.dims.v_head_dim {
                        v.pad_with_zeros(D::Minus1, 0, self.q_head_dim - self.dims.v_head_dim)?
                            .contiguous()?
                    } else {
                        v.contiguous()?
                    };
                    let slots = input_metadata
                        .slot_mappings
                        .get(&q.device().location())
                        .ok_or_else(|| {
                            inference_tensor::Error::msg("DSA KV write missing slot_mapping")
                        })?;
                    paged_attn.write_rows(&k, &v_padded, key_cache, value_cache, slots)?;
                    sparse_standard_paged_attend(
                        &q,
                        &k,
                        &v,
                        &topk_per_seq,
                        key_cache,
                        value_cache,
                        &batch,
                        self.dims.v_head_dim,
                        self.sdpa_params.softmax_scale,
                        self.sdpa_params.sinks.as_ref(),
                    )?
                };
                let attn_out = attn_out.transpose(1, 2)?.reshape((bs, seq_len, ()))?;
                return self.apply_output_gate_and_proj(xs, attn_out);
            }
        }

        // FlashInfer's MLA decode kernel is compiled specifically for (kv_lora_rank=512, kpe=64).
        let use_mla_decode = self.keeps_latents()
            && self.dims.kv_lora_rank == 512
            && self.dims.qk_rope_head_dim == 64
            && should_use_mla_decode(
                attention_mask,
                seq_len,
                self.paged_attn.is_some(),
                q_nope.device(),
                &metadata,
                &self.kv_b_proj,
            );

        let mut attn_out = if use_mla_decode {
            mla_decode_forward(
                &q_nope,
                q_pe.as_ref().expect("MLA decode needs q_pe"),
                &ckv,
                k_pe.as_ref().expect("MLA decode needs k_pe"),
                &metadata,
                &self.mla_weights,
                &self.kv_b_proj,
                &self.sdpa_params,
                self.num_attention_heads,
                self.dims.kv_lora_rank,
                self.dims.qk_rope_head_dim,
                self.dims.qk_nope_head_dim,
                self.dims.v_head_dim,
                bs,
                seq_len,
            )?
        } else {
            let use_mla_cache = self.keeps_latents()
                && self.dims.qk_rope_head_dim > 0
                && should_use_mla_cache(
                    self.paged_attn.is_some(),
                    q_nope.device(),
                    &self.kv_b_proj,
                );
            // Preallocated non-paged caches use (q_head_dim, v_head_dim); only use absorbed widths when compatible.
            let absorbed_k_dim = self.dims.kv_lora_rank + self.dims.qk_rope_head_dim;
            let cache_accepts_absorbed = match &*kv_cache {
                KvCache::Normal { k, .. } => k
                    .all_data()
                    .is_none_or(|buf| buf.dim(3).ok() == Some(absorbed_k_dim)),
                KvCache::Rotating { k, .. } => k
                    .all_data()
                    .is_none_or(|buf| buf.dim(3).ok() == Some(absorbed_k_dim)),
                KvCache::Shared { .. } => false,
            };
            let use_absorbed = self.kv_b_proj.is_split()
                && (use_mla_cache || (self.paged_attn.is_none() && cache_accepts_absorbed));
            let (k_nope, mut v, q_nope, value_head_dim) = if use_absorbed {
                let q_nope = self.kv_b_proj.project_query(&q_nope)?;
                let latent = ckv
                    .unsqueeze(1)?
                    .repeat((1, self.num_attention_heads, 1, 1))?;
                (latent.clone(), latent, q_nope, self.dims.kv_lora_rank)
            } else {
                let (k_nope, v) = self.kv_b_proj.expanded_kv(
                    &ckv,
                    self.num_attention_heads,
                    self.dims.qk_nope_head_dim,
                    self.dims.v_head_dim,
                )?;
                (k_nope, v, q_nope, self.dims.v_head_dim)
            };

            let (q, mut k) = if let (Some(qp), Some(kp)) = (&q_pe, &k_pe) {
                (
                    Tensor::cat(&[&q_nope, qp], D::Minus1)?.contiguous()?,
                    Tensor::cat(
                        &[&k_nope, &kp.repeat((1, self.num_attention_heads, 1, 1))?],
                        D::Minus1,
                    )?
                    .contiguous()?,
                )
            } else {
                (q_nope.contiguous()?, k_nope.contiguous()?)
            };

            if use_mla_cache {
                mla_cache_forward(
                    &q,
                    &k,
                    &v,
                    &ckv,
                    k_pe.as_ref().expect("MLA cache needs k_pe"),
                    attention_mask,
                    ctx.seqlen_offsets(),
                    &metadata,
                    ctx.flash_params(),
                    &self.kv_b_proj,
                    &self.sdpa_params,
                    self.num_attention_heads,
                    self.dims.kv_lora_rank,
                    self.dims.qk_rope_head_dim,
                    if use_absorbed {
                        self.dims.kv_lora_rank
                    } else {
                        self.dims.qk_nope_head_dim
                    },
                    value_head_dim,
                    bs,
                    seq_len,
                )?
            } else {
                let output = match &self.paged_attn {
                    Some(paged_attn) => match metadata {
                        Some(((key_cache, value_cache), input_metadata)) => {
                            let v = if self.q_head_dim > self.dims.v_head_dim {
                                v.pad_with_zeros(
                                    D::Minus1,
                                    0,
                                    self.q_head_dim - self.dims.v_head_dim,
                                )?
                                .contiguous()?
                            } else {
                                v.contiguous()?
                            };
                            let out = paged_attn.forward(
                                &q,
                                &k,
                                &v,
                                attention_mask,
                                Some(key_cache),
                                Some(value_cache),
                                input_metadata,
                                &self.sdpa_params,
                                Some(ctx.flash_params()),
                            )?;
                            if self.q_head_dim > self.dims.v_head_dim {
                                out.narrow(D::Minus1, 0, self.dims.v_head_dim)?
                            } else {
                                out
                            }
                        }
                        None => {
                            // If we don't have metadata, we are most likely generating an imatrix so we don't want to populate that.
                            // Generating the dummy metadata with the assumption that we are not generating text (only processing prompts).
                            let sparse_mask = match (&self.dsa, &dsa_step) {
                                (
                                    Some(DsaLayer::Full {
                                        indexer, shared, ..
                                    }),
                                    Some(step),
                                ) => {
                                    let mask = indexer.uncached_mask(step, q.dtype())?;
                                    if let Some(shared) = shared {
                                        shared.set(match &mask {
                                            Some(m) => DsaSharedSelection::AdditiveMask(m.clone()),
                                            None => DsaSharedSelection::Dense,
                                        });
                                    }
                                    mask
                                }
                                (Some(DsaLayer::Shared { shared }), _) => match shared.get()? {
                                    DsaSharedSelection::Dense => None,
                                    DsaSharedSelection::AdditiveMask(m) => {
                                        let m = if m.device().same_device(q.device()) {
                                            m
                                        } else {
                                            m.to_device(q.device())?
                                        };
                                        Some(m.to_dtype(q.dtype())?)
                                    }
                                    DsaSharedSelection::PagedTopk(_) => {
                                        inference_tensor::bail!(
                                            "shared DSA layer expected additive mask, found paged top-k"
                                        )
                                    }
                                },
                                _ => None,
                            };
                            if let Some(mask) = sparse_mask {
                                Sdpa.run_attention(
                                    &q,
                                    &k,
                                    &v,
                                    &AttentionMask::Custom(mask),
                                    Some(ctx.flash_params()),
                                    &self.sdpa_params,
                                )?
                            } else {
                                let input_metadata =
                                    PagedAttentionInputMetadata::dummy(q.device())?;
                                // Sanity check.
                                assert!(!attention_mask.is_none());
                                let v = if self.q_head_dim > self.dims.v_head_dim {
                                    v.pad_with_zeros(
                                        D::Minus1,
                                        0,
                                        self.q_head_dim - self.dims.v_head_dim,
                                    )?
                                    .contiguous()?
                                } else {
                                    v.contiguous()?
                                };
                                let out = paged_attn.forward(
                                    &q,
                                    &k,
                                    &v,
                                    attention_mask,
                                    None,
                                    None,
                                    &input_metadata,
                                    &self.sdpa_params,
                                    Some(ctx.flash_params()),
                                )?;
                                if self.q_head_dim > self.dims.v_head_dim {
                                    out.narrow(D::Minus1, 0, self.dims.v_head_dim)?
                                } else {
                                    out
                                }
                            }
                        }
                    },
                    None => {
                        let prev_len = kv_cache.current_seq_len();
                        let sparse_mask = match (&self.dsa, &dsa_step) {
                            (
                                Some(DsaLayer::Full {
                                    indexer, shared, ..
                                }),
                                Some(step),
                            ) => {
                                if prev_len == 0 {
                                    // a preallocated buffer has no room for the indexer's keys
                                    kv_cache.reset();
                                }
                                let (cached, values) =
                                    kv_cache.append(&indexer.with_riders(step, &k)?, &v)?;
                                let mask;
                                (k, mask) =
                                    indexer.split_riders(step, &cached, prev_len, q.dtype())?;
                                v = values;
                                if let Some(shared) = shared {
                                    shared.set(match &mask {
                                        Some(m) => DsaSharedSelection::AdditiveMask(m.clone()),
                                        None => DsaSharedSelection::Dense,
                                    });
                                }
                                mask
                            }
                            (Some(DsaLayer::Shared { shared }), _) => match shared.get()? {
                                DsaSharedSelection::Dense => None,
                                DsaSharedSelection::AdditiveMask(m) => {
                                    let m = if m.device().same_device(q.device()) {
                                        m
                                    } else {
                                        m.to_device(q.device())?
                                    };
                                    Some(m.to_dtype(q.dtype())?)
                                }
                                DsaSharedSelection::PagedTopk(_) => {
                                    inference_tensor::bail!(
                                        "shared DSA layer expected additive mask, found paged top-k"
                                    )
                                }
                            },
                            _ => None,
                        };
                        if !matches!(self.dsa, Some(DsaLayer::Full { .. })) {
                            (k, v) = kv_cache.append(&k, &v)?;
                        }
                        let effective_mask = match sparse_mask {
                            Some(mask) => AttentionMask::Custom(mask),
                            None => attention_mask.clone(),
                        };

                        Sdpa.run_attention(
                            &q,
                            &k,
                            &v,
                            &effective_mask,
                            Some(ctx.flash_params()),
                            &self.sdpa_params,
                        )?
                    }
                };
                if use_absorbed {
                    self.kv_b_proj.project_value(&output)?
                } else {
                    output
                }
            }
        };

        attn_out = if !matches!(attention_mask, AttentionMask::None) {
            attn_out.transpose(1, 2)?.reshape((bs, seq_len, ()))?
        } else {
            attn_out.reshape((bs, seq_len, ()))?
        };

        self.apply_output_gate_and_proj(xs, attn_out)
    }

    fn sliding_window(&self) -> Option<usize> {
        self.sdpa_params.sliding_window
    }

    fn supports_packed_prefill(&self) -> bool {
        self.dsa.is_none()
    }

    fn cuda_decode_graphs(&self) -> bool {
        self.dsa.is_none()
            && self.keeps_latents()
            && self.dims.kv_lora_rank == 512
            && self.dims.qk_rope_head_dim == 64
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        if let (Some(name), Some(sinks)) = (self.sinks_name, &self.sdpa_params.sinks) {
            uvb.add_tensor(name, sinks.clone());
        }
        uvb.pp("kv_a_layernorm").add(&self.kv_a_layernorm.norm);
        if let Some(norm) = &self.k_rope_only_layernorm {
            uvb.pp("k_rope_only_layernorm").add(norm);
        }
        if let QProj::Lora { norm, .. } = &self.q {
            uvb.pp("q_a_layernorm").add(&norm.norm);
        }
        if let Some(DsaLayer::Full { indexer, .. }) = &self.dsa {
            indexer.add_residual(&uvb.pp(indexer.cfg().names.prefix));
        }
    }

    fn add_projections(&self, uvb: &UnVarBuilder) {
        match &self.q {
            QProj::Plain(q) => uvb.pp("q_proj").add(q),
            QProj::Lora { a, norm, b } => {
                uvb.pp("q_a_proj").add(a);
                uvb.pp("q_a_layernorm").add(&norm.norm);
                uvb.pp("q_b_proj").add(b);
            }
        }
        uvb.pp("kv_a_proj_with_mqa").add(&self.kv_a_proj_with_mqa);
        if let Some(projection) = self.kv_b_proj.fused_layer() {
            uvb.pp("kv_b_proj").add(projection);
        } else if let Some((key, value)) = self.kv_b_proj.split_projections() {
            uvb.pp("k_b_proj").add(key);
            uvb.pp("v_b_proj").add(value);
        }
        uvb.pp(self.o_proj_name).add(&self.o_proj);
        if let Some(gate) = &self.output_gate {
            gate.add_projection(uvb);
        }
        if let Some(DsaLayer::Full { indexer, .. }) = &self.dsa {
            indexer.add_projections(&uvb.pp(indexer.cfg().names.prefix));
        }
    }
}

impl FamilyAttention for MlaAttention {
    type Config = MlaConfig;
    type Rope = DeepSeekV2RotaryEmbedding;

    fn rope(
        cfg: &FamilyConfig<MlaConfig>,
        dtype: DType,
        device: &Device,
        is_gptx: bool,
    ) -> Result<DeepSeekV2RotaryEmbedding> {
        let rope_cfg = DeepSeekV2RopeConfig {
            rope_scaling: cfg.attn.rope_scaling.clone(),
            max_position_embeddings: cfg.max_position_embeddings,
            rope_theta: cfg.attn.rope_theta,
            qk_rope_head_dim: cfg.attn.qk_rope_head_dim,
            half_split: cfg.attn.half_split_rope && is_gptx,
        };
        DeepSeekV2RotaryEmbedding::new(&rope_cfg, dtype, device)
    }

    fn paged_head_dim(cfg: &FamilyConfig<MlaConfig>) -> usize {
        cfg.attn.v_head_dim
    }

    fn new(
        ctx: &LayerCtx<'_, MlaConfig>,
        rotary_emb: Arc<DeepSeekV2RotaryEmbedding>,
        vb: ShardedVarBuilder,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self> {
        Self::load(ctx, Some(rotary_emb), vb, paged_attn)
    }

    fn new_mtp(
        ctx: &LayerCtx<'_, MlaConfig>,
        rotary_emb: Arc<DeepSeekV2RotaryEmbedding>,
        vb: ShardedVarBuilder,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self> {
        let mut mtp_cfg = ctx.cfg.clone();
        let scheduled = mtp_cfg.attn.dsa_full_layers.get(ctx.layer_idx) == Some(&true);
        // conversions may leave the layer's indexer out, and then it reads every key
        if !(scheduled && Self::has_indexer(&vb)) {
            mtp_cfg.attn.dsa = None;
            mtp_cfg.attn.dsa_full_layers.clear();
        }
        let mtp_ctx = LayerCtx {
            cfg: &mtp_cfg,
            mapper: ctx.mapper,
            layer_idx: ctx.layer_idx,
            loading_isq: ctx.loading_isq,
            comm: ctx.comm,
            dsa_shared: None,
            dsa_aux_layer_idx: None,
        };
        let rope = (mtp_cfg.attn.qk_rope_head_dim > 0).then_some(rotary_emb);
        Self::load(&mtp_ctx, rope, vb, paged_attn)
    }

    fn model_metadata(
        cfg: &FamilyConfig<MlaConfig>,
        attention_mechanism: &AttentionImplementation,
        real_device: &Device,
        world_size: usize,
    ) -> ModelConfigMetadata {
        Self::metadata(cfg, attention_mechanism, real_device, world_size)
    }

    fn layers_together(cfg: &FamilyConfig<MlaConfig>) -> Vec<std::ops::Range<usize>> {
        let full = &cfg.attn.dsa_full_layers;
        let selects =
            |layer: usize| cfg.attn.dsa.is_none() || full.get(layer).copied().unwrap_or(true);
        let mut together: Vec<std::ops::Range<usize>> = Vec::new();
        for layer in 0..cfg.num_hidden_layers {
            match together.last_mut() {
                Some(run) if !selects(layer) => run.end = layer + 1,
                _ => together.push(layer..layer + 1),
            }
        }
        together
    }

    fn auxiliary_paged_layers(
        cfg: &FamilyConfig<MlaConfig>,
    ) -> Option<crate::paged_attention::AuxiliaryPagedLayers> {
        let dsa = cfg.attn.dsa?;
        let scheduled = cfg.attn.dsa_full_layers.len();
        let full_count = cfg
            .attn
            .dsa_full_layer_count(cfg.num_hidden_layers.max(scheduled));
        (full_count > 0).then(|| dsa.auxiliary_paged_layers(full_count))
    }
}

impl MlaAttention {
    pub fn has_indexer(vb: &ShardedVarBuilder) -> bool {
        crate::layers::contains_tensor_or_weight_source(&vb.pp("indexer").pp("wk"), "weight")
    }

    // a windowed layer keeps the K/V of its window alone, which the usual paged attention reads
    fn keeps_latents(&self) -> bool {
        self.sdpa_params.sliding_window.is_none()
    }

    fn apply_output_gate_and_proj(&self, xs: &Tensor, mut attn_out: Tensor) -> Result<Tensor> {
        if let Some(gate) = &self.output_gate {
            attn_out = gate.forward(xs, &attn_out)?;
        }
        self.o_proj.forward(&attn_out)
    }

    /// Second pass of a GLM-5.4 looped layer: reuses Pass 1's sparse selection and attends in
    /// one unified softmax over Pass 1's MLA bank concatenated with Pass 2's SWA bank.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_loop_second_pass(
        &self,
        xs: &Tensor,
        full_mask: &AttentionMask,
        base_kv_cache: &KvCache,
        swa_kv_cache: &mut KvCache,
        ctx: &mut ModelForwardContext<'_>,
        base_layer_idx: usize,
        swa_layer_idx: usize,
        saved_selection: &DsaSharedSelection,
        swa_window: usize,
    ) -> Result<Tensor> {
        let (bs, seq_len, _) = xs.dims3()?;
        let (mut q, _) = self.q.forward_with_latent(xs)?;
        q = q
            .reshape((bs, seq_len, self.num_attention_heads, self.q_head_dim))?
            .transpose(1, 2)?;
        let (q_nope, mut q_pe) = if self.dims.qk_rope_head_dim > 0 {
            let q_split = q.split(
                &[self.dims.qk_nope_head_dim, self.dims.qk_rope_head_dim],
                D::Minus1,
            )?;
            (q_split[0].clone(), Some(q_split[1].clone()))
        } else {
            (q, None)
        };

        let mut compressed_kv = self.kv_a_proj_with_mqa.forward(xs)?;
        let mut k_pe = if self.dims.qk_rope_head_dim > 0 {
            let ckv_split = compressed_kv.split(
                &[self.dims.kv_lora_rank, self.dims.qk_rope_head_dim],
                D::Minus1,
            )?;
            compressed_kv = ckv_split[0].clone();
            let rope_key = match &self.k_rope_only_layernorm {
                Some(norm) => norm.forward(&ckv_split[1])?,
                None => ckv_split[1].clone(),
            };
            Some(
                rope_key
                    .reshape((bs, seq_len, 1, self.dims.qk_rope_head_dim))?
                    .transpose(1, 2)?,
            )
        } else {
            None
        };
        let ckv = self.kv_a_layernorm.forward(&compressed_kv)?;

        let rope_positions = if self.rotary_emb.is_some()
            && self.dims.qk_rope_head_dim > 0
            && let Some(qp) = &q_pe
        {
            Some(
                ctx.text_positions(qp.device(), qp.dim(2)?)?
                    .ok_or_else(|| inference_tensor::Error::msg("missing RoPE positions"))?
                    .clone(),
            )
        } else {
            None
        };
        if let (Some(rotary_emb), Some(positions), Some(qp), Some(kp)) =
            (&self.rotary_emb, &rope_positions, &q_pe, &k_pe)
        {
            let (qp, kp) = if ctx.has_rope_tables() {
                let rows = ctx.rope_table_rows(qp.device(), bs * seq_len)?;
                rotary_emb.forward_tables(qp, kp, ctx.rope_tables(qp.device())?, &rows)?
            } else {
                rotary_emb.forward(qp, kp, positions)?
            };
            q_pe = Some(qp);
            k_pe = Some(kp);
        }

        let base_meta = ctx.paged_layer(base_layer_idx);
        let swa_meta = ctx.paged_layer(swa_layer_idx);
        if let (
            Some(paged_attn),
            Some(((base_kc, base_vc), input_metadata)),
            Some(((swa_kc, swa_vc), _)),
        ) = (&self.paged_attn, &base_meta, &swa_meta)
        {
            let batch = DsaIndexer::paged_batch_layout(
                bs,
                seq_len,
                ctx.seqlen_offsets(),
                xs.device(),
                input_metadata,
            )?;
            let topk_opt = match saved_selection {
                DsaSharedSelection::PagedTopk(topk) => Some(topk.as_slice()),
                DsaSharedSelection::Dense => None,
                DsaSharedSelection::AdditiveMask(_) => {
                    inference_tensor::bail!(
                        "GLM loop paged second pass expected paged top-k or dense selection"
                    )
                }
            };
            let use_mla_cache = self.dims.qk_rope_head_dim > 0
                && should_use_mla_cache(true, q_nope.device(), &self.kv_b_proj);
            let attn_out = if use_mla_cache {
                let (qp, kp) = (
                    q_pe.as_ref().expect("MLA cache needs q_pe"),
                    k_pe.as_ref().expect("MLA cache needs k_pe"),
                );
                loop_mla_paged_attend(
                    &q_nope,
                    qp,
                    &ckv,
                    kp,
                    topk_opt,
                    (base_kc, base_vc),
                    (swa_kc, swa_vc),
                    input_metadata,
                    &batch,
                    &self.mla_weights,
                    &self.kv_b_proj,
                    self.dims.qk_nope_head_dim,
                    self.dims.v_head_dim,
                    self.sdpa_params.softmax_scale,
                    swa_window,
                )?
            } else {
                let (k_nope, v) = self.kv_b_proj.expanded_kv(
                    &ckv,
                    self.num_attention_heads,
                    self.dims.qk_nope_head_dim,
                    self.dims.v_head_dim,
                )?;
                let (q, k) = if let (Some(qp), Some(kp)) = (&q_pe, &k_pe) {
                    (
                        Tensor::cat(&[&q_nope, qp], D::Minus1)?.contiguous()?,
                        Tensor::cat(
                            &[&k_nope, &kp.repeat((1, self.num_attention_heads, 1, 1))?],
                            D::Minus1,
                        )?
                        .contiguous()?,
                    )
                } else {
                    (q_nope.contiguous()?, k_nope.contiguous()?)
                };
                let v_padded = if self.q_head_dim > self.dims.v_head_dim {
                    v.pad_with_zeros(D::Minus1, 0, self.q_head_dim - self.dims.v_head_dim)?
                        .contiguous()?
                } else {
                    v.contiguous()?
                };
                let slots = input_metadata
                    .slot_mappings
                    .get(&q.device().location())
                    .ok_or_else(|| {
                        inference_tensor::Error::msg("GLM loop KV write missing slot_mapping")
                    })?;
                paged_attn.write_rows(&k, &v_padded, swa_kc, swa_vc, slots)?;
                loop_standard_paged_attend(
                    &q,
                    topk_opt,
                    (base_kc, base_vc),
                    (swa_kc, swa_vc),
                    &batch,
                    self.dims.v_head_dim,
                    self.sdpa_params.softmax_scale,
                    swa_window,
                )?
            };
            let attn_out = attn_out.transpose(1, 2)?.reshape((bs, seq_len, ()))?;
            return self.apply_output_gate_and_proj(xs, attn_out);
        }

        // Eager path: match Pass 1's absorbed vs expanded cache layout.
        let absorbed_k_dim = self.dims.kv_lora_rank + self.dims.qk_rope_head_dim;
        let base_k_raw = base_kv_cache
            .k()?
            .ok_or_else(|| inference_tensor::Error::msg("GLM loop missing Pass 1 K cache"))?;
        let base_v = base_kv_cache
            .v()?
            .ok_or_else(|| inference_tensor::Error::msg("GLM loop missing Pass 1 V cache"))?;
        let base_k = if base_k_raw.dim(1)? > self.num_attention_heads {
            base_k_raw.narrow(1, 0, self.num_attention_heads)?
        } else {
            base_k_raw
        };
        let use_absorbed = self.kv_b_proj.is_split() && base_k.dim(D::Minus1)? == absorbed_k_dim;
        let (k_nope, v2, q_nope) = if use_absorbed {
            let q_nope = self.kv_b_proj.project_query(&q_nope)?;
            let latent = ckv
                .unsqueeze(1)?
                .repeat((1, self.num_attention_heads, 1, 1))?;
            (latent.clone(), latent, q_nope)
        } else {
            let (k_nope, v) = self.kv_b_proj.expanded_kv(
                &ckv,
                self.num_attention_heads,
                self.dims.qk_nope_head_dim,
                self.dims.v_head_dim,
            )?;
            (k_nope, v, q_nope)
        };
        let (q, k2) = if let (Some(qp), Some(kp)) = (&q_pe, &k_pe) {
            (
                Tensor::cat(&[&q_nope, qp], D::Minus1)?.contiguous()?,
                Tensor::cat(
                    &[&k_nope, &kp.repeat((1, self.num_attention_heads, 1, 1))?],
                    D::Minus1,
                )?
                .contiguous()?,
            )
        } else {
            (q_nope.contiguous()?, k_nope.contiguous()?)
        };
        let (win_k, win_v) = swa_kv_cache.append(&k2, &v2.contiguous()?)?;
        let base_len = base_k.dim(2)?;
        let win_len = win_k.dim(2)?;
        let offset = win_len.saturating_sub(seq_len);

        let mask_base = match saved_selection {
            DsaSharedSelection::AdditiveMask(m) => {
                let m = if m.device().same_device(q.device()) {
                    m.clone()
                } else {
                    m.to_device(q.device())?
                };
                m.to_dtype(q.dtype())?
            }
            DsaSharedSelection::Dense => match full_mask {
                AttentionMask::Custom(t) => {
                    let t = if t.dims().len() == 2 {
                        t.unsqueeze(0)?.unsqueeze(0)?
                    } else if t.dims().len() == 3 {
                        t.unsqueeze(1)?
                    } else {
                        t.clone()
                    };
                    t.broadcast_as((bs, 1, seq_len, base_len))?
                        .to_dtype(q.dtype())?
                        .contiguous()?
                }
                _ => Tensor::zeros((bs, 1, seq_len, base_len), q.dtype(), q.device())?,
            },
            DsaSharedSelection::PagedTopk(_) => {
                inference_tensor::bail!("GLM loop eager second pass expected additive mask")
            }
        };
        let mask_swa =
            swa_causal_additive_mask(seq_len, win_len, offset, 0, swa_window, q.device())?
                .unsqueeze(0)?
                .unsqueeze(0)?
                .broadcast_as((bs, 1, seq_len, win_len))?
                .to_dtype(q.dtype())?
                .contiguous()?;

        let k_all = Tensor::cat(&[&base_k, &win_k], 2)?;
        let v_all = Tensor::cat(&[&base_v, &win_v], 2)?;
        let mask_all = Tensor::cat(&[&mask_base, &mask_swa], 3)?;
        let output = Sdpa.run_attention(
            &q,
            &k_all,
            &v_all,
            &AttentionMask::Custom(mask_all),
            Some(ctx.flash_params()),
            &self.sdpa_params,
        )?;
        let output = if use_absorbed {
            self.kv_b_proj.project_value(&output)?
        } else {
            output
        };
        let attn_out = output.transpose(1, 2)?.reshape((bs, seq_len, ()))?;
        self.apply_output_gate_and_proj(xs, attn_out)
    }

    /// The layer under `vb`; `rotary_emb` none for an MLA without positions (Kimi's).
    pub fn load(
        ctx: &LayerCtx<'_, MlaConfig>,
        rotary_emb: Option<Arc<DeepSeekV2RotaryEmbedding>>,
        vb: ShardedVarBuilder,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self> {
        let LayerCtx {
            cfg,
            mapper,
            layer_idx,
            loading_isq,
            comm,
            dsa_shared,
            dsa_aux_layer_idx,
        } = *ctx;
        let mla = &cfg.attn;
        let q_head_dim = mla.q_head_dim();
        let q = match mla.q_lora_rank {
            Some(lora_rank) => {
                let a = ReplicatedLayer::new(
                    cfg.hidden_size,
                    lora_rank,
                    &cfg.quantization_config,
                    mla.attention_bias,
                    mapper.set_device(layer_idx, vb.pp("q_a_proj"), loading_isq),
                )?;
                let norm = LatentNorm::new(
                    cfg,
                    lora_rank,
                    mapper.set_device(layer_idx, vb.pp("q_a_layernorm"), false),
                )?;
                let b = ColumnParallelLayer::new(
                    lora_rank,
                    cfg.num_attention_heads * q_head_dim,
                    &cfg.quantization_config,
                    false,
                    comm,
                    mapper.set_device(layer_idx, vb.pp("q_b_proj"), loading_isq),
                )?;
                QProj::Lora { a, norm, b }
            }
            None => QProj::Plain(ColumnParallelLayer::new(
                cfg.hidden_size,
                cfg.num_attention_heads * q_head_dim,
                &cfg.quantization_config,
                false,
                comm,
                mapper.set_device(layer_idx, vb.pp("q_proj"), loading_isq),
            )?),
        };

        let kv_a_proj_with_mqa = ReplicatedLayer::new(
            cfg.hidden_size,
            mla.kv_lora_rank + mla.qk_rope_head_dim,
            &cfg.quantization_config,
            mla.attention_bias,
            mapper.set_device(layer_idx, vb.pp("kv_a_proj_with_mqa"), loading_isq),
        )?;
        let kv_a_layernorm = LatentNorm::new(
            cfg,
            mla.kv_lora_rank,
            mapper.set_device(layer_idx, vb.pp("kv_a_layernorm"), false),
        )?;
        let k_rope_only_layernorm = mla
            .rope_key_norm
            .then(|| {
                RmsNorm::new(
                    mla.qk_rope_head_dim,
                    cfg.rms_norm_eps,
                    mapper.set_device(layer_idx, vb.pp("k_rope_only_layernorm"), false),
                )
            })
            .transpose()?;
        let layer_device = mapper.device_for(layer_idx, false).unwrap_or(vb.device());
        let kv_b_vb = if mla.qk_rope_head_dim > 0
            && crate::mla::uses_mla_paged_cache(paged_attn.is_some(), layer_device.is_cuda())
        {
            if let Some(registry) = vb.lora_registry() {
                for name in ["kv_b_proj", "k_b_proj", "v_b_proj"] {
                    registry
                        .exclude_site(LoraSiteKey::new(vb.pp(name).prefix()), KV_B_LORA_EXCLUDED);
                }
            }
            vb.clone().without_lora_registry()
        } else {
            vb.clone()
        };
        let k_b_vb = kv_b_vb.pp("k_b_proj");
        let v_b_vb = kv_b_vb.pp("v_b_proj");
        let kv_b_proj = match (
            crate::layers::contains_tensor_or_weight_source(&k_b_vb, "weight"),
            crate::layers::contains_tensor_or_weight_source(&v_b_vb, "weight"),
        ) {
            (true, true) => MlaKvBProjection::split(
                ColumnParallelLayer::new(
                    mla.qk_nope_head_dim,
                    cfg.num_attention_heads * mla.kv_lora_rank,
                    &cfg.quantization_config,
                    false,
                    comm,
                    mapper.set_device(layer_idx, k_b_vb, loading_isq),
                )?,
                ColumnParallelLayer::new(
                    mla.kv_lora_rank,
                    cfg.num_attention_heads * mla.v_head_dim,
                    &cfg.quantization_config,
                    false,
                    comm,
                    mapper.set_device(layer_idx, v_b_vb, loading_isq),
                )?,
            ),
            (false, false) => MlaKvBProjection::fused(ColumnParallelLayer::new(
                mla.kv_lora_rank,
                cfg.num_attention_heads * (q_head_dim - mla.qk_rope_head_dim + mla.v_head_dim),
                &cfg.quantization_config,
                false,
                comm,
                mapper.set_device(layer_idx, kv_b_vb.pp("kv_b_proj"), loading_isq),
            )?),
            _ => inference_tensor::bail!(
                "{} layer {layer_idx} has incomplete split MLA weights",
                mla.label
            ),
        };

        let output_gate = mla
            .output_gate
            .map(|gate| {
                let shape = GateShape {
                    input: cfg.hidden_size,
                    heads: cfg.num_attention_heads,
                    head_dim: mla.v_head_dim,
                    replicated: false,
                };
                LoadedGate::new(gate, shape, &cfg.quantization_config, comm, |isq| {
                    mapper.set_device(layer_idx, vb.clone(), isq && loading_isq)
                })
            })
            .transpose()?;

        let o_proj = RowParallelLayer::new(
            cfg.num_attention_heads * mla.v_head_dim,
            cfg.hidden_size,
            &cfg.quantization_config,
            mla.attention_bias,
            comm,
            mapper.set_device(layer_idx, vb.pp(mla.o_proj_name), loading_isq),
        )?;

        let dsa = match mla.dsa {
            Some(dsa) => {
                if let Some(aux_offset) = mla.dsa_aux_offset(layer_idx) {
                    let q_lora_rank = mla.q_lora_rank.ok_or_else(|| {
                        inference_tensor::Error::msg(format!(
                            "{}: DSA indexer requires q_lora_rank",
                            mla.label
                        ))
                    })?;
                    let vb_idx = vb.pp(dsa.names.prefix);
                    let indexer = DsaIndexer::load(
                        cfg.hidden_size,
                        q_lora_rank,
                        dsa,
                        &cfg.quantization_config,
                        mapper.set_device(layer_idx, vb_idx.clone(), loading_isq),
                        mapper.set_device(layer_idx, vb_idx, false),
                    )?;
                    Some(DsaLayer::Full {
                        indexer: Box::new(indexer),
                        aux_layer_idx: dsa_aux_layer_idx
                            .unwrap_or_else(|| cfg.kv_layer_count() + aux_offset),
                        shared: dsa_shared.cloned(),
                    })
                } else {
                    let shared = dsa_shared.cloned().ok_or_else(|| {
                        inference_tensor::Error::msg(format!(
                            "{}: shared DSA layer {layer_idx} has no shared state",
                            mla.label
                        ))
                    })?;
                    Some(DsaLayer::Shared { shared })
                }
            }
            None => None,
        };

        if mla.sinks.is_some() && dsa.is_none() && cfg.window.is_none() {
            inference_tensor::bail!("{}: attention sinks need the DSA indexer", mla.label);
        }
        let sinks = mla
            .sinks
            .map(|name| {
                let heads = cfg.num_attention_heads;
                let vb = mapper.set_device(layer_idx, vb.clone(), false);
                vb.get_with_hints_dtype(heads, name, Default::default(), DType::F32)
            })
            .transpose()?;

        let mla_weights = MlaWeights::new(
            paged_attn.is_some(),
            mapper.device_for(layer_idx, loading_isq),
        );

        Ok(Self {
            q,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            k_rope_only_layernorm,
            kv_b_proj,
            output_gate,
            o_proj,
            o_proj_name: mla.o_proj_name,
            rotary_emb,
            dsa,
            dims: MlaDims {
                kv_lora_rank: mla.kv_lora_rank,
                qk_nope_head_dim: mla.qk_nope_head_dim,
                qk_rope_head_dim: mla.qk_rope_head_dim,
                v_head_dim: mla.v_head_dim,
            },
            sinks_name: mla.sinks,
            q_head_dim,
            attention_temperature: mla.attention_temperature,
            paged_attn,
            num_attention_heads: cfg.num_attention_heads / comm.world_size(),
            sdpa_params: SdpaParams {
                n_kv_groups: 1,
                softcap: None,
                softmax_scale: mla.softmax_scale,
                sliding_window: cfg.window,
                sinks,
                chunk: None,
            },
            mla_weights,
        })
    }

    /// The paged cache's view of the stack's layers.
    pub fn metadata(
        cfg: &FamilyConfig<MlaConfig>,
        attention_mechanism: &AttentionImplementation,
        real_device: &Device,
        world_size: usize,
    ) -> ModelConfigMetadata {
        let mla = &cfg.attn;
        let paged = matches!(attention_mechanism, AttentionImplementation::PagedAttention);
        let mla_layout = cfg.window.is_none()
            && mla.qk_rope_head_dim > 0
            && crate::mla::uses_mla_paged_cache(paged, real_device.is_cuda());
        ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.kv_layer_count(),
            hidden_size: cfg.hidden_size,
            num_kv_heads: (cfg.num_attention_heads / world_size).max(1),
            num_attn_heads: (cfg.num_attention_heads / world_size).max(1),
            sliding_window: cfg
                .window
                .or(cfg.windowed.as_ref().and_then(|layers| layers.cfg.window)),
            k_head_dim: mla.q_head_dim(),
            v_head_dim: if paged {
                mla.q_head_dim()
            } else {
                mla.v_head_dim
            },
            kv_cache_layout: if mla_layout {
                crate::paged_attention::KvCacheLayout::Mla {
                    kv_lora_rank: mla.kv_lora_rank,
                    kpe_head_dim: mla.qk_rope_head_dim,
                }
            } else {
                crate::paged_attention::KvCacheLayout::Standard
            },
        }
    }
}
