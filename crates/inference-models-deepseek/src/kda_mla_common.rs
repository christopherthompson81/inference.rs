//! Shared hybrid KDA + MLA layer helpers used by `kda_mla` and `kimi_k3`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::decoder::LayerAttention;
use crate::deepseek_family::{FamilyConfig, LayerCtx, MlaAttention, MlaConfig, Moe, MoeOrMlp};
use crate::device_map::DeviceMapper;
use crate::gdn::{
    GdnLayerCache, KdaConfig, KdaReplayInputs, KimiDeltaAttention, RecurrentBatchKind,
};
use crate::kv_cache::{
    HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, RecurrentLayerConfig,
    RecurrentStateSpec,
};
use crate::layers::{Activation, DeepSeekV2RotaryEmbedding, Mlp};
use crate::model::{ModelForwardContext, RecurrentMetadata, WholeRun};
use crate::paged_attention::{AttentionImplementation, PagedAttention};
use crate::speculative::SpeculativeCommitRow;
use crate::utils::unvarbuilder::UnVarBuilder;

pub(crate) enum KdaMlaMixer {
    Mla(Box<MlaAttention>),
    Kda(Box<KimiDeltaAttention>),
}

impl KdaMlaMixer {
    /// Over a streamed run's states, from no state of its own.
    pub(crate) fn forward_alone(
        &self,
        xs: &Tensor,
        kda_config: &KdaConfig,
        layer_idx: usize,
        run: &mut WholeRun<'_>,
    ) -> Result<Tensor> {
        match self {
            Self::Mla(attn) => {
                let mask = run.mask(None)?;
                let mut cache = run.cache();
                attn.forward(xs, &mask, Some(&mut cache), &mut run.ctx, layer_idx, None)
            }
            Self::Kda(kda) => {
                let mut state = kda_config.fresh_state(run.batch, run.dtype, run.device)?;
                kda.forward(xs, &mut state, RecurrentBatchKind::Prefill)
            }
        }
    }

    pub(crate) fn add_residual(&self, attn: &UnVarBuilder) {
        match self {
            Self::Mla(mla) => mla.add_residual(attn),
            Self::Kda(kda) => kda.add_residual(attn),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_kda_mla_mixer(
    is_full_attention: bool,
    rope: Option<Arc<DeepSeekV2RotaryEmbedding>>,
    attention_mechanism: AttentionImplementation,
    device: &Device,
    ctx: &LayerCtx<'_, MlaConfig>,
    kda: &KdaConfig,
    vb_attn: ShardedVarBuilder,
    loading_isq: bool,
) -> Result<KdaMlaMixer> {
    if is_full_attention {
        let paged_attn = match attention_mechanism {
            AttentionImplementation::Eager => None,
            AttentionImplementation::PagedAttention => {
                Some(PagedAttention::new(ctx.cfg.attn.v_head_dim, device, None)?)
            }
        };
        Ok(KdaMlaMixer::Mla(Box::new(MlaAttention::load(
            ctx, rope, vb_attn, paged_attn,
        )?)))
    } else {
        Ok(KdaMlaMixer::Kda(Box::new(KimiDeltaAttention::load(
            kda,
            ctx.mapper.set_device(ctx.layer_idx, vb_attn, loading_isq),
        )?)))
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_kda_moe_or_mlp(
    is_moe_layer: bool,
    ctx: &LayerCtx<'_, MlaConfig>,
    family: &FamilyConfig<MlaConfig>,
    vb_layer: &ShardedVarBuilder,
    moe_name: &'static str,
    mlp_name: &'static str,
    mlp_act: Activation,
    real_device: Device,
    loading_isq: bool,
) -> Result<(MoeOrMlp, &'static str)> {
    if is_moe_layer {
        Ok((
            MoeOrMlp::Moe(Box::new(Moe::new(ctx, vb_layer.pp(moe_name), real_device)?)),
            moe_name,
        ))
    } else {
        Ok((
            MoeOrMlp::Mlp(Mlp::new(
                ctx.mapper
                    .set_device(ctx.layer_idx, vb_layer.pp(mlp_name), loading_isq),
                family.hidden_size,
                family.intermediate_size,
                &family.quantization_config,
                mlp_act,
                ctx.comm,
            )?),
            mlp_name,
        ))
    }
}

pub(crate) fn build_kda_hybrid_cache(
    paged_layers: &[bool],
    mapper: &dyn DeviceMapper,
    real_device: &Device,
    max_seq_len: usize,
    kda: &KdaConfig,
    state_dtype: DType,
    dtype: DType,
) -> Result<HybridCache> {
    let layer_devices = (0..paged_layers.len())
        .map(|layer| {
            mapper
                .device_for(layer, false)
                .unwrap_or(real_device)
                .clone()
        })
        .collect::<Vec<_>>();
    HybridCache::new(
        HybridCacheConfig {
            initial_capacity: None,
            layer_types: paged_layers
                .iter()
                .map(|&full| {
                    if full {
                        HybridLayerType::Attention
                    } else {
                        HybridLayerType::Recurrent
                    }
                })
                .collect(),
            max_seq_len,
            recurrent: RecurrentLayerConfig {
                conv_dim: kda.conv_dim(),
                conv_width: kda.conv_kernel,
                state: RecurrentStateSpec::Opaque {
                    dims: vec![kda.heads, kda.head_dim, kda.head_dim],
                },
                recurrent_dtype: Some(state_dtype),
            },
            auxiliary: Vec::new(),
        },
        dtype,
        &layer_devices,
    )
}

/// A KDA layer's state before a verify step, and what the step's rows did to it.
struct KdaReplay {
    layer_idx: usize,
    indices: Tensor,
    host_indices: Option<Vec<u32>>,
    conv_state: Tensor,
    recurrent_state: Tensor,
    inputs: KdaReplayInputs,
}

/// One forward's KDA layers. A verify step keeps what undoes the rows it may reject.
pub(crate) struct KdaPass {
    label: &'static str,
    metadata: RecurrentMetadata,
    verifying: bool,
    replays: Vec<KdaReplay>,
}

impl KdaPass {
    pub(crate) fn new(
        ctx: &ModelForwardContext<'_>,
        label: &'static str,
        drafting: bool,
    ) -> Result<Self> {
        let Some(metadata) = ctx.recurrent_metadata().cloned() else {
            inference_tensor::bail!("{label} needs the hybrid cache's recurrent metadata");
        };
        let verifying =
            drafting && matches!(metadata.batch_kind(), RecurrentBatchKind::SpeculativeDecode);
        Ok(Self {
            label,
            metadata,
            verifying,
            replays: Vec::new(),
        })
    }

    pub(crate) fn forward(
        &mut self,
        kda: &KimiDeltaAttention,
        layer_idx: usize,
        xs: &Tensor,
        cache: &mut HybridCache,
    ) -> Result<Tensor> {
        let label = self.label;
        let host_indices = self.metadata.state_indices_host();
        let batch_kind = self.metadata.batch_kind();
        let Some(indices) = cache.state_indices_for_layer(layer_idx)? else {
            inference_tensor::bail!("{label} layer {layer_idx} has no recurrent state indices");
        };
        let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(layer_idx) else {
            inference_tensor::bail!("{label} layer {layer_idx} has no recurrent state");
        };
        let mut state = GdnLayerCache::checkout(pool, &indices, host_indices)?;
        let out = if self.verifying {
            let (conv_state, recurrent_state) = if state.slots.is_some() {
                (
                    pool.gather_conv_state(&indices)?,
                    pool.gather_recurrent_state(&indices)?,
                )
            } else {
                (
                    state.conv_state.contiguous()?.copy()?,
                    state.recurrent_state.contiguous()?.copy()?,
                )
            };
            let (out, inputs) = kda.forward_replayable(xs, &mut state, batch_kind)?;
            self.replays.push(KdaReplay {
                layer_idx,
                indices: indices.clone(),
                host_indices: host_indices.map(<[u32]>::to_vec),
                conv_state,
                recurrent_state,
                inputs,
            });
            out
        } else {
            kda.forward(xs, &mut state, batch_kind)?
        };
        state.commit(pool, &indices, host_indices)?;
        Ok(out)
    }
}

/// The last verify step's [`KdaPass`], until its commit.
#[derive(Default)]
pub(crate) struct KdaReplays(Mutex<Vec<KdaReplay>>);

impl KdaReplays {
    pub(crate) fn keep(&self, pass: KdaPass) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = pass.replays;
    }

    /// Leaves each sequence's KDA states as the rows it keeps made them; `kda` gives a layer's module.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn rewind<'a>(
        &self,
        cache: &mut HybridCache,
        kda: impl Fn(usize) -> Option<&'a KimiDeltaAttention>,
        rows: &[SpeculativeCommitRow],
    ) -> Result<()> {
        let replays = std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner));
        let mut groups: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for row in rows.iter().filter(|row| !row.accepted_all) {
            groups
                .entry(row.keep_rows)
                .or_default()
                .push(row.batch_idx as u32);
        }
        if replays.is_empty() || groups.is_empty() {
            return Ok(());
        }
        let batch = replays[0].indices.dim(0)?;
        let device = replays[0].indices.device().clone();
        let group_rows = groups
            .values()
            .map(|rows| {
                let whole =
                    rows.len() == batch && rows.iter().enumerate().all(|(i, &r)| r == i as u32);
                (!whole)
                    .then(|| Tensor::new(rows.as_slice(), &device))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        for replay in &replays {
            let Some(kda) = kda(replay.layer_idx) else {
                inference_tensor::bail!("KDA replay of non-KDA layer {}", replay.layer_idx);
            };
            let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(replay.layer_idx) else {
                inference_tensor::bail!("Hybrid cache layer {} is not recurrent", replay.layer_idx);
            };
            for ((&keep, batch_rows), rows_on_device) in groups.iter().zip(&group_rows) {
                let pick = |t: &Tensor| -> Result<Tensor> {
                    match rows_on_device {
                        Some(rows) => t.contiguous()?.index_select(rows, 0),
                        None => Ok(t.clone()),
                    }
                };
                let conv_state = pick(&replay.conv_state)?;
                let recurrent_state = pick(&replay.recurrent_state)?;
                let slots = pick(&replay.indices)?;
                let host_slots: Option<Vec<u32>> = replay
                    .host_indices
                    .as_ref()
                    .map(|host| batch_rows.iter().map(|&row| host[row as usize]).collect());
                let host_slots = host_slots.as_deref();
                pool.scatter_conv_state_with_host_indices(&slots, host_slots, &conv_state)?;
                pool.scatter_recurrent_state_with_host_indices(
                    &slots,
                    host_slots,
                    &recurrent_state,
                )?;
                let mut state = GdnLayerCache::checkout(pool, &slots, host_slots)?;
                let sub_inputs;
                let inputs = match rows_on_device {
                    Some(rows) => {
                        sub_inputs = replay.inputs.select_rows(rows)?;
                        &sub_inputs
                    }
                    None => &replay.inputs,
                };
                kda.replay(inputs, &mut state, keep)?;
                state.commit(pool, &slots, host_slots)?;
            }
        }
        Ok(())
    }
}
