//! Shared hybrid KDA + MLA layer helpers used by `kda_mla` and `kimi_k3`.

use std::sync::Arc;

use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::decoder::LayerAttention;
use crate::deepseek_family::{FamilyConfig, LayerCtx, MlaAttention, MlaConfig, Moe, MoeOrMlp};
use crate::device_map::DeviceMapper;
use crate::gdn::{KdaConfig, KimiDeltaAttention, RecurrentBatchKind};
use crate::kv_cache::{
    HybridCache, HybridCacheConfig, HybridLayerType, RecurrentLayerConfig, RecurrentStateSpec,
};
use crate::layers::{Activation, DeepSeekV2RotaryEmbedding, Mlp};
use crate::model::WholeRun;
use crate::paged_attention::{AttentionImplementation, PagedAttention};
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
