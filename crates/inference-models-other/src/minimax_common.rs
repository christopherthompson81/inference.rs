//! Partial RoPE and paged/eager SDPA helpers shared by `minimax_01` and `minimax_m3`.

#![allow(clippy::cast_precision_loss)]

use inference_quant::QuantMethod;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    attention::{AttentionMask, SdpaParams},
    kv_cache::KvCache,
    layers::{self, RotaryEmbedding, Sdpa},
    model::ModelForwardContext,
    paged_attention::{PagedAttention, PagedAttentionInputMetadata},
};

pub(crate) const MAX_ROPE_TABLE_POSITIONS: usize = 131_072;

pub(crate) struct CappedPartialRotary {
    table: RotaryEmbedding,
    table_len: usize,
    inv_freq: Tensor,
    is_gpt_neox: bool,
}

impl CappedPartialRotary {
    pub(crate) fn new(
        theta: f32,
        rotary_dim: usize,
        max_position_embeddings: usize,
        device: &Device,
        is_gpt_neox: bool,
        dtype: DType,
    ) -> Result<Self> {
        let table_len = max_position_embeddings.clamp(1, MAX_ROPE_TABLE_POSITIONS);
        let table =
            RotaryEmbedding::new_partial(theta, rotary_dim, table_len, device, is_gpt_neox, dtype)?;
        let inv_freq_vals: Vec<f32> = (0..rotary_dim)
            .step_by(2)
            .map(|i| 1.0_f32 / theta.powf(i as f32 / rotary_dim as f32))
            .collect();
        let half = inv_freq_vals.len();
        let inv_freq = Tensor::from_vec(inv_freq_vals, (1, half), device)?;
        Ok(Self {
            table,
            table_len,
            inv_freq,
            is_gpt_neox,
        })
    }

    pub(crate) fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
        max_pos: usize,
    ) -> Result<(Tensor, Tensor)> {
        if max_pos <= self.table_len {
            return self.table.forward(q, k, positions);
        }
        // Positions past the precomputed cap compute cos/sin on demand to avoid huge tables.
        let pos_f = positions.to_dtype(DType::F32)?.reshape(((), 1))?;
        let freqs = pos_f.matmul(&self.inv_freq)?;
        let cos = freqs.cos()?.to_dtype(q.dtype())?;
        let sin = freqs.sin()?.to_dtype(q.dtype())?;
        layers::apply_rotary_preselected_qk(q, k, &cos, &sin, self.is_gpt_neox)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_paged_or_eager_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attention_mask: &AttentionMask,
    kv_cache: &mut KvCache,
    ctx: &mut ModelForwardContext<'_>,
    layer_idx: usize,
    paged_attn: Option<&PagedAttention>,
    sdpa_params: &SdpaParams,
    o_proj: &dyn QuantMethod,
    b_sz: usize,
    seq_len: usize,
) -> Result<Tensor> {
    let y = match paged_attn {
        Some(paged_attn) => match ctx.paged_layer(layer_idx) {
            Some(((key_cache, value_cache), input_metadata)) => paged_attn.forward(
                q,
                k,
                v,
                attention_mask,
                Some(key_cache),
                Some(value_cache),
                input_metadata,
                sdpa_params,
                Some(ctx.flash_params()),
            )?,
            None => {
                let input_metadata = PagedAttentionInputMetadata::dummy(q.device())?;
                paged_attn.forward(
                    q,
                    k,
                    v,
                    attention_mask,
                    None,
                    None,
                    &input_metadata,
                    sdpa_params,
                    Some(ctx.flash_params()),
                )?
            }
        },
        None => {
            let (k, v) = kv_cache.append(k, v)?;
            Sdpa.run_attention(
                q,
                &k,
                &v,
                attention_mask,
                Some(ctx.flash_params()),
                sdpa_params,
            )?
        }
    };
    let y = if !matches!(attention_mask, AttentionMask::None) {
        y.transpose(1, 2)?
            .contiguous()?
            .reshape((b_sz, seq_len, ()))?
    } else {
        y.reshape((b_sz, seq_len, ()))?
    };
    o_proj.forward(&y)
}
