//! NemoChonk's attention: many query heads over one key and value head, no positions, each query reading the keys DSA's
//! indexer picks for it.

use std::sync::Arc;

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{Module, Result, Tensor, nn::LayerNorm};

use super::{LayerLoad, config::IndexerParams};
use crate::attention::{AttentionMask, Sdpa, SdpaParams};
use crate::dsa::DsaIndexer;
use crate::kv_cache::KvCache;
use crate::layers::layer_norm;
use crate::model::ModelForwardContext;
use crate::paged_attention::{AttentionImplementation, PagedAttention};
use crate::utils::unvarbuilder::UnVarBuilder;

const INDEXER: &str = "indexer";
const QUERY_NORM: &str = "q_input_norm";

pub(super) struct SparseMqa {
    wq: Arc<dyn QuantMethod>,
    wk: Arc<dyn QuantMethod>,
    wv: Arc<dyn QuantMethod>,
    wo: Arc<dyn QuantMethod>,
    indexer: DsaIndexer,
    // over what the indexer's queries are projected from
    query_norm: LayerNorm,
    // the paged pool's layer of the indexer's keys
    aux_layer_idx: Option<usize>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl SparseMqa {
    pub(super) fn load(
        load: &LayerLoad<'_>,
        indexer: &IndexerParams,
        aux_layer_idx: Option<usize>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let cfg = load.cfg;
        let (hidden, head_dim) = (cfg.dim, cfg.head_dim);
        let vb_plain = load.plain(vb.pp(INDEXER));
        let vb = load.quantizable(vb);
        let quantization = &cfg.quantization_config;
        let projection = |size_in, size_out, name| {
            ReplicatedLayer::new(size_in, size_out, quantization, false, vb.pp(name))
        };
        let dsa = indexer.dsa();
        Ok(Self {
            wq: projection(hidden, cfg.n_heads * head_dim, "wq")?,
            wk: projection(hidden, cfg.n_kv_heads * head_dim, "wk")?,
            wv: projection(hidden, cfg.n_kv_heads * head_dim, "wv")?,
            wo: projection(cfg.n_heads * head_dim, hidden, "wo")?,
            query_norm: layer_norm(hidden, indexer.norm_eps, vb_plain.pp(QUERY_NORM))?,
            indexer: DsaIndexer::load(hidden, hidden, dsa, quantization, vb.pp(INDEXER), vb_plain)?,
            aux_layer_idx,
            paged_attn: match load.attention {
                AttentionImplementation::Eager => None,
                AttentionImplementation::PagedAttention => {
                    Some(PagedAttention::new(head_dim, load.device, None)?)
                }
            },
            sdpa_params: SdpaParams {
                n_kv_groups: cfg.n_heads / cfg.n_kv_heads,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
            heads: cfg.n_heads,
            kv_heads: cfg.n_kv_heads,
            head_dim,
        })
    }

    pub(super) fn forward(
        &self,
        xs: &Tensor,
        mask: &AttentionMask,
        kv_cache: &mut KvCache,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let (batch, tokens, _) = xs.dims3()?;
        let heads = |proj: &Arc<dyn QuantMethod>, heads| {
            proj.forward(xs)?
                .reshape((batch, tokens, heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = heads(&self.wq, self.heads)?;
        let k = heads(&self.wk, self.kv_heads)?;
        let v = heads(&self.wv, self.kv_heads)?;
        let step =
            self.indexer
                .project_and_rotate(xs, &self.query_norm.forward(xs)?, None, None)?;

        // without a mask the paged cache gives tokens before heads
        let mut tokens_first = false;
        let paged = ctx.paged_layer(layer_idx);
        let attended = if let (Some(paged_attn), Some(((keys, values), metadata))) =
            (&self.paged_attn, paged)
        {
            let Some(((index_keys, index_values), _)) =
                self.aux_layer_idx.and_then(|idx| ctx.paged_layer(idx))
            else {
                inference_tensor::bail!("layer {layer_idx}'s indexer has no paged layer");
            };
            let layout = DsaIndexer::paged_batch_layout(
                batch,
                tokens,
                ctx.seqlen_offsets(),
                xs.device(),
                metadata,
            )?;
            self.indexer.write_paged_keys(
                &step.k,
                None,
                &index_keys,
                &index_values,
                paged_attn,
                metadata,
            )?;
            if layout.max_total_len() > self.indexer.cfg().sparse_threshold() {
                let slots = metadata
                    .slot_mappings
                    .get(&xs.device().location())
                    .ok_or_else(|| inference_tensor::Error::msg("no slots for the step's K/V"))?;
                paged_attn.write_rows(&k, &v, &keys, &values, slots)?;
                self.indexer.sparse_standard_paged_forward(
                    &q,
                    &k,
                    &v,
                    &step,
                    &keys,
                    &values,
                    &index_keys,
                    &index_values,
                    &layout,
                    self.head_dim,
                    self.sdpa_params.softmax_scale,
                )?
            } else {
                tokens_first = matches!(mask, AttentionMask::None);
                paged_attn.forward(
                    &q,
                    &k,
                    &v,
                    mask,
                    Some(keys),
                    Some(values),
                    metadata,
                    &self.sdpa_params,
                    Some(ctx.flash_params()),
                )?
            }
        } else {
            let past = kv_cache.current_seq_len();
            if past == 0 {
                // a preallocated buffer has no room for the indexer's keys
                kv_cache.reset();
            }
            let (cached, v) = kv_cache.append(&self.indexer.with_riders(&step, &k)?, &v)?;
            let (k, sparse) = self.indexer.split_riders(&step, &cached, past, q.dtype())?;
            let mask = sparse.map_or_else(|| mask.clone(), AttentionMask::Custom);
            Sdpa.run_attention(
                &q,
                &k,
                &v,
                &mask,
                Some(ctx.flash_params()),
                &self.sdpa_params,
            )?
        };
        let attended = if tokens_first {
            attended
        } else {
            attended.transpose(1, 2)?
        };
        let attended = attended.reshape((batch, tokens, self.heads * self.head_dim))?;
        self.wo.forward(&attended)
    }

    pub(super) fn add_residual(&self, uvb: &UnVarBuilder) {
        let uvb = uvb.pp(INDEXER);
        self.indexer.add_residual(&uvb);
        let uvb = uvb.pp(QUERY_NORM);
        uvb.add_tensor("weight", self.query_norm.weight().clone());
        if let Some(bias) = self.query_norm.bias() {
            uvb.add_tensor("bias", bias.clone());
        }
    }
}
