//! MTP speculative decoding for Qwen3.5 / Qwen3.8 using the checkpoint's built-in head.
//!
//! Follows vLLM's EAGLE-style proposer: after every target step the drafter is refreshed over the
//! accepted rows (input token shifted by one, target hidden state, same position), which writes its
//! own paged KV for those positions and yields the first draft; further drafts are chained from the
//! drafter's own hidden state at consecutive positions.

use crate::attention::FlashParams;
use std::sync::{Arc, atomic::Ordering};

use inference_tensor::{IndexOp, Result, Tensor};

use crate::{
    attention::AttentionMask,
    get_mut_arcmutex,
    layers::CausalMasker,
    layers::masker::CausalMaskConfig,
    speculative::{
        AUTO_DEPTHS, AUTO_MAX_DEPTH, MtpRuntimeConfig, SpeculativeAttachInfo, SpeculativeBatchPlan,
        SpeculativeCommitRow, SpeculativeConfig, SpeculativeGraphPlan, SpeculativeGraphState,
        SpeculativeKvCache, SpeculativePrefillCtx, SpeculativeProposal, SpeculativeProposalBatch,
        SpeculativeProposeBatchCtx, SpeculativeProposePreparation, SpeculativeProposePrepareCtx,
        SpeculativeTargetMixin, TargetAttentionInputs, auto_depth_graph_plans, depths_up_to,
        paged_rows::make_paged_rows_metadata, proposer::sample_draft_rows,
    },
};
use inference_drafters::dflash::{DFlashLoadTarget, HyperTap};
use inference_drafters::host::{DrafterAttach, DrafterTarget, ExternalDrafter};

use super::{
    Qwen3_5Model,
    mtp::{MtpAttentionInputs, MtpDraft, Qwen3_5MtpHead},
    qsa::{QsaLayerInput, QsaRow, QsaStep, QsaStepInput},
    text::{Qwen3_5TextModel, SpecCapture, SpecGraphState},
};

/// vLLM's documented setting for these single-layer MTP heads.
pub const DEFAULT_MTP_N_PREDICT: usize = 2;
// On larger models the verify forward dominates the step, so deeper drafting pays; measured on
// Qwen3.8-27B: n=3 beats n=2 by ~5% while n=4 over-drafts (acceptance falls under 50%).
pub const DEFAULT_MTP_N_PREDICT_LARGE: usize = 3;
pub use crate::decoder::DEFAULT_MTP_N_PREDICT_OFFLOADED;
const MTP_LARGE_HIDDEN_SIZE: usize = 4096;
// Verify cost grows with block width and quantized targets accept shorter blocks anyway; deeper
// drafting stays available via --mtp-n-predict.
const MROPE_DIMS: usize = 3;
// Feeds prompt rows whose next token is not known yet; their KV is rewritten before it is ever attended to
const PLACEHOLDER_TOKEN: u32 = 0;

/// The last prompt position of a sequence: its next token is only known once sampled, so the
/// drafter processes it during bootstrap instead of prefill.
pub(super) struct PendingPromptTail {
    pub(super) position: usize,
    pub(super) hidden: Tensor,
    pub(super) mrope: [u32; MROPE_DIMS],
}

/// One drafter query row: which sequence, at which target position, fed which (shifted) token.
struct DraftRow {
    seq_id: usize,
    position: usize,
    token: u32,
    mrope: [u32; MROPE_DIMS],
}

use crate::speculative::mtp::MtpForwardInputs;

impl Qwen3_5TextModel {
    fn mtp_n_predict(&self) -> usize {
        self.mtp_n_predict.load(Ordering::Relaxed)
    }

    fn mtp_head(&self) -> Result<&Qwen3_5MtpHead> {
        self.mtp
            .as_ref()
            .ok_or_else(|| inference_tensor::Error::msg("Qwen3.5 MTP head is not loaded"))
    }

    /// Runs the drafter over `rows` (all sequences flattened, `[1, rows]`) and returns its outputs per row
    /// `[1, rows, _]`, writing drafter KV at each row's position.
    fn drafter_forward(
        &self,
        head: &Qwen3_5MtpHead,
        rows: &[DraftRow],
        target_hidden: &Tensor,
        kv_cache: &[(Tensor, Tensor)],
        paged_meta: &crate::paged_attention::PagedAttentionMeta,
    ) -> Result<MtpDraft> {
        let device = head.device();
        let n = rows.len();
        // QSA plans each sequence's rows together, so a QSA head runs its rows as a batch of one-row sequences
        let shape = if head.qsa().is_some() { (n, 1) } else { (1, n) };
        let seq_ids = rows.iter().map(|row| row.seq_id).collect::<Vec<_>>();
        let context_lens = rows.iter().map(|row| row.position + 1).collect::<Vec<_>>();
        let tokens = rows.iter().map(|row| row.token).collect::<Vec<_>>();
        let starts = rows.iter().map(|row| row.position).collect::<Vec<_>>();
        let mut mrope = Vec::with_capacity(MROPE_DIMS * n);
        for dim in 0..MROPE_DIMS {
            mrope.extend(rows.iter().map(|row| row.mrope[dim]));
        }
        let target_hidden = target_hidden
            .to_device(device)?
            .to_dtype(head.dtype())?
            .reshape((shape.0, shape.1, ()))?;
        let forward =
            |inputs: MtpForwardInputs<'_>| self.drafter_forward_inputs(head, inputs, kv_cache);
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if paged_meta.sliding_window.is_none() {
            let kv = mtp_kv_layers(head)
                .map(|layer| {
                    kv_cache
                        .get(layer)
                        .map(|(k, v)| [k.id(), v.id()])
                        .ok_or_else(|| inference_tensor::Error::msg("paged cache has no MTP layer"))
                })
                .collect::<Result<Vec<_>>>()?
                .concat();
            let run = crate::speculative::mtp_graph::MtpGraphRun {
                shape,
                tokens: crate::speculative::mtp_graph::MtpGraphTokens::Host(&tokens),
                head_positions: &mrope,
                positions: &context_lens,
                starts: &starts,
                target_hidden: &target_hidden.contiguous()?,
                decode_rows: crate::speculative::paged_rows::make_paged_rows_decode_rows(
                    &seq_ids,
                    &context_lens,
                    paged_meta,
                    device,
                )?,
                kv,
            };
            if let Some(draft) = self.mtp_graphs.forward(&run, &forward)? {
                return Ok(draft);
            }
        }
        let metadata = make_paged_rows_metadata(&seq_ids, &context_lens, paged_meta, device)?;
        let tokens = Tensor::from_vec(tokens, shape, device)?;
        let positions = Tensor::from_vec(mrope, (MROPE_DIMS, shape.0, shape.1), device)?;
        forward(MtpForwardInputs {
            tokens: &tokens,
            positions: Some(&positions),
            target_hidden: &target_hidden,
            metadata: &metadata,
            starts: &starts,
        })
    }

    fn drafter_forward_inputs(
        &self,
        head: &Qwen3_5MtpHead,
        inputs: MtpForwardInputs<'_>,
        kv_cache: &[(Tensor, Tensor)],
    ) -> Result<MtpDraft> {
        let MtpForwardInputs {
            tokens,
            positions,
            target_hidden,
            metadata,
            starts,
        } = inputs;
        let positions = positions.ok_or_else(|| {
            inference_tensor::Error::msg("a Qwen3.5 MTP forward ropes its own positions")
        })?;
        let device = head.device();
        let (batch, len) = tokens.dims2()?;
        let n = batch * len;
        let mtp_kv = kv_cache
            .get(head.kv_layer_idx())
            .ok_or_else(|| inference_tensor::Error::msg("paged cache has no MTP layer"))?
            .clone();
        let qsa = head.qsa();
        let embeds = self.embed_tokens(tokens)?.to_dtype(head.dtype())?;
        let step = qsa
            .map(|(cfg, _)| {
                let qsa_rows = starts
                    .iter()
                    .map(|&start| QsaRow { start, len: 1 })
                    .collect::<Vec<_>>();
                QsaStep::new(QsaStepInput {
                    cfg,
                    rows: &qsa_rows,
                    query_len: 1,
                    input_metadata: metadata,
                    device,
                })
            })
            .transpose()?;
        let qsa_cache = qsa
            .map(|(_, layers)| {
                let layer = |idx: usize| {
                    kv_cache.get(idx).ok_or_else(|| {
                        inference_tensor::Error::msg("paged cache has no MTP QSA layer")
                    })
                };
                Ok::<_, inference_tensor::Error>((layer(layers.raw)?, layer(layers.pooled)?))
            })
            .transpose()?;
        let draft = head.forward(
            &embeds,
            target_hidden,
            positions,
            MtpAttentionInputs {
                kv_cache: mtp_kv,
                metadata,
                attention_mask: &AttentionMask::None,
                flash_params: &FlashParams::empty(false),
            },
            step.as_ref()
                .zip(qsa_cache)
                .map(|(step, ((k, v), (pooled_k, pooled_v)))| QsaLayerInput {
                    step,
                    cache: (k, v),
                    pooled: (pooled_k, pooled_v),
                }),
        )?;
        Ok(MtpDraft {
            logits_hidden: draft.logits_hidden.reshape((1, n, ()))?,
            chain_hidden: draft.chain_hidden.reshape((1, n, ()))?,
        })
    }

    /// Catch the drafter up over a whole prompt chunk with the target's own attention inputs: one causal
    /// prefill instead of one decode query per prompt row. Row p is fed token p+1; the last row of a
    /// final chunk has no next token yet, so it gets a placeholder whose KV the bootstrap refresh rewrites.
    fn drafter_prefill_chunk(
        &self,
        head: &Qwen3_5MtpHead,
        ctx: &SpeculativePrefillCtx<'_>,
        target: TargetAttentionInputs<'_>,
        capture: &SpecCapture,
        kv_cache: &[(Tensor, Tensor)],
    ) -> Result<()> {
        let device = head.device();
        let mtp_kv = kv_cache
            .get(head.kv_layer_idx())
            .ok_or_else(|| inference_tensor::Error::msg("paged cache has no MTP layer"))?
            .clone();
        let (batch, seq_len, _) = capture.hidden.dims3()?;
        if batch != ctx.chunk_ranges.len() {
            inference_tensor::bail!(
                "MTP prefill capture has {batch} rows for {} sequences",
                ctx.chunk_ranges.len()
            );
        }
        let mut shifted = Vec::with_capacity(batch * seq_len);
        let mut offsets = Vec::with_capacity(batch);
        for ((start, end), toks) in ctx.chunk_ranges.iter().zip(ctx.tokens.iter()) {
            offsets.push(*start);
            for row in 0..seq_len {
                let position = start + row;
                let token = (position + 1 < *end || !ctx.is_final_prompt_chunk)
                    .then(|| toks.get(position + 1).copied())
                    .flatten();
                shifted.push(token.unwrap_or(PLACEHOLDER_TOKEN));
            }
        }
        let tokens = Tensor::from_vec(shifted, (batch, seq_len), device)?;
        let embeds = self.embed_tokens(&tokens)?.to_dtype(head.dtype())?;
        let target_hidden = capture.hidden.to_device(device)?.to_dtype(head.dtype())?;
        let positions = capture.positions.to_device(device)?;
        // Same mask policy as the target's prompt forward: explicit causal mask on the first chunk only
        let attention_mask = if target.metadata.is_first_prompt_chunk {
            CausalMasker.make_causal_mask(
                &tokens,
                &offsets.as_slice(),
                head.dtype(),
                &CausalMaskConfig::default(),
            )?
        } else {
            AttentionMask::None
        };
        let qsa = head.qsa();
        let step = qsa
            .map(|(cfg, _)| {
                let qsa_rows = ctx
                    .chunk_ranges
                    .iter()
                    .map(|(start, end)| QsaRow {
                        start: *start,
                        len: end - start,
                    })
                    .collect::<Vec<_>>();
                QsaStep::new(QsaStepInput {
                    cfg,
                    rows: &qsa_rows,
                    query_len: seq_len,
                    input_metadata: target.metadata,
                    device,
                })
            })
            .transpose()?;
        let qsa_cache = qsa
            .map(|(_, layers)| {
                let layer = |idx: usize| {
                    kv_cache.get(idx).ok_or_else(|| {
                        inference_tensor::Error::msg("paged cache has no MTP QSA layer")
                    })
                };
                Ok::<_, inference_tensor::Error>((layer(layers.raw)?, layer(layers.pooled)?))
            })
            .transpose()?;
        head.forward(
            &embeds,
            &target_hidden,
            &positions,
            MtpAttentionInputs {
                kv_cache: mtp_kv,
                metadata: target.metadata,
                attention_mask: &attention_mask,
                flash_params: target.flash_params,
            },
            step.as_ref()
                .zip(qsa_cache)
                .map(|(step, ((k, v), (pooled_k, pooled_v)))| QsaLayerInput {
                    step,
                    cache: (k, v),
                    pooled: (pooled_k, pooled_v),
                }),
        )?;
        Ok(())
    }

    fn draft_logits(&self, normed_hidden: &Tensor) -> Result<Tensor> {
        let draft_head = self.draft_lm_head.lock().expect("draft lm_head poisoned");
        let head = draft_head.as_ref().unwrap_or_else(|| self.lm_head());
        // [1, rows, hidden] -> [rows, vocab]
        head.forward(normed_hidden)?.squeeze(0)
    }

    fn attach_dflash(
        &mut self,
        config: crate::speculative::MtpConfig,
        runtime: MtpRuntimeConfig,
    ) -> Result<Option<SpeculativeAttachInfo>> {
        let recurrent_capacity = self.cache.hybrid().recurrent_capacity();
        let serving_capacity = self
            .cache
            .hybrid()
            .fitted_serving_capacity()
            .unwrap_or_else(|| {
                recurrent_capacity.saturating_sub(crate::kv_cache::RECURRENT_GRAPH_PAD_SLOTS)
            });
        let (drafter, info) = ExternalDrafter::attach(
            &config,
            DrafterAttach {
                load: DFlashLoadTarget {
                    num_layers: self.layer_types.len(),
                    hidden_size: self.cfg.hidden_size,
                    yarn_rope_config: self.yarn_rope_config.as_ref(),
                    device: &self.device,
                    dtype: self.dtype,
                    logit_vocab: None,
                },
                checkpoint_lanes: self.cache.hybrid().checkpoint_lanes(),
                recurrent_capacity,
                serving_capacity,
                cache_config: &*self.paged_kv_config(),
                runtime,
                recurrent_pad_slots: crate::kv_cache::RECURRENT_GRAPH_PAD_SLOTS,
            },
        )?;
        let n_predict = drafter.n_predict();
        self.set_dflash_tap_layers(drafter.target_layer_ids.clone(), drafter.hyper_tap);
        self.mtp_n_predict.store(n_predict, Ordering::Relaxed);
        self.mtp_auto_depth
            .store(config.auto_depth, Ordering::Relaxed);
        self.mtp_primary_depth.store(n_predict, Ordering::Relaxed);
        self.set_store_spec_hidden(true);
        if let Some(ty) = config.draft_lm_head_isq {
            let head = self.lm_head().clone().apply_isq(
                Some(ty),
                self.device.clone(),
                &std::sync::atomic::AtomicUsize::new(0),
                None,
                inference_quant::QuantizeOntoGuard::new(),
            )?;
            *self.draft_lm_head.lock().expect("draft lm_head poisoned") = Some(head);
        }
        if let Some(head) = inference_drafters::draft_head::clustered_draft_head(
            &self.draft_lm_head(),
            config.draft_head_probes,
        )? {
            *self.draft_lm_head.lock().expect("draft lm_head poisoned") = Some(head);
        }
        *self.dflash.lock().expect("dflash poisoned") = Some(Arc::new(drafter));
        Ok(Some(info))
    }

    fn drafter(&self) -> Option<Arc<ExternalDrafter>> {
        self.dflash.lock().expect("dflash poisoned").clone()
    }

    // an EAGLE-3 drafter in the paged layer after the target's; `None` for another drafter
    fn attach_eagle3(
        &mut self,
        config: &crate::speculative::MtpConfig,
    ) -> Result<Option<SpeculativeAttachInfo>> {
        let Some((drafter, info)) = crate::decoder::Eagle3Drafter::attach(
            config,
            crate::decoder::Eagle3Target {
                hidden_size: self.cfg.hidden_size,
                num_layers: self.layer_types.len(),
                vocab_size: self.vocab_size,
                token_embedding: &**self.token_embedding(),
                cache_config: &*self.paged_kv_config(),
                mapper: &*self.mapper,
                device: &self.device,
                dtype: self.dtype,
                isq: config.drafter_isq,
            },
        )?
        else {
            return Ok(None);
        };
        let n_predict = drafter.head.n_predict();
        let mut taps = drafter.taps().to_vec();
        taps.sort_unstable();
        self.set_dflash_tap_layers(taps, HyperTap::StreamMean);
        self.mtp_n_predict.store(n_predict, Ordering::Relaxed);
        self.mtp_auto_depth.store(false, Ordering::Relaxed);
        self.mtp_primary_depth.store(n_predict, Ordering::Relaxed);
        self.set_store_spec_hidden(true);
        *self.dflash.lock().expect("dflash poisoned") = None;
        *self.eagle3.lock().expect("eagle3 poisoned") = Some(Arc::new(drafter));
        Ok(Some(info))
    }

    fn eagle3(&self) -> Option<Arc<crate::decoder::Eagle3Drafter>> {
        self.eagle3.lock().expect("eagle3 poisoned").clone()
    }

    /// Records the fused taps of `capture` as the EAGLE-3 head's target states; false without a full set of taps.
    fn record_eagle3(
        drafter: &crate::decoder::Eagle3Drafter,
        capture: Option<SpecCapture>,
    ) -> Result<bool> {
        let Some(capture) = capture.filter(|c| c.taps.len() == crate::decoder::EAGLE3_TAPS) else {
            return Ok(false);
        };
        let fused = drafter.fuse_layer_ordered(&capture.taps)?;
        drafter.head.record(&fused, &fused);
        Ok(true)
    }

    fn mtp_propose(
        &self,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        let head = self.mtp_head()?;
        let max_n = self.mtp_n_predict();
        let n_predict = ctx.proposal_len;
        let batch = ctx.sequences.len();
        if batch == 0 || max_n == 0 {
            return Ok(None);
        }
        if n_predict == 0 || n_predict > max_n {
            inference_tensor::bail!(
                "MTP proposal length {n_predict} is outside the configured range 1..={max_n}"
            );
        }
        if ctx.target_rows.len() != batch || ctx.base_lens.len() != batch {
            inference_tensor::bail!(
                "MTP batch shape mismatch: sequences={batch}, target_rows={}, base_lens={}",
                ctx.target_rows.len(),
                ctx.base_lens.len()
            );
        }
        let SpeculativeKvCache::Paged {
            metadata: paged_meta,
            kv_cache,
        } = ctx.cache;
        let Some(capture) = self.last_spec_capture() else {
            return Ok(None);
        };
        let CaptureView { hidden, mrope } = capture_view(&capture)?;

        // Reserve blocks for the drafter's chained positions and the next verify step up front.
        {
            let mut kv_mgr = get_mut_arcmutex!(paged_meta.kv_cache_manager);
            for (seq_id, base_len) in ctx.seq_ids.iter().zip(ctx.base_lens.iter()) {
                if kv_mgr
                    .allocate_slots(*seq_id, base_len + n_predict, &[])
                    .is_none()
                {
                    return Ok(None);
                }
            }
        }

        // Refresh over the anchor + accepted rows of every sequence, flattened into one forward.
        let mut rows = Vec::new();
        let mut hidden_rows = Vec::with_capacity(batch);
        let mut last_row_idx = Vec::with_capacity(batch);
        let mut pending_tails = self
            .pending_prompt_tails
            .lock()
            .expect("mtp tails poisoned");
        for (i, seq) in ctx.sequences.iter().enumerate() {
            let (batch_idx, count) = ctx.target_rows[i];
            let base_len = ctx.base_lens[i];
            let toks = seq.get_toks();
            if count == 0 || base_len < count || toks.len() <= base_len {
                inference_tensor::bail!(
                    "MTP refresh rows out of range: base_len={base_len}, count={count}, toks={}",
                    toks.len()
                );
            }
            if let Some(tail) = pending_tails.remove(&seq.id())
                && tail.position + 1 < toks.len()
            {
                rows.push(DraftRow {
                    seq_id: ctx.seq_ids[i],
                    position: tail.position,
                    token: toks[tail.position + 1],
                    mrope: tail.mrope,
                });
                hidden_rows.push(tail.hidden.to_device(hidden.device())?);
            }
            for r in 0..count {
                let position = base_len - count + r;
                rows.push(DraftRow {
                    seq_id: ctx.seq_ids[i],
                    position,
                    token: toks[position + 1],
                    mrope: mrope_at(&mrope, batch_idx, r)?,
                });
            }
            hidden_rows.push(hidden.narrow(0, batch_idx, 1)?.narrow(1, 0, count)?);
            last_row_idx.push(rows.len() - 1);
        }
        pending_tails.retain(|seq_id, _| ctx.seq_ids.contains(seq_id));
        drop(pending_tails);
        let target_hidden = Tensor::cat(&hidden_rows, 1)?;
        let draft = self.drafter_forward(head, &rows, &target_hidden, kv_cache, paged_meta)?;
        let last_idx = Tensor::from_vec(
            last_row_idx.iter().map(|i| *i as u32).collect::<Vec<_>>(),
            (batch,),
            draft.logits_hidden.device(),
        )?;
        let mut hidden = MtpDraft {
            logits_hidden: draft.logits_hidden.index_select(&last_idx, 1)?,
            chain_hidden: draft.chain_hidden.index_select(&last_idx, 1)?,
        };
        let mut cursor = last_row_idx
            .iter()
            .map(|i| (rows[*i].position, rows[*i].mrope))
            .collect::<Vec<_>>();

        let mut contexts = ctx
            .sequences
            .iter()
            .map(|seq| seq.get_toks().to_vec())
            .collect::<Vec<_>>();
        let mut tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(n_predict); batch];
        let mut logits = Vec::with_capacity(n_predict);
        #[cfg(feature = "cuda")]
        let cuda_sampler = crate::speculative::proposer::CudaDraftSampler::new(
            ctx.sequences,
            n_predict,
            hidden.logits_hidden.device(),
            &ctx.rng,
        )?;
        #[cfg(feature = "cuda")]
        let mut cuda_samples = Vec::with_capacity(n_predict);
        for step in 0..n_predict {
            let step_logits = self.draft_logits(&hidden.logits_hidden)?;
            #[cfg(feature = "cuda")]
            let drafts = match &cuda_sampler {
                Some(sampler) => {
                    let (drafts, sample) = sampler.sample(step, &step_logits)?;
                    cuda_samples.push(sample);
                    drafts
                }
                None => {
                    let drafts =
                        sample_draft_rows(&step_logits, ctx.sequences, &mut contexts, &ctx.rng)?;
                    logits.push(step_logits);
                    drafts
                }
            };
            #[cfg(not(feature = "cuda"))]
            let drafts = {
                let drafts =
                    sample_draft_rows(&step_logits, ctx.sequences, &mut contexts, &ctx.rng)?;
                logits.push(step_logits);
                drafts
            };
            for (i, draft) in drafts.iter().enumerate() {
                tokens[i].push(*draft);
            }
            if step + 1 == n_predict {
                break;
            }
            // Chain: the draft becomes the next input at the next position, hidden state carried over.
            let chained = ctx
                .seq_ids
                .iter()
                .zip(cursor.iter_mut())
                .zip(drafts.iter())
                .map(|((seq_id, (position, mrope)), draft)| {
                    *position += 1;
                    for value in mrope.iter_mut() {
                        *value += 1;
                    }
                    DraftRow {
                        seq_id: *seq_id,
                        position: *position,
                        token: *draft,
                        mrope: *mrope,
                    }
                })
                .collect::<Vec<_>>();
            hidden =
                self.drafter_forward(head, &chained, &hidden.chain_hidden, kv_cache, paged_meta)?;
        }

        #[cfg(feature = "cuda")]
        if !cuda_samples.is_empty() {
            // [batch, n_predict, k] -> per sequence [n_predict, k]
            let ids = Tensor::stack(
                &cuda_samples
                    .iter()
                    .map(|sample| &sample.ids)
                    .collect::<Vec<_>>(),
                1,
            )?;
            let probs = Tensor::stack(
                &cuda_samples
                    .iter()
                    .map(|sample| &sample.probs)
                    .collect::<Vec<_>>(),
                1,
            )?;
            let proposals = tokens
                .into_iter()
                .enumerate()
                .map(|(row, tokens)| {
                    SpeculativeProposal::with_sparse_probs(tokens, ids.get(row)?, probs.get(row)?)
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok(Some(SpeculativeProposalBatch::new(proposals)));
        }
        // [n_predict, batch, vocab] -> per sequence [n_predict, vocab]
        let logits = Tensor::stack(&logits, 1)?;
        let proposals = tokens
            .into_iter()
            .enumerate()
            .map(|(row, tokens)| Ok(SpeculativeProposal::with_logits(tokens, logits.get(row)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(SpeculativeProposalBatch::new(proposals)))
    }

    /// Catch the drafter up over a prompt chunk: every position gets (next token, target hidden),
    /// except the last prompt position whose next token is only known once sampled (bootstrap).
    fn mtp_prefill(&self, ctx: SpeculativePrefillCtx<'_>) -> Result<()> {
        let head = self.mtp_head()?;
        let SpeculativeKvCache::Paged {
            metadata: paged_meta,
            kv_cache,
        } = ctx.cache;
        let Some(capture) = self.last_full_capture() else {
            return Ok(());
        };
        let CaptureView { hidden, mrope } = capture_view(&capture)?;

        let mut rows = Vec::new();
        let mut hidden_rows = Vec::new();
        let mut pending_tails = self
            .pending_prompt_tails
            .lock()
            .expect("mtp tails poisoned");
        for (i, seq_id) in ctx.seq_ids.iter().enumerate() {
            let batch_idx = ctx.batch_indices[i];
            let toks = ctx.tokens[i];
            let (start, end) = ctx.chunk_ranges[i];
            if end <= start || hidden.dim(1)? < end - start {
                inference_tensor::bail!(
                    "MTP prefill rows out of range: chunk=({start}, {end}), hidden rows={}",
                    hidden.dim(1)?
                );
            }
            let last = if ctx.is_final_prompt_chunk {
                let tail_row = end - 1 - start;
                pending_tails.insert(
                    *seq_id,
                    PendingPromptTail {
                        position: end - 1,
                        hidden: hidden.narrow(0, batch_idx, 1)?.narrow(1, tail_row, 1)?,
                        mrope: mrope_at(&mrope, batch_idx, tail_row)?,
                    },
                );
                end - 1
            } else {
                end
            };
            if ctx.target_attention.is_some() {
                continue;
            }
            let count = last - start;
            if count == 0 {
                continue;
            }
            if toks.len() <= last {
                inference_tensor::bail!(
                    "MTP prefill tokens out of range: chunk=({start}, {end}), toks={}",
                    toks.len()
                );
            }
            for r in 0..count {
                let position = start + r;
                rows.push(DraftRow {
                    seq_id: *seq_id,
                    position,
                    token: toks[position + 1],
                    mrope: mrope_at(&mrope, batch_idx, r)?,
                });
            }
            hidden_rows.push(hidden.narrow(0, batch_idx, 1)?.narrow(1, 0, count)?);
        }
        drop(pending_tails);
        if let Some(target) = ctx.target_attention {
            return self.drafter_prefill_chunk(head, &ctx, target, &capture, kv_cache);
        }
        if rows.is_empty() {
            return Ok(());
        }
        let target_hidden = Tensor::cat(&hidden_rows, 1)?;
        self.drafter_forward(head, &rows, &target_hidden, kv_cache, paged_meta)?;
        Ok(())
    }
}

struct CaptureView {
    hidden: Tensor,
    mrope: Vec<Vec<Vec<u32>>>,
}

// The paged layers a drafter forward writes: the head's own, and its QSA indexer's
#[cfg(all(feature = "cuda", target_family = "unix"))]
fn mtp_kv_layers(head: &Qwen3_5MtpHead) -> impl Iterator<Item = usize> {
    std::iter::once(head.kv_layer_idx()).chain(
        head.qsa()
            .into_iter()
            .flat_map(|(_, layers)| [layers.raw, layers.pooled]),
    )
}

fn capture_view(capture: &SpecCapture) -> Result<CaptureView> {
    let hidden = match capture.hidden.rank() {
        3 => capture.hidden.clone(),
        2 => capture.hidden.unsqueeze(1)?,
        rank => inference_tensor::bail!("unexpected MTP hidden rank {rank}"),
    };
    let positions = capture.positions.to_dtype(inference_tensor::DType::U32)?;
    let mrope = match positions.rank() {
        3 => positions.to_vec3::<u32>()?,
        2 => {
            let positions = positions.to_vec2::<u32>()?;
            vec![positions.clone(), positions.clone(), positions]
        }
        rank => inference_tensor::bail!("unexpected MTP position rank {rank}"),
    };
    Ok(CaptureView { hidden, mrope })
}

fn mrope_at(mrope: &[Vec<Vec<u32>>], batch_idx: usize, row: usize) -> Result<[u32; MROPE_DIMS]> {
    let mut out = [0u32; MROPE_DIMS];
    for (dim, slot) in out.iter_mut().enumerate() {
        *slot = *mrope
            .get(dim)
            .and_then(|b| b.get(batch_idx))
            .and_then(|r| r.get(row))
            .ok_or_else(|| {
                inference_tensor::Error::msg(format!(
                    "MTP position ids missing for batch {batch_idx} row {row}"
                ))
            })?;
    }
    Ok(out)
}

impl SpeculativeTargetMixin for Qwen3_5TextModel {
    fn attach_speculative(
        &mut self,
        config: SpeculativeConfig,
    ) -> Result<Option<SpeculativeAttachInfo>> {
        self.attach_speculative_with_runtime(config, MtpRuntimeConfig::default())
    }

    fn attach_speculative_with_runtime(
        &mut self,
        config: SpeculativeConfig,
        runtime: MtpRuntimeConfig,
    ) -> Result<Option<SpeculativeAttachInfo>> {
        let SpeculativeConfig::Mtp(config) = config else {
            self.mtp_n_predict.store(0, Ordering::Relaxed);
            self.mtp_auto_depth.store(false, Ordering::Relaxed);
            self.set_store_spec_hidden(false);
            self.set_dflash_tap_layers(Vec::new(), HyperTap::StreamMean);
            *self.dflash.lock().expect("dflash poisoned") = None;
            *self.eagle3.lock().expect("eagle3 poisoned") = None;
            return Ok(None);
        };
        *self.eagle3.lock().expect("eagle3 poisoned") = None;
        if !config.is_builtin() {
            if let Some(info) = self.attach_eagle3(&config)? {
                return Ok(Some(info));
            }
            return self.attach_dflash(config, runtime);
        }
        if self.mtp.is_none() {
            inference_tensor::bail!(
                "The built-in MTP head was not loaded; pass `--mtp` when loading the model."
            );
        }
        let default_n_predict = if self.experts_offloaded() {
            DEFAULT_MTP_N_PREDICT_OFFLOADED
        } else if self.cfg.hidden_size >= MTP_LARGE_HIDDEN_SIZE {
            DEFAULT_MTP_N_PREDICT_LARGE
        } else {
            DEFAULT_MTP_N_PREDICT
        };
        let n_predict = match (config.n_predict, config.auto_depth) {
            (Some(n_predict), _) => n_predict,
            (None, true) => AUTO_MAX_DEPTH,
            (None, false) => default_n_predict,
        };
        if n_predict == 0 {
            inference_tensor::bail!("MTP n_predict must be at least 1.");
        }
        self.mtp_n_predict.store(n_predict, Ordering::Relaxed);
        self.mtp_auto_depth
            .store(config.auto_depth, Ordering::Relaxed);
        self.mtp_primary_depth
            .store(default_n_predict.min(n_predict), Ordering::Relaxed);
        self.set_store_spec_hidden(true);
        let own_head = self.mtp.as_ref().and_then(|mtp| mtp.draft_head());
        // The promoted (sensitive) lm_head is read once per draft; a base-type copy makes the
        // drafter cheaper without touching what the target verifies with
        if let Some(ty) = config.draft_lm_head_isq {
            let head = own_head
                .unwrap_or_else(|| self.lm_head().clone())
                .apply_isq(
                    Some(ty),
                    self.device.clone(),
                    &std::sync::atomic::AtomicUsize::new(0),
                    None,
                    inference_quant::QuantizeOntoGuard::new(),
                )?;
            *self.draft_lm_head.lock().expect("draft lm_head poisoned") = Some(head);
        } else {
            *self.draft_lm_head.lock().expect("draft lm_head poisoned") = own_head;
        }
        if let Some(head) = inference_drafters::draft_head::clustered_draft_head(
            &self.draft_lm_head(),
            config.draft_head_probes,
        )? {
            *self.draft_lm_head.lock().expect("draft lm_head poisoned") = Some(head);
        }
        Ok(Some(SpeculativeAttachInfo::mtp(
            "built-in".to_string(),
            n_predict,
        )))
    }

    fn has_speculative_proposer(&self) -> bool {
        self.mtp_n_predict() > 0
    }

    fn supports_recurrent_speculative_checkpoints(&self) -> bool {
        Qwen3_5TextModel::supports_recurrent_speculative_checkpoints(self)
    }

    fn supports_recurrent_speculative_transitions(&self) -> bool {
        Qwen3_5TextModel::supports_recurrent_speculative_transitions(self)
    }

    fn reserve_recurrent_speculative_transition_storage(&self) -> Result<bool> {
        self.reserve_recurrent_transition_storage()
    }

    fn reserve_recurrent_decode_deferred_storage(&self) -> Result<bool> {
        if self.has_speculative_proposer() {
            Ok(false)
        } else {
            Qwen3_5TextModel::reserve_recurrent_decode_deferred_storage(self)
        }
    }

    fn disable_recurrent_decode_deferred_storage(&self) -> Result<bool> {
        Qwen3_5TextModel::disable_recurrent_decode_deferred_storage(self)
    }

    fn recurrent_decode_deferred_state_spec(
        &self,
    ) -> Result<Option<crate::kv_cache::GdnDeferredStateSpec>> {
        if self.has_speculative_proposer() {
            Ok(None)
        } else {
            self.gdn_deferred_state_spec()
        }
    }

    fn apply_recurrent_speculative_transitions_for_current_batch(&self) -> Result<bool> {
        self.apply_current_recurrent_transitions()
    }

    fn flush_recurrent_state_for_current_batch(&self) -> Result<()> {
        self.flush_current_recurrent_state()
    }

    fn flush_recurrent_speculative_transitions(&self, seq_ids: &[usize]) -> Result<()> {
        self.flush_recurrent_transitions_for_sequences(seq_ids)
    }

    fn supports_speculative_prompt_bootstrap(&self) -> bool {
        self.dflash.lock().expect("dflash poisoned").is_some()
    }

    fn supports_speculative_packed_prefill(&self) -> bool {
        self.dflash.lock().expect("dflash poisoned").is_some()
    }

    inference_drafters::external_drafter_prefix_hooks!(|this| this.drafter());

    fn speculative_plan(&self, batch_size: usize) -> Option<SpeculativeBatchPlan> {
        let n = self.mtp_n_predict();
        if n == 0 {
            return None;
        }
        if let Some(drafter) = self.dflash.lock().expect("dflash poisoned").as_ref() {
            return Some(drafter.plan(n, batch_size));
        }
        if self.eagle3().is_some() {
            return Some(SpeculativeBatchPlan::new(n).without_target_hiddens());
        }
        Some(SpeculativeBatchPlan::new(n))
    }

    fn speculative_graph_plans(&self) -> Vec<SpeculativeGraphPlan> {
        let n = self.mtp_n_predict();
        if n == 0 {
            return Vec::new();
        }
        if self.mtp_auto_depth.load(Ordering::Relaxed) {
            return auto_depth_graph_plans(
                &self.speculative_depth_candidates(),
                self.mtp_primary_depth.load(Ordering::Relaxed),
            );
        }
        if let Some(drafter) = self.dflash.lock().expect("dflash poisoned").as_ref() {
            return drafter.graph_plans(n);
        }
        vec![SpeculativeGraphPlan::new(n, None)]
    }

    fn speculative_depth_candidates(&self) -> Vec<usize> {
        let n = self.mtp_n_predict();
        if n == 0 || !self.mtp_auto_depth.load(Ordering::Relaxed) {
            return Vec::new();
        }
        if self.dflash.lock().expect("dflash poisoned").is_some() {
            return ExternalDrafter::depth_candidates(n);
        }
        depths_up_to(&AUTO_DEPTHS, n)
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn precapture_speculative_cuda_graphs(&self) -> Result<()> {
        let Some(drafter) = self.drafter() else {
            return Ok(());
        };
        drafter.precapture(self, self.mtp_n_predict())
    }

    fn evict_speculative_cuda_graphs(&self, max_entries: usize) -> usize {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        let mtp = self.mtp_graphs.evict_lru(max_entries);
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        let mtp = 0;
        let Some(drafter) = self.dflash.lock().expect("dflash poisoned").clone() else {
            return mtp;
        };
        mtp + drafter.evict_cuda_graphs_lru(max_entries - mtp)
    }

    fn speculative_bypass(&mut self, seq_ids: &[usize]) -> Result<()> {
        let flush_result = self.flush_recurrent_transitions_for_sequences(seq_ids);
        if let Some(drafter) = self.dflash.lock().expect("dflash poisoned").as_ref() {
            drafter.mark_seqs_dormant(seq_ids);
        }
        flush_result
    }

    fn release_speculative_sequences(&mut self, seq_ids: &[usize]) -> Result<()> {
        let flush_result = self.flush_recurrent_transitions_for_sequences(seq_ids);
        if let Some(drafter) = self.dflash.lock().expect("dflash poisoned").as_ref() {
            drafter.release_seqs(seq_ids);
        }
        flush_result
    }

    fn speculative_propose(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        if let Some(drafter) = self.drafter() {
            let max_n = self.mtp_n_predict();
            return drafter.propose(self, ctx, max_n, &self.device);
        }
        if let Some(drafter) = self.eagle3() {
            if !Self::record_eagle3(&drafter, self.last_spec_capture())? {
                return Ok(None);
            }
            return drafter
                .head
                .propose(&|ids| self.embed_tokens(ids), &**self.lm_head(), ctx);
        }
        self.mtp_propose(ctx)
    }

    fn speculative_prepare_propose(
        &mut self,
        ctx: SpeculativeProposePrepareCtx<'_>,
    ) -> Result<Option<Box<dyn SpeculativeProposePreparation>>> {
        if let Some(drafter) = self.drafter() {
            return drafter.prepare_propose(self, ctx);
        }
        Ok(None)
    }

    fn speculative_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        let Some(capture) = self.last_spec_capture() else {
            return Ok(None);
        };
        let hidden = capture_view(&capture)?.hidden;
        let gathered = rows
            .iter()
            .map(|(batch_idx, row)| hidden.i((*batch_idx, *row)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Tensor::stack(&gathered, 0)?))
    }

    fn speculative_prefill(&mut self, ctx: SpeculativePrefillCtx<'_>) -> Result<()> {
        if self.mtp_n_predict() == 0 {
            return Ok(());
        }
        if let Some(drafter) = self.drafter() {
            return drafter.prefill(self, ctx);
        }
        if let Some(drafter) = self.eagle3() {
            if !Self::record_eagle3(&drafter, self.last_full_capture())? {
                return Ok(());
            }
            return drafter.head.prefill(&|ids| self.embed_tokens(ids), ctx);
        }
        self.mtp_prefill(ctx)
    }

    fn speculative_commit(&mut self, rows: &[SpeculativeCommitRow]) -> Result<()> {
        let checkpoint_rows = rows
            .iter()
            .map(|row| (row.batch_idx, row.keep_rows))
            .collect::<Vec<_>>();
        self.commit_recurrent_prefixes(rows, &checkpoint_rows)?;
        // after the GDN commit, which may rewrite every recurrent pool's state from its checkpoints
        self.commit_ple_prefixes(&checkpoint_rows)?;
        match self.drafter() {
            Some(drafter) => drafter.commit_terminal(self, rows),
            None => Ok(()),
        }
    }

    fn supports_tree_verify(&self) -> bool {
        let cache = self.cache.hybrid();
        cfg!(feature = "cuda")
            && !self.has_ple()
            && cache.uses_recurrent_transition_log()
            && self.supports_recurrent_speculative_transitions_with_cache(&cache)
    }

    fn speculative_tree_commit(
        &mut self,
        paths: &[(usize, Vec<usize>)],
        defer: bool,
    ) -> Result<()> {
        self.commit_tree_paths(paths, defer)
    }

    fn speculative_tree_flush(&mut self) -> Result<()> {
        self.flush_tree_moves()
    }

    fn take_speculative_graph_state(&self) -> Option<Box<dyn SpeculativeGraphState>> {
        self.take_spec_graph_state()
            .map(|state| Box::new(state) as Box<dyn SpeculativeGraphState>)
    }

    fn install_speculative_graph_state(&self, state: &dyn SpeculativeGraphState) -> Result<()> {
        let state = state
            .as_any()
            .downcast_ref::<SpecGraphState>()
            .ok_or_else(|| {
                inference_tensor::Error::msg("foreign speculative graph state for Qwen3.5")
            })?;
        self.install_spec_graph_state(state)
    }
}

// The wrapper adds media inputs only; speculative decoding is the text model's.
inference_nn::delegate_speculative_target!(Qwen3_5Model, text: Qwen3_5TextModel);

impl DrafterTarget for Qwen3_5TextModel {
    fn spec_taps(&self) -> Option<Vec<Tensor>> {
        self.last_spec_capture().map(|capture| capture.taps)
    }

    fn prompt_taps(&self) -> Option<Vec<Tensor>> {
        self.last_full_capture().map(|capture| capture.taps)
    }

    fn embed_tokens(&self, ids: &Tensor) -> Result<Tensor> {
        Qwen3_5TextModel::embed_tokens(self, ids)
    }

    fn token_embedding(&self) -> &Arc<dyn inference_quant::QuantMethod> {
        Qwen3_5TextModel::token_embedding(self)
    }

    fn draft_lm_head(&self) -> Arc<dyn inference_quant::QuantMethod> {
        let draft_head = self.draft_lm_head.lock().expect("draft lm_head poisoned");
        draft_head
            .as_ref()
            .unwrap_or_else(|| self.lm_head())
            .clone()
    }

    fn verifies_trees(&self) -> bool {
        SpeculativeTargetMixin::supports_tree_verify(self)
    }

    fn drafts_launched(&self) -> Result<()> {
        self.flush_tree_moves()
    }
}

impl Qwen3_5TextModel {
    // The GDN layers' recurrent state at each row's kept prefix: staged transitions, pool checkpoints, or a replay.
    fn commit_recurrent_prefixes(
        &self,
        rows: &[SpeculativeCommitRow],
        checkpoint_rows: &[(usize, usize)],
    ) -> Result<()> {
        if self.cache.hybrid().uses_recurrent_transition_log() {
            if !self.stage_recurrent_prefixes(rows)? {
                self.replay_recurrent_prefixes(checkpoint_rows)?;
            }
            self.clear_gdn_replay_stash();
            return Ok(());
        }
        let checkpointed = {
            let mut cache = self.cache.hybrid();
            self.supports_recurrent_speculative_checkpoints_with_cache(&cache)
                && cache.commit_speculative_rows(checkpoint_rows)?
        };
        if checkpointed {
            self.clear_gdn_replay_stash();
            return Ok(());
        }
        let rejected = rows
            .iter()
            .filter(|row| !row.accepted_all)
            .map(|row| (row.batch_idx, row.keep_rows))
            .collect::<Vec<_>>();
        self.replay_recurrent_prefixes(&rejected)?;
        self.clear_gdn_replay_stash();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{SpecCapture, capture_view};
    use inference_tensor::{DType, Device, Tensor};

    #[test]
    fn text_capture_positions_expand_to_equal_mrope_planes() {
        let device = Device::Cpu;
        let capture = SpecCapture {
            hidden: Tensor::zeros((2, 2, 4), DType::F32, &device).unwrap(),
            positions: Tensor::from_vec(vec![3u32, 4, 9, 10], (2, 2), &device).unwrap(),
            taps: Vec::new(),
        };
        let view = capture_view(&capture).unwrap();
        let expected = vec![vec![3u32, 4], vec![9, 10]];
        assert_eq!(
            view.mrope,
            vec![expected.clone(), expected.clone(), expected]
        );
    }
}
