//! One pipeline step: forward the scheduled rows, then sample or respond with what the forward produced.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use futures::future::BoxFuture;
use inference_tensor::{DType, Device, IndexOp, Tensor};
use rand_isaac::Isaac64Rng;

#[cfg(device_decode)]
use super::execution;
use super::{
    CacheBackendMetadata, CacheInstruction, ForwardInputsResult, ForwardStepResult,
    InputProcessorOutput, Pipeline, SpeculativePromptChunk, SpeculativePromptRow, StepLookahead,
    StepSubmission, next_pipeline_prompt_chunk_group, prompt_chunk_is_final,
    prompt_chunks::{PromptChunkPlan, build_prompt_chunk_plan, recurrent_checkpoint_boundaries},
    response, sampling, should_sample_step, should_try_speculative_sampling,
};
use crate::{
    IntervalLogger, Response,
    paged_attention::PagedAttentionMeta,
    panics::contain_panic,
    pipeline::text_models_inputs_processor::NoncausalMmContext,
    prefix_cacher::PrefixCacheManagerV2,
    sequence::{SeqStepType, Sequence, SequenceState, StopReason},
};

/// Moves prompt rows that go on to decode into the completion state once their prompt is done.
pub(crate) fn start_decoding_prompt_rows(seqs: &mut [&mut Sequence]) {
    for seq in seqs.iter_mut() {
        if !seq.is_finished_paged_attn()
            && matches!(seq.sequence_stepping_type(), SeqStepType::PromptAndDecode)
        {
            seq.set_state(SequenceState::RunningCompletion);
        }
    }
}

/// What every step shares: the batch kind and what sampling needs.
struct StepCtx<'a> {
    is_prompt: bool,
    return_raw_logits: bool,
    prefix_cacher: &'a mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    logger: &'a IntervalLogger,
}

/// The speculative sampling a causal-generation step tries before plain sampling.
struct SpeculativeAttempt<'a> {
    batched_logits: Option<&'a Tensor>,
    metadata: Option<PagedAttentionMeta>,
}

/// Per-row forward results gathered across a step's forwards.
struct RowOutputs {
    generation: Vec<Option<ForwardInputsResult>>,
    raw_logits: Vec<Vec<Option<Tensor>>>,
    embeddings: Vec<Option<Tensor>>,
}

impl RowOutputs {
    fn new(rows: usize, forwards: usize) -> Self {
        Self {
            generation: vec![None; rows],
            raw_logits: vec![vec![None; forwards]; rows],
            embeddings: vec![None; rows],
        }
    }

    fn scatter(
        &mut self,
        forward_idx: usize,
        result: &ForwardInputsResult,
        seq_indices: Vec<usize>,
        seqs: &[&mut Sequence],
    ) -> inference_tensor::Result<()> {
        for (logit_idx, seq_idx) in seq_indices.into_iter().enumerate() {
            match result {
                ForwardInputsResult::RawLogits { logits } => {
                    let logits = logits.i(logit_idx)?;
                    self.raw_logits[seq_idx][forward_idx] =
                        Some(if seqs[seq_idx].raw_logits_on_device {
                            // the caller reads them on another stream, after this step's kernels
                            logits.device().synchronize()?;
                            logits
                        } else {
                            logits.to_device(&Device::Cpu)?
                        });
                }
                ForwardInputsResult::Embeddings { embeddings } => {
                    self.embeddings[seq_idx] =
                        Some(embeddings.i(logit_idx)?.to_device(&Device::Cpu)?);
                }
                _ => self.generation[seq_idx] = Some(result.index_bs(logit_idx)?),
            }
        }
        Ok(())
    }

    /// A capture's layer outputs in place of the (one) row's raw logits.
    fn take_capture(
        &mut self,
        pipeline: &(impl Pipeline + ?Sized),
    ) -> inference_tensor::Result<()> {
        if let Some(layers) = pipeline
            .take_layer_capture()
            .map_err(inference_tensor::Error::msg)?
        {
            self.raw_logits[0] = layers.into_iter().map(Some).collect();
        }
        Ok(())
    }

    /// Sends raw-logit or embedding responses when the step produced them; the time that took, if it did.
    async fn respond_without_generation(
        &mut self,
        seqs: &mut [&mut Sequence],
    ) -> inference_tensor::Result<Option<Duration>> {
        let start = Instant::now();
        if self.raw_logits[0][0].is_some() {
            response::send_raw_responses(
                seqs,
                std::mem::take(&mut self.raw_logits)
                    .into_iter()
                    .map(|raw| raw.into_iter().flatten().collect::<Vec<_>>())
                    .collect(),
            )
            .await?;
            return Ok(Some(start.elapsed()));
        }
        if self.embeddings[0].is_some() {
            response::send_embedding_responses(
                seqs,
                std::mem::take(&mut self.embeddings)
                    .into_iter()
                    .zip(seqs.iter())
                    .map(|(raw, seq)| {
                        let mut raw = raw.expect("every row has its embedding");
                        // a late-interaction row is a vector per token
                        if let Some(vectors) = seq.token_vectors() {
                            let scored = Tensor::new(vectors.scored.as_slice(), raw.device())?;
                            raw = raw.index_select(&scored, 0)?;
                        }
                        raw.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
                    })
                    .collect::<inference_tensor::Result<_>>()?,
            )
            .await?;
            return Ok(Some(start.elapsed()));
        }
        Ok(None)
    }

    fn into_generation(self) -> Vec<ForwardInputsResult> {
        self.generation
            .into_iter()
            .map(|result| result.expect("missing forward result"))
            .collect()
    }
}

/// One forward of a paged step and the bookkeeping that follows it.
struct StepInput {
    processed: anyhow::Result<InputProcessorOutput>,
    recurrent_boundaries: Vec<(usize, usize)>,
    recurrent_captures: Vec<RecurrentCapture>,
    prompt_chunk: Option<SpeculativePromptChunk>,
    computed_updates: Vec<(usize, usize)>,
}

/// A recurrent checkpoint inside a row's prompt chunk, which the forward captures as it passes.
struct RecurrentCapture {
    seq_idx: usize,
    chunk_start: usize,
    boundary: usize,
}

/// A paged step's forwards, before sampling.
struct PagedForwards {
    outputs: RowOutputs,
    batched_causal_logits: Option<Tensor>,
    #[cfg(device_decode)]
    batched_decode_launch: Option<execution::DecodeLaunch>,
    exec_duration: Duration,
}

/// A prompt the pipeline splits into chunks, one forward per chunk group.
struct ChunkedPrompt<'a> {
    plans: Vec<Vec<PromptChunkPlan>>,
    metadata: &'a PagedAttentionMeta,
    block_size: usize,
    scheduler_visible: bool,
    scheduler_visible_is_final: bool,
}

impl dyn Pipeline {
    // a capture request's prompt step records its layer outputs; it runs alone, as every raw-logits row does
    fn begin_capture_for(&self, seqs: &[&mut Sequence], ctx: &StepCtx<'_>) -> bool {
        ctx.is_prompt
            && ctx.return_raw_logits
            && seqs.iter().any(|seq| seq.capture_layer_outputs)
            && self.begin_layer_capture()
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn submit_step<'a>(
        &'a mut self,
        input_seqs: &'a mut [&mut Sequence],
        is_prompt: bool,
        return_raw_logits: bool,
        prefix_cacher: &'a mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
        backend_metadata: CacheBackendMetadata,
        logger: &'a IntervalLogger,
        lookahead: StepLookahead,
    ) -> BoxFuture<'a, Result<StepSubmission, inference_tensor::Error>> {
        #[cfg(feature = "vulkan")]
        if self.device().is_vulkan() {
            inference_tensor::vulkan::profile_step(|| {
                let tokens: usize = input_seqs.iter().map(|seq| seq.len()).sum();
                let kind = if is_prompt { "prompt" } else { "decode" };
                format!("{kind} seqs={} tokens={tokens}", input_seqs.len())
            });
        }
        Box::pin(async move {
            let mut ctx = StepCtx {
                is_prompt,
                return_raw_logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                logger,
            };
            match backend_metadata {
                CacheBackendMetadata::DefaultInstructions { pre_op, post_op } => {
                    self.default_step(input_seqs, &mut ctx, pre_op, post_op)
                        .await
                }
                CacheBackendMetadata::PagedAttention { metadata } => {
                    self.paged_step(input_seqs, &mut ctx, metadata, lookahead)
                        .await
                }
            }
        })
    }

    fn process_step_inputs(
        &self,
        seqs: &mut [&mut Sequence],
        ctx: &StepCtx<'_>,
        paged_metadata: Option<PagedAttentionMeta>,
    ) -> anyhow::Result<InputProcessorOutput> {
        // before the forward, so a panic has touched only these sequences, which the step's failure ends
        contain_panic("preparing a step's inputs", || {
            self.get_processor().inputs_processor().process_inputs(
                self.tokenizer(),
                seqs,
                ctx.is_prompt,
                &self.device(),
                self.get_metadata().no_kv_cache,
                None,
                ctx.return_raw_logits,
                self.get_metadata().sliding_window,
                self.get_input_processor_config(),
                paged_metadata,
                self.device_mapper(),
            )
        })
    }

    /// Whether a forward keeps its causal logits batched for device-side sampling or verification.
    fn preserves_causal_generation(
        &self,
        seqs: &[&mut Sequence],
        batched: bool,
        ctx: &StepCtx<'_>,
    ) -> bool {
        let device = self.device();
        // Vulkan's greedy rows take their argmax on the device, a lone sequence's too
        let vulkan_greedy = device.is_vulkan()
            && self.supports_device_sampling()
            && sampling::can_submit_token_batch_seqs(seqs, &device);
        !ctx.return_raw_logits
            && (vulkan_greedy
                || (batched
                    && device.is_cuda()
                    && ((self.supports_device_sampling()
                        && (sampling::can_sample_batch_cuda(seqs)
                            || sampling::can_submit_token_batch_seqs(seqs, &device)))
                        || crate::speculative::verifier::can_batch_device_verify(seqs))))
    }

    async fn default_step(
        &mut self,
        input_seqs: &mut [&mut Sequence],
        ctx: &mut StepCtx<'_>,
        pre_op: CacheInstruction,
        post_op: CacheInstruction,
    ) -> inference_tensor::Result<StepSubmission> {
        if !ctx.is_prompt && !ctx.return_raw_logits {
            crate::speculative::driver::clear_staged_speculative_tokens(input_seqs);
        }

        let processed = self.process_step_inputs(input_seqs, ctx, None);
        let mut outputs = RowOutputs::new(input_seqs.len(), 1);
        let InputProcessorOutput {
            inputs,
            seq_indices,
        } = processed.map_err(inference_tensor::Error::msg)?;
        match pre_op {
            CacheInstruction::In => self.clone_in_cache(input_seqs)?,
            CacheInstruction::Nothing => (),
            CacheInstruction::Reset {
                load_preallocated_cache,
            } => self.set_none_cache(input_seqs, false, load_preallocated_cache)?,
            _ => unreachable!("Unreachable PRE cache op."),
        }

        let preserve_causal_generation =
            self.preserves_causal_generation(input_seqs, input_seqs.len() > 1, ctx);
        let capturing = self.begin_capture_for(input_seqs, ctx);
        let start = Instant::now();
        let bf16 = self.get_metadata().bf16_matmuls;
        self.set_row_scorer(input_seqs[0].row_scorer.clone());
        let result = in_precision(bf16, || self.forward_inputs(inputs, ctx.return_raw_logits));
        self.set_row_scorer(None);
        let result = result?.into_cpu_for_batch(input_seqs.len(), preserve_causal_generation)?;
        let mut exec_duration = start.elapsed();
        outputs.scatter(0, &result, seq_indices, input_seqs)?;
        if capturing {
            outputs.take_capture(self)?;
        }

        match post_op {
            CacheInstruction::Out => self.clone_out_cache(input_seqs),
            CacheInstruction::Nothing => (),
            CacheInstruction::Reset {
                load_preallocated_cache,
            } => self.set_none_cache(input_seqs, false, load_preallocated_cache)?,
            _ => unreachable!("Unreachable POST cache op."),
        }

        if let Some(spent) = outputs.respond_without_generation(input_seqs).await? {
            return Ok(StepSubmission::ready(exec_duration + spent));
        }

        let start = Instant::now();
        let speculative =
            (!ctx.is_prompt && !ctx.return_raw_logits).then_some(SpeculativeAttempt {
                batched_logits: None,
                metadata: None,
            });
        self.dispatch_generation(input_seqs, outputs.into_generation(), ctx, speculative)
            .await?;
        exec_duration += start.elapsed();

        Ok(StepSubmission::ready(exec_duration))
    }

    async fn paged_step(
        &mut self,
        input_seqs: &mut [&mut Sequence],
        ctx: &mut StepCtx<'_>,
        mut metadata: PagedAttentionMeta,
        lookahead: StepLookahead,
    ) -> inference_tensor::Result<StepSubmission> {
        let is_prompt = ctx.is_prompt;
        let block_size = metadata.block_size;
        let speculative_metadata = metadata.clone();
        let scheduled_prompt_chunks = metadata.scheduled_prompt_chunks.take();
        let scheduler_visible_prompt_step = scheduled_prompt_chunks.is_some();
        let scheduler_visible_prompt_is_final =
            scheduler_visible_prompt_step && metadata.is_final_prompt_chunk;
        // a mixed step's rows whose chunk ends the sequence (its decode rows and last prompt chunks) sample, the rest
        // only advance
        let mixed_final_rows = (scheduler_visible_prompt_step
            && !metadata.is_final_prompt_chunk
            && metadata.final_prompt_rows.contains(&true))
        .then(|| metadata.final_prompt_rows.clone());
        // Later chunks attend over the paged cache in place (CUDA, Vulkan); an iGPU chunks too, since a whole long
        // prompt's dispatches outrun the driver's job timeout, and hybrid models on the CPU split at full blocks to
        // checkpoint recurrent prefixes. Raw logits arrive a forward at a time too; a layer capture stays whole, as it
        // hands back one forward's layer outputs.
        let chunk_size = if !scheduler_visible_prompt_step
            && is_prompt
            && !input_seqs.iter().any(|seq| seq.capture_layer_outputs)
            && (self.device().is_cuda()
                || self.device().is_vulkan()
                || (self.device().is_cpu() && self.cache().is_hybrid()))
        {
            metadata.prompt_chunk_size
        } else {
            None
        };
        if is_prompt {
            self.get_processor()
                .inputs_processor()
                .prepare_for_paged_prompt_planning(
                    self.tokenizer(),
                    input_seqs,
                    &self.device(),
                    self.get_input_processor_config(),
                    Some(&mut metadata),
                )
                .map_err(|e| inference_tensor::Error::msg(e.to_string()))?;
            for seq in input_seqs.iter_mut() {
                seq.clip_prefix_cache_len_for_mm_features(metadata.block_size);
            }
        }
        let chunk_plans = scheduled_prompt_chunks
            .map(|chunks| chunks.into_iter().map(|chunk| vec![chunk]).collect())
            .or_else(|| {
                // a hybrid prompt ends a chunk at its last full block only where that checkpoint is kept
                let checkpoints = ctx.prefix_cacher.accepts_paged_recurrent_prefix();
                self.plan_prompt_chunks(input_seqs, chunk_size, block_size, checkpoints)
            });
        let should_chunk = scheduler_visible_prompt_step
            || chunk_plans
                .as_ref()
                .is_some_and(|plans| plans.iter().any(|plan| plan.len() > 1));
        let decode_lookahead = lookahead.is_enabled()
            && !is_prompt
            && !ctx.return_raw_logits
            && super::execution::chains_decode_steps(&self.device(), self.replays_vulkan_decode())
            && self.supports_device_sampling()
            && sampling::can_submit_token_batch_seqs(input_seqs, &self.device())
            && sampling::can_launch_one_token_lookahead(
                input_seqs,
                self.get_metadata().max_seq_len,
            );

        let step_inputs = match chunk_plans.filter(|_| should_chunk) {
            Some(plans) => self.chunked_prompt_inputs(
                input_seqs,
                ctx,
                ChunkedPrompt {
                    plans,
                    metadata: &metadata,
                    block_size,
                    scheduler_visible: scheduler_visible_prompt_step,
                    scheduler_visible_is_final: scheduler_visible_prompt_is_final,
                },
            ),
            None => {
                metadata.set_noncausal_mm_context(input_seqs);
                let prompt_chunk = is_prompt.then(|| SpeculativePromptChunk {
                    rows: input_seqs
                        .iter()
                        .enumerate()
                        .map(|(seq_idx, seq)| SpeculativePromptRow {
                            seq_idx,
                            range: (seq.prefix_cache_len(), seq.get_toks().len()),
                            tokens: seq.get_toks().to_vec(),
                        })
                        .collect(),
                    is_final_prompt_chunk: true,
                });
                vec![StepInput {
                    processed: self.process_step_inputs(input_seqs, ctx, Some(metadata)),
                    recurrent_boundaries: Vec::new(),
                    recurrent_captures: Vec::new(),
                    prompt_chunk,
                    computed_updates: Vec::new(),
                }]
            }
        };
        let PagedForwards {
            mut outputs,
            batched_causal_logits,
            #[cfg(device_decode)]
            mut batched_decode_launch,
            mut exec_duration,
        } = {
            let capturing = self.begin_capture_for(input_seqs, ctx);
            let mut forwards = self.run_paged_forwards(
                input_seqs,
                ctx,
                step_inputs,
                decode_lookahead,
                &speculative_metadata,
            )?;
            if capturing {
                forwards.outputs.take_capture(self)?;
            }
            forwards
        };

        if let Some(spent) = outputs.respond_without_generation(input_seqs).await? {
            return Ok(StepSubmission::ready(exec_duration + spent));
        }
        if let Some(final_rows) = mixed_final_rows {
            let start = Instant::now();
            let (mut seqs, results): (Vec<_>, Vec<_>) = input_seqs
                .iter_mut()
                .zip(outputs.into_generation())
                .zip(final_rows)
                .filter_map(|((seq, result), last)| last.then_some((&mut **seq, result)))
                .unzip();
            self.dispatch_generation(&mut seqs, results, ctx, None)
                .await?;
            start_decoding_prompt_rows(&mut seqs);
            return Ok(StepSubmission::ready(exec_duration + start.elapsed()));
        }
        if !should_sample_step(
            is_prompt,
            scheduler_visible_prompt_step,
            scheduler_visible_prompt_is_final,
        ) {
            return Ok(StepSubmission::ready(exec_duration));
        }

        let start = Instant::now();
        let mut speculative_batched_logits = None;
        if let Some(batched_causal_logits) = batched_causal_logits {
            #[cfg(device_decode)]
            let mut batched_causal_logits = batched_causal_logits;
            #[cfg(device_decode)]
            if decode_lookahead {
                let forward = ForwardStepResult::device_decode(
                    ForwardInputsResult::CausalGeneration {
                        logits: batched_causal_logits,
                    },
                    batched_decode_launch.take(),
                );
                match execution::submit_forward_lookahead(
                    self,
                    input_seqs,
                    forward,
                    exec_duration,
                    &ctx.rng,
                )? {
                    Ok(submission) => return Ok(StepSubmission::device(submission)),
                    Err(forward) => {
                        let ForwardInputsResult::CausalGeneration { logits } = forward.output
                        else {
                            unreachable!("lookahead changed the forward result type")
                        };
                        batched_causal_logits = logits;
                    }
                }
            }
            if self
                .try_sample_causal_gen_batched(
                    input_seqs,
                    &batched_causal_logits,
                    ctx.prefix_cacher,
                    ctx.disable_eos_stop,
                    ctx.rng.clone(),
                )
                .await?
            {
                if scheduler_visible_prompt_step {
                    start_decoding_prompt_rows(input_seqs);
                }
                exec_duration += start.elapsed();
                return Ok(StepSubmission::ready(exec_duration));
            }
            for (seq_idx, logits) in outputs.generation.iter_mut().enumerate() {
                *logits = Some(ForwardInputsResult::CausalGeneration {
                    logits: batched_causal_logits.i(seq_idx)?,
                });
            }
            speculative_batched_logits = Some(batched_causal_logits);
        }
        let speculative = should_try_speculative_sampling(
            is_prompt,
            scheduler_visible_prompt_step,
            scheduler_visible_prompt_is_final,
            ctx.return_raw_logits,
            is_prompt && self.supports_speculative_prompt_bootstrap(),
        )
        .then(|| SpeculativeAttempt {
            batched_logits: speculative_batched_logits.as_ref(),
            metadata: Some(speculative_metadata),
        });
        self.dispatch_generation(input_seqs, outputs.into_generation(), ctx, speculative)
            .await?;
        if scheduler_visible_prompt_step {
            start_decoding_prompt_rows(input_seqs);
        }
        exec_duration += start.elapsed();

        Ok(StepSubmission::ready(exec_duration))
    }

    /// The pipeline's own prompt chunking, when a chunk size applies and nothing forces one forward per prompt.
    fn plan_prompt_chunks(
        &self,
        input_seqs: &[&mut Sequence],
        chunk_size: Option<usize>,
        block_size: usize,
        checkpoints: bool,
    ) -> Option<Vec<Vec<PromptChunkPlan>>> {
        let chunk_size = chunk_size?;
        if self.whole_prompt() {
            return None;
        }
        let has_deferred_multimodal_prompt = input_seqs.iter().any(|seq| {
            (seq.has_images() || seq.has_audios() || seq.has_videos())
                && seq.mm_features().is_empty()
        });
        let has_suffix_only_prefill = input_seqs
            .iter()
            .any(|seq| seq.has_suffix_only_prefill_toks());
        let keep_complete_packed_candidates = input_seqs.len() > 1
            && self.supports_packed_prefill()
            && input_seqs
                .iter()
                .all(|seq| seq.prefix_cache_len() == 0 && seq.len() <= chunk_size);
        if has_deferred_multimodal_prompt
            || has_suffix_only_prefill
            || keep_complete_packed_candidates
        {
            return None;
        }
        let block_align = (checkpoints && self.cache().is_hybrid()).then_some(block_size);
        let prefix_policy = self.speculative_prefix_checkpoint_policy();
        Some(
            input_seqs
                .iter()
                .map(|seq| {
                    build_prompt_chunk_plan(
                        seq.get_toks().len(),
                        seq.prefix_cache_len(),
                        chunk_size,
                        block_align,
                        prefix_policy.replay_for(),
                        seq.mm_features(),
                        seq.checkpoint_hints(),
                    )
                })
                .collect(),
        )
    }

    /// One forward input per chunk group, with each row's prompt restored once all are built.
    fn chunked_prompt_inputs(
        &self,
        input_seqs: &mut [&mut Sequence],
        ctx: &StepCtx<'_>,
        prompt: ChunkedPrompt<'_>,
    ) -> Vec<StepInput> {
        let ChunkedPrompt {
            plans: chunk_plans,
            metadata,
            block_size,
            scheduler_visible,
            scheduler_visible_is_final,
        } = prompt;
        let hybrid_recurrent = self.cache().is_hybrid();
        let captures_mid_chunk = scheduler_visible && self.captures_recurrent_state_mid_chunk();
        let prefix_policy = self.speculative_prefix_checkpoint_policy();
        let originals = input_seqs
            .iter()
            .map(|seq| (seq.get_toks().to_vec(), seq.prefix_cache_len()))
            .collect::<Vec<_>>();
        let checkpoint_boundaries = input_seqs
            .iter()
            .zip(&originals)
            .map(|(seq, (tokens, prefix_len))| {
                recurrent_checkpoint_boundaries(
                    tokens.len(),
                    *prefix_len,
                    hybrid_recurrent.then_some(block_size),
                    prefix_policy.replay_for(),
                    seq.mm_features(),
                    seq.checkpoint_hints(),
                )
            })
            .collect::<Vec<_>>();
        let mut plan_indices = vec![0usize; chunk_plans.len()];
        let requires_uniform_prompt_batch = self.requires_uniform_prompt_batch();
        let supports_packed_prefill = self.supports_packed_prefill();
        let mut inputs = Vec::new();
        while plan_indices
            .iter()
            .zip(chunk_plans.iter())
            .any(|(plan_idx, plan)| *plan_idx < plan.len())
        {
            let (active_indices, attention_policy, planned_final_prompt_chunk) =
                next_pipeline_prompt_chunk_group(
                    &plan_indices,
                    &chunk_plans,
                    requires_uniform_prompt_batch,
                    supports_packed_prefill,
                    hybrid_recurrent,
                )
                .expect("at least one chunk plan is active");
            let is_final_prompt_chunk = prompt_chunk_is_final(
                scheduler_visible,
                scheduler_visible_is_final,
                planned_final_prompt_chunk,
            );

            let mut recurrent_boundaries = Vec::new();
            let mut recurrent_captures = Vec::new();
            let mut prompt_chunk = SpeculativePromptChunk {
                rows: Vec::with_capacity(active_indices.len()),
                is_final_prompt_chunk,
            };
            for &seq_idx in &active_indices {
                let chunk = chunk_plans[seq_idx][plan_indices[seq_idx]];
                let seq = &mut input_seqs[seq_idx];
                seq.set_prefix_cache_len(chunk.start);
                seq.set_prefill_toks(originals[seq_idx].0[..chunk.end].to_vec());
                if checkpoint_boundaries[seq_idx].contains(&chunk.end) {
                    recurrent_boundaries.push((seq_idx, chunk.end));
                }
                if captures_mid_chunk {
                    recurrent_captures.extend(
                        checkpoint_boundaries[seq_idx]
                            .iter()
                            .filter(|&&boundary| chunk.start < boundary && boundary < chunk.end)
                            .map(|&boundary| RecurrentCapture {
                                seq_idx,
                                chunk_start: chunk.start,
                                boundary,
                            }),
                    );
                }
                prompt_chunk.rows.push(SpeculativePromptRow {
                    seq_idx,
                    range: (chunk.start, chunk.end),
                    tokens: originals[seq_idx].0.clone(),
                });
            }

            let mut chunk_metadata = metadata.clone();
            chunk_metadata.prompt_chunk_attention_policy = attention_policy;
            chunk_metadata.is_final_prompt_chunk = is_final_prompt_chunk;
            // a scheduler-visible step wants logits where any row's chunk ends its sequence
            chunk_metadata.needs_logits = if scheduler_visible {
                metadata.needs_logits
            } else {
                is_final_prompt_chunk || ctx.return_raw_logits
            };
            let mut active_input_seqs = input_seqs
                .iter_mut()
                .enumerate()
                .filter_map(|(idx, seq)| active_indices.contains(&idx).then_some(&mut **seq))
                .collect::<Vec<_>>();
            chunk_metadata.set_noncausal_mm_context(active_input_seqs.as_slice());
            let mut processed = self.process_step_inputs(
                active_input_seqs.as_mut_slice(),
                ctx,
                Some(chunk_metadata),
            );
            drop(active_input_seqs);
            if let Ok(processed) = &mut processed {
                for seq_idx in &mut processed.seq_indices {
                    *seq_idx = active_indices[*seq_idx];
                }
            }
            let computed_updates = if scheduler_visible {
                active_indices
                    .iter()
                    .map(|&seq_idx| (seq_idx, chunk_plans[seq_idx][plan_indices[seq_idx]].end))
                    .collect()
            } else {
                Vec::new()
            };
            inputs.push(StepInput {
                processed,
                recurrent_boundaries,
                recurrent_captures,
                prompt_chunk: Some(prompt_chunk),
                computed_updates,
            });
            for &seq_idx in &active_indices {
                plan_indices[seq_idx] += 1;
            }
        }
        for (seq, (tokens, prefix_len)) in input_seqs.iter_mut().zip(originals.iter()) {
            seq.set_prefix_cache_len(*prefix_len);
            seq.set_prefill_toks(tokens.clone());
        }
        inputs
    }

    // a snapshot slot for each checkpoint inside a row's chunk, handed to the forward; `(seq_idx, boundary, slot)`
    // for the ones that got a slot
    fn install_recurrent_captures(
        &self,
        captures: &[RecurrentCapture],
        seq_indices: &[usize],
    ) -> inference_tensor::Result<Vec<(usize, usize, crate::kv_cache::RecurrentSnapshotSlot)>> {
        if captures.is_empty() {
            return Ok(Vec::new());
        }
        let mut hybrid = self.cache().hybrid();
        let mut points = Vec::with_capacity(captures.len());
        let mut captured = Vec::with_capacity(captures.len());
        for capture in captures {
            let Some(row) = seq_indices.iter().position(|&idx| idx == capture.seq_idx) else {
                continue;
            };
            let Some(snapshot) = hybrid.reserve_recurrent_snapshot(capture.boundary)? else {
                break;
            };
            let point = crate::kv_cache::RecurrentCapturePoint {
                row,
                offset: capture.boundary - capture.chunk_start,
            };
            points.push((point, snapshot));
            captured.push((capture.seq_idx, capture.boundary, snapshot));
        }
        hybrid.set_recurrent_captures(&points)?;
        Ok(captured)
    }

    fn install_recurrent_slots(
        &self,
        input_seqs: &[&mut Sequence],
        seq_indices: &[usize],
    ) -> inference_tensor::Result<()> {
        let mut hybrid_cache = self.cache().hybrid();
        let sequence_slots = seq_indices
            .iter()
            .map(|&seq_idx| {
                let seq = input_seqs.get(seq_idx).ok_or_else(|| {
                    inference_tensor::Error::msg(format!(
                        "processed sequence index {seq_idx} exceeds batch size {}",
                        input_seqs.len()
                    ))
                })?;
                let slot_idx = seq.recurrent_state_idx().ok_or_else(|| {
                    inference_tensor::Error::msg(format!(
                        "sequence {} has no recurrent state slot",
                        seq.id()
                    ))
                })?;
                Ok((*seq.id(), slot_idx))
            })
            .collect::<inference_tensor::Result<Vec<_>>>()?;
        hybrid_cache.install_sequence_state_indices(&sequence_slots)
    }

    fn run_paged_forwards(
        &mut self,
        input_seqs: &mut [&mut Sequence],
        ctx: &mut StepCtx<'_>,
        step_inputs: Vec<StepInput>,
        decode_lookahead: bool,
        speculative_metadata: &PagedAttentionMeta,
    ) -> inference_tensor::Result<PagedForwards> {
        let len_inputs = step_inputs.len();
        let mut outputs = RowOutputs::new(input_seqs.len(), len_inputs);
        let mut batched_causal_logits = None;
        #[cfg(device_decode)]
        let mut batched_decode_launch = None;
        let mut exec_duration = Duration::ZERO;
        for (i, step_input) in step_inputs.into_iter().enumerate() {
            let StepInput {
                processed,
                recurrent_boundaries,
                recurrent_captures,
                prompt_chunk,
                computed_updates,
            } = step_input;
            let InputProcessorOutput {
                inputs,
                seq_indices,
            } = processed.map_err(inference_tensor::Error::msg)?;

            let preserves_batch =
                self.preserves_causal_generation(input_seqs, input_seqs.len() > 1, ctx);
            if self.cache().is_hybrid() {
                self.install_recurrent_slots(input_seqs, &seq_indices)?;
            }
            let captured = self.install_recurrent_captures(&recurrent_captures, &seq_indices)?;
            let start = Instant::now();
            let bf16 = self.get_metadata().bf16_matmuls;
            let device = self.device();
            let forward_span = inference_tensor::profile::span("step.forward", Some(&device));
            #[cfg(device_decode)]
            let forward = if decode_lookahead {
                let _work = inference_tensor::utils::InFlight::enter();
                self.forward_step(inputs, ctx.return_raw_logits)
            } else {
                in_precision(bf16, || self.forward_inputs(inputs, ctx.return_raw_logits))
                    .map(ForwardStepResult::eager)
            };
            #[cfg(not(device_decode))]
            let forward = in_precision(bf16, || self.forward_inputs(inputs, ctx.return_raw_logits))
                .map(ForwardStepResult::eager);
            if !captured.is_empty() {
                self.cache().hybrid().clear_recurrent_captures();
            }
            let forward = match forward {
                Ok(forward) => forward,
                Err(err) => {
                    // only a hybrid cache captures
                    if !captured.is_empty() {
                        let mut hybrid = self.cache().hybrid();
                        for (_, _, snapshot) in captured {
                            hybrid.release_recurrent_snapshot(snapshot)?;
                        }
                    }
                    return Err(err);
                }
            };
            #[cfg(device_decode)]
            let mut decode_launch = forward.device_decode;
            // a lookahead samples on the device, so its logits stay there: on Vulkan only where the step replayed
            // (CUDA's batched sampler takes them either way)
            #[cfg(device_decode)]
            let preserve_causal_generation = preserves_batch
                || (decode_lookahead && (device.is_cuda() || decode_launch.is_some()));
            #[cfg(not(device_decode))]
            let preserve_causal_generation = {
                let _ = decode_lookahead;
                preserves_batch
            };
            let result = forward
                .output
                .into_cpu_for_batch(input_seqs.len(), preserve_causal_generation)?;
            drop(forward_span);
            if let Some(prompt_chunk) = prompt_chunk.as_ref() {
                let _span = inference_tensor::profile::span("step.drafter_prefill", Some(&device));
                self.speculative_prompt_chunk(input_seqs, prompt_chunk, speculative_metadata)?;
            }
            for (seq_idx, end) in computed_updates {
                input_seqs[seq_idx].set_num_computed_tokens(end);
            }
            exec_duration += start.elapsed();

            let snapshot_span =
                inference_tensor::profile::span("step.prefix_snapshots", Some(&device));
            for (seq_idx, end) in recurrent_boundaries {
                self.snapshot_paged_recurrent_prefix(
                    &*input_seqs[seq_idx],
                    ctx.prefix_cacher,
                    speculative_metadata.block_size,
                    end,
                    true,
                    None,
                )?;
            }
            for (seq_idx, boundary, snapshot) in captured {
                self.snapshot_paged_recurrent_prefix(
                    &*input_seqs[seq_idx],
                    ctx.prefix_cacher,
                    speculative_metadata.block_size,
                    boundary,
                    true,
                    Some(snapshot),
                )?;
            }
            drop(snapshot_span);

            let keep_batched_causal_logits = !ctx.is_prompt
                && preserve_causal_generation
                && len_inputs == 1
                && seq_indices.len() == input_seqs.len()
                && seq_indices.iter().copied().eq(0..input_seqs.len());
            let result = match result {
                ForwardInputsResult::CausalGeneration { logits } if keep_batched_causal_logits => {
                    #[cfg(device_decode)]
                    {
                        batched_decode_launch = decode_launch.take();
                    }
                    batched_causal_logits = Some(logits);
                    continue;
                }
                result => result,
            };
            outputs.scatter(i, &result, seq_indices, input_seqs)?;
        }
        Ok(PagedForwards {
            outputs,
            batched_causal_logits,
            #[cfg(device_decode)]
            batched_decode_launch,
            exec_duration,
        })
    }

    /// Samples, or sends the images, audio or token blocks of, the step's generation results.
    async fn dispatch_generation(
        &mut self,
        input_seqs: &mut [&mut Sequence],
        results: Vec<ForwardInputsResult>,
        ctx: &mut StepCtx<'_>,
        speculative: Option<SpeculativeAttempt<'_>>,
    ) -> inference_tensor::Result<()> {
        match &results[0] {
            ForwardInputsResult::RawLogits { .. } | ForwardInputsResult::Embeddings { .. } => {
                unreachable!()
            }
            ForwardInputsResult::CausalGeneration { .. } => {
                let logits = results
                    .into_iter()
                    .map(|r| {
                        let ForwardInputsResult::CausalGeneration { logits } = r else {
                            unreachable!("All results must have same type, `CausalGeneration`")
                        };
                        logits
                    })
                    .collect::<Vec<_>>();
                let sampled_speculatively = match speculative {
                    Some(attempt) => {
                        self.try_sample_speculative_causal_gen(
                            input_seqs,
                            &logits,
                            attempt.batched_logits,
                            ctx.prefix_cacher,
                            ctx.disable_eos_stop,
                            ctx.rng.clone(),
                            attempt.metadata,
                            ctx.logger,
                        )
                        .await?
                    }
                    None => false,
                };
                if !sampled_speculatively {
                    self.sample_causal_gen(
                        input_seqs,
                        logits,
                        ctx.prefix_cacher,
                        ctx.disable_eos_stop,
                        ctx.rng.clone(),
                    )
                    .await?;
                }
            }
            ForwardInputsResult::Image { .. } => {
                let images = results
                    .into_iter()
                    .map(|r| {
                        let ForwardInputsResult::Image { images } = r else {
                            unreachable!("All results must have same type, `Image`")
                        };
                        images
                            .into_iter()
                            .next()
                            .expect("Must have at least 1 element.")
                    })
                    .collect::<Vec<_>>();
                response::send_image_responses(input_seqs, images).await?;
            }
            ForwardInputsResult::Speech { .. } => {
                let mut outputs = Vec::with_capacity(results.len());
                for r in results {
                    let ForwardInputsResult::Speech {
                        outputs: row_outputs,
                    } = r
                    else {
                        unreachable!("All results must have same type, `Speech`")
                    };
                    assert_eq!(
                        row_outputs.len(),
                        1,
                        "Each sequence must have 1 speech output."
                    );
                    outputs.extend(row_outputs);
                }
                response::send_speech_responses(input_seqs, outputs).await?;
            }
            ForwardInputsResult::Transcription { .. } => {
                let transcripts = results
                    .into_iter()
                    .flat_map(|r| {
                        let ForwardInputsResult::Transcription { transcripts } = r else {
                            unreachable!("All results must have same type, `Transcription`")
                        };
                        transcripts
                    })
                    .collect::<Vec<_>>();
                response::send_transcription_responses(input_seqs, transcripts).await?;
            }
            ForwardInputsResult::VoiceActivity { .. } => {
                let results = results
                    .into_iter()
                    .flat_map(|r| {
                        let ForwardInputsResult::VoiceActivity { results } = r else {
                            unreachable!("All results must have same type, `VoiceActivity`")
                        };
                        results
                    })
                    .collect::<Vec<_>>();
                response::send_analysis_responses(
                    input_seqs,
                    results,
                    Response::VoiceActivity,
                    StopReason::DetectedSpeech,
                )
                .await?;
            }
            ForwardInputsResult::Diarization { .. } => {
                let results = results
                    .into_iter()
                    .flat_map(|r| {
                        let ForwardInputsResult::Diarization { results } = r else {
                            unreachable!("All results must have same type, `Diarization`")
                        };
                        results
                    })
                    .collect::<Vec<_>>();
                response::send_analysis_responses(
                    input_seqs,
                    results,
                    Response::Diarization,
                    StopReason::Diarized,
                )
                .await?;
            }
            ForwardInputsResult::LanguageId { .. } => {
                let results = results
                    .into_iter()
                    .flat_map(|r| {
                        let ForwardInputsResult::LanguageId { results } = r else {
                            unreachable!("All results must have same type, `LanguageId`")
                        };
                        results
                    })
                    .collect::<Vec<_>>();
                response::send_analysis_responses(
                    input_seqs,
                    results,
                    Response::LanguageId,
                    StopReason::IdentifiedLanguage,
                )
                .await?;
            }
            ForwardInputsResult::Music { .. } => {
                let results = results
                    .into_iter()
                    .flat_map(|r| {
                        let ForwardInputsResult::Music { results } = r else {
                            unreachable!("All results must have same type, `Music`")
                        };
                        results
                    })
                    .collect::<Vec<_>>();
                response::send_analysis_responses(
                    input_seqs,
                    results,
                    Response::Music,
                    StopReason::GeneratedMusic,
                )
                .await?;
            }
            ForwardInputsResult::BlockGeneration { .. } => {
                let mut denoise_times = Vec::with_capacity(results.len());
                let token_blocks = results
                    .into_iter()
                    .map(|r| {
                        let ForwardInputsResult::BlockGeneration {
                            token_blocks,
                            denoise_time,
                        } = r
                        else {
                            unreachable!("All results must have same type, `BlockGeneration`")
                        };
                        denoise_times.push(denoise_time);
                        token_blocks
                            .into_iter()
                            .next()
                            .expect("Must have at least 1 element.")
                    })
                    .collect::<Vec<_>>();
                self.sample_block_gen(
                    input_seqs,
                    token_blocks,
                    denoise_times,
                    ctx.prefix_cacher,
                    ctx.disable_eos_stop,
                )
                .await?;
            }
        }
        Ok(())
    }
}

// a model whose loader measured it to hold under bf16 matmul inputs takes them on the CPU (`bf16_matmuls`), as
// every model does under `INFERENCE_CPU_BF16` for its measurement; counted in flight for the exit handler
fn in_precision<R>(bf16: bool, forward: impl FnOnce() -> R) -> R {
    let _work = inference_tensor::utils::InFlight::enter();
    if bf16 || inference_tensor::cpu::bf16_forced() {
        inference_tensor::cpu::with_bf16_matmuls(forward)
    } else {
        forward()
    }
}
