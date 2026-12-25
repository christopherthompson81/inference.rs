use std::{
    any::Any,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

use base64::{Engine, engine::general_purpose};
use either::Either;
use futures::future::BoxFuture;
use hf_hub::{Repo, RepoType};
use image::DynamicImage;
use indexmap::IndexMap;
use inference_nn::optim::{AdamW, Optimizer, ParamsAdamW};
use inference_quant::{IsqType, ShardedVarBuilder};
use inference_tensor::{DType, Device, Tensor};
use rand::{rng, seq::SliceRandom};
use rand_isaac::Isaac64Rng;
use regex_automata::meta::Regex;
use tracing::{info, warn};

use crate::pipeline::LoadOptions;
use crate::{
    Loader, ModelCategory, ModelKind, ModelPaths, Pipeline, Response, TokenSource,
    amoe::{AnyMoeConfig, AnyMoeTrainingInputRow, AnyMoeTrainingInputs, AnyMoeTrainingResult},
    device_map::DeviceMapper,
    get_mut_arcmutex,
    pipeline::hf::build_api,
    prefix_cacher::PrefixCacheManagerV2,
    sampler::Sampler,
    sequence::{SeqStepType, Sequence, SequenceGroup, SequenceRecognizer},
    utils::{
        progress::{NiceProgressBar, ProgressScopeGuard, new_multi_progress},
        varbuilder_utils::{DeviceForLoadTensor, from_mmaped_safetensors},
    },
};

use super::{
    AnyMoePipelineMixin, CacheManagerMixin, EitherCache, ForwardInputsResult, IsqPipelineMixin,
    MetadataMixin, PreProcessingMixin,
};

pub struct AnyMoeLoader {
    pub target: Box<dyn Loader>,
    pub config: AnyMoeConfig,
    pub path: String,
    pub prefix: String,
    pub mlp: String,
    pub model_ids: Vec<String>,
    pub layers: Vec<usize>,
}

pub struct AnyMoePipeline {
    target: Arc<tokio::sync::Mutex<dyn Pipeline>>,
    // the target's, which its lock cannot lend
    cache: EitherCache,
    config: AnyMoeConfig,
}

impl Loader for AnyMoeLoader {
    fn load_model_from_hf(
        &self,
        revision: Option<String>,
        token_source: TokenSource,
        mut options: LoadOptions<'_>,
    ) -> anyhow::Result<Arc<tokio::sync::Mutex<dyn Pipeline + Send + Sync>>> {
        let silent = options.silent;
        let _progress_guard = ProgressScopeGuard::new(silent);
        if options.paged_attn_config.take().is_some() {
            warn!("AnyMoE does not currently support PagedAttention, running without");
        }

        let target =
            self.target
                .load_model_from_hf(revision.clone(), token_source.clone(), options)?;
        Ok(Arc::new(tokio::sync::Mutex::new(AnyMoePipeline::new(
            target,
            self.config.clone(),
            AnyMoeTrainingInputs::from_json(&self.path)?,
            self.prefix.clone(),
            self.mlp.clone(),
            self.model_ids.clone(),
            token_source,
            revision,
            self.layers.clone(),
            silent,
        )?)))
    }

    fn load_model_from_path(
        &self,
        paths: &dyn ModelPaths,
        mut options: LoadOptions<'_>,
    ) -> anyhow::Result<Arc<tokio::sync::Mutex<dyn Pipeline + Send + Sync>>> {
        let silent = options.silent;
        let _progress_guard = ProgressScopeGuard::new(silent);
        if options.paged_attn_config.take().is_some() {
            warn!("AnyMoE does not currently support PagedAttention, running without");
        }

        let target = self.target.load_model_from_path(paths, options)?;
        Ok(Arc::new(tokio::sync::Mutex::new(AnyMoePipeline::new(
            target,
            self.config.clone(),
            AnyMoeTrainingInputs::from_json(&self.path)?,
            self.prefix.clone(),
            self.mlp.clone(),
            self.model_ids.clone(),
            TokenSource::None,
            None,
            self.layers.clone(),
            silent,
        )?)))
    }
    fn get_id(&self) -> String {
        format!("AnyMoE: tgt = `{}`", self.target.get_id(),)
    }
    fn get_kind(&self) -> ModelKind {
        ModelKind::AnyMoe {
            target: Box::new(self.target.get_kind()),
        }
    }
}

impl AnyMoePipeline {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        target: Arc<tokio::sync::Mutex<dyn Pipeline>>,
        config: AnyMoeConfig,
        inputs: AnyMoeTrainingInputs,
        prefix: String,
        mlp: String,
        model_ids: Vec<String>,
        token: TokenSource,
        revision: Option<String>,
        layers: Vec<usize>,
        silent: bool,
    ) -> anyhow::Result<Self> {
        let cache = get_mut_arcmutex!(target).cache().clone();
        let this = Self {
            target,
            cache,
            config,
        };
        info!("Loaded pretraining dataset of {} samples.", inputs.len());
        match this.amoe_pre_train(
            inputs,
            (prefix, mlp),
            model_ids,
            token,
            revision,
            layers,
            silent,
        )? {
            Some(AnyMoeTrainingResult { steps, final_loss }) => {
                info!("Finished training in {steps} steps. Final losses per layer: {final_loss:?}")
            }
            None => {
                info!("Not training gating layer, using trained gating layer specified in config")
            }
        }
        Ok(this)
    }
}

impl CacheManagerMixin for AnyMoePipeline {
    fn cache(&self) -> &EitherCache {
        &self.cache
    }
    fn clone_in_cache(&self, seqs: &mut [&mut Sequence]) -> inference_tensor::Result<()> {
        get_mut_arcmutex!(self.target).clone_in_cache(seqs)
    }
    fn clone_out_cache(&self, seqs: &mut [&mut Sequence]) {
        get_mut_arcmutex!(self.target).clone_out_cache(seqs)
    }
    fn set_none_cache(
        &self,
        seqs: &mut [&mut Sequence],
        modify_draft_cache: bool,
        load_preallocated_cache: bool,
    ) -> inference_tensor::Result<()> {
        get_mut_arcmutex!(self.target).set_none_cache(
            seqs,
            modify_draft_cache,
            load_preallocated_cache,
        )
    }
}

impl IsqPipelineMixin for AnyMoePipeline {
    fn re_isq_model(&mut self, dtype: IsqType) -> anyhow::Result<()> {
        get_mut_arcmutex!(self.target).re_isq_model(dtype)
    }

    fn begin_calibration(&mut self) -> anyhow::Result<()> {
        get_mut_arcmutex!(self.target).begin_calibration()
    }

    fn calibration_status(&self) -> anyhow::Result<super::isq_flow::CalibrationStatus> {
        get_mut_arcmutex!(self.target).calibration_status()
    }

    fn apply_calibration(
        &mut self,
        save_cimatrix: Option<std::path::PathBuf>,
    ) -> anyhow::Result<super::isq_flow::CalibrationStatus> {
        get_mut_arcmutex!(self.target).apply_calibration(save_cimatrix)
    }
}

impl PreProcessingMixin for AnyMoePipeline {
    fn get_chat_template(&self) -> Option<Arc<crate::ChatTemplate>> {
        get_mut_arcmutex!(self.target).get_chat_template()
    }
    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
        get_mut_arcmutex!(self.target).get_input_processor_config()
    }
    fn get_processor(&self) -> Arc<dyn super::Processor> {
        get_mut_arcmutex!(self.target).get_processor()
    }
}

impl MetadataMixin for AnyMoePipeline {
    fn device(&self) -> Device {
        get_mut_arcmutex!(self.target).device()
    }
    fn get_metadata(&self) -> Arc<super::GeneralMetadata> {
        get_mut_arcmutex!(self.target).get_metadata()
    }
    fn name(&self) -> String {
        get_mut_arcmutex!(self.target).name()
    }
    fn release_sequence_state(&self, sequence_id: usize) {
        get_mut_arcmutex!(self.target).release_sequence_state(sequence_id)
    }
    fn cleanup_cuda_graphs(&self) {
        get_mut_arcmutex!(self.target).cleanup_cuda_graphs()
    }
    fn reclaim_cuda_graph_memory(&self, max_entries: usize) -> usize {
        get_mut_arcmutex!(self.target).reclaim_cuda_graph_memory(max_entries)
    }
    fn generation_defaults(&self) -> Option<crate::ModelGenerationDefaults> {
        get_mut_arcmutex!(self.target).generation_defaults()
    }
    fn denoiser_sampling(&self) -> Option<crate::model::DenoiserSampling> {
        get_mut_arcmutex!(self.target).denoiser_sampling()
    }
    fn tokenizer(&self) -> Option<Arc<tokenizers::Tokenizer>> {
        get_mut_arcmutex!(self.target).tokenizer()
    }
    fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
        None
    }
    fn execution_devices(&self) -> Vec<Device> {
        get_mut_arcmutex!(self.target).execution_devices()
    }
}

impl Pipeline for AnyMoePipeline {
    fn requires_uniform_prompt_batch(&self) -> bool {
        get_mut_arcmutex!(self.target).requires_uniform_prompt_batch()
    }

    fn requires_uniform_completion_batch(&self) -> bool {
        get_mut_arcmutex!(self.target).requires_uniform_completion_batch()
    }

    fn requires_uniform_media_batch(&self) -> bool {
        get_mut_arcmutex!(self.target).requires_uniform_media_batch()
    }

    fn supports_device_sampling(&self) -> bool {
        get_mut_arcmutex!(self.target).supports_device_sampling()
    }

    fn replays_vulkan_decode(&self) -> bool {
        get_mut_arcmutex!(self.target).replays_vulkan_decode()
    }

    fn supports_packed_prefill(&self) -> bool {
        get_mut_arcmutex!(self.target).supports_packed_prefill()
    }

    fn supports_mixed_paged_steps(&self) -> bool {
        get_mut_arcmutex!(self.target).supports_mixed_paged_steps()
    }

    fn adapter_runtime(&self) -> Option<Arc<crate::DynamicLoraRuntime>> {
        get_mut_arcmutex!(self.target).adapter_runtime()
    }

    fn forward_inputs(
        &mut self,
        inputs: Box<dyn Any>,
        return_raw_logits: bool,
    ) -> Result<ForwardInputsResult, inference_tensor::Error> {
        get_mut_arcmutex!(self.target).forward_inputs(inputs, return_raw_logits)
    }

    fn attach_speculative(
        &mut self,
        config: crate::SpeculativeConfig,
    ) -> Result<(), inference_tensor::Error> {
        get_mut_arcmutex!(self.target).attach_speculative(config)
    }

    fn attach_speculative_with_runtime(
        &mut self,
        config: crate::SpeculativeConfig,
        runtime: crate::MtpRuntimeConfig,
    ) -> Result<(), inference_tensor::Error> {
        get_mut_arcmutex!(self.target).attach_speculative_with_runtime(config, runtime)
    }

    fn release_ended_engine(&mut self, sequence_ids: &[usize]) -> inference_tensor::Result<()> {
        get_mut_arcmutex!(self.target).release_ended_engine(sequence_ids)
    }

    fn release_speculative_sequences(&mut self, seq_ids: &[usize]) -> inference_tensor::Result<()> {
        get_mut_arcmutex!(self.target).release_speculative_sequences(seq_ids)
    }

    fn flush_recurrent_speculative_transitions(
        &self,
        seq_ids: &[usize],
    ) -> inference_tensor::Result<()> {
        get_mut_arcmutex!(self.target).flush_recurrent_speculative_transitions(seq_ids)
    }

    fn supports_speculative_prompt_bootstrap(&self) -> bool {
        get_mut_arcmutex!(self.target).supports_speculative_prompt_bootstrap()
    }

    fn speculative_prefix_replay(&self) -> crate::speculative::SpeculativePrefixReplay {
        get_mut_arcmutex!(self.target).speculative_prefix_replay()
    }

    fn supports_paged_auxiliary_prefix_state(&self) -> bool {
        get_mut_arcmutex!(self.target).supports_paged_auxiliary_prefix_state()
    }

    fn capture_paged_auxiliary_prefix_state(
        &mut self,
        sequence_id: usize,
        cached_tokens: usize,
    ) -> Result<
        Option<std::sync::Arc<dyn crate::kv_cache::PagedAuxiliaryPrefixState>>,
        inference_tensor::Error,
    > {
        get_mut_arcmutex!(self.target)
            .capture_paged_auxiliary_prefix_state(sequence_id, cached_tokens)
    }

    fn restore_paged_auxiliary_prefix_state(
        &mut self,
        sequence_id: usize,
        cached_tokens: usize,
        state: &dyn crate::kv_cache::PagedAuxiliaryPrefixState,
    ) -> Result<(), inference_tensor::Error> {
        get_mut_arcmutex!(self.target).restore_paged_auxiliary_prefix_state(
            sequence_id,
            cached_tokens,
            state,
        )
    }

    fn export_paged_auxiliary_prefix_state(
        &mut self,
        state: &dyn crate::kv_cache::PagedAuxiliaryPrefixState,
    ) -> Result<Option<crate::kv_cache::PagedAuxiliaryPrefixData>, inference_tensor::Error> {
        get_mut_arcmutex!(self.target).export_paged_auxiliary_prefix_state(state)
    }

    fn import_paged_auxiliary_prefix_state(
        &mut self,
        data: &crate::kv_cache::PagedAuxiliaryPrefixData,
    ) -> Result<
        Option<std::sync::Arc<dyn crate::kv_cache::PagedAuxiliaryPrefixState>>,
        inference_tensor::Error,
    > {
        get_mut_arcmutex!(self.target).import_paged_auxiliary_prefix_state(data)
    }

    fn paged_auxiliary_prefix_signature(&self) -> Option<String> {
        get_mut_arcmutex!(self.target).paged_auxiliary_prefix_signature()
    }

    fn speculative_prompt_chunk(
        &mut self,
        seqs: &[&mut Sequence],
        chunk: &crate::pipeline::SpeculativePromptChunk,
        metadata: &crate::paged_attention::PagedAttentionMeta,
    ) -> Result<(), inference_tensor::Error> {
        get_mut_arcmutex!(self.target).speculative_prompt_chunk(seqs, chunk, metadata)
    }

    fn try_sample_speculative_causal_gen<'a>(
        &'a mut self,
        input_seqs: &'a mut [&mut Sequence],
        logits: &'a [Tensor],
        batched_logits: Option<&'a Tensor>,
        prefix_cacher: &'a mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
        metadata: Option<crate::paged_attention::PagedAttentionMeta>,
        logger: &'a crate::IntervalLogger,
    ) -> BoxFuture<'a, Result<bool, inference_tensor::Error>> {
        Box::pin(async move {
            get_mut_arcmutex!(self.target)
                .try_sample_speculative_causal_gen(
                    input_seqs,
                    logits,
                    batched_logits,
                    prefix_cacher,
                    disable_eos_stop,
                    rng,
                    metadata,
                    logger,
                )
                .await
        })
    }

    fn try_sample_causal_gen_batched<'a>(
        &'a self,
        seqs: &'a mut [&mut Sequence],
        logits: &'a Tensor,
        prefix_cacher: &'a mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> BoxFuture<'a, Result<bool, inference_tensor::Error>> {
        Box::pin(async move {
            get_mut_arcmutex!(self.target)
                .try_sample_causal_gen_batched(seqs, logits, prefix_cacher, disable_eos_stop, rng)
                .await
        })
    }

    fn sample_causal_gen<'a>(
        &'a self,
        seqs: &'a mut [&mut Sequence],
        logits: Vec<Tensor>,
        prefix_cacher: &'a mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> BoxFuture<'a, Result<(), inference_tensor::Error>> {
        Box::pin(async move {
            get_mut_arcmutex!(self.target)
                .sample_causal_gen(seqs, logits, prefix_cacher, disable_eos_stop, rng)
                .await
        })
    }

    fn category(&self) -> ModelCategory {
        get_mut_arcmutex!(self.target).category()
    }
}

impl AnyMoePipelineMixin for AnyMoePipeline {
    // Training result is None if inference
    fn amoe_pre_train(
        &self,
        inputs: AnyMoeTrainingInputs,
        (prefix, mlp): (String, String),
        model_ids: Vec<String>,
        token: TokenSource,
        revision: Option<String>,
        layers: Vec<usize>,
        silent: bool,
    ) -> anyhow::Result<Option<AnyMoeTrainingResult>, inference_tensor::Error> {
        let mut target = get_mut_arcmutex!(self.target);
        if !target.amoe_supported() {
            inference_tensor::bail!("AnyMoE is not supported for this model.");
        }

        let device = target.device();
        let processor = target.get_processor();
        let inputs_processor = target.get_processor().inputs_processor();
        let tokenizer = target.tokenizer();
        let metadata = target.get_metadata().clone();
        let input_processor_cfg = target.get_input_processor_config().clone();

        let AnyMoeConfig {
            hidden_size: _,
            lr,
            epochs,
            batch_size,
            expert_type,
            gate_model_id,
            training,
            loss_csv_path,
        } = self.config.clone();
        let mut steps = 0;

        info!("Expert type: {expert_type:?}");
        info!("Expert model ids: {model_ids:?}");

        // Inject the AnyMoE layers
        target.amoe_create_layers(
            model_ids,
            &token,
            revision,
            &mlp.clone(),
            self.config.clone(),
            metadata.activation_dtype,
            &device,
            (prefix, mlp),
            layers,
            expert_type,
            silent,
            if !training {
                gate_model_id.clone()
            } else {
                None
            },
        )?;
        let layer_vars = target.amoe_layer_vars();

        // If there are no trainable params, assume we got a gate model id so no training
        if target.amoe_base_model_trainable_params() == 0 {
            return Ok(None);
        }

        info!(
            "{} gating layers, {} trainable parameters, lr = {lr}, {epochs} epochs, batch size = {batch_size}",
            layer_vars.len(),
            target.amoe_base_model_trainable_params()
        );

        let mut optimizers = layer_vars
            .into_iter()
            .map(|vars| {
                AdamW::new(
                    vars,
                    ParamsAdamW {
                        lr,
                        beta1: 0.9,
                        beta2: 0.999,
                        eps: 1e-8,
                        weight_decay: 0.0,
                    },
                )
            })
            .collect::<inference_tensor::Result<Vec<_>>>()?;

        let mut rng = rng();
        let mut samples = inputs.into_inner();

        // Create several dummy objects for the sequences. No custom logits processors.
        let (dummy_sender, _) = tokio::sync::mpsc::channel(10000);
        let dummy_sampler = Sampler::new(
            None,
            0,
            tokenizer.clone(),
            None,
            None,
            None,
            None,
            -1,
            0.0,
            0.0,
            Default::default(),
            vec![],
        )
        .map_err(inference_tensor::Error::msg)?;

        let dummy_group = Arc::new(tokio::sync::Mutex::new(SequenceGroup::new(
            1, false, false, None,
        )));

        let mut latest_loss = vec![0.0; optimizers.len()];
        let mut all_losses = Vec::new();

        for _ in
            NiceProgressBar::<_, 'g'>(0..epochs, "Training gating layers", &new_multi_progress())
        {
            samples.as_mut_slice().shuffle(&mut rng);
            for batch in samples.chunks(batch_size) {
                steps += 1;

                // PREPARE INPUTS
                let mut seqs = Vec::new();
                for AnyMoeTrainingInputRow {
                    prompt,
                    expert: _,
                    image_urls,
                } in batch
                {
                    let tokens = processor
                        .process(
                            &*target,
                            vec![IndexMap::from([
                                ("role".to_string(), Either::Left("user".to_string())),
                                ("content".to_string(), Either::Left(prompt.clone())),
                            ])],
                            true,
                            true,
                            None,
                            None,
                            Vec::new(),
                        )
                        .map_err(inference_tensor::Error::msg)?;
                    let images = image_urls.as_ref().map(|urls| {
                        urls.iter()
                            .map(|url| -> anyhow::Result<DynamicImage> {
                                let bytes = if url.contains("http") {
                                    // Read from http
                                    match crate::remote_fetch::blocking_http_client_builder()
                                        .build()
                                        .and_then(|client| client.get(url.clone()).send())
                                    {
                                        Ok(http_resp) => http_resp.bytes()?.to_vec(),
                                        Err(e) => anyhow::bail!(e),
                                    }
                                } else {
                                    match File::open(url) {
                                        Ok(mut f) => {
                                            // Read from local file
                                            let metadata = fs::metadata(url)?;
                                            #[allow(clippy::cast_possible_truncation)]
                                            let mut buffer = vec![0; metadata.len() as usize];
                                            f.read_exact(&mut buffer)?;
                                            buffer
                                        }
                                        _ => {
                                            // Decode with base64
                                            general_purpose::STANDARD.decode(url)?
                                        }
                                    }
                                };
                                Ok(image::load_from_memory(&bytes)?)
                            })
                            .collect::<anyhow::Result<Vec<_>>>()
                    });
                    let images = match images {
                        Some(Ok(x)) => Some(x),
                        Some(Err(e)) => {
                            return anyhow::Result::Err(inference_tensor::Error::Msg(
                                e.to_string(),
                            ));
                        }
                        None => None,
                    };
                    seqs.push(new_dummy_seq(
                        tokens,
                        dummy_sender.clone(),
                        dummy_sampler.clone(),
                        dummy_group.clone(),
                        images,
                        target.get_metadata().eos_tok.clone(),
                    ));
                }
                let mut input_seqs = seqs.iter_mut().collect::<Vec<_>>();

                // Clear KV cache in prep for training
                target.set_none_cache(&mut input_seqs, true, false)?;

                let inputs = inputs_processor.process_inputs(
                    tokenizer.clone(),
                    &mut input_seqs,
                    true, // Always a prompt
                    &device,
                    metadata.no_kv_cache,
                    None,
                    false,
                    metadata.sliding_window,
                    input_processor_cfg.clone(),
                    None, // TODO: get block tables/handle it for PagedAttention
                    None,
                );

                // PREPARE AND RUN MODEL

                // Run the model, ignoring the logits
                let _ = target.forward_inputs(inputs.unwrap().inputs, false)?;

                // Clear the KV cache
                target.set_none_cache(&mut input_seqs, true, false)?;

                // BACKWARD STEP
                #[allow(clippy::cast_possible_truncation)]
                let labels = Tensor::from_vec(
                    batch
                        .iter()
                        .map(
                            |AnyMoeTrainingInputRow {
                                 prompt: _,
                                 expert,
                                 image_urls: _,
                             }| *expert as u32,
                        )
                        .collect::<Vec<_>>(),
                    (batch.len(),),
                    &device,
                )?;

                let cached = target.amoe_take_cached_gating_outputs();
                for (layer, (optimizer, output)) in optimizers.iter_mut().zip(cached).enumerate() {
                    let loss = inference_nn::loss::cross_entropy(
                        &output,
                        &labels.to_device(output.device())?,
                    )?;
                    let gradstore = loss.backward()?;
                    optimizer.step(&gradstore)?;
                    latest_loss[layer] = loss.to_dtype(DType::F32)?.to_scalar::<f32>()?;
                }
                all_losses.push(latest_loss.clone());
            }
        }

        target.amoe_finish_training(gate_model_id)?;
        assert_eq!(target.amoe_base_model_trainable_params(), 0);

        if let Some(loss_csv_path) = loss_csv_path {
            let path = Path::new(&loss_csv_path);
            if path
                .extension()
                .is_none_or(|e| e.to_string_lossy() != *"csv")
            {
                inference_tensor::bail!("`loss_csv_path` must have an extension `csv`.");
            }

            let mut writer = csv::Writer::from_path(path).map_err(inference_tensor::Error::msg)?;

            let mut header = vec!["Step".to_string()];
            header.extend((0..all_losses[0].len()).map(|i| format!("Gating layer {i}")));
            writer
                .write_record(&header)
                .map_err(inference_tensor::Error::msg)?;

            for (i, row) in all_losses.into_iter().enumerate() {
                let mut new_row = vec![format!("Step {i}")];
                new_row.extend(row.iter().map(|x| format!("{x:.4}")));
                writer
                    .write_record(&new_row)
                    .map_err(inference_tensor::Error::msg)?;
            }

            writer.flush().map_err(inference_tensor::Error::msg)?;
        }

        Ok(Some(AnyMoeTrainingResult {
            steps,
            final_loss: latest_loss,
        }))
    }
}

/// Create a dummy sequence containing just the prompt. This is OK because we just want a sequence that
/// has no information other than the input tokens (and maybe images).
fn new_dummy_seq(
    (tokens, prompt): (Vec<u32>, String),
    dummy_sender: tokio::sync::mpsc::Sender<Response>,
    dummy_sampler: Sampler,
    dummy_group: Arc<tokio::sync::Mutex<SequenceGroup>>,
    images: Option<Vec<DynamicImage>>,
    eos_toks: Vec<u32>,
) -> Sequence {
    Sequence::new_waiting(
        tokens,
        prompt,
        0,
        0,
        1,
        dummy_sender,
        dummy_sampler,
        vec![],
        vec![],
        None,
        false,
        dummy_group,
        0,
        0,
        SequenceRecognizer::None,
        None,
        None,
        images,
        None,
        None, // input_videos
        None, // TODO incorrect for PagedAttention
        None,
        SeqStepType::PromptAndDecode,
        None,
        None,
        false,
        false,
        eos_toks,
        None,
    )
}

pub(crate) struct AnyMoeWeightSources<'a> {
    pub model_ids: Vec<String>,
    pub token: &'a TokenSource,
    pub revision: Option<String>,
    pub match_regex: &'a str,
    pub dtype: DType,
    pub dev: &'a Device,
    pub layers: &'a [usize],
    pub silent: bool,
    pub gate_model_id: Option<String>,
}

fn repo_safetensors(
    token: &TokenSource,
    revision: &Option<String>,
    model_id: &str,
    silent: bool,
) -> inference_tensor::Result<Vec<PathBuf>> {
    let api = build_api(token, !silent).map_err(inference_tensor::Error::msg)?;
    let revision = revision.clone().unwrap_or("main".to_string());
    let api = api.repo(Repo::with_revision(
        model_id.to_string(),
        RepoType::Model,
        revision.clone(),
    ));
    let mut filenames = vec![];
    for rfilename in
        crate::pipeline::hf::list_repo_files(&api, std::path::Path::new(model_id), true, &revision)
            .map_err(inference_tensor::Error::msg)?
            .into_iter()
            .filter(|x| x.ends_with(".safetensors"))
    {
        filenames.push(
            crate::pipeline::hf::get_file(
                &api,
                std::path::Path::new(model_id),
                &rfilename,
                &revision,
            )
            .map_err(inference_tensor::Error::msg)?,
        );
    }
    Ok(filenames)
}

/// Expert weights (restricted to the matched MLPs of `layers`) and the optional gate for AnyMoE layer creation.
pub(crate) fn load_anymoe_weights(
    src: AnyMoeWeightSources<'_>,
) -> inference_tensor::Result<(Vec<ShardedVarBuilder>, Option<ShardedVarBuilder>)> {
    let regex = Regex::new(src.match_regex).map_err(inference_tensor::Error::msg)?;
    let mut vbs = Vec::new();
    for model_id in &src.model_ids {
        let filenames = repo_safetensors(src.token, &src.revision, model_id, src.silent)?;
        let regex = regex.clone();
        let match_regex = src.match_regex.to_string();
        let layers = src.layers.to_vec();
        let vb = from_mmaped_safetensors(
            filenames,
            Some(src.dtype),
            src.dev,
            vec![None],
            src.silent,
            None,
            move |key| {
                if regex.is_match(&key) {
                    // key is `...<N>.<match_regex>...`; slice out N
                    let last_layer_idx = key.find(&match_regex).unwrap() - 1;
                    let first_layer_idx = key[..last_layer_idx].rfind('.').unwrap();
                    let layer_n = key[first_layer_idx + 1..last_layer_idx]
                        .parse::<usize>()
                        .unwrap();
                    layers.contains(&layer_n) || layers.is_empty()
                } else {
                    false
                }
            },
            Arc::new(|_| DeviceForLoadTensor::Base),
        )?;
        vbs.push(vb);
    }

    let gate_vb = if let Some(gate_model_id) = &src.gate_model_id {
        let gate_filenames = repo_safetensors(src.token, &src.revision, gate_model_id, src.silent)?;
        assert_eq!(
            gate_filenames.len(),
            1,
            "Gate model ID must contain only one .safetensors file"
        );
        let gate_path = gate_filenames[0].display().to_string();
        let vb = from_mmaped_safetensors(
            gate_filenames,
            Some(src.dtype),
            src.dev,
            vec![None],
            src.silent,
            None,
            |_| true,
            Arc::new(|_| DeviceForLoadTensor::Base),
        )?;
        info!("Loaded gating layers from `{gate_path}`");
        Some(vb)
    } else {
        None
    };
    Ok((vbs, gate_vb))
}
