use inference_protocol::chat_template::{ChatTemplate, is_chat_template_request_error};

use crate::{
    AudioInput, ModelCategory, RequestMessage, Response, SupportedModality, VideoInput,
    kv_cache::RecurrentSnapshotSlot,
    panics::contain_panic,
    pipeline::{
        KvCache, NormalCache, is_inputs_processor_validation_error,
        llg::llg_grammar_from_constraint,
    },
    prefix_cacher::MatchingCache,
    reasoning_parsers::{ReasoningParser, TagReasoningContext, tag_based::THINK_OPEN_TAG},
    request::{
        Constraint, DetokenizationRequest, NormalRequest, TokenizationRequest, TokenizedText,
    },
    sequence::{EmbeddingParams, OneShotParams, SeqPreallocatedCache, SeqStepType, TokenVectors},
    tools::{ToolCallFormat, ToolCallState, ToolChoice, allow_reasoning_first, allow_tokens_first},
};
use either::Either;
use inference_nn::embedding::late_interaction::LateInteractionPrompt;
use inference_nn::embedding::media::{
    EmbeddingMediaProcessor, EmbeddingPart, PlacedMedia, encode_parts,
};
use inference_nn::prompt_text::{
    PromptPiece, encode_prompt, encode_prompt_offsets, encode_prompt_pieces,
};
use inference_tensor::Tensor;
use std::{
    ops::Deref,
    sync::{Arc, atomic::Ordering},
    time::{SystemTime, UNIX_EPOCH},
};
use tracing::warn;

use crate::{
    StopTokens, get_mut_arcmutex,
    request::Request,
    sampler::{CustomLogitsProcessor, NoRepeatNgram, Sampler},
    sequence::{Sequence, SequenceGroup},
};

use super::{
    AGENTIC_LOOP_REENTRY_SENTINEL, Engine, TERMINATE_ALL_NEXT_STEP,
    recurrent_slot::take_recurrent_slot, registered_tool_active_for_request,
};

const MUSIC_ONLY: &str = "this model writes songs: ask for one through `/v1/audio/music`";
const SPEECH_ONLY: &str =
    "this model speaks and writes no songs: ask for speech through `/v1/audio/speech`";
const LATE_INTERACTION_ONLY_RANKS: &str = "this is a late-interaction model (ColBERT): it gives a vector per token, \
     where an embeddings request returns one vector an input. Send it `/v1/rerank` requests";

const NO_TOOLS_IN_TEMPLATE: &str =
    "this model's chat template takes no tools, so `tool_choice` cannot ask for a call";

fn tools_for_chat_template(
    tools: Option<&[crate::Tool]>,
    tool_choice: Option<&ToolChoice>,
    format: Option<ToolCallFormat>,
) -> Vec<crate::Tool> {
    if format == Some(ToolCallFormat::Atem) && matches!(tool_choice, Some(ToolChoice::None)) {
        Vec::new()
    } else {
        tools.unwrap_or_default().to_vec()
    }
}

fn set_reasoning_budget(
    seq: &mut Sequence,
    tokenizer: Option<Arc<tokenizers::Tokenizer>>,
    (open, close): (&str, &str),
    budget: Option<usize>,
) {
    let (Some(budget), Some(tokenizer)) = (budget, tokenizer) else {
        return;
    };
    if let (Some(open), Some(close)) = (tokenizer.token_to_id(open), tokenizer.token_to_id(close)) {
        seq.set_reasoning_budget(Some(open), vec![close], budget);
        return;
    }
    match tokenizer.encode_fast(close, false) {
        Ok(close) if !close.is_empty() => {
            seq.set_reasoning_budget(None, close.get_ids().to_vec(), budget);
        }
        _ => warn!("The tokenizer cannot write `{close}`; ignoring the thinking budget"),
    }
}

fn is_thinking_off(messages: &RequestMessage) -> bool {
    let (RequestMessage::Chat {
        enable_thinking,
        reasoning_effort,
        ..
    }
    | RequestMessage::MultimodalChat {
        enable_thinking,
        reasoning_effort,
        ..
    }) = messages
    else {
        return false;
    };
    *enable_thinking == Some(false) || reasoning_effort.is_some_and(|effort| effort.is_off())
}

/// The parser of the reasoning tags that `template` uses, inside the block if `prompt` leaves one open.
fn template_reasoning(template: &ChatTemplate, prompt: &str) -> Option<TagReasoningContext> {
    let parser = if template.uses_channel_tags() && !template.is_harmony_format() {
        // Gemma 4: <|channel>thought\n...<channel|>
        if prompt.contains("<|think|>") {
            TagReasoningContext::new_gemma_channel_with_implicit_thinking()
        } else {
            TagReasoningContext::new_gemma_channel()
        }
    } else if template.uses_inkling_blocks() {
        TagReasoningContext::new_inkling()
    } else if template.uses_seed_think_tags() {
        TagReasoningContext::new_seed_think_tags(prompt)
    } else if template.uses_apertus_inner_tags() {
        TagReasoningContext::new_apertus_inner_tags(prompt)
    } else if template.uses_mistral_think_tags() {
        TagReasoningContext::new_mistral_think_tags(prompt)
    } else if template.uses_ifm_think_tags() {
        TagReasoningContext::new_ifm_think_tags(prompt)
    } else if template.uses_think_tags() {
        // DeepSeek, QwQ, SmolLM3: <think>...</think>
        if prompt.trim_end().ends_with(THINK_OPEN_TAG) {
            TagReasoningContext::new_in_think_block()
        } else {
            let texts = template.get_template_contents();
            TagReasoningContext::new_think_tags().with_response_tags(&texts.concat(), prompt)
        }
    } else if template.uses_gemma_turns() {
        // Gemma-family thinking (MedGemma 1.5 etc): <unused94>thought\n...<unused95>; no-op if never emitted.
        TagReasoningContext::new_gemma_thought()
    } else if template.uses_kimi_vl_turns() {
        TagReasoningContext::new_kimi_vl()
    } else {
        return None;
    };
    Some(parser)
}

fn choice_seed(seed: Option<u64>, response_index: usize) -> Option<u64> {
    seed.map(|seed| {
        let stream = u64::try_from(response_index).expect("choice index must fit into u64");
        seed.wrapping_add(stream)
    })
}

// `audio`'s samples, out of it (its rate and channels stay)
fn take_audio(audio: &mut AudioInput) -> AudioInput {
    AudioInput {
        samples: std::mem::take(&mut audio.samples),
        sample_rate: audio.sample_rate,
        channels: audio.channels,
    }
}

fn is_generative(category: &ModelCategory) -> bool {
    matches!(
        category,
        ModelCategory::Text | ModelCategory::Multimodal { .. }
    )
}

// The first medium the messages hold that is not among what the model reads.
fn unread_medium(messages: &RequestMessage, read: &[SupportedModality]) -> Option<&'static str> {
    let (images, audios, videos) = match messages {
        RequestMessage::MultimodalChat {
            images,
            audios,
            videos,
            ..
        } => (images.len(), audios.len(), videos.len()),
        RequestMessage::MultimodalTokens { images, audios, .. } => (images.len(), audios.len(), 0),
        _ => return None,
    };
    [
        (images, SupportedModality::Vision, "image"),
        (audios, SupportedModality::Audio, "audio"),
        (videos, SupportedModality::Video, "video"),
    ]
    .into_iter()
    .find(|(held, modality, _)| *held > 0 && !read.contains(modality))
    .map(|(.., medium)| medium)
}

fn over_context(tokens: usize, max_len: usize) -> String {
    format!(
        "the prompt's {tokens} tokens exceed the {max_len}-token context the model was loaded with (a device or setting \
         can cap it below the model's window; the load log says which)"
    )
}

// Fields of the request message the per-choice loop needs after the message itself is consumed for the prompt.
struct MessageExtras {
    is_chat: bool,
    echo_prompt: bool,
    best_of: Option<usize>,
    images: Option<Vec<image::DynamicImage>>,
    audios: Option<Vec<AudioInput>>,
    videos: Option<Vec<VideoInput>>,
    seq_step_type: SeqStepType,
    one_shot: Option<OneShotParams>,
    keep_prompt_tokens: bool,
}

impl MessageExtras {
    // a one-shot audio request's recording moves out of the message, which keeps only what the prompt needs
    fn of(messages: &mut RequestMessage) -> Self {
        let mut extras = Self {
            is_chat: false,
            echo_prompt: false,
            best_of: None,
            images: None,
            audios: None,
            videos: None,
            seq_step_type: SeqStepType::PromptAndDecode,
            one_shot: None,
            keep_prompt_tokens: false,
        };
        match messages {
            RequestMessage::Chat { .. } => extras.is_chat = true,
            RequestMessage::MultimodalChat {
                images,
                audios,
                videos,
                ..
            } => {
                extras.is_chat = true;
                extras.images = Some(images.clone());
                extras.audios = Some(audios.clone());
                extras.videos = Some(videos.clone());
            }
            RequestMessage::Completion {
                echo_prompt,
                best_of,
                ..
            } => {
                extras.echo_prompt = *echo_prompt;
                extras.best_of = *best_of;
            }
            RequestMessage::CompletionTokens(_) => {}
            RequestMessage::MultimodalTokens { images, audios, .. } => {
                extras.images = Some(images.clone());
                extras.audios = Some(audios.clone());
                extras.keep_prompt_tokens = true;
            }
            RequestMessage::ImageGeneration {
                generation_params, ..
            } => {
                extras.seq_step_type = SeqStepType::OneShot;
                extras.one_shot = Some(OneShotParams::Diffusion(generation_params.clone()));
            }
            RequestMessage::SpeechGeneration { options, .. } => {
                extras.seq_step_type = SeqStepType::OneShot;
                extras.one_shot = Some(OneShotParams::Speech(options.clone()));
            }
            RequestMessage::MusicGeneration {
                options, progress, ..
            } => {
                extras.seq_step_type = SeqStepType::OneShot;
                extras.one_shot = Some(OneShotParams::Music(options.clone(), progress.clone()));
            }
            RequestMessage::Transcription {
                audio,
                options,
                progress,
            } => {
                extras.seq_step_type = SeqStepType::OneShot;
                extras.audios = Some(vec![take_audio(audio)]);
                extras.one_shot = Some(OneShotParams::Transcription(
                    options.clone(),
                    progress.clone(),
                ));
            }
            RequestMessage::TranscriptionStream { request } => {
                extras.seq_step_type = SeqStepType::OneShot;
                extras.one_shot = Some(OneShotParams::TranscriptionStream(request.clone()));
            }
            RequestMessage::VoiceActivity { audio, options } => {
                extras.seq_step_type = SeqStepType::OneShot;
                extras.audios = Some(vec![take_audio(audio)]);
                extras.one_shot = Some(OneShotParams::VoiceActivity(options.clone()));
            }
            RequestMessage::LanguageId { audio } => {
                extras.seq_step_type = SeqStepType::OneShot;
                extras.audios = Some(vec![take_audio(audio)]);
            }
            RequestMessage::Diarization {
                audio,
                options,
                progress,
            } => {
                extras.seq_step_type = SeqStepType::OneShot;
                extras.audios = Some(vec![take_audio(audio)]);
                extras.one_shot = Some(OneShotParams::Diarization(
                    options.clone(),
                    progress.clone(),
                ));
            }
            RequestMessage::Embedding { .. }
            | RequestMessage::EmbeddingTokens { .. }
            | RequestMessage::EmbeddingParts { .. }
            | RequestMessage::EmbeddingPair { .. }
            | RequestMessage::LateInteraction { .. }
            | RequestMessage::Decision { .. }
            | RequestMessage::DecisionTokens { .. } => extras.seq_step_type = SeqStepType::OneShot,
        }
        extras
    }
}

fn tool_call_state(
    has_tools: bool,
    requested: Option<ToolChoice>,
    tools: Option<&[crate::Tool]>,
    format: Option<ToolCallFormat>,
) -> Result<ToolCallState, Box<Response>> {
    let requested = requested.unwrap_or(ToolChoice::Auto);
    let tool_choice = if has_tools || requested.forced_function_name().is_some() {
        requested
    } else {
        ToolChoice::None
    };
    ToolCallState::new(tool_choice, tools, format)
        .map_err(|e| Box::new(Response::ValidationError(e.into())))
}

fn first_unknown_token_id(tokenizer: &tokenizers::Tokenizer, token_ids: &[u32]) -> Option<u32> {
    token_ids
        .iter()
        .copied()
        .find(|token_id| tokenizer.id_to_token(*token_id).is_none())
}

impl Engine {
    // reads what each layer's paged K/V is stored as, changing it first when `layers` are given
    fn paged_cache_layers(
        &self,
        layers: Option<&crate::paged_attention::PagedCacheLayers>,
    ) -> anyhow::Result<crate::request::PagedCacheLayersState> {
        if let Some(layers) = layers {
            let manager = {
                let mut scheduler = get_mut_arcmutex!(self.scheduler);
                self.free_finished_scheduler_sequences(&mut *scheduler);
                scheduler
                    .kv_cache_manager()
                    .ok_or_else(|| anyhow::anyhow!("this model runs without a paged KV cache"))?
            };
            {
                let mut prefixes = get_mut_arcmutex!(self.prefix_cacher);
                if prefixes.disk_tier().is_some() {
                    anyhow::bail!(
                        "a prefix cache on disk holds K/V in the types the model was loaded with"
                    );
                }
                prefixes.evict_all_caches()?;
            }
            self.prune_revoked_paged_recurrent_prefixes();
            if !get_mut_arcmutex!(manager).reset_prefix_cache() {
                anyhow::bail!("the KV cache is in use; change its layers when no request runs");
            }
            get_mut_arcmutex!(self.pipeline).set_paged_cache_layers(layers)?;
        }
        get_mut_arcmutex!(self.pipeline).paged_cache_layers()
    }

    pub async fn handle_request(self: Arc<Self>, request: Request) {
        match request {
            Request::Normal(mut request) => {
                let spoken = request.audio_reply.is_some();
                if spoken && let Some(reason) = crate::audio_reply::unspeakable(&request) {
                    let _ = request
                        .response
                        .send(crate::Response::ValidationError(reason.into()))
                        .await;
                    return;
                }
                let is_chat = matches!(
                    &request.messages,
                    RequestMessage::Chat { .. } | RequestMessage::MultimodalChat { .. }
                );
                let in_agentic_loop = request.max_tool_rounds == AGENTIC_LOOP_REENTRY_SENTINEL;
                let has_tooling = self.tool_callbacks.keys().any(|name| {
                    registered_tool_active_for_request(
                        name,
                        request.enable_code_execution,
                        request.enable_shell,
                    )
                });
                let has_search = request.web_search_options.is_some();
                let has_host_tools = !request.host_tools.is_empty();
                let has_agentic =
                    request.max_tool_rounds.is_some() || request.tool_dispatch_url.is_some();
                let has_input_files =
                    cfg!(feature = "code-execution") && is_chat && !request.input_files.is_empty();

                // a spoken reply calls no tools, the server's own included
                if is_chat
                    && !spoken
                    && !in_agentic_loop
                    && (has_search
                        || has_tooling
                        || has_host_tools
                        || has_agentic
                        || has_input_files)
                {
                    match self.agent_runner() {
                        Some(runner) => runner.run(self.clone(), *request).await,
                        None => {
                            let _ = request
                                .response
                                .send(crate::Response::ValidationError(
                                    "tools, web search and file inputs need an agent runner, which \
                                     this engine was built without"
                                        .into(),
                                ))
                                .await;
                        }
                    }
                } else if request.files.as_ref().is_some_and(|f| !f.is_empty()) {
                    // `request.files` is set but nothing would produce them. Reject rather than silently degrading to a plain chat.
                    let _ = request
                        .response
                        .send(crate::Response::ValidationError(
                            "request.files is set but no agentic surface is enabled \
                             (enable_code_execution / tools / web_search / \
                             enable_shell / max_tool_rounds / tool_dispatch_url). Files cannot be \
                             produced without one of these."
                                .into(),
                        ))
                        .await;
                } else {
                    if is_chat && !request.input_files.is_empty() {
                        request.inject_input_files_message();
                    }
                    self.add_request(*request).await;
                }
            }
            Request::ReIsq(req) => {
                let result = get_mut_arcmutex!(self.pipeline).re_isq_model(req.isq);
                if let Err(e) = &result {
                    warn!("ISQ requantization failed: {e:?}");
                }
                let _ = req.response.send(result).await;
            }
            Request::Calibration(req) => {
                let result = {
                    let mut pipeline = get_mut_arcmutex!(self.pipeline);
                    match &req.action {
                        crate::CalibrationAction::Start => pipeline
                            .begin_calibration()
                            .and_then(|()| pipeline.calibration_status()),
                        crate::CalibrationAction::Status => pipeline.calibration_status(),
                        crate::CalibrationAction::Apply { save_cimatrix } => {
                            pipeline.apply_calibration(save_cimatrix.clone())
                        }
                    }
                };
                if let Err(e) = &result {
                    warn!("Calibration request failed: {e:?}");
                }
                let _ = req.response.send(result).await;
            }
            Request::Tokenize(req) => self.tokenize_text(req).await,
            Request::Detokenize(req) => self.detokenize_text(req).await,
            Request::ControlVectors(req) => {
                let result = {
                    let mut pipeline = get_mut_arcmutex!(self.pipeline);
                    let applied = match req.set {
                        Some(set) => pipeline.set_control_vectors(set),
                        None => Ok(()),
                    };
                    applied.map(|()| crate::request::ControlVectorState {
                        set: pipeline.control_vectors(),
                        derive_key: pipeline.derived_vector_key(),
                    })
                };
                if let Err(e) = &result {
                    warn!("Setting control vectors failed: {e:?}");
                }
                let _ = req.response.send(result).await;
            }
            Request::PagedCacheLayers(req) => {
                let result = self.paged_cache_layers(req.layers.as_ref());
                if let Err(e) = &result {
                    warn!("Setting the paged KV cache's layers failed: {e:?}");
                }
                let _ = req.response.send(result).await;
            }
            Request::JointDecision(req) => {
                let scores = get_mut_arcmutex!(self.pipeline)
                    .joint_decision(&req.hidden, &req.layout)
                    .map_err(anyhow::Error::from);
                let _ = req.response.send(scores).await;
            }
            Request::WordTimestamps(req) => {
                let words = get_mut_arcmutex!(self.pipeline).word_timestamps(
                    &req.audio,
                    &req.transcript,
                    req.language.as_deref(),
                );
                let _ = req.response.send(words).await;
            }
            Request::HearAudio(req) => {
                let heard = {
                    let pipeline = get_mut_arcmutex!(self.pipeline);
                    contain_panic("hearing audio", || {
                        self.heard_clips().step(&*pipeline, req.clip, &req.op)
                    })
                };
                let _ = req.response.send(heard).await;
            }
            Request::Terminate => (),
            Request::TerminateAllSeqsNextStep => {
                TERMINATE_ALL_NEXT_STEP.store(true, Ordering::SeqCst)
            }
        }
    }

    pub(super) async fn add_request(&self, request: NormalRequest) {
        let response = request.response.clone();
        let prepared = match self.speech_preparation(&request) {
            // data loading may download, so it runs off the pipeline lock and the runtime's workers
            Some(prepare) => tokio::task::spawn_blocking(prepare)
                .await
                .unwrap_or_else(|err| Err(err.to_string())),
            None => Ok(()),
        };
        let admitted = prepared
            .map_err(|err| Box::new(Response::ValidationError(err.into())))
            .and_then(|()| self.admit_request(request));
        if let Err(rejection) = admitted {
            response
                .send(*rejection)
                .await
                .unwrap_or_else(|_| warn!("Receiver disconnected"));
        }
    }

    fn speech_preparation(
        &self,
        request: &NormalRequest,
    ) -> Option<crate::pipeline::SpeechPreparation> {
        match &request.messages {
            RequestMessage::SpeechGeneration { options, .. } => {
                get_mut_arcmutex!(self.pipeline).speech_preparation(options)
            }
            _ => None,
        }
    }

    fn admit_request(&self, mut request: NormalRequest) -> Result<(), Box<Response>> {
        if request.response.is_closed() {
            return Ok(());
        }
        let adapter_lease = match request.adapter.as_ref() {
            Some(selection) => match selection.lease() {
                Some(lease) => Some(lease.clone()),
                None => {
                    return Err(Box::new(Response::InternalError(
                        "request adapter selection was not pinned before admission".into(),
                    )));
                }
            },
            None => None,
        };
        self.validate_request_kind(&request)?;
        let mut extras = MessageExtras::of(&mut request.messages);
        let embedding_task = self.resolve_embedding_task(&mut request.messages)?;
        let truncate_sequence = request.truncate_sequence;

        let has_tools = request.tools.as_ref().is_some_and(|t| !t.is_empty());
        let preferred_tool_call_format = self.preferred_tool_call_format();
        let uses_channel_tool_call_strategy = matches!(
            preferred_tool_call_format,
            Some(ToolCallFormat::Harmony | ToolCallFormat::Atem)
        );
        let validates_forced_tool_choice = request
            .tool_choice
            .as_ref()
            .is_some_and(|choice| choice.forced_function_name().is_some());
        let is_chat = matches!(
            request.messages,
            RequestMessage::Chat { .. } | RequestMessage::MultimodalChat { .. }
        );
        let reads_whole_reply =
            is_chat && preferred_tool_call_format.is_some_and(ToolCallFormat::reads_whole_reply);
        let may_reason = is_chat && !is_thinking_off(&request.messages);
        let needs_tool_call_state = has_tools
            || uses_channel_tool_call_strategy
            || validates_forced_tool_choice
            || reads_whole_reply;
        let (prompt_tokens, prompt_text) = match request.messages {
            RequestMessage::EmbeddingPair { first, second } => {
                let (tokens, text, types) = self.encode_pair(first, second)?;
                extras.one_shot = Some(OneShotParams::Embedding(EmbeddingParams {
                    token_types: Some(types),
                    ..Default::default()
                }));
                (tokens, text)
            }
            RequestMessage::EmbeddingParts { parts, .. } => {
                let (tokens, media) = self.encode_embedding_parts(&parts)?;
                extras.one_shot = Some(OneShotParams::Embedding(EmbeddingParams {
                    task: embedding_task,
                    media: Some(Arc::new(media)),
                    ..Default::default()
                }));
                (tokens, String::new())
            }
            RequestMessage::LateInteraction { text, is_query } => {
                let prompt = self.encode_late_interaction(&text, is_query)?;
                extras.one_shot = Some(OneShotParams::Embedding(EmbeddingParams {
                    token_vectors: Some(TokenVectors {
                        attended: prompt.attended,
                        scored: prompt.scored,
                    }),
                    ..Default::default()
                }));
                (prompt.ids, text)
            }
            RequestMessage::Decision { state, question } => {
                let (tokens, input) = self.encode_decision(&state, &question)?;
                extras.one_shot = Some(OneShotParams::Embedding(EmbeddingParams {
                    decision: Some(input),
                    ..Default::default()
                }));
                (tokens, state)
            }
            RequestMessage::DecisionTokens { prompt } => {
                extras.one_shot = Some(OneShotParams::Embedding(EmbeddingParams {
                    decision: Some(crate::sequence::DecisionInput {
                        kind: prompt.kind.index(),
                        markers: prompt.markers,
                        media: prompt.media,
                    }),
                    ..Default::default()
                }));
                (prompt.ids, String::new())
            }
            messages => self.render_prompt(
                messages,
                request.tools.as_deref(),
                request.tool_choice.as_ref(),
                preferred_tool_call_format,
            )?,
        };
        if embedding_task.is_some() && extras.one_shot.is_none() {
            extras.one_shot = Some(OneShotParams::Embedding(EmbeddingParams {
                task: embedding_task,
                ..Default::default()
            }));
        }
        if prompt_tokens.is_empty() {
            return Err(Box::new(Response::ValidationError(
                "Received an empty prompt.".into(),
            )));
        }
        let reasoning_choice = if is_chat {
            self.lead_into_answer(
                &mut request.constraint,
                &prompt_text,
                preferred_tool_call_format,
                may_reason,
            )
            .map_err(|err| Response::ValidationError(format!("Invalid grammar. {err}").into()))?
        } else {
            None
        };
        if request.response.is_closed() {
            return Ok(());
        }
        let mut prompt_tokens = self.fit_prompt_to_context(
            prompt_tokens,
            truncate_sequence,
            request.sampling_params.max_len,
            request.id,
        )?;
        if let Some(start) = get_mut_arcmutex!(self.pipeline).decoder_start_token() {
            if request.return_raw_logits {
                return Err(Box::new(Response::ValidationError(
                    "an encoder-decoder model gives no logits for its prompt.".into(),
                )));
            }
            prompt_tokens.push(start);
        }
        if let Some(OneShotParams::Embedding(EmbeddingParams {
            token_vectors: Some(vectors),
            ..
        })) = &mut extras.one_shot
        {
            vectors
                .scored
                .retain(|row| (*row as usize) < prompt_tokens.len());
        }

        if let Some(defaults) = get_mut_arcmutex!(self.pipeline).generation_defaults() {
            request.sampling_params.fill_model_defaults(&defaults);
        }
        let topk = request
            .sampling_params
            .top_k
            .map(|x| x as i64)
            .unwrap_or(-1);
        let topp = request.sampling_params.top_p.unwrap_or(1.0);
        let minp = request.sampling_params.min_p.unwrap_or(0.0);
        let num_hidden_layers = get_mut_arcmutex!(self.pipeline)
            .get_metadata()
            .num_hidden_layers;

        let (stop_toks, stop_strings) =
            self.stop_criteria(request.sampling_params.stop_toks.as_ref())?;

        let mut group = SequenceGroup::new(
            request.sampling_params.n_choices,
            request.is_streaming,
            extras.is_chat,
            extras.best_of,
        );
        group.continuous_usage = request.is_streaming && request.continuous_usage;
        let group = Arc::new(tokio::sync::Mutex::new(group));

        let tokenizer = get_mut_arcmutex!(self.pipeline).tokenizer();
        let (control_vector_hash, control_vectors_storable) = {
            let vectors = get_mut_arcmutex!(self.pipeline).control_vectors();
            (vectors.hash(), vectors.key_fixes_states())
        };

        let sampler = Sampler::new(
            Some(request.sampling_params.temperature.unwrap_or(1.0)),
            request.sampling_params.top_n_logprobs,
            tokenizer,
            request.sampling_params.frequency_penalty,
            request.sampling_params.presence_penalty,
            request.sampling_params.repetition_penalty,
            request.sampling_params.dry_params,
            topk,
            topp,
            minp,
            request.sampling_params.logits_bias.unwrap_or_default(),
            request
                .logits_processors
                .unwrap_or_default()
                .into_iter()
                .chain(
                    request
                        .sampling_params
                        .no_repeat_ngram_size
                        .map(|n| Arc::new(NoRepeatNgram(n)) as Arc<dyn CustomLogitsProcessor>),
                )
                .collect(),
        );
        let sampler = sampler.map_err(|e| Response::ValidationError(e.into()))?;

        if request.sampling_params.n_choices == 0 {
            return Err(Box::new(Response::ValidationError(
                "Number of choices must be greater than 0.".into(),
            )));
        }

        let mut added_seq = false;
        for response_index in 0..request.sampling_params.n_choices {
            if request.response.is_closed() {
                return Ok(());
            }
            let factory = get_mut_arcmutex!(self.pipeline)
                .get_metadata()
                .llg_factory
                .clone();
            let recognizer = match Self::build_sequence_recognizer(&factory, &request.constraint) {
                Ok(recognizer) => recognizer,
                Err(err) => {
                    return Err(Box::new(Response::ValidationError(
                        format!("Invalid grammar. {err}").into(),
                    )));
                }
            };

            let block_size = get_mut_arcmutex!(self.pipeline)
                .get_metadata()
                .cache_config
                .clone()
                .map(|conf| conf.block_size);

            let eos_toks = get_mut_arcmutex!(self.pipeline)
                .get_metadata()
                .eos_tok
                .clone();

            let seq_preallocated_cache = self.preallocated_seq_cache(prompt_tokens.len())?;

            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("Time travel has occurred!");
            let tool_call_state = if needs_tool_call_state {
                let mut state = tool_call_state(
                    has_tools,
                    request.tool_choice.clone(),
                    request.tools.as_deref(),
                    preferred_tool_call_format,
                )?;
                state.seed_from_prompt(&prompt_text);
                Some(state)
            } else {
                None
            };
            let mut seq = Sequence::new_waiting(
                prompt_tokens.clone(),
                prompt_text.clone(),
                *get_mut_arcmutex!(self.next_seq_id).deref(),
                now.as_millis(),
                num_hidden_layers,
                request.response.clone(),
                sampler.clone(),
                stop_toks.clone(),
                stop_strings.clone(),
                request.sampling_params.max_len,
                request.return_logprobs,
                group.clone(),
                response_index,
                now.as_secs(),
                recognizer,
                request.suffix.clone(),
                if extras.echo_prompt {
                    Some(prompt_text.clone())
                } else {
                    None
                },
                extras.images.clone(),
                // the last choice takes the media rather than a copy (a recording is tens of MB)
                if response_index + 1 == request.sampling_params.n_choices {
                    extras.audios.take()
                } else {
                    extras.audios.clone()
                },
                extras.videos.clone(),
                block_size,
                tool_call_state,
                extras.seq_step_type,
                extras.one_shot.clone(),
                seq_preallocated_cache,
                request.return_raw_logits,
                request.sampling_params.ignore_eos,
                eos_toks,
                choice_seed(request.seed, response_index),
            );
            if let Some(adapter_lease) = &adapter_lease {
                seq.bind_adapter(adapter_lease.clone());
            }
            seq.set_control_vector_hash(control_vector_hash, control_vectors_storable);

            seq.set_cancellation(request.cancellation.clone());
            seq.set_prefix_warmup(request.prefix_warmup);
            seq.raw_logits_on_device = request.raw_logits_on_device;
            seq.row_scorer = request.row_scorer.clone();
            seq.capture_layer_outputs = request.capture_layer_outputs;
            seq.teacher = request.teacher.clone().map(|teacher| (teacher, 0));
            seq.set_trim_leading_whitespace(is_chat);
            seq.set_prefix_cache_ttl(request.prefix_cache_ttl);
            if let Some(reply) = &request.audio_reply {
                self.start_audio_reply(&mut seq, reply, choice_seed(request.seed, response_index))?;
            }
            self.enable_template_reasoning(&mut seq, request.sampling_params.thinking_budget);
            if let Some((open, close)) = reasoning_choice {
                seq.let_reply_open_reasoning(open, close);
            }
            seq.multimodal.keep_prompt_tokens = extras.keep_prompt_tokens;
            if let Some(hashes) = seq.multimodal.audio_hashes() {
                let heard = self.heard_clips().of(hashes);
                metrics::counter!(super::heard_audio::HEARD_CLIPS_METRIC)
                    .increment(heard.len() as u64);
                seq.multimodal.heard_audio = heard;
            }
            self.prepare_multimodal_prompt(&mut seq)?;
            seq.set_checkpoint_hints(self.checkpoint_hints(&seq, is_chat));
            if request.response.is_closed() {
                return Ok(());
            }

            let prefill_cache = if seq.return_raw_logits {
                None
            } else {
                get_mut_arcmutex!(self.prefix_cacher)
                    .search_for_matching_cache(
                        seq.get_toks(),
                        crate::prefix_cacher::StateKey::of(&seq),
                        seq.mm_features(),
                        seq.image_hashes(),
                        seq.audio_hashes(),
                        seq.video_hashes(),
                    )
                    .map_err(|e| Response::InternalError(e.into()))?
            };

            let matched = match &prefill_cache {
                Some(MatchingCache::Normal {
                    recurrent_snapshot: Some(snapshot),
                    ..
                }) => Some(*snapshot),
                _ => self.matched_paged_snapshot(&seq),
            };
            self.assign_recurrent_slot(&mut seq, matched)?;
            // after the slot, which could otherwise reclaim the restored snapshot's
            self.promote_stored_prefix(&seq);

            if matches!(extras.seq_step_type, SeqStepType::PromptAndDecode) {
                self.logger.add_new_sequence();
            }
            if let Some(cache) = prefill_cache {
                seq = self.apply_prefix_cache_hit(seq, cache)?;
            }

            if request.response.is_closed() {
                self.release_recurrent_slot(&mut seq, "for abandoned request");
                return Ok(());
            }

            *get_mut_arcmutex!(self.next_seq_id) += 1;
            get_mut_arcmutex!(self.scheduler).add_seq(seq);
            added_seq = true;
        }
        if added_seq {
            self.pending_notify.notify_one();
        }
        Ok(())
    }

    // Rejects requests the loaded model cannot serve, before any tokenization work.
    fn validate_request_kind(&self, request: &NormalRequest) -> Result<(), Box<Response>> {
        let is_text_generation = matches!(
            &request.messages,
            RequestMessage::Chat { .. }
                | RequestMessage::Completion { .. }
                | RequestMessage::CompletionTokens(_)
                | RequestMessage::MultimodalTokens { .. }
                | RequestMessage::MultimodalChat { .. }
        );
        if is_text_generation && request.sampling_params.max_len == Some(0) {
            return Err(Box::new(Response::ValidationError(
                "max_tokens must be at least 1.".into(),
            )));
        }
        let is_chat = matches!(
            request.messages,
            RequestMessage::Chat { .. } | RequestMessage::MultimodalChat { .. }
        );
        if is_chat
            && !get_mut_arcmutex!(self.pipeline)
                .get_chat_template()
                .as_ref()
                .is_some_and(|ch_t| ch_t.has_chat_template())
        {
            return Err(Box::new(Response::ValidationError(
                        "Received messages for a model which does not have a chat template. Either use a different model or pass a single string as the prompt".into(),
                    )));
        }

        let pipeline = get_mut_arcmutex!(self.pipeline);
        let category = pipeline.category();
        let refused = match &pipeline.get_metadata().label_decision {
            Some(decision) if decision.family.decision_only() => Some(
                "this model's output is a decision head: it answers decisions, not generation requests",
            ),
            // a decision reads the logits of its one token with a processor
            Some(decision)
                if decision.family.fills_mask() && request.logits_processors.is_none() =>
            {
                Some(
                    "this model fills in the end of a decision's prompt: it answers decisions, not generation requests",
                )
            }
            _ => None,
        };
        if let Some(refused) = refused.filter(|_| !request.return_raw_logits) {
            return Err(Box::new(Response::ValidationError(refused.into())));
        }
        let options_check = match &request.messages {
            RequestMessage::SpeechGeneration { options, .. } => {
                pipeline.validate_speech_options(options)
            }
            RequestMessage::MusicGeneration { options, .. } => {
                pipeline.validate_music_options(options)
            }
            RequestMessage::ImageGeneration {
                generation_params, ..
            } => pipeline.validate_image_params(generation_params),
            RequestMessage::TranscriptionStream { .. } => {
                pipeline.transcribes_live().map_err(str::to_string)
            }
            _ => Ok(()),
        };
        let late_interaction = pipeline.late_interaction().is_some();
        if is_text_generation && is_generative(&category) {
            let read = &pipeline.get_metadata().modalities.input;
            if let Some(medium) = unread_medium(&request.messages, read) {
                return Err(Box::new(Response::ValidationError(
                    format!(
                        "the model `{}` as loaded takes no {medium} input",
                        pipeline.name()
                    )
                    .into(),
                )));
            }
        }
        drop(pipeline);
        match (category, &request.messages) {
            (
                ModelCategory::Text | ModelCategory::Multimodal { .. },
                RequestMessage::Chat { .. }
                | RequestMessage::MultimodalChat { .. }
                | RequestMessage::Completion { .. }
                | RequestMessage::CompletionTokens(_)
                | RequestMessage::MultimodalTokens { .. },
            ) => Ok(()),
            (ModelCategory::Diffusion, RequestMessage::ImageGeneration { .. }) => {
                options_check.map_err(|err| Box::new(Response::ValidationError(err.into())))
            }
            (ModelCategory::Transcription, RequestMessage::Transcription { .. }) => Ok(()),
            (_, RequestMessage::TranscriptionStream { .. }) => {
                options_check.map_err(|err| Box::new(Response::ValidationError(err.into())))
            }
            (ModelCategory::VoiceActivity, RequestMessage::VoiceActivity { .. }) => Ok(()),
            (ModelCategory::Diarization, RequestMessage::Diarization { .. }) => Ok(()),
            (ModelCategory::LanguageId, RequestMessage::LanguageId { .. }) => Ok(()),
            (ModelCategory::Speech, RequestMessage::SpeechGeneration { .. })
            | (ModelCategory::Music, RequestMessage::MusicGeneration { .. }) => {
                options_check.map_err(|err| Box::new(Response::ValidationError(err.into())))
            }
            (ModelCategory::Music, RequestMessage::SpeechGeneration { .. }) => {
                Err(Box::new(Response::ValidationError(MUSIC_ONLY.into())))
            }
            (ModelCategory::Speech, RequestMessage::MusicGeneration { .. }) => {
                Err(Box::new(Response::ValidationError(SPEECH_ONLY.into())))
            }
            (ModelCategory::Embedding, RequestMessage::LateInteraction { .. }) => Ok(()),
            (ModelCategory::Embedding, _) if late_interaction => Err(Box::new(
                Response::ValidationError(LATE_INTERACTION_ONLY_RANKS.into()),
            )),
            (
                ModelCategory::Embedding,
                RequestMessage::Embedding { .. }
                | RequestMessage::EmbeddingTokens { .. }
                | RequestMessage::EmbeddingParts { .. }
                | RequestMessage::EmbeddingPair { .. }
                | RequestMessage::Decision { .. }
                | RequestMessage::DecisionTokens { .. },
            ) => Ok(()),
            _ => Err(Box::new(Response::ValidationError(
                "Received a request incompatible for this model's category.".into(),
            ))),
        }
    }

    fn preferred_tool_call_format(&self) -> Option<ToolCallFormat> {
        get_mut_arcmutex!(self.pipeline)
            .get_chat_template()
            .and_then(|chat_template| chat_template.tool_call_format())
    }

    fn checkpoint_hints(&self, seq: &Sequence, is_chat: bool) -> crate::pipeline::CheckpointHints {
        // progressive checkpoints are worth their copies only where the store keeps them
        let stored = seq.storable_states() && !seq.return_raw_logits;
        let interval = get_mut_arcmutex!(self.prefix_cacher)
            .disk_tier()
            .map(|tier| tier.checkpoint_tokens)
            .filter(|tokens| stored && *tokens > 0);
        crate::pipeline::CheckpointHints {
            final_message_start: is_chat
                .then(|| self.final_message_start(seq.get_toks()))
                .flatten(),
            interval,
        }
    }

    // Where a chat prompt's final message starts, so a hybrid model also checkpoints its recurrent state there
    fn final_message_start(&self, tokens: &[u32]) -> Option<usize> {
        final_message_start(tokens, self.turn_markers()?)
    }

    // The tokens the template opens and closes a turn with, from a probe turn: the generation prompt's first, and the
    // last marker token of the turn itself
    fn turn_markers(&self) -> Option<TurnMarkers> {
        *self.turn_markers.get_or_init(|| {
            let pipeline = &*get_mut_arcmutex!(self.pipeline);
            if !pipeline.cache().is_hybrid() {
                return None;
            }
            let probe = || {
                vec![indexmap::IndexMap::from([
                    ("role".to_string(), Either::Left("user".to_string())),
                    ("content".to_string(), Either::Left("x".to_string())),
                ])]
            };
            let render = |generation_prompt| {
                pipeline
                    .get_processor()
                    .process(
                        pipeline,
                        probe(),
                        generation_prompt,
                        true,
                        None,
                        None,
                        Vec::new(),
                    )
                    .ok()
                    .map(|(ids, _)| ids)
            };
            let (with, without) = (render(true)?, render(false)?);
            // a template without marker tokens (`role: text` lines) gives words, which open and close no turn
            let tokenizer = pipeline.tokenizer()?;
            let added = tokenizer.get_added_tokens_decoder();
            let start = (with.len() > without.len() && with.starts_with(&without))
                .then(|| with[without.len()])
                .filter(|token| added.contains_key(token));
            let end = without
                .iter()
                .rev()
                .find(|token| added.contains_key(token))
                .copied();
            (start.is_some() || end.is_some()).then_some(TurnMarkers { start, end })
        })
    }

    /// The adapter index of the task an embedding request names, with its instruction prepended to a text prompt.
    fn resolve_embedding_task(
        &self,
        messages: &mut RequestMessage,
    ) -> Result<Option<usize>, Box<Response>> {
        let task = match messages {
            RequestMessage::Embedding { task, .. }
            | RequestMessage::EmbeddingTokens { task, .. }
            | RequestMessage::EmbeddingParts { task, .. } => match task {
                Some(task) => task.clone(),
                None => return Ok(None),
            },
            _ => return Ok(None),
        };
        let validation = |message: String| Box::new(Response::ValidationError(message.into()));
        let Some(tasks) = get_mut_arcmutex!(self.pipeline).embedding_tasks() else {
            return Err(validation(format!(
                "task `{task}` was given, but this model has no task adapters"
            )));
        };
        let Some(index) = tasks.index(&task) else {
            return Err(validation(format!(
                "unknown task `{task}`; this model's tasks are: {}",
                tasks.names.join(", ")
            )));
        };
        let instruction = &tasks.instructions[index];
        match messages {
            RequestMessage::Embedding { prompt, .. } => prompt.insert_str(0, instruction),
            RequestMessage::EmbeddingParts { parts, .. } => {
                parts.insert(0, EmbeddingPart::Text(instruction.clone()));
            }
            _ => {}
        }
        Ok(Some(index))
    }

    /// The tokens of an item with images or audio, and its media where their features go.
    fn encode_embedding_parts(
        &self,
        parts: &[EmbeddingPart],
    ) -> Result<(Vec<u32>, Vec<PlacedMedia>), Box<Response>> {
        let validation = |message: String| Box::new(Response::ValidationError(message.into()));
        let (name, processor, tokenizer, max_len) = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            (
                pipeline.name(),
                pipeline.embedding_media(),
                pipeline.tokenizer(),
                pipeline.get_metadata().max_seq_len,
            )
        };
        let has = |kind: fn(&EmbeddingPart) -> bool| parts.iter().any(kind);
        let reads =
            |kind: fn(&dyn EmbeddingMediaProcessor) -> bool| processor.as_deref().is_some_and(kind);
        for (what, given, read) in [
            (
                "image",
                has(|part| matches!(part, EmbeddingPart::Image(_))),
                reads(|media| media.reads_images()),
            ),
            (
                "audio",
                has(|part| matches!(part, EmbeddingPart::Audio(_))),
                reads(|media| media.reads_audio()),
            ),
        ] {
            if given && !read {
                return Err(validation(format!(
                    "the embedding model `{name}` as loaded has no {what} encoder, so its inputs cannot hold {what} parts"
                )));
            }
        }
        let (Some(processor), Some(tokenizer)) = (processor, tokenizer) else {
            return Err(validation(format!(
                "the embedding model `{name}` takes no list of parts"
            )));
        };
        let (tokens, media) = encode_parts(&*processor, &tokenizer, parts)
            .map_err(|error| Box::new(Response::ValidationError(error.into())))?;
        if tokens.len() > max_len {
            return Err(validation(format!(
                "the input's {} tokens exceed the {max_len}-token context, and an input with images or audio is not \
                 truncated",
                tokens.len()
            )));
        }
        Ok((tokens, media))
    }

    /// A decision question's tokens within the model's budgets, with its type and option markers.
    fn encode_decision(
        &self,
        state: &str,
        question: &inference_nn::decision::DecisionQuestion,
    ) -> Result<(Vec<u32>, crate::sequence::DecisionInput), Box<Response>> {
        let validation = |message: String| Box::new(Response::ValidationError(message.into()));
        let (spec, tokenizer) = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            (pipeline.decision_spec(), pipeline.tokenizer())
        };
        let Some(spec) = spec else {
            return Err(validation("this model is not a decision model".into()));
        };
        let Some(tokenizer) = tokenizer else {
            return Err(validation("a decision model needs a tokenizer".into()));
        };
        let special = |text: &str| {
            tokenizer.token_to_id(text).ok_or_else(|| {
                Box::new(Response::InternalError(
                    anyhow::anyhow!("the tokenizer has no `{text}` token").into(),
                ))
            })
        };
        let tokens = inference_nn::decision::DecisionTokens {
            cls: special(&spec.cls_token)?,
            sep: special(&spec.sep_token)?,
            mask: special(&spec.mask_token)?,
            mask_text: spec.mask_token.clone(),
        };
        // the special tokens between the fields are the engine's, so none comes from a field's text
        let encode = |text: &str| {
            encode_prompt_pieces(&tokenizer, &[PromptPiece::Text(text)])
                .map_err(|e| Box::new(Response::InternalError(e.into())))
        };
        let Some(prompt) = spec.prompt(question, state, &tokens, encode)? else {
            return Err(validation(format!(
                "the question's options do not fit in the model's {} tokens",
                spec.max_len
            )));
        };
        Ok((
            prompt.ids,
            crate::sequence::DecisionInput {
                kind: prompt.kind.index(),
                markers: prompt.markers,
                media: None,
            },
        ))
    }

    /// A text pair through the tokenizer's pair template: its tokens, its text, and each token's segment id.
    fn encode_late_interaction(
        &self,
        text: &str,
        is_query: bool,
    ) -> Result<LateInteractionPrompt, Box<Response>> {
        let (model, tokenizer) = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            (pipeline.late_interaction(), pipeline.tokenizer())
        };
        let (Some(model), Some(tokenizer)) = (model, tokenizer) else {
            return Err(Box::new(Response::ValidationError(
                "this is not a late-interaction model".into(),
            )));
        };
        let ids = tokenizer
            .encode_fast(text, true)
            .map_err(|e| Box::new(Response::InternalError(anyhow::Error::msg(e).into())))?
            .get_ids()
            .to_vec();
        Ok(match is_query {
            true => model.query(ids),
            false => model.document(ids),
        })
    }

    fn encode_pair(
        &self,
        first: String,
        second: String,
    ) -> Result<(Vec<u32>, String, Vec<u32>), Box<Response>> {
        let Some(tokenizer) = &get_mut_arcmutex!(self.pipeline).tokenizer() else {
            return Err(Box::new(Response::ValidationError(
                "Pair embedding requests require the pipeline to have a tokenizer".into(),
            )));
        };
        // not encode_fast: its offset-free path gives every token type id 0, dropping the second segment's
        let encoding = tokenizer
            .encode((first.clone(), second.clone()), true)
            .map_err(|e| Box::new(Response::InternalError(anyhow::Error::msg(e).into())))?;
        Ok((
            encoding.get_ids().to_vec(),
            format!("{first}\n{second}"),
            encoding.get_type_ids().to_vec(),
        ))
    }

    fn render_prompt(
        &self,
        messages: RequestMessage,
        tools: Option<&[crate::Tool]>,
        tool_choice: Option<&ToolChoice>,
        preferred_tool_call_format: Option<ToolCallFormat>,
    ) -> Result<(Vec<u32>, String), Box<Response>> {
        match messages {
            RequestMessage::Chat {
                messages,
                enable_thinking,
                reasoning_effort,
            }
            | RequestMessage::MultimodalChat {
                images: _,
                audios: _,
                videos: _,
                messages,
                enable_thinking,
                reasoning_effort,
            } => {
                let pipeline = &*get_mut_arcmutex!(self.pipeline);
                let must_call = tool_choice.is_some_and(ToolChoice::requires_tool_call);
                let template = pipeline.get_chat_template();
                if must_call && template.is_some_and(|template| !template.takes_tools()) {
                    return Err(Box::new(Response::ValidationError(
                        NO_TOOLS_IN_TEMPLATE.into(),
                    )));
                }
                let tools = tools_for_chat_template(tools, tool_choice, preferred_tool_call_format);
                let template = pipeline.get_processor().process(
                    pipeline,
                    messages,
                    true,
                    true,
                    enable_thinking,
                    reasoning_effort,
                    tools,
                );
                template.map_err(|error| {
                    Box::new(if is_chat_template_request_error(&error) {
                        Response::ValidationError(error.into())
                    } else {
                        Response::InternalError(error.into())
                    })
                })
            }
            RequestMessage::Completion { text, .. }
            | RequestMessage::Embedding { prompt: text, .. } => {
                let Some(tokenizer) = &get_mut_arcmutex!(self.pipeline).tokenizer() else {
                    return Err(Box::new(Response::ValidationError(
                        "Completion requests require the pipeline to have a tokenizer".into(),
                    )));
                };
                let prompt = tokenizer
                    .encode_fast(text.clone(), true)
                    .map_err(anyhow::Error::msg);
                Ok((
                    prompt
                        .map_err(|e| Response::InternalError(e.into()))?
                        .get_ids()
                        .to_vec(),
                    text,
                ))
            }
            RequestMessage::ImageGeneration { prompt, .. }
            | RequestMessage::SpeechGeneration { prompt, .. }
            | RequestMessage::MusicGeneration { style: prompt, .. } => Ok((vec![u32::MAX], prompt)),
            RequestMessage::Transcription { .. }
            | RequestMessage::TranscriptionStream { .. }
            | RequestMessage::VoiceActivity { .. }
            | RequestMessage::LanguageId { .. }
            | RequestMessage::Diarization { .. } => Ok((vec![u32::MAX], String::new())),
            RequestMessage::LateInteraction { .. } => {
                unreachable!("a late-interaction text is encoded by encode_late_interaction")
            }
            RequestMessage::EmbeddingParts { .. } => {
                unreachable!("an item of parts is encoded by encode_embedding_parts")
            }
            RequestMessage::EmbeddingPair { .. } => {
                unreachable!("a pair is encoded by encode_pair")
            }
            RequestMessage::Decision { .. } | RequestMessage::DecisionTokens { .. } => {
                unreachable!("a decision question is encoded by encode_decision")
            }
            RequestMessage::CompletionTokens(it)
            | RequestMessage::MultimodalTokens { tokens: it, .. }
            | RequestMessage::EmbeddingTokens { prompt: it, .. } => {
                let Some(tokenizer) = &get_mut_arcmutex!(self.pipeline).tokenizer() else {
                    return Err(Box::new(Response::ValidationError(
                            "Completion requests w/ raw tokens require the pipeline to have a tokenizer".into(),
                        )));
                };
                if let Some(token_id) = first_unknown_token_id(tokenizer, &it) {
                    return Err(Box::new(Response::ValidationError(
                        format!(
                            "Token ID {token_id} is not present in the selected model tokenizer."
                        )
                        .into(),
                    )));
                }
                let prompt = tokenizer
                    .decode(&it, false)
                    .map_err(|e| anyhow::Error::msg(e.to_string()));
                Ok((it, prompt.map_err(|e| Response::InternalError(e.into()))?))
            }
        }
    }

    // Text/vision prompts over the limit keep their end (leaving room to generate); embeddings keep their start.
    fn fit_prompt_to_context(
        &self,
        prompt_tokens: Vec<u32>,
        truncate_sequence: bool,
        requested_max_len: Option<usize>,
        request_id: usize,
    ) -> Result<Vec<u32>, Box<Response>> {
        let (category, max_len) = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            (pipeline.category(), pipeline.get_metadata().max_seq_len)
        };
        let is_generative = is_generative(&category);
        if !(is_generative || matches!(category, ModelCategory::Embedding))
            || prompt_tokens.len() <= max_len
        {
            return Ok(prompt_tokens);
        }
        if !truncate_sequence {
            return Err(Box::new(Response::ValidationError(
                format!(
                    "{}, perhaps consider using `truncate_sequence`?",
                    over_context(prompt_tokens.len(), max_len)
                )
                .into(),
            )));
        }
        let prompt_len = prompt_tokens.len();
        let currently_over = prompt_len - max_len;
        if is_generative {
            let sampling_max =
                requested_max_len.map_or(1, |sampling_max| sampling_max.min(max_len));
            let tokens_to_keep = max_len.saturating_sub(sampling_max);
            let slice_start = prompt_len.saturating_sub(tokens_to_keep);
            warn!(
                "Prompt for request {request_id} was {currently_over} tokens over the model maximum length. The first {slice_start} tokens were truncated to make space for generation."
            );
            Ok(prompt_tokens[slice_start..].to_vec())
        } else {
            warn!(
                "Prompt for request {request_id} was {currently_over} tokens over the model maximum length. The last {currently_over} tokens were truncated to make space for generation."
            );
            Ok(prompt_tokens[..max_len].to_vec())
        }
    }

    // A stop string that is a single token prefixing others (e.g. ` `) would fire early, so it is matched as text.
    fn stop_criteria(
        &self,
        stop: Option<&StopTokens>,
    ) -> Result<(Vec<u32>, Vec<String>), Box<Response>> {
        let Some(StopTokens { seqs, ids }) = stop else {
            return Ok((vec![], vec![]));
        };
        let mut stop_toks = ids.clone();
        let mut stop_strings: Vec<String> = Vec::new();
        let (tok_env, tokenizer) = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            (pipeline.get_metadata().tok_env(), pipeline.tokenizer())
        };
        // A requested id matches the sampled token exactly, so only one past the vocabulary is refused.
        if let Some(tok_env) = tok_env.as_ref()
            && let Some(id) = ids
                .iter()
                .find(|&&id| id as usize >= tok_env.tok_trie().vocab_size())
        {
            return Err(Box::new(Response::ValidationError(
                format!("Stop token id {id} is outside the model's vocabulary.").into(),
            )));
        }
        for stop_txt in seqs {
            let Some(tokenizer) = &tokenizer else {
                return Err(Box::new(Response::ValidationError(
                    "Completion requests require the pipeline to have a tokenizer".into(),
                )));
            };
            let encoded = tokenizer.encode_fast(stop_txt.to_string(), true);
            let toks = encoded.map_err(Response::InternalError)?.get_ids().to_vec();
            let single_unambiguous = toks.len() == 1
                && !tok_env.as_ref().is_some_and(|tok_env| {
                    let tok_trie = tok_env.tok_trie();
                    tok_trie.has_extensions(tok_trie.token(toks[0]))
                });
            if single_unambiguous {
                stop_toks.push(toks[0]);
            } else {
                stop_strings.push(stop_txt.clone());
            }
        }
        Ok((stop_toks, stop_strings))
    }

    // Per-sequence KV templates for layers that own a normal cache, sized to the prompt in CACHE_GROW_SIZE steps.
    fn preallocated_seq_cache(
        &self,
        n_tokens: usize,
    ) -> Result<Option<SeqPreallocatedCache>, Box<Response>> {
        // only the default scheduler's prompt step loads it; under paged attention it would be context-sized dead weight
        if get_mut_arcmutex!(self.scheduler).block_size().is_some() {
            return Ok(None);
        }
        let (metadata, device, needs_preallocated_cache) = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            if !matches!(
                pipeline.category(),
                ModelCategory::Text | ModelCategory::Multimodal { .. }
            ) {
                return Ok(None);
            }
            let needs_preallocated_cache: Vec<bool> = match pipeline.cache() {
                crate::pipeline::EitherCache::Normal(normal) => normal
                    .lock()
                    .unwrap()
                    .0
                    .iter()
                    .map(|cache| matches!(cache, KvCache::Normal { .. }))
                    .collect(),
                _ => Vec::new(),
            };
            (
                pipeline.get_metadata(),
                pipeline.device(),
                needs_preallocated_cache,
            )
        };
        let model_metadata = metadata
            .model_metadata
            .as_ref()
            .expect("If a model has a NormalCache it must have a model metadata");
        let required_blocks = n_tokens.div_ceil(NormalCache::CACHE_GROW_SIZE);
        let max_seq_len = required_blocks * NormalCache::CACHE_GROW_SIZE;
        let mut dtype = metadata.activation_dtype;
        // matches the f16 conversion KvCache::append applies on CPU
        if device.is_cpu() && dtype == inference_tensor::DType::F32 && crate::kv_cache::cpu_kv_f16()
        {
            dtype = inference_tensor::DType::F16;
        }
        let alloc = |shape: (usize, usize, usize, usize)| {
            Tensor::zeros(shape, dtype, &device).map_err(|err| {
                Box::new(Response::InternalError(
                    err.context("Failed to allocate preallocated KV cache.")
                        .into(),
                ))
            })
        };
        let mut layer_caches = Vec::with_capacity(model_metadata.num_layers());
        for layer_idx in 0..model_metadata.num_layers() {
            if !needs_preallocated_cache
                .get(layer_idx)
                .copied()
                .unwrap_or(false)
                || !model_metadata.uses_own_kv_cache_for_layer(layer_idx)
            {
                layer_caches.push(None);
                continue;
            }
            let num_kv_heads = model_metadata.num_kv_heads_for_layer(layer_idx);
            let k_shape = (
                1usize,
                num_kv_heads,
                max_seq_len,
                model_metadata.k_head_dim_for_layer(layer_idx),
            );
            let v_shape = (
                1usize,
                num_kv_heads,
                max_seq_len,
                model_metadata.v_head_dim_for_layer(layer_idx),
            );
            let k_seq_cache = alloc(k_shape)?;
            let v_seq_cache = if k_shape == v_shape {
                k_seq_cache.clone()
            } else {
                alloc(v_shape)?
            };
            layer_caches.push(Some((k_seq_cache, v_seq_cache)));
        }
        Ok(Some(layer_caches))
    }

    /// Lets the reply reason ahead of a response grammar where the prompt leaves it to the model to open the block, and
    /// open its answer as its format does. The reasoning's markers, when they are single tokens: the grammar then takes
    /// the opening one and has to wait for the other.
    fn lead_into_answer(
        &self,
        constraint: &mut Constraint,
        prompt: &str,
        format: Option<ToolCallFormat>,
        may_reason: bool,
    ) -> anyhow::Result<Option<(u32, u32)>> {
        if matches!(constraint, Constraint::None)
            || matches!(
                format,
                Some(ToolCallFormat::Harmony | ToolCallFormat::Atem | ToolCallFormat::Inkling)
            )
        {
            return Ok(None);
        }
        let pipeline = get_mut_arcmutex!(self.pipeline);
        let is_whole_reply = format.is_some_and(ToolCallFormat::reads_whole_reply);
        let token = |marker: &str| pipeline.tokenizer()?.token_to_id(marker);
        let answer_open = format.and_then(ToolCallFormat::answer_open).and_then(token);
        let tags = if !may_reason {
            None
        } else if is_whole_reply {
            format
                .and_then(|format| format.reasoning_left_open(prompt))
                .map(|(open, close)| (open.to_string(), close.to_string()))
                .filter(|(_, close)| !prompt.trim_end().ends_with(close.as_str()))
        } else {
            pipeline
                .get_chat_template()
                .and_then(|template| template_reasoning(&template, prompt))
                .filter(|reasoning| reasoning.open_block_end().is_none())
                .map(|reasoning| {
                    let (open, close) = reasoning.tags();
                    (open.to_string(), close.to_string())
                })
                .filter(|(_, close)| !prompt.trim_end().ends_with(close.as_str()))
        };
        if tags.is_none() && answer_open.is_none() {
            return Ok(None);
        }
        let Some(mut grammar) = llg_grammar_from_constraint(constraint)? else {
            return Ok(None);
        };
        let ids = tags
            .as_ref()
            .and_then(|(open, close)| Some((token(open)?, token(close)?)));
        if let (Some((open, close)), None) = (&tags, ids) {
            allow_reasoning_first(&mut grammar, open, close);
        } else {
            let reasoning = match ids {
                // MiniMax-M3 starts a reply without reasoning with the closing marker
                Some((open, close)) if is_whole_reply => vec![open, close],
                Some((open, _)) => vec![open],
                None => Vec::new(),
            };
            let answer = answer_open.as_slice();
            let groups = [reasoning.as_slice(), answer].into_iter();
            let groups = groups.filter(|tokens| !tokens.is_empty());
            allow_tokens_first(&mut grammar, &groups.collect::<Vec<_>>());
        }
        *constraint = Constraint::Llguidance(grammar);
        Ok(ids)
    }

    // `thinking_budget`: reasoning tokens before the template's closing marker is pushed up
    fn enable_template_reasoning(&self, seq: &mut Sequence, thinking_budget: Option<usize>) {
        use crate::reasoning_parsers::{ReasoningMode, tag_based::INKLING_TEXT_TAG};

        let pipeline = get_mut_arcmutex!(self.pipeline);
        let is_split = seq.defer_recognizer_to_answer();
        if let Some(tags) = seq.reply_reasoning_tags() {
            set_reasoning_budget(seq, pipeline.tokenizer(), tags, thinking_budget);
        }
        if is_split {
            return;
        }
        let Some(chat_template) = pipeline.get_chat_template() else {
            return;
        };
        if chat_template.uses_inkling_blocks()
            && let Some(text) = pipeline
                .tokenizer()
                .and_then(|tokenizer| tokenizer.token_to_id(INKLING_TEXT_TAG))
        {
            // the model opens its own blocks, reasoning first; a response grammar shapes the text block after it
            seq.defer_recognizer_until(text);
        }
        let Some(ctx) = template_reasoning(&chat_template, seq.get_initial_prompt()) else {
            return;
        };
        if let Some(tokenizer) = pipeline.tokenizer() {
            let (open, close) = ctx.tags();
            if let (Some(open), Some(close)) =
                (tokenizer.token_to_id(open), tokenizer.token_to_id(close))
            {
                seq.defer_recognizer_through_reasoning(open, close);
            }
        }
        let (open, close) = ctx.tags();
        let (open, close) = (open.to_string(), close.to_string());
        seq.enable_reasoning(ReasoningMode::TagBased, Box::new(ctx));
        seq.defer_recognizer_through_open_block();
        set_reasoning_budget(seq, pipeline.tokenizer(), (&open, &close), thinking_budget);
    }

    fn heard_clips(&self) -> std::sync::MutexGuard<'_, super::heard_audio::HeardClips> {
        // a panic while hearing drops the clip it was on, and leaves the others whole
        self.heard_clips
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn start_audio_reply(
        &self,
        seq: &mut Sequence,
        reply: &crate::AudioReplyRequest,
        seed: Option<u64>,
    ) -> Result<(), Box<Response>> {
        let pipeline = get_mut_arcmutex!(self.pipeline);
        let options = inference_nn::media_inputs::audio_reply::AudioReplyOptions {
            seed,
            ..reply.options.clone()
        };
        let started = pipeline
            .start_audio_reply(&options)
            .map_err(|error| Box::new(Response::InternalError(error.into())))?;
        if started.is_none() {
            let needs = pipeline.speech_needs();
            return Err(Box::new(Response::ValidationError(
                format!(
                    "`{}` replies in text only; it does not take the `audio` modality{}",
                    pipeline.name(),
                    needs.map(|needs| format!(". {needs}")).unwrap_or_default()
                )
                .into(),
            )));
        }
        seq.multimodal.audio_reply = started;
        seq.spoken = Some(crate::audio_reply::SpokenReply::new(reply.format));
        Ok(())
    }

    // Runs before the prefix-cache lookup, keyed on the seq's own media so reconstructed multi-turn history is covered.
    fn prepare_multimodal_prompt(&self, seq: &mut Sequence) -> Result<(), Box<Response>> {
        if !(seq.has_images() || seq.has_audios() || seq.has_videos()) {
            return Ok(());
        }
        let pipeline = get_mut_arcmutex!(self.pipeline);
        pipeline
            .encode_prompt_media(seq)
            .map_err(|error| Box::new(Response::InternalError(error.into())))?;
        // what a panic leaves half done is this sequence's, which no scheduler, cache or slot holds yet
        contain_panic("reading a request's media", || {
            pipeline
                .get_processor()
                .inputs_processor()
                .prepare_for_paged_prompt_planning(
                    pipeline.tokenizer(),
                    &mut [&mut *seq],
                    &pipeline.device(),
                    pipeline.get_input_processor_config(),
                    None,
                )
        })
        .map_err(|error| {
            Box::new(if is_inputs_processor_validation_error(&error) {
                Response::ValidationError(error.into())
            } else {
                Response::InternalError(error.into())
            })
        })?;
        // the prompt was fitted to the context before its placeholders became the media's tokens
        let (len, max_len) = (seq.get_toks().len(), pipeline.get_metadata().max_seq_len);
        if is_generative(&pipeline.category()) && len > max_len {
            return Err(Box::new(Response::ValidationError(
                format!(
                    "{}, and a prompt is not truncated within its images, audio and video",
                    over_context(len, max_len)
                )
                .into(),
            )));
        }
        Ok(())
    }

    fn assign_recurrent_slot(
        &self,
        seq: &mut Sequence,
        matched: Option<RecurrentSnapshotSlot>,
    ) -> Result<(), Box<Response>> {
        let pipeline = get_mut_arcmutex!(self.pipeline);
        if pipeline.get_metadata().no_kv_cache || !pipeline.cache().is_hybrid() {
            return Ok(());
        }
        let defer_initialization = pipeline.get_metadata().cache_config.is_some();
        let mut hybrid_cache = pipeline.cache().hybrid();
        let generation_before = hybrid_cache.recurrent_storage_generation();
        let slot = take_recurrent_slot(&mut hybrid_cache, matched, *seq.id(), defer_initialization);
        let storage_changed = hybrid_cache.recurrent_storage_generation() != generation_before;
        drop(hybrid_cache);
        if storage_changed {
            pipeline.cleanup_cuda_graphs();
            if let Some(ctx) = &self.graph_precapture_ctx {
                pipeline.precapture_cuda_decode_graphs(ctx);
            }
        }
        drop(pipeline);
        let slot_idx = slot.map_err(|err| Box::new(Response::InternalError(err.into())))?;
        seq.set_recurrent_state_idx(Some(slot_idx));
        Ok(())
    }

    fn release_recurrent_slot(&self, seq: &mut Sequence, context: &str) {
        let Some(slot_idx) = seq.recurrent_state_idx() else {
            return;
        };
        let pipeline = get_mut_arcmutex!(self.pipeline);
        if pipeline.cache().is_hybrid() {
            match pipeline.cache().hybrid().release_seq(*seq.id(), slot_idx) {
                Ok(_) => seq.set_recurrent_state_idx(None),
                Err(err) => tracing::error!("Failed to release recurrent state {context}: {err}"),
            }
        }
    }

    fn apply_prefix_cache_hit(
        &self,
        mut seq: Sequence,
        cache: MatchingCache,
    ) -> Result<Sequence, Box<Response>> {
        let MatchingCache::Normal {
            normal,
            recurrent_snapshot,
            images_to_keep,
            audios_to_keep,
            video_frames_to_keep,
            toks,
            offset,
        } = cache;

        if let (Some(snapshot), Some(slot_idx)) = (recurrent_snapshot, seq.recurrent_state_idx()) {
            let restore_result = {
                let pipeline = get_mut_arcmutex!(self.pipeline);
                if pipeline.cache().is_hybrid() {
                    pipeline.cache().hybrid().restore_recurrent_snapshot(
                        *seq.id(),
                        slot_idx,
                        snapshot,
                    )
                } else {
                    Ok(true)
                }
            };
            match restore_result {
                // The pool reclaimed the snapshot slot, so the attention cache alone is no prefix
                Ok(false) => {
                    get_mut_arcmutex!(self.prefix_cacher).drop_stale_recurrent_snapshot(snapshot);
                    return Ok(seq);
                }
                Ok(true) => {}
                Err(err) => {
                    self.release_recurrent_slot(&mut seq, "after restore error");
                    return Err(Box::new(Response::InternalError(err.into())));
                }
            }
        }
        if seq.record_prefix_cache_hit() {
            self.logger.add_prefix_cache_hit();
        }

        if !get_mut_arcmutex!(self.pipeline)
            .get_processor()
            .retain_prefix_cached_images()
        {
            seq.keep_num_images(images_to_keep);
        }
        seq.keep_num_audios(audios_to_keep);
        seq.keep_num_video_frames(video_frames_to_keep);
        Ok(seq.prefill_v2_normal(normal, toks, offset))
    }

    async fn tokenize_text(&self, request: TokenizationRequest) {
        match request.text {
            Either::Left(messages) => {
                let pipeline = &*get_mut_arcmutex!(self.pipeline);
                let tools = request.tools.unwrap_or_default();
                let template = pipeline.get_processor().process(
                    pipeline,
                    messages,
                    request.add_generation_prompt,
                    request.add_special_tokens,
                    request.enable_thinking,
                    request.reasoning_effort,
                    tools,
                );
                let toks = match template {
                    Ok((toks, _)) => toks,
                    Err(e) => {
                        request
                            .response
                            .send(Err(e))
                            .await
                            .unwrap_or_else(|_| warn!("Receiver disconnected"));
                        return;
                    }
                };
                request
                    .response
                    .send(Ok(TokenizedText {
                        tokens: toks,
                        offsets: Vec::new(),
                    }))
                    .await
                    .unwrap_or_else(|_| warn!("Receiver disconnected"));
            }
            Either::Right(text) => {
                let pipeline = &*get_mut_arcmutex!(self.pipeline);
                let tokenizer = pipeline.tokenizer();
                let tokenizer = match tokenizer {
                    Some(tokenizer) => tokenizer,
                    None => {
                        request
                            .response
                            .send(Err(anyhow::Error::msg(
                                "Pipeline does not include a tokenizer.",
                            )))
                            .await
                            .unwrap_or_else(|_| warn!("Receiver disconnected"));
                        return;
                    }
                };
                // text a decision prompt has guarded stays text
                let special = request.add_special_tokens;
                let encoded = match request.with_offsets {
                    true => encode_prompt_offsets(&tokenizer, &text, special),
                    false => encode_prompt(&tokenizer, &text, special).map(|ids| (ids, Vec::new())),
                };
                let encoded = encoded.map(|(tokens, offsets)| TokenizedText { tokens, offsets });
                request
                    .response
                    .send(encoded)
                    .await
                    .unwrap_or_else(|_| warn!("Receiver disconnected"));
            }
        };
    }

    async fn detokenize_text(&self, request: DetokenizationRequest) {
        let pipeline = &*get_mut_arcmutex!(self.pipeline);
        let tokenizer = pipeline.tokenizer();
        let tokenizer = match tokenizer {
            Some(tokenizer) => tokenizer,
            None => {
                request
                    .response
                    .send(Err(anyhow::Error::msg(
                        "Pipeline does not include a tokenizer.",
                    )))
                    .await
                    .unwrap_or_else(|_| warn!("Receiver disconnected"));
                return;
            }
        };
        let txt = tokenizer.decode(&request.tokens, request.skip_special_tokens);
        let txt = match txt {
            Ok(tokenizer) => tokenizer,
            Err(e) => {
                request
                    .response
                    .send(Err(anyhow::Error::msg(e)))
                    .await
                    .unwrap_or_else(|_| warn!("Receiver disconnected"));
                return;
            }
        };
        request
            .response
            .send(Ok(txt))
            .await
            .unwrap_or_else(|_| warn!("Receiver disconnected"));
    }
}

/// The marker tokens a chat template opens and closes each turn with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TurnMarkers {
    pub(crate) start: Option<u32>,
    pub(crate) end: Option<u32>,
}

// The second-to-last turn start (the last opens the generation prompt); a template opening each role with its own token
// has one start, so then the token after the second-to-last turn end (the last closes the final message)
fn final_message_start(tokens: &[u32], markers: TurnMarkers) -> Option<usize> {
    let nth_last = |marker: Option<u32>| {
        let marker = marker?;
        tokens
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, token)| **token == marker)
            .nth(1)
            .map(|(pos, _)| pos)
    };
    nth_last(markers.start)
        .or_else(|| nth_last(markers.end).map(|pos| pos + 1))
        .filter(|pos| *pos > 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Function, Tool};
    use ahash::AHashMap;
    use indexmap::IndexMap;
    use inference_protocol::chat_template::{ChatTemplateValue, apply_chat_template_to};
    use tokenizers::{Tokenizer, models::wordlevel::WordLevel};

    #[test]
    fn the_final_message_starts_after_its_turn_markers() {
        const SYSTEM: u32 = 1;
        const USER: u32 = 2;
        const MODEL: u32 = 3;
        const END: u32 = 4;
        const TEXT: u32 = 9;
        let shared = TurnMarkers {
            start: Some(USER),
            end: Some(END),
        };
        // one opening token for every role: the final message is the second-to-last opening
        let prompt = [TEXT, USER, TEXT, END, USER, TEXT, TEXT, END, USER];
        assert_eq!(final_message_start(&prompt, shared), Some(4));
        // a token per role opens the generation prompt once, so the previous turn's end bounds the final message
        let per_role = TurnMarkers {
            start: Some(MODEL),
            end: Some(END),
        };
        let prompt = [SYSTEM, TEXT, END, USER, TEXT, TEXT, END, MODEL];
        assert_eq!(final_message_start(&prompt, per_role), Some(3));
        // a lone message has nothing before it to resume from
        assert_eq!(final_message_start(&[USER, TEXT, END, USER], shared), None);
        assert_eq!(
            final_message_start(&[USER, TEXT, END, MODEL], per_role),
            None
        );
    }

    #[test]
    fn choice_seeds_are_stable_and_distinct() {
        assert_eq!(choice_seed(None, 0), None);
        assert_eq!(choice_seed(Some(42), 0), Some(42));
        assert_eq!(choice_seed(Some(42), 1), Some(43));
        assert_eq!(choice_seed(Some(u64::MAX), 1), Some(0));
    }

    #[test]
    fn raw_token_ids_must_exist_in_the_selected_tokenizer() {
        let tokenizer = Tokenizer::new(
            WordLevel::builder()
                .vocab(AHashMap::from([
                    ("<unk>".to_string(), 0),
                    ("hello".to_string(), 1),
                ]))
                .unk_token("<unk>".to_string())
                .build()
                .unwrap(),
        );

        assert_eq!(first_unknown_token_id(&tokenizer, &[0, 1]), None);
        assert_eq!(first_unknown_token_id(&tokenizer, &[0, 2]), Some(2));
    }

    fn tool() -> Tool {
        Tool::from(Function {
            name: "get_weather".to_string(),
            ..Default::default()
        })
    }

    #[test]
    fn atem_tool_choice_none_omits_tools_from_the_rendered_prompt() {
        let tools = vec![tool()];
        let rendered_tools = tools_for_chat_template(
            Some(&tools),
            Some(&ToolChoice::None),
            Some(ToolCallFormat::Atem),
        );
        let messages = vec![IndexMap::from([
            ("role".to_string(), Either::Left("user".to_string())),
            ("content".to_string(), Either::Left("hello".to_string())),
        ])];
        let template = ChatTemplateValue(Either::Left(
            "{% if tools %}tools{% else %}no-tools{% endif %}<atem:function_calls><atem:invoke"
                .to_string(),
        ));

        let rendered = apply_chat_template_to(
            messages,
            true,
            None,
            None,
            &template,
            None,
            None,
            None,
            rendered_tools,
        )
        .unwrap();

        assert!(rendered.starts_with("no-tools"));
        let qwen_tools = tools_for_chat_template(
            Some(&tools),
            Some(&ToolChoice::None),
            Some(ToolCallFormat::Qwen),
        );
        assert_eq!(qwen_tools.len(), 1);
        assert_eq!(qwen_tools[0].function.name, "get_weather");
    }
}
