use futures::future::BoxFuture;
use std::sync::Arc;

use inference_tensor::{DType, Device, IndexOp, Result, Tensor};
#[cfg(feature = "cuda")]
use rand::distr::{Distribution, Uniform};
use rand_isaac::Isaac64Rng;
use toktrie::TokTrie;

#[cfg(device_decode)]
use super::execution::DeviceSync;
#[cfg(device_decode)]
use crate::sampler::DeviceSamplingPlan;
#[cfg(feature = "cuda")]
use crate::sampler::{
    CudaTop1BatchSubmission, CudaTopKBatchSubmission, DeviceSamplingKind, Sampler,
};
use crate::{
    audio_reply::{audio_deltas, finished_audio},
    prefix_cacher::PrefixCacheManagerV2,
    sampler::Logprobs,
    sequence::{Sequence, SequenceRecognizer, SequenceState, StopReason},
    tools::ToolCallState,
};

use super::Pipeline;

const MIN_WIRE_LOGPROB: f32 = -9999.0;

macro_rules! fixup_sentencepiece {
    ($txt:expr) => {
        $txt.to_string().replace("▁", " ")
    };
    (Option $txt:expr) => {
        match &$txt {
            Some(txt) => Some(fixup_sentencepiece!(txt)),
            None => None,
        }
    };
}

#[cfg(test)]
fn parse_text_and_tool_calls(
    raw_text: &str,
    state: Option<&mut ToolCallState>,
) -> Result<(Option<String>, Vec<crate::tools::ToolCallResponse>)> {
    let Some(state) = state else {
        return Ok((Some(raw_text.to_string()), Vec::new()));
    };
    let parsed = state
        .finalize_for_response(raw_text, None, None, None)
        .map_err(inference_tensor::Error::msg)?;
    Ok((parsed.content, parsed.tool_calls))
}

#[cfg(test)]
fn parse_streaming_text_and_tool_calls(
    content_delta: Option<String>,
    raw_delta: &str,
    has_reasoning_parser: bool,
    state: Option<&mut ToolCallState>,
) -> Result<(Option<String>, Vec<crate::tools::ToolCallResponse>)> {
    let Some(state) = state else {
        return Ok((
            content_delta.or_else(|| Some(raw_delta.to_string())),
            Vec::new(),
        ));
    };
    let parsed = state
        .parse_streaming(content_delta, raw_delta, None, has_reasoning_parser, false)
        .map_err(inference_tensor::Error::msg)?;
    Ok((parsed.content, parsed.tool_calls))
}

fn activate_required_tool_call_grammar(
    seq: &mut Sequence,
    factory: Option<&Arc<llguidance::ParserFactory>>,
    max_model_len: usize,
    force_now: bool,
) {
    if !matches!(seq.recognizer, SequenceRecognizer::None) {
        return;
    }
    let generated = seq.generated_len();
    let max_generation_len = seq.max_generation_len(max_model_len);
    let (_, remaining, deadline_tokens) =
        ToolCallState::required_tool_call_deadline_status(generated, max_generation_len);
    let grm = seq.tool_call_state.as_mut().and_then(|state| {
        state.maybe_force_required_grammar(remaining, max_generation_len, force_now)
    });
    let Some(mut grm) = grm else {
        return;
    };
    let Some(factory) = factory else {
        tracing::warn!("Cannot force required tool call: llguidance is unavailable");
        return;
    };
    crate::tools::specialize_tool_call_grammar(&mut grm, factory.tok_env().tok_trie());
    if let Some(end) = seq.open_reasoning_end() {
        crate::tools::end_reasoning_first(&mut grm, end, factory.tok_env().tok_trie());
    }
    match crate::pipeline::llg::constraint_from_llg_grammar(factory, grm) {
        Ok(matcher) => {
            seq.recognizer = SequenceRecognizer::Llguidance(Box::new(matcher));
            if let Some(state) = seq.tool_call_state.as_mut() {
                state.mark_grammar_active(true);
            }
            tracing::info!(
                generated_tokens = generated,
                remaining_tokens = remaining,
                deadline_tokens,
                "Forcing required tool call"
            );
        }
        Err(e) => {
            tracing::warn!("Failed to force required tool call grammar: {e}");
        }
    }
}

fn append_hidden_stop(mut text: Option<String>, hidden_stop: Option<&str>) -> Option<String> {
    if let (Some(text), Some(hidden_stop)) = (&mut text, hidden_stop) {
        text.push_str(hidden_stop);
    }
    text
}

fn response_stop_sequence(reason: Option<StopReason>, hidden_stop: Option<&str>) -> Option<String> {
    match reason {
        Some(StopReason::StopString { .. }) => hidden_stop.map(str::to_string),
        _ => None,
    }
}

// With a think-tag parser, only content outside the think block counts as tool text.
fn tool_detection_text(seq: &Sequence, hidden_stop: Option<&str>) -> Option<String> {
    let text = if seq.reasoning_mode().is_some() {
        seq.get_response_content()
    } else {
        seq.peek_delta().ok().flatten()
    };
    append_hidden_stop(text, hidden_stop)
}

/// `bytes` is what the token wrote, or as much of it as this part of the reply holds.
fn response_logprob(trie: &TokTrie, logprobs: &Logprobs, bytes: Vec<u8>) -> crate::ResponseLogprob {
    crate::ResponseLogprob {
        token: String::from_utf8_lossy(&bytes).into_owned(),
        logprob: wire_logprob(logprobs.logprob),
        bytes: Some(bytes),
        top_logprobs: logprobs
            .top_logprobs
            .iter()
            .flatten()
            .map(|top| {
                let bytes = trie.decode(&[top.token]);
                crate::TopLogprob {
                    token: String::from_utf8_lossy(&bytes).into_owned(),
                    token_id: top.token,
                    logprob: wire_logprob(top.logprob),
                    bytes: Some(bytes),
                }
            })
            .collect(),
    }
}

// JSON has no infinity; the OpenAI API writes this for tokens that cannot follow
fn wire_logprob(logprob: f32) -> f32 {
    logprob.max(MIN_WIRE_LOGPROB)
}

pub(crate) fn cache_finished_sequence(
    this: &dyn Pipeline,
    prefix_cacher: &mut PrefixCacheManagerV2,
    seq: &mut Sequence,
) -> Result<()> {
    if !prefix_cacher.accepts_sequence_cache() || seq.spoken.is_some() {
        return Ok(());
    }
    let recurrent_snapshot = if this.cache().is_hybrid() {
        let Some(idx) = seq.recurrent_state_idx() else {
            tracing::warn!(
                sequence_id = seq.id(),
                "Skipping hybrid prefix cache entry without recurrent state"
            );
            return Ok(());
        };
        this.flush_recurrent_speculative_transitions(&[*seq.id()])?;
        match this
            .cache()
            .hybrid()
            .store_recurrent_snapshot(*seq.id(), idx, seq.get_toks().len())
        {
            Ok(Some(snapshot)) => Some(snapshot),
            Ok(None) => return Ok(()),
            Err(error) => {
                tracing::warn!(
                    sequence_id = seq.id(),
                    %error,
                    "Skipping hybrid prefix cache entry after recurrent snapshot failure"
                );
                return Ok(());
            }
        }
    } else {
        None
    };
    prefix_cacher.add_sequence(seq, recurrent_snapshot);
    prefix_cacher.evict_caches()?;
    Ok(())
}

pub(crate) async fn finish_or_add_toks_to_seq(
    this: &dyn Pipeline,
    prefix_cacher: &mut PrefixCacheManagerV2,
    seq: &mut Sequence,
    logprobs: Logprobs,
    eos_tok: Option<&[u32]>,
    use_prefix_cacher: bool,
) -> Result<()> {
    let is_done = seq.is_done(logprobs.token, eos_tok, this.get_metadata().max_seq_len);
    let metadata = this.get_metadata();
    let tok_env = metadata.tok_env().ok_or(inference_tensor::Error::Msg(
        "`finish_or_add_toks_to_seq` requires the pipeline to have a token trie".to_string(),
    ))?;
    // Include special tokens when tool calling is active (so tool parsers can see
    // delimiters like <tool_call>, [TOOL_CALLS], <|python_tag|>) or when think tag
    // mode is enabled (so <think>/<\/think> delimiters are visible in the output).
    let stops = matches!(is_done, Some(StopReason::Eos | StopReason::StopTok(_)));
    let include_special = seq.tool_call_state.is_some()
        || seq.needs_special_tokens()
        || (metadata.output_special_tokens && !stops);
    let completion_bytes = tok_env
        .tok_trie()
        .decode_ext(&[logprobs.token], include_special);
    let mut is_done = seq.add_token(logprobs.clone(), completion_bytes, is_done);
    let hidden_stop = match is_done {
        Some(StopReason::StopString {
            stop_string_idx, ..
        }) => Some(seq.stop_strings()[stop_string_idx].clone()),
        _ => None,
    };

    // If we can have a tool and we got a tool, stop the sequence early.
    // Doesn't conflict with the logic below because it does the same thing anyway.
    if let Some(d) = tool_detection_text(seq, hidden_stop.as_deref())
        && let Some(ref mut state) = seq.tool_call_state
    {
        let (_tool_use_still_possible, tool_use_is_done) = state
            .prefix_status(d.as_str())
            .map_err(inference_tensor::Error::msg)?;

        if tool_use_is_done
            && state.stops_after_complete_tool_call()
            && let Ok(tools) = state.complete_if_tool_call(d.as_str())
            && !tools.is_empty()
        {
            seq.set_state(SequenceState::Done(StopReason::Eos));
            is_done = Some(StopReason::Eos);
        }
    };

    // Mid-stream grammar activation for tool calls.
    // When a tool call prefix is detected and no grammar is already active,
    // build a format-specific grammar and activate it so subsequent tokens
    // are constrained to valid tool call syntax.
    // Skip when the sequence is already done: peek_delta() still contains
    // the tool call prefix from earlier generation, which would spuriously
    // re-activate the grammar on a completed sequence.
    if matches!(seq.recognizer, SequenceRecognizer::None) && is_done.is_none() {
        let text = tool_detection_text(seq, None);
        let grm = seq
            .tool_call_state
            .as_mut()
            .and_then(|state| state.maybe_activate_continuation_grammar(text.as_deref()));

        if let Some(mut grm) = grm
            && let Some(ref factory) = metadata.llg_factory
        {
            crate::tools::specialize_tool_call_grammar(&mut grm, factory.tok_env().tok_trie());
            match crate::pipeline::llg::constraint_from_llg_grammar(factory, grm) {
                Ok(matcher) => {
                    tracing::debug!("Activated tool call grammar");
                    seq.recognizer = SequenceRecognizer::Llguidance(Box::new(matcher));
                    if let Some(state) = seq.tool_call_state.as_mut() {
                        state.mark_grammar_active(false);
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        "Failed to build tool call grammar: {e}. \
                             Continuing without constraint."
                    );
                }
            }
        }
    }

    if is_done.is_some() {
        seq.flush_stop_pending_bytes();
    }

    // Handle streaming requests
    if seq.get_mut_group().is_streaming {
        let mut tool_use_still_possible = false;
        let mut tool_use_is_done = false;
        if let Some(d) = tool_detection_text(seq, hidden_stop.as_deref())
            && let Some(ref state) = seq.tool_call_state
        {
            (tool_use_still_possible, tool_use_is_done) = state
                .prefix_status(d.as_str())
                .map_err(inference_tensor::Error::msg)?;
        };

        // Send chunks when:
        // 1. Tool call is not possible (!tool_use_still_possible) - normal streaming
        // 2. Tool call is complete (tool_use_is_done) - send the tool call
        // 3. Sequence is done (is_done.is_some()) - send buffered output as text since it wasn't a valid tool call
        if !tool_use_still_possible || tool_use_is_done || is_done.is_some() {
            if is_done.is_some() && seq.has_reasoning_state() {
                seq.finalize_reasoning();
            }
            let mut streaming_emissions = if seq.return_logprobs() {
                seq.take_ready_streaming_emissions(is_done.is_some())
            } else {
                Vec::new()
            };
            let delta_result = if seq.return_logprobs() {
                if streaming_emissions.is_empty() && is_done.is_none() {
                    Ok(None)
                } else {
                    Ok(Some(
                        streaming_emissions
                            .iter()
                            .map(|emission| emission.text.as_str())
                            .collect::<String>(),
                    ))
                }
            } else if is_done.is_some() {
                Ok(Some(seq.get_final_delta()))
            } else if seq.spoken.is_some() {
                // a frame writes nothing and still makes audio
                seq.get_delta().map(|delta| Some(delta.unwrap_or_default()))
            } else {
                seq.get_delta()
            };
            if let Some(mut delta) = crate::handle_seq_error_stateaware_ok!(delta_result, seq) {
                if seq.get_mut_group().is_chat {
                    let has_external_reasoning_parser = seq.reasoning_mode().is_some();
                    let has_reasoning_parser = seq.has_reasoning_state();
                    let reasoning_delta = if has_reasoning_parser {
                        seq.get_reasoning_content_delta()
                    } else {
                        None
                    };
                    let mut content_delta = if has_reasoning_parser {
                        seq.get_response_content_delta()
                    } else {
                        Some(delta.clone())
                    };

                    let tool_calls = if let Some(state) = seq.tool_call_state.as_mut() {
                        let parser_text = hidden_stop.as_deref().and_then(|hidden_stop| {
                            append_hidden_stop(
                                content_delta.clone().or_else(|| {
                                    (!has_external_reasoning_parser).then(|| delta.clone())
                                }),
                                Some(hidden_stop),
                            )
                        });
                        let parsed = state
                            .parse_streaming(
                                content_delta.take(),
                                delta.as_str(),
                                parser_text.as_deref(),
                                has_external_reasoning_parser,
                                is_done.is_some(),
                            )
                            .map_err(inference_tensor::Error::msg)?;
                        content_delta = parsed.content;
                        let parsed_tool_use_is_done = parsed.tool_use_is_done;
                        let _parsed_tool_use_still_possible = parsed.tool_use_still_possible;
                        if parsed_tool_use_is_done || !parsed.tool_calls.is_empty() {
                            is_done = Some(StopReason::ToolCalls);
                        }
                        parsed.tool_calls
                    } else {
                        Vec::new()
                    };

                    if is_done.is_some() && !seq.stop_strings().is_empty() {
                        seq.flush_stop_pending_bytes();
                        if seq.return_logprobs() {
                            let tail = seq.take_ready_streaming_emissions(true);
                            for emission in &tail {
                                delta.push_str(&emission.text);
                            }
                            streaming_emissions.extend(tail);
                        } else {
                            delta.push_str(&seq.get_final_delta());
                        }
                    }

                    let aligned_content = reasoning_delta.is_none()
                        && tool_calls.is_empty()
                        && content_delta.as_deref() == Some(delta.as_str());
                    if seq.return_logprobs() && aligned_content && !streaming_emissions.is_empty() {
                        let emission_count = streaming_emissions.len();
                        for (idx, emission) in streaming_emissions.iter().enumerate() {
                            seq.add_streaming_chunk_choice_to_group(crate::ChunkChoice {
                                delta: crate::Delta {
                                    content: Some(fixup_sentencepiece!(emission.text)),
                                    role: "assistant".to_string(),
                                    tool_calls: None,
                                    reasoning_content: None,
                                    audio: None,
                                },
                                index: seq.get_response_index(),
                                finish_reason: if idx + 1 == emission_count {
                                    is_done.map(|reason| reason.to_string())
                                } else {
                                    None
                                },
                                stop_sequence: if idx + 1 == emission_count {
                                    response_stop_sequence(is_done, hidden_stop.as_deref())
                                } else {
                                    None
                                },
                                logprobs: Some(response_logprob(
                                    tok_env.tok_trie(),
                                    &emission.logprobs,
                                    emission.bytes.clone(),
                                )),
                            });
                        }
                    } else {
                        if seq.return_logprobs() {
                            for emission in &streaming_emissions {
                                seq.add_streaming_chunk_choice_to_group(crate::ChunkChoice {
                                    delta: crate::Delta {
                                        content: None,
                                        role: "assistant".to_string(),
                                        tool_calls: None,
                                        reasoning_content: None,
                                        audio: None,
                                    },
                                    index: seq.get_response_index(),
                                    finish_reason: None,
                                    stop_sequence: None,
                                    logprobs: Some(response_logprob(
                                        tok_env.tok_trie(),
                                        &emission.logprobs,
                                        emission.bytes.clone(),
                                    )),
                                });
                            }
                        }
                        let spoken = seq.spoken.is_some();
                        if spoken {
                            let text =
                                fixup_sentencepiece!(content_delta.take().unwrap_or_default());
                            for audio in audio_deltas(seq, &text, is_done.is_some())? {
                                seq.add_streaming_chunk_choice_to_group(crate::ChunkChoice {
                                    delta: crate::Delta {
                                        content: None,
                                        role: "assistant".to_string(),
                                        tool_calls: None,
                                        reasoning_content: None,
                                        audio: Some(audio),
                                    },
                                    index: seq.get_response_index(),
                                    finish_reason: None,
                                    stop_sequence: None,
                                    logprobs: None,
                                });
                            }
                        }
                        if !spoken || is_done.is_some() {
                            seq.add_streaming_chunk_choice_to_group(crate::ChunkChoice {
                                delta: crate::Delta {
                                    content: fixup_sentencepiece!(Option content_delta),
                                    role: "assistant".to_string(),
                                    tool_calls: Some(tool_calls).filter(|v| !v.is_empty()),
                                    reasoning_content: reasoning_delta,
                                    audio: None,
                                },
                                index: seq.get_response_index(),
                                finish_reason: is_done.map(|reason| reason.to_string()),
                                stop_sequence: response_stop_sequence(
                                    is_done,
                                    hidden_stop.as_deref(),
                                ),
                                logprobs: None,
                            });
                        }
                    }
                } else {
                    if seq.return_logprobs() {
                        let emission_count = streaming_emissions.len();
                        for (idx, emission) in streaming_emissions.iter().enumerate() {
                            seq.add_streaming_completion_chunk_choice_to_group(
                                crate::CompletionChunkChoice {
                                    text: fixup_sentencepiece!(emission.text),
                                    index: seq.get_response_index(),
                                    finish_reason: if idx + 1 == emission_count {
                                        is_done.map(|reason| reason.to_string())
                                    } else {
                                        None
                                    },
                                    logprobs: Some(response_logprob(
                                        tok_env.tok_trie(),
                                        &emission.logprobs,
                                        emission.bytes.clone(),
                                    )),
                                },
                            );
                        }
                        if streaming_emissions.is_empty() && is_done.is_some() {
                            seq.add_streaming_completion_chunk_choice_to_group(
                                crate::CompletionChunkChoice {
                                    text: String::new(),
                                    index: seq.get_response_index(),
                                    finish_reason: is_done.map(|reason| reason.to_string()),
                                    logprobs: None,
                                },
                            );
                        }
                    } else {
                        seq.add_streaming_completion_chunk_choice_to_group(
                            crate::CompletionChunkChoice {
                                text: fixup_sentencepiece!(delta),
                                index: seq.get_response_index(),
                                finish_reason: is_done.map(|x| x.to_string()),
                                logprobs: None,
                            },
                        );
                    }
                }
            }

            // Send usage on final chunk.
            let usage_opt = if is_done.is_some() {
                seq.update_time_info();
                let usage = seq.get_mut_group().get_usage();
                seq.get_mut_group().total_prompt_toks = 0;
                seq.get_mut_group().total_toks = 0;
                Some(usage)
            } else {
                // a group that streams its usage takes it up to date onto this chunk
                if seq.get_mut_group().continuous_usage {
                    seq.update_time_info();
                }
                None
            };

            if seq
                .get_mut_group()
                .maybe_send_streaming_response(seq, this.name().clone(), usage_opt)
                .await
                .is_err()
            {
                // If we can't send the response, cancel the sequence
                seq.set_state(crate::sequence::SequenceState::Done(
                    crate::sequence::StopReason::Canceled,
                ));
                this.release_sequence_state(*seq.id());
            }
        }
        // output held back (a tool call being written) still reports its progress where the request asked for it
        else if seq.get_mut_group().continuous_usage {
            seq.update_time_info();
            if seq
                .get_mut_group()
                .send_usage_progress(seq, this.name().clone())
                .await
                .is_err()
            {
                seq.set_state(crate::sequence::SequenceState::Done(
                    crate::sequence::StopReason::Canceled,
                ));
                this.release_sequence_state(*seq.id());
            }
        }

        // Handle Done state regardless of tool detection - must be outside the tool_use check
        // to ensure sequence completes even when tool detection thinks output might be a tool call
        if let Some(reason) = is_done {
            if use_prefix_cacher {
                cache_finished_sequence(this, prefix_cacher, seq)?;
            }
            seq.set_state(crate::sequence::SequenceState::Done(reason));
            this.release_sequence_state(*seq.id());
        }
    } else if let Some(mut reason) = is_done {
        /*
        ***********************
        Finish the sequence now
        ***********************
        */
        {
            seq.set_state(crate::sequence::SequenceState::Done(reason));
            let pipeline_name = this.name();

            let logprobs = seq.return_logprobs().then(|| {
                let trie = tok_env.tok_trie();
                seq.logprobs()
                    .iter()
                    .map(|logprobs| {
                        response_logprob(trie, logprobs, trie.decode(&[logprobs.token]))
                    })
                    .collect::<Vec<_>>()
            });

            // Signal EOS to parsers before final response assembly.
            seq.finalize_reasoning();

            let text = match reason {
                crate::sequence::StopReason::Length(_)
                | crate::sequence::StopReason::ModelLength(_)
                | crate::sequence::StopReason::Eos
                | crate::sequence::StopReason::StopTok(_)
                | crate::sequence::StopReason::StopString { .. }
                | crate::sequence::StopReason::Canceled
                | crate::sequence::StopReason::ToolCalls => seq
                    .reply_start(&String::from_utf8_lossy(seq.completion_bytes()), true)
                    .to_string(),
                crate::sequence::StopReason::GeneratedImage
                | crate::sequence::StopReason::GeneratedSpeech
                | crate::sequence::StopReason::Transcribed
                | crate::sequence::StopReason::DetectedSpeech
                | crate::sequence::StopReason::Diarized
                | crate::sequence::StopReason::IdentifiedLanguage => {
                    inference_tensor::bail!("Stop reason was `GeneratedImage`.")
                }
            };

            if seq.get_mut_group().is_chat {
                let has_reasoning_state = seq.has_reasoning_state();
                // An unclosed think block leaves no content; never fall back to the raw text
                let parsed_content = if has_reasoning_state {
                    seq.get_response_content().or_else(|| Some(String::new()))
                } else {
                    None
                };
                let reasoning_content = if has_reasoning_state {
                    seq.get_reasoning_content()
                } else {
                    None
                };
                let parsed = if let Some(state) = seq.tool_call_state.as_mut() {
                    let parser_text = hidden_stop.as_deref().map(|hidden_stop| {
                        let mut parser_text = parsed_content
                            .as_ref()
                            .cloned()
                            .unwrap_or_else(|| text.clone());
                        parser_text.push_str(hidden_stop);
                        parser_text
                    });
                    state
                        .finalize_for_response(
                            text.as_str(),
                            parsed_content,
                            reasoning_content,
                            parser_text.as_deref(),
                        )
                        .map_err(inference_tensor::Error::msg)?
                } else {
                    crate::tools::state::ToolCallParse {
                        content: parsed_content.or_else(|| Some(text.clone())),
                        reasoning_content,
                        tool_calls: Vec::new(),
                        tool_use_still_possible: false,
                        tool_use_is_done: false,
                    }
                };
                let mut text_new = parsed.content;
                let audio = match seq.spoken {
                    Some(_) => finished_audio(seq, &text_new.take().unwrap_or_default())?,
                    None => None,
                };
                let tool_calls = parsed.tool_calls;
                let reasoning_content = parsed.reasoning_content;

                if !tool_calls.is_empty() {
                    reason = StopReason::ToolCalls;
                }

                let choice = crate::Choice {
                    finish_reason: fixup_sentencepiece!(reason),
                    stop_sequence: response_stop_sequence(Some(reason), hidden_stop.as_deref()),
                    index: seq.get_response_index(),
                    message: crate::ResponseMessage {
                        content: text_new,
                        role: "assistant".to_string(),
                        tool_calls: Some(tool_calls).filter(|v| !v.is_empty()),
                        reasoning_content,
                        audio,
                    },
                    logprobs: logprobs.map(|l| crate::Logprobs { content: Some(l) }),
                };
                seq.add_choice_to_group(choice);
            } else {
                let choice = crate::CompletionChoice {
                    finish_reason: fixup_sentencepiece!(reason),
                    index: seq.get_response_index(),
                    text,
                    logprobs: logprobs.map(|l| crate::Logprobs { content: Some(l) }),
                };
                seq.add_completion_choice_to_group(choice);
            }

            if use_prefix_cacher {
                cache_finished_sequence(this, prefix_cacher, seq)?;
            }

            // Ensure timing info is synced to group before sending response
            seq.update_time_info();

            let group = seq.get_mut_group();
            if group.is_chat {
                group
                    .maybe_send_chat_done_response(
                        crate::ChatCompletionResponse {
                            id: seq.id().to_string(),
                            choices: group.get_choices().to_vec(),
                            created: seq.creation_time(),
                            model: pipeline_name,
                            system_fingerprint: crate::SYSTEM_FINGERPRINT.to_string(),
                            object: "chat.completion".to_string(),
                            usage: group.get_usage(),
                            adapter_generation: seq
                                .adapter_generation()
                                .map(|generation| generation.to_string()),
                            agentic_tool_calls: None,
                            files: None,
                            session_id: None,
                        },
                        seq.responder(),
                    )
                    .await
                    .map_err(inference_tensor::Error::msg)?;
            } else {
                group
                    .maybe_send_completion_done_response(
                        crate::CompletionResponse {
                            id: seq.id().to_string(),
                            choices: group.get_completion_choices().to_vec(),
                            created: seq.creation_time(),
                            model: pipeline_name,
                            system_fingerprint: crate::SYSTEM_FINGERPRINT.to_string(),
                            object: "text_completion".to_string(),
                            usage: group.get_usage(),
                            adapter_generation: seq
                                .adapter_generation()
                                .map(|generation| generation.to_string()),
                        },
                        seq.responder(),
                    )
                    .await
                    .map_err(inference_tensor::Error::msg)?;
            }
        }
        this.release_sequence_state(*seq.id());
    }

    Ok(())
}

/// Append a block of pre-sampled tokens (e.g. a committed block-diffusion canvas) to each
/// sequence, running the standard per-token finalize path (EOS/length stop, tool parsing,
/// streaming, prefix caching) for every token. Stops consuming a block once its sequence
/// finishes.
pub(crate) fn finalize_block_gen<'a>(
    this: &'a dyn Pipeline,
    seqs: &'a mut [&mut Sequence],
    token_blocks: Vec<Vec<u32>>,
    denoise_times: Vec<std::time::Duration>,
    prefix_cacher: &'a mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
) -> BoxFuture<'a, Result<()>> {
    Box::pin(finalize_block_gen_impl(
        this,
        seqs,
        token_blocks,
        denoise_times,
        prefix_cacher,
        disable_eos_stop,
    ))
}

async fn finalize_block_gen_impl(
    this: &dyn Pipeline,
    seqs: &mut [&mut Sequence],
    token_blocks: Vec<Vec<u32>>,
    denoise_times: Vec<std::time::Duration>,
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
) -> Result<()> {
    debug_assert_eq!(token_blocks.len(), seqs.len());

    for ((block, denoise_time), seq) in
        std::iter::zip(std::iter::zip(token_blocks, denoise_times), seqs.iter_mut())
    {
        seq.add_pending_denoise_time(denoise_time);
        let metadata = this.get_metadata();
        let eos_tok = seq.effective_eos_tokens(&metadata.eos_tok, disable_eos_stop);

        for token in block {
            if !seq.is_running() {
                break;
            }
            let logprobs = crate::sampler::Logprobs {
                token,
                logprob: 0.0,
                top_logprobs: None,
            };
            finish_or_add_toks_to_seq(this, prefix_cacher, seq, logprobs, eos_tok, true).await?;
        }
    }

    Ok(())
}

// Boxed so each pipeline's `sample_*` wrapper awaits a small future instead of re-checking this state machine.
pub fn sample_and_add_toks<'a>(
    this: &'a dyn Pipeline,
    seqs: &'a mut [&mut Sequence],
    logits_seq: Vec<Tensor>,
    prefix_cacher: &'a mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
) -> BoxFuture<'a, Result<()>> {
    Box::pin(sample_and_add_toks_inner(
        this,
        seqs,
        CausalLogitsBatch::PerSequence(logits_seq),
        prefix_cacher,
        disable_eos_stop,
        rng,
    ))
}

pub fn sample_and_add_toks_batched<'a>(
    this: &'a dyn Pipeline,
    seqs: &'a mut [&mut Sequence],
    logits: Tensor,
    prefix_cacher: &'a mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
) -> BoxFuture<'a, Result<()>> {
    Box::pin(sample_and_add_toks_inner(
        this,
        seqs,
        CausalLogitsBatch::Batched(logits),
        prefix_cacher,
        disable_eos_stop,
        rng,
    ))
}

enum CausalLogitsBatch {
    PerSequence(Vec<Tensor>),
    Batched(Tensor),
}

impl CausalLogitsBatch {
    fn len(&self) -> Result<usize> {
        match self {
            Self::PerSequence(logits) => Ok(logits.len()),
            Self::Batched(logits) => logits.dim(0),
        }
    }

    fn into_cpu_rows(self) -> Result<Vec<Tensor>> {
        match self {
            Self::PerSequence(logits) => coalesce_batch_logits_to_cpu(logits),
            Self::Batched(logits) => {
                let batch = logits.dim(0)?;
                let logits = logits.to_device(&inference_tensor::Device::Cpu)?;
                (0..batch).map(|idx| logits.i(idx)).collect()
            }
        }
    }
}

async fn sample_and_add_toks_inner(
    this: &dyn Pipeline,
    seqs: &mut [&mut Sequence],
    logits: CausalLogitsBatch,
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
) -> Result<()> {
    let seqs_len = seqs.len();
    debug_assert_eq!(logits.len()?, seqs_len);

    let use_async_pool = seqs_len > 1;
    let metadata = this.get_metadata();
    let llg_factory = metadata.llg_factory.clone();
    let max_model_len = metadata.max_seq_len;
    let eos_toks = metadata.eos_tok.clone();

    let forced = teacher_tokens(&logits, seqs)?;
    if forced.iter().all(Option::is_some) {
        for (token, seq) in std::iter::zip(forced, seqs.iter_mut()) {
            let eos_tok = seq.effective_eos_tokens(&eos_toks, disable_eos_stop);
            let token = token.expect("every row forced");
            finish_or_add_toks_to_seq(this, prefix_cacher, seq, token, eos_tok, true).await?;
        }
        return Ok(());
    }
    let device_sampled = match try_sample_batch_vulkan(&logits, seqs)? {
        Some(sampled) => Some(sampled),
        None => try_sample_batch_cuda(&logits, seqs, &rng)?,
    };
    let sampled_vec = match device_sampled {
        Some(sampled) => sampled,
        None => {
            let logits_seq = logits.into_cpu_rows()?;
            let sampling_futures: Vec<_> = std::iter::zip(logits_seq, seqs.iter_mut())
                .map(|(logits_per_seq, seq)| {
                    let return_logprobs = seq.return_logprobs();
                    let eos_tok = seq.effective_eos_tokens(&eos_toks, disable_eos_stop);
                    sample_sequence(
                        logits_per_seq,
                        seq,
                        return_logprobs,
                        eos_tok,
                        llg_factory.clone(),
                        max_model_len,
                        rng.clone(),
                        use_async_pool,
                        false,
                        use_async_pool,
                    )
                })
                .collect();
            futures::future::join_all(sampling_futures).await
        }
    };

    for ((sampled, forced), seq) in std::iter::zip(sampled_vec, forced).zip(seqs.iter_mut()) {
        // A sequence that fails to sample must not cost the rest of the batch this step's token.
        let next_token = match forced.map_or(sampled, Ok) {
            Ok(token) => token,
            Err(error) => {
                if seq
                    .responder()
                    .send(crate::response::Response::InternalError(error.into()))
                    .await
                    .is_err()
                {
                    tracing::warn!("Receiver disconnected");
                }
                seq.set_state(SequenceState::Error);
                continue;
            }
        };

        let metadata = this.get_metadata();
        let eos_tok = seq.effective_eos_tokens(&metadata.eos_tok, disable_eos_stop);

        finish_or_add_toks_to_seq(this, prefix_cacher, seq, next_token, eos_tok, true).await?;
    }

    Ok(())
}

// each teacher-forced row's next given token, its logits scored first when a decode step computed them
fn teacher_tokens(
    logits: &CausalLogitsBatch,
    seqs: &mut [&mut Sequence],
) -> Result<Vec<Option<Logprobs>>> {
    let mut forced = Vec::with_capacity(seqs.len());
    for (idx, seq) in seqs.iter_mut().enumerate() {
        let Some((teacher, generated)) = &mut seq.teacher else {
            forced.push(None);
            continue;
        };
        if *generated > 0 {
            let row = match logits {
                CausalLogitsBatch::PerSequence(rows) => rows[idx].clone(),
                CausalLogitsBatch::Batched(rows) => rows.i(idx)?,
            };
            let vocab = row.dim(inference_tensor::D::Minus1)?;
            let row = row.flatten_all()?;
            teacher
                .scorer
                .0
                .score(&row.narrow(0, row.dim(0)? - vocab, vocab)?.unsqueeze(0)?)?;
        }
        let Some(&token) = teacher.tokens.get(*generated) else {
            inference_tensor::bail!(
                "a teacher-forced sequence ran past its {} tokens",
                teacher.tokens.len()
            );
        };
        *generated += 1;
        forced.push(Some(Logprobs {
            token,
            logprob: 0.0,
            top_logprobs: None,
        }));
    }
    Ok(forced)
}

// a batch whose rows are all greedy, sampled on Vulkan: the argmax on the device, so only the tokens come back (their
// logprobs unset, as the device samplers commit them)
fn try_sample_batch_vulkan(
    logits: &CausalLogitsBatch,
    seqs: &[&mut Sequence],
) -> Result<Option<Vec<Result<Logprobs>>>> {
    let CausalLogitsBatch::Batched(logits) = logits else {
        return Ok(None);
    };
    if !logits.device().is_vulkan()
        || logits.dim(0)? != seqs.len()
        || !can_submit_token_batch_seqs(seqs, logits.device())
    {
        return Ok(None);
    }
    let tokens = biased_rows(final_batched_logits(logits)?, seqs)?
        .argmax_keepdim(inference_tensor::D::Minus1)?
        .flatten_all()?
        .to_vec1::<u32>()?;
    Ok(Some(
        tokens
            .into_iter()
            .map(|token| {
                Ok(Logprobs {
                    token,
                    logprob: 0.0,
                    top_logprobs: None,
                })
            })
            .collect(),
    ))
}

pub(crate) fn can_sample_batch_cuda(seqs: &[&mut Sequence]) -> bool {
    #[cfg(feature = "cuda")]
    {
        let mut categorical = None;
        for seq in seqs {
            if !matches!(&seq.recognizer, SequenceRecognizer::None)
                || seq.tool_call_constrains_sampling()
                || seq.teacher.is_some()
            {
                return false;
            }
            let Some(plan) = seq
                .sampler()
                .device_sampling_plan(seq.return_logprobs())
                .filter(|plan| !matches!(plan.kind, DeviceSamplingKind::Nucleus))
            else {
                return false;
            };
            let plan_is_categorical = matches!(plan.kind, DeviceSamplingKind::Categorical);
            if categorical.is_some_and(|expected| expected != plan_is_categorical) {
                return false;
            }
            categorical = Some(plan_is_categorical);
        }
        categorical.is_some()
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = seqs;
        false
    }
}

#[cfg(feature = "cuda")]
enum CudaTokenBatchSubmissionInner {
    Top1(CudaTop1BatchSubmission),
    TopK(CudaTopKBatchSubmission),
}

#[cfg(feature = "cuda")]
pub(crate) struct CudaTokenBatchSubmission {
    inner: CudaTokenBatchSubmissionInner,
}

#[cfg(feature = "cuda")]
impl CudaTokenBatchSubmission {
    pub(crate) fn batch_size(&self) -> usize {
        match &self.inner {
            CudaTokenBatchSubmissionInner::Top1(inner) => inner.batch_size(),
            CudaTokenBatchSubmissionInner::TopK(inner) => inner.batch_size(),
        }
    }

    pub(crate) fn wait_on(
        &self,
        stream: &Arc<inference_tensor::cuda_backend::cudarc::driver::CudaStream>,
    ) -> Result<()> {
        match &self.inner {
            CudaTokenBatchSubmissionInner::Top1(inner) => inner.wait_on(stream),
            CudaTokenBatchSubmissionInner::TopK(inner) => inner.wait_on(stream),
        }
    }

    pub(crate) fn release_after(
        &self,
        stream: &Arc<inference_tensor::cuda_backend::cudarc::driver::CudaStream>,
    ) -> Result<()> {
        match &self.inner {
            CudaTokenBatchSubmissionInner::Top1(inner) => inner.release_after(stream),
            CudaTokenBatchSubmissionInner::TopK(inner) => inner.release_after(stream),
        }
    }

    pub(crate) fn complete(self) -> Result<Vec<u32>> {
        match self.inner {
            CudaTokenBatchSubmissionInner::Top1(inner) => Ok(inner.complete()?.token_ids),
            CudaTokenBatchSubmissionInner::TopK(inner) => inner.complete(),
        }
    }
}

#[cfg(feature = "cuda")]
struct CudaTokenBatchPlan {
    sampler: Arc<Sampler>,
    topk_params: Option<Vec<inference_nn::ops::CudaTopKSamplingParams>>,
}

#[cfg(device_decode)]
fn token_sampling_plan(seq: &Sequence) -> Option<DeviceSamplingPlan> {
    if !matches!(&seq.recognizer, SequenceRecognizer::None)
        || seq.teacher.is_some()
        || seq.tool_call_constrains_sampling()
        || seq.sampling_logprob_required()
        || seq.active_staged_speculative_len() != 0
    {
        return None;
    }
    seq.sampler().resident_sampling_plan(seq.return_logprobs())
}

#[cfg(feature = "cuda")]
fn prepare_cuda_token_batch(
    seqs: &[&mut Sequence],
    rng: &Arc<std::sync::Mutex<Isaac64Rng>>,
) -> Option<CudaTokenBatchPlan> {
    let mut sampler = None;
    let mut needs_topk = false;
    for seq in seqs {
        if seq.is_finished_paged_attn() {
            continue;
        }
        let plan = token_sampling_plan(seq)?;
        needs_topk |= !plan.kind.is_argmax();
        sampler.get_or_insert_with(|| seq.sampler());
    }
    let sampler = sampler?;
    if !needs_topk {
        return Some(CudaTokenBatchPlan {
            sampler,
            topk_params: None,
        });
    }

    let mut fallback_rng = None;
    let mut topk_params = Vec::with_capacity(seqs.len());
    for seq in seqs {
        if seq.is_finished_paged_attn() {
            topk_params.push(inference_nn::ops::CudaTopKSamplingParams {
                inverse_temperature: 1.0,
                top_k: 1,
                top_p: 1.0,
                min_p: 0.0,
                uniform: 0.0,
            });
            continue;
        }
        let plan =
            token_sampling_plan(seq).expect("live resident sampling plan was validated above");
        let top_k = match plan.kind {
            DeviceSamplingKind::Greedy => 1,
            DeviceSamplingKind::TopK { k } => k,
            DeviceSamplingKind::Nucleus => 0,
            DeviceSamplingKind::Categorical => {
                unreachable!("resident sampling excludes categorical plans")
            }
        };
        let uniform = if plan.kind.is_argmax() {
            0.0
        } else {
            let sequence_rng = seq.sampling_rng(rng);
            if Arc::ptr_eq(&sequence_rng, rng) {
                let rng = fallback_rng
                    .get_or_insert_with(|| rng.lock().expect("could not lock rng mutex"));
                Sampler::draw_resident_uniform(rng)
            } else {
                let mut rng = sequence_rng.lock().expect("could not lock rng mutex");
                Sampler::draw_resident_uniform(&mut rng)
            }
        };
        topk_params.push(inference_nn::ops::CudaTopKSamplingParams {
            inverse_temperature: plan.inverse_temperature,
            top_k,
            top_p: plan.top_p,
            min_p: plan.min_p,
            uniform,
        });
    }
    Some(CudaTokenBatchPlan {
        sampler,
        topk_params: Some(topk_params),
    })
}

#[cfg(feature = "cuda")]
fn try_submit_cuda_token_batch_inner(
    logits: &Tensor,
    seqs: &[&mut Sequence],
    resident_input: Option<&Tensor>,
    rng: &Arc<std::sync::Mutex<Isaac64Rng>>,
) -> Result<Option<CudaTokenBatchSubmission>> {
    if !can_submit_token_batch_seqs(seqs, logits.device()) || !logits.device().is_cuda() {
        return Ok(None);
    }

    let logits = final_batched_logits(logits)?;
    if logits.dim(0)? != seqs.len() {
        return Ok(None);
    }
    let logits = biased_rows(logits, seqs)?;
    let Some(plan) = prepare_cuda_token_batch(seqs, rng) else {
        return Ok(None);
    };
    let inner = match (plan.topk_params, resident_input) {
        (None, Some(resident_input)) => CudaTokenBatchSubmissionInner::Top1(
            plan.sampler
                .submit_cuda_top1_batch_into(&logits, resident_input)?,
        ),
        (None, None) => {
            CudaTokenBatchSubmissionInner::Top1(plan.sampler.submit_cuda_top1_batch_owned(&logits)?)
        }
        (Some(params), Some(resident_input)) => CudaTokenBatchSubmissionInner::TopK(
            plan.sampler
                .submit_cuda_topk_batch_into(&logits, resident_input, &params)?,
        ),
        (Some(params), None) => CudaTokenBatchSubmissionInner::TopK(
            plan.sampler
                .submit_cuda_topk_batch_owned(&logits, &params)?,
        ),
    };
    Ok(Some(CudaTokenBatchSubmission { inner }))
}

/// A batch's next tokens sampled on its device, read back to the host once they are made.
#[cfg(device_decode)]
pub(crate) enum TokenBatchSubmission {
    #[cfg(feature = "cuda")]
    Cuda(CudaTokenBatchSubmission),
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanTokenBatchSubmission),
}

#[cfg(device_decode)]
impl TokenBatchSubmission {
    pub(crate) fn batch_size(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(submission) => submission.batch_size(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(submission) => submission.batch_size,
        }
    }

    /// Orders `sync`'s later work after the tokens are written (Vulkan's one stream orders them already).
    pub(crate) fn wait_on(&self, sync: &DeviceSync) -> Result<()> {
        match (self, sync) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(submission), DeviceSync::Cuda(stream)) => submission.wait_on(stream),
            #[cfg(feature = "vulkan")]
            (Self::Vulkan(_), DeviceSync::Vulkan(_)) => Ok(()),
            #[allow(unreachable_patterns)]
            _ => inference_tensor::bail!("a token batch and its decode tail on different backends"),
        }
    }

    /// Keeps the token buffer until `sync`'s work so far has read it.
    pub(crate) fn release_after(&self, sync: &DeviceSync) -> Result<()> {
        match (self, sync) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(submission), DeviceSync::Cuda(stream)) => submission.release_after(stream),
            #[cfg(feature = "vulkan")]
            (Self::Vulkan(_), DeviceSync::Vulkan(_)) => Ok(()),
            #[allow(unreachable_patterns)]
            _ => inference_tensor::bail!("a token batch and its decode tail on different backends"),
        }
    }

    /// Waits for the tokens and returns them, a row each.
    pub(crate) fn complete(self) -> Result<Vec<u32>> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(submission) => submission.complete(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(submission) => submission.pending.finish(),
        }
    }
}

/// Greedy tokens a Vulkan argmax made, read back without waiting for later work.
#[cfg(feature = "vulkan")]
pub(crate) struct VulkanTokenBatchSubmission {
    pending: inference_tensor::vulkan::PendingU32s,
    batch_size: usize,
}

// the device argmax of `logits`' rows, written into `resident_input` (a capture's token input) where given
#[cfg(feature = "vulkan")]
fn try_submit_vulkan_token_batch(
    logits: &Tensor,
    seqs: &[&mut Sequence],
    resident_input: Option<&Tensor>,
) -> Result<Option<VulkanTokenBatchSubmission>> {
    let logits = final_batched_logits(logits)?;
    if logits.dim(0)? != seqs.len() {
        return Ok(None);
    }
    let tokens = biased_rows(logits, seqs)?.argmax_keepdim(inference_tensor::D::Minus1)?;
    if let Some(resident_input) = resident_input {
        let written = tokens
            .reshape(resident_input.shape())?
            .to_dtype(resident_input.dtype())?;
        resident_input.slice_set(&written, 0, 0)?;
    }
    Ok(Some(VulkanTokenBatchSubmission {
        pending: inference_tensor::vulkan::read_u32_later(&tokens)?,
        batch_size: seqs.len(),
    }))
}

/// Samples `logits`' rows on their device, writing the tokens into `resident_input` (the next replay's token input)
/// where given; `None` where a row's sampler or the device has no device path.
#[cfg(device_decode)]
pub(crate) fn try_submit_token_batch(
    logits: &Tensor,
    seqs: &[&mut Sequence],
    resident_input: Option<&Tensor>,
    rng: &Arc<std::sync::Mutex<Isaac64Rng>>,
) -> Result<Option<TokenBatchSubmission>> {
    if !can_submit_token_batch_seqs(seqs, logits.device()) {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    if logits.device().is_cuda() {
        return Ok(
            try_submit_cuda_token_batch_inner(logits, seqs, resident_input, rng)?
                .map(TokenBatchSubmission::Cuda),
        );
    }
    #[cfg(feature = "vulkan")]
    if logits.device().is_vulkan() {
        let _ = rng;
        return Ok(try_submit_vulkan_token_batch(logits, seqs, resident_input)?
            .map(TokenBatchSubmission::Vulkan));
    }
    let _ = (resident_input, rng);
    Ok(None)
}

/// Whether `seqs`' live rows all sample on `device`: CUDA's samplers take greedy, top-k, top-p and min-p rows; Vulkan's
/// argmax takes greedy ones.
pub(crate) fn can_submit_token_batch_seqs(seqs: &[&mut Sequence], device: &Device) -> bool {
    #[cfg(device_decode)]
    {
        (device.is_cuda() || device.is_vulkan())
            && live_rows_sample_on_device(seqs, device.is_vulkan())
    }
    #[cfg(not(device_decode))]
    {
        let _ = (seqs, device);
        false
    }
}

// whether some row is live and every live row has a device plan (an argmax one where `argmax_only`)
#[cfg(device_decode)]
fn live_rows_sample_on_device(seqs: &[&mut Sequence], argmax_only: bool) -> bool {
    let mut has_live_sequence = false;
    for seq in seqs {
        if seq.is_finished_paged_attn() {
            continue;
        }
        has_live_sequence = true;
        match token_sampling_plan(seq) {
            Some(plan) if !argmax_only || plan.kind.is_argmax() => {}
            _ => return false,
        }
    }
    has_live_sequence
}

pub(crate) fn can_launch_one_token_lookahead(seqs: &[&mut Sequence], max_model_len: usize) -> bool {
    !seqs.is_empty()
        && seqs.iter().all(|seq| {
            !seq.is_finished_paged_attn()
                && one_token_stays_within_limits(
                    seq.generated_len(),
                    seq.max_generation_len(max_model_len),
                    seq.get_toks().len(),
                    max_model_len,
                )
        })
}

fn one_token_stays_within_limits(
    generated_len: usize,
    max_generation_len: usize,
    sequence_len: usize,
    max_model_len: usize,
) -> bool {
    generated_len.saturating_add(1) < max_generation_len && sequence_len < max_model_len
}

#[cfg(any(device_decode, test))]
fn validate_token_batch_cardinality(
    sequence_count: usize,
    token_count: usize,
    commit_count: usize,
) -> Result<()> {
    if token_count != sequence_count || commit_count != sequence_count {
        inference_tensor::bail!(
            "device token completion rows do not match the active batch: tokens={token_count}, commits={commit_count}, sequences={sequence_count}"
        );
    }
    Ok(())
}

#[cfg(device_decode)]
pub(crate) fn token_batch_will_finish(
    this: &dyn Pipeline,
    seqs: &[&mut Sequence],
    token_ids: &[u32],
    commit_rows: &[bool],
    disable_eos_stop: bool,
) -> Result<bool> {
    let metadata = this.get_metadata();
    token_batch_will_finish_with_metadata(
        seqs,
        token_ids,
        commit_rows,
        &metadata.eos_tok,
        metadata.max_seq_len,
        disable_eos_stop,
    )
}

#[cfg(any(device_decode, test))]
fn token_batch_will_finish_with_metadata(
    seqs: &[&mut Sequence],
    token_ids: &[u32],
    commit_rows: &[bool],
    eos_tokens: &[u32],
    max_model_len: usize,
    disable_eos_stop: bool,
) -> Result<bool> {
    validate_token_batch_cardinality(seqs.len(), token_ids.len(), commit_rows.len())?;
    Ok(seqs
        .iter()
        .zip(token_ids)
        .zip(commit_rows)
        .any(|((seq, token), commit)| {
            if !*commit {
                return false;
            }
            let eos_tokens = seq.effective_eos_tokens(eos_tokens, disable_eos_stop);
            seq.is_done(*token, eos_tokens, max_model_len).is_some()
        }))
}

#[cfg(device_decode)]
pub(crate) async fn finish_token_batch(
    this: &dyn Pipeline,
    seqs: &mut [&mut Sequence],
    token_ids: Vec<u32>,
    commit_rows: &[bool],
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
) -> Result<()> {
    validate_token_batch_cardinality(seqs.len(), token_ids.len(), commit_rows.len())?;
    let metadata = this.get_metadata();
    for ((token, commit), seq) in token_ids.into_iter().zip(commit_rows).zip(seqs.iter_mut()) {
        if !*commit {
            continue;
        }
        let next_token = Logprobs {
            token,
            logprob: 0.0,
            top_logprobs: None,
        };
        let eos_tok = seq.effective_eos_tokens(&metadata.eos_tok, disable_eos_stop);
        finish_or_add_toks_to_seq(this, prefix_cacher, seq, next_token, eos_tok, true).await?;
    }
    Ok(())
}

fn final_logits_row(logits: &Tensor) -> Result<Tensor> {
    logits.squeeze(0)?.squeeze(0)
}

fn stack_final_logits(logits: &[Tensor]) -> Result<Tensor> {
    if let [logits] = logits {
        return final_logits_row(logits)?.unsqueeze(0)?.to_dtype(DType::F32);
    }
    let rows = logits
        .iter()
        .map(final_logits_row)
        .collect::<Result<Vec<_>>>()?;
    Tensor::stack(&rows.iter().collect::<Vec<_>>(), 0)?
        .contiguous()?
        .to_dtype(DType::F32)
}

// `logits` `(rows, vocab)` with each live row's sampler's logits bias added, as the host sampler adds it: the device
// token batches' plans allow a bias on that understanding
fn biased_rows(logits: Tensor, seqs: &[&mut Sequence]) -> Result<Tensor> {
    let vocab = logits.dim(1)?;
    let device = logits.device().clone();
    let rows = seqs
        .iter()
        .map(|seq| {
            if seq.is_finished_paged_attn() {
                return Ok(None);
            }
            seq.sampler().device_logits_bias(vocab, &device)
        })
        .collect::<Result<Vec<_>>>()?;
    if rows.iter().all(Option::is_none) {
        return Ok(logits);
    }
    let zeros = Tensor::zeros((1, vocab), DType::F32, &device)?;
    let bias = Tensor::cat(
        &rows
            .iter()
            .map(|row| row.as_ref().unwrap_or(&zeros))
            .collect::<Vec<_>>(),
        0,
    )?;
    logits.add(&bias.to_dtype(logits.dtype())?)
}

fn final_batched_logits(logits: &Tensor) -> Result<Tensor> {
    let dims = logits.dims();
    if dims.len() < 2 || dims[1..dims.len() - 1].iter().any(|&dim| dim != 1) {
        inference_tensor::bail!(
            "batched causal logits must have shape [batch, ..., vocab] with singleton middle dimensions, got {dims:?}"
        );
    }
    logits
        .contiguous()?
        .reshape((dims[0], dims[dims.len() - 1]))
}

fn coalesce_batch_logits_to_cpu(logits: Vec<Tensor>) -> Result<Vec<Tensor>> {
    if logits.len() <= 1 || logits.iter().all(|logits| logits.device().is_cpu()) {
        return Ok(logits);
    }
    let batch = stack_final_logits(&logits)?.to_device(&inference_tensor::Device::Cpu)?;
    (0..logits.len())
        .map(|idx| batch.i(idx)?.unsqueeze(0)?.unsqueeze(0))
        .collect()
}

#[cfg(feature = "cuda")]
fn try_sample_batch_cuda(
    logits: &CausalLogitsBatch,
    seqs: &[&mut Sequence],
    rng: &Arc<std::sync::Mutex<Isaac64Rng>>,
) -> Result<Option<Vec<Result<Logprobs>>>> {
    let logits = match logits {
        CausalLogitsBatch::PerSequence(logits) => {
            if logits.is_empty()
                || logits.len() != seqs.len()
                || logits.iter().any(|logits| !logits.device().is_cuda())
            {
                return Ok(None);
            }
            stack_final_logits(logits)?
        }
        CausalLogitsBatch::Batched(logits) => {
            if logits.dim(0)? != seqs.len() || !logits.device().is_cuda() {
                return Ok(None);
            }
            final_batched_logits(logits)?
        }
    };

    if seqs.iter().any(|seq| {
        seq.sampler()
            .device_sampling_plan(seq.return_logprobs())
            .is_some_and(|plan| matches!(plan.kind, DeviceSamplingKind::Nucleus))
    }) {
        // Only the resident sampler draws nucleus rows; it commits tokens without logprobs, as its decode path does.
        let Some(submission) = try_submit_cuda_token_batch_inner(&logits, seqs, None, rng)? else {
            return Ok(None);
        };
        return Ok(Some(
            submission
                .complete()?
                .into_iter()
                .map(|token| {
                    Ok(Logprobs {
                        token,
                        logprob: 0.0,
                        top_logprobs: None,
                    })
                })
                .collect(),
        ));
    }

    let mut samplers_and_plans = Vec::with_capacity(seqs.len());
    let mut sampling_logprob_required = false;
    for seq in seqs {
        if !matches!(&seq.recognizer, SequenceRecognizer::None)
            || seq.tool_call_constrains_sampling()
        {
            return Ok(None);
        }
        let sampler = seq.sampler();
        let Some(plan) = sampler
            .device_sampling_plan(seq.return_logprobs())
            .filter(|plan| !matches!(plan.kind, DeviceSamplingKind::Nucleus))
        else {
            return Ok(None);
        };
        sampling_logprob_required |= seq.sampling_logprob_required();
        samplers_and_plans.push((sampler, plan));
    }

    let categorical = matches!(
        samplers_and_plans[0].1.kind,
        DeviceSamplingKind::Categorical
    );
    if samplers_and_plans
        .iter()
        .any(|(_, plan)| matches!(plan.kind, DeviceSamplingKind::Categorical) != categorical)
        || seqs.len() == 1 && !categorical
    {
        return Ok(None);
    }

    let all_argmax = samplers_and_plans
        .iter()
        .all(|(_, plan)| plan.kind.is_argmax());
    if all_argmax && !sampling_logprob_required {
        let packed = samplers_and_plans[0].0.sample_cuda_top1_batch(&logits)?;
        let sampled = std::iter::zip(packed, samplers_and_plans)
            .map(|(row, (sampler, _))| sampler.sample_cuda_top1_row(row.as_slice()))
            .collect();
        return Ok(Some(sampled));
    }

    let inverse_temperatures = samplers_and_plans
        .iter()
        .map(|(_, plan)| plan.inverse_temperature)
        .collect::<Vec<_>>();

    if categorical {
        let inverse_temperatures = Tensor::from_vec(
            inverse_temperatures,
            samplers_and_plans.len(),
            logits.device(),
        )?;
        let uniform = Uniform::new(0.0f32, 1.0f32).expect("valid unit uniform distribution");
        let uniforms = seqs
            .iter()
            .map(|seq| {
                let rng = seq.sampling_rng(rng);
                let mut rng = rng.lock().expect("could not lock rng mutex");
                uniform.sample(&mut *rng)
            })
            .collect::<Vec<_>>();
        let uniforms = Tensor::from_vec(uniforms, samplers_and_plans.len(), logits.device())?;
        let output = inference_nn::ops::cuda_categorical_logits_f32_packed_batched(
            &logits,
            &inverse_temperatures,
            &uniforms,
        )?;
        let packed = output.packed.to_vec2::<f32>()?;
        let sampled = std::iter::zip(packed, samplers_and_plans)
            .map(|(row, (sampler, _))| sampler.sample_cuda_categorical_row(&row))
            .collect();
        return Ok(Some(sampled));
    }

    let common_k = samplers_and_plans
        .iter()
        .map(|(_, plan)| match plan.kind {
            DeviceSamplingKind::Greedy => 1,
            DeviceSamplingKind::TopK { k } => k,
            DeviceSamplingKind::Categorical | DeviceSamplingKind::Nucleus => unreachable!(),
        })
        .max()
        .expect("batch is non-empty");
    if !sampling_logprob_required {
        let output = inference_nn::ops::cuda_topk_ranked_packed_batched(&logits, common_k)?;
        let packed = output.packed.to_vec2::<f32>()?;
        Ok(Some(
            std::iter::zip(std::iter::zip(packed, samplers_and_plans), seqs.iter())
                .map(|((row, (sampler, plan)), seq)| {
                    let rng = seq.sampling_rng(rng);
                    let mut rng = rng.lock().expect("could not lock rng mutex");
                    sampler.sample_cuda_ranked_topk_packed_row(&row, output.k, plan, &mut rng)
                })
                .collect(),
        ))
    } else {
        let inverse_temperatures = Tensor::from_vec(
            inverse_temperatures,
            samplers_and_plans.len(),
            logits.device(),
        )?;
        let output = inference_nn::ops::cuda_topk_logits_f32_packed_batched(
            &logits,
            common_k,
            &inverse_temperatures,
        )?;
        let packed = output.packed.to_vec2::<f32>()?;
        Ok(Some(
            std::iter::zip(std::iter::zip(packed, samplers_and_plans), seqs.iter())
                .map(|((row, (sampler, plan)), seq)| {
                    let rng = seq.sampling_rng(rng);
                    let mut rng = rng.lock().expect("could not lock rng mutex");
                    sampler.sample_cuda_topk_packed_row(&row, output.k, plan, &mut rng)
                })
                .collect(),
        ))
    }
}

#[cfg(not(feature = "cuda"))]
fn try_sample_batch_cuda(
    _logits: &CausalLogitsBatch,
    _seqs: &[&mut Sequence],
    _rng: &Arc<std::sync::Mutex<Isaac64Rng>>,
) -> Result<Option<Vec<Result<Logprobs>>>> {
    Ok(None)
}

/// Async sample optionally adding to trie.
#[allow(clippy::too_many_arguments)]
pub async fn sample_sequence(
    logits: Tensor,
    seq: &mut Sequence,
    return_logprobs: bool,
    eos_tok: Option<&[u32]>,
    llg_factory: Option<Arc<llguidance::ParserFactory>>,
    max_model_len: usize,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    use_async_pool: bool,
    sample_speculative: bool,
    multiple_sequences: bool,
) -> Result<Logprobs> {
    sample_sequence_with_first(
        logits,
        seq,
        None,
        SampleOptions {
            return_logprobs,
            eos_tok,
            llg_factory,
            max_model_len,
            rng,
            use_async_pool,
            sample_speculative,
            multiple_sequences,
        },
    )
    .await
}

/// [`sample_sequence`]'s options.
pub struct SampleOptions<'a> {
    pub return_logprobs: bool,
    pub eos_tok: Option<&'a [u32]>,
    pub llg_factory: Option<Arc<llguidance::ParserFactory>>,
    pub max_model_len: usize,
    pub rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    pub use_async_pool: bool,
    pub sample_speculative: bool,
    pub multiple_sequences: bool,
}

/// [`sample_sequence`], its first, unconstrained draw `first` where the caller already made it (from a row ranked
/// with others); the grammar check and its masked resample run as they do after the sampler's own draw.
pub async fn sample_sequence_with_first(
    logits: Tensor,
    seq: &mut Sequence,
    first: Option<Logprobs>,
    options: SampleOptions<'_>,
) -> Result<Logprobs> {
    let SampleOptions {
        return_logprobs,
        eos_tok,
        llg_factory,
        max_model_len,
        rng,
        use_async_pool,
        sample_speculative,
        multiple_sequences,
    } = options;
    activate_required_tool_call_grammar(seq, llg_factory.as_ref(), max_model_len, false);
    let rng = seq.sampling_rng(&rng);

    let logits = logits.squeeze(0)?.squeeze(0)?.to_dtype(DType::F32)?;

    let sampler = seq.sampler();
    let ctx_clone = seq.get_toks().to_vec();
    let prompt_len = seq.prompt_tokens();
    let rng_clone = rng.clone();
    let logits_clone = logits.clone();
    let first_lobprobs_response = if let Some(first) = first {
        first
    } else if use_async_pool {
        tokio_rayon::spawn(move || {
            sampler.sample(
                logits_clone,
                &ctx_clone,
                prompt_len,
                return_logprobs,
                rng_clone,
                sample_speculative,
                multiple_sequences,
            )
        })
        .await?
    } else {
        sampler.sample(
            logits_clone,
            &ctx_clone,
            prompt_len,
            return_logprobs,
            rng_clone,
            sample_speculative,
            multiple_sequences,
        )?
    };

    let stop_token_requires_tool = seq.tool_call_state.as_ref().is_some_and(|state| {
        state.is_stop_token_blocked(first_lobprobs_response.token, eos_tok, seq.stop_tokens())
    });
    if stop_token_requires_tool {
        activate_required_tool_call_grammar(seq, llg_factory.as_ref(), max_model_len, true);
    }

    let bias_if_not_allowed = match &mut seq.recognizer {
        SequenceRecognizer::Llguidance(llg) => {
            // llguidance's EOS is <|endoftext|>-style; turn enders like <|im_end|> must pass once the grammar could stop
            let grammar_can_stop =
                llg.is_stopped() || llg.is_accepting().map_err(inference_tensor::Error::msg)?;
            let is_model_eos = |token: u32| eos_tok.is_some_and(|eos| eos.contains(&token));
            if !stop_token_requires_tool
                && (grammar_can_stop && is_model_eos(first_lobprobs_response.token)
                    || !llg.is_stopped()
                        && llg
                            .validate_tokens(&[first_lobprobs_response.token])
                            .unwrap_or(0)
                            == 1)
            {
                None
            } else {
                let mask = llg
                    .compute_mask_or_eos()
                    .map_err(inference_tensor::Error::msg)?;
                if mask.is_allowed(first_lobprobs_response.token) {
                    // shouldn't really happen, except for EOS
                    None
                } else {
                    let mut acc = vec![-f32::INFINITY; logits.shape().dims1().unwrap()];
                    mask.iter_set_entries(|idx| {
                        if idx < acc.len() {
                            acc[idx] = 0.0;
                        }
                    });
                    if grammar_can_stop && !stop_token_requires_tool {
                        for token in eos_tok.unwrap_or_default() {
                            if let Some(slot) = acc.get_mut(*token as usize) {
                                *slot = 0.0;
                            }
                        }
                    }

                    Some(acc)
                }
            }
        }
        SequenceRecognizer::None => None,
    };
    let second_logprobs_response = match bias_if_not_allowed {
        Some(acc) => {
            let new_logits = (&logits + Tensor::from_slice(&acc, acc.len(), logits.device())?)?;

            let ctx_clone = seq.get_toks().to_vec();
            let rng_clone = rng.clone();
            let sampler = seq.sampler();
            if use_async_pool {
                tokio_rayon::spawn(move || {
                    sampler.sample(
                        new_logits,
                        &ctx_clone,
                        prompt_len,
                        return_logprobs,
                        rng_clone,
                        sample_speculative,
                        multiple_sequences,
                    )
                })
                .await?
            } else {
                sampler.sample(
                    new_logits,
                    &ctx_clone,
                    prompt_len,
                    return_logprobs,
                    rng_clone,
                    sample_speculative,
                    multiple_sequences,
                )?
            }
        }
        None => first_lobprobs_response,
    };

    let mut grammar_done = false;
    match seq.recognizer {
        SequenceRecognizer::Llguidance(ref mut llg) => {
            let ends_turn = eos_tok
                .is_some_and(|eos| eos.contains(&second_logprobs_response.token))
                && llg.is_accepting().map_err(inference_tensor::Error::msg)?;
            if !llg.is_stopped() && !ends_turn {
                llg.consume_token(second_logprobs_response.token)
                    .map_err(inference_tensor::Error::msg)?;
            }
            // a grammar that takes further calls never stops by itself
            grammar_done = llg.is_stopped() || ends_turn;
        }
        SequenceRecognizer::None => {}
    }

    if grammar_done
        && let Some(state) = seq.tool_call_state.as_mut()
        && state.clear_active_grammar()
    {
        seq.recognizer = SequenceRecognizer::None;
        tracing::debug!("Deactivated tool call grammar (body complete)");
    }

    Ok(second_logprobs_response)
}

#[cfg(test)]
mod tests {
    use inference_mcp::{Function, Tool};
    #[cfg(feature = "cuda")]
    use rand::RngCore;
    use rand::SeedableRng;
    use std::{collections::HashMap, sync::Arc};
    use tokio::sync::mpsc::channel;

    use super::*;
    use crate::sampler::Sampler;
    use crate::sequence::TestSequence;
    use crate::tools::{ToolCallState, ToolChoice};

    fn terminal_test_sequence(
        stop_tokens: Vec<u32>,
        max_len: Option<usize>,
        ignore_eos: bool,
    ) -> Sequence {
        let (tx, _rx) = channel(1);
        TestSequence {
            stop_tokens,
            max_len,
            ignore_eos,
            ..TestSequence::new(vec![1, 2, 3], tx)
        }
        .build()
    }

    fn sampled_test_sequence(seed: u64, top_k: i64, top_p: f64) -> Sequence {
        let (tx, _rx) = channel(1);
        let sampler = Sampler::new(
            Some(1.0),
            0,
            None,
            None,
            None,
            None,
            None,
            top_k,
            top_p,
            0.0,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        TestSequence {
            sampler,
            sampling_seed: Some(seed),
            ..TestSequence::new(vec![1, 2, 3], tx)
        }
        .build()
    }

    fn stochastic_test_sequence(seed: u64) -> Sequence {
        sampled_test_sequence(seed, -1, 1.0)
    }

    async fn sample_test_token(
        seq: &mut Sequence,
        fallback: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> u32 {
        let logits = Tensor::from_vec(
            vec![0.1f32, 0.2, 0.3, 0.4],
            (1, 1, 4),
            &inference_tensor::Device::Cpu,
        )
        .unwrap();
        sample_sequence(
            logits, seq, false, None, None, 1024, fallback, false, false, false,
        )
        .await
        .unwrap()
        .token
    }

    #[tokio::test]
    async fn seeded_sampling_is_independent_of_sequence_order() {
        let fallback = || Arc::new(std::sync::Mutex::new(Isaac64Rng::seed_from_u64(999)));
        let (mut first_a, mut first_b) =
            (stochastic_test_sequence(42), stochastic_test_sequence(43));
        let a_then_b = (
            sample_test_token(&mut first_a, fallback()).await,
            sample_test_token(&mut first_b, fallback()).await,
        );

        let (mut second_a, mut second_b) =
            (stochastic_test_sequence(42), stochastic_test_sequence(43));
        let b = sample_test_token(&mut second_b, fallback()).await;
        let a = sample_test_token(&mut second_a, fallback()).await;

        assert_eq!(a_then_b, (a, b));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn resident_batch_plan_draws_once_only_for_sampled_rows() {
        let fallback = Arc::new(std::sync::Mutex::new(Isaac64Rng::seed_from_u64(999)));
        let mut sampled = sampled_test_sequence(42, 20, 0.95);
        let mut reference = Isaac64Rng::seed_from_u64(42);
        let expected_uniform = Sampler::draw_resident_uniform(&mut reference);
        let expected_next = reference.next_u64();

        let plan = prepare_cuda_token_batch(&[&mut sampled], &fallback).unwrap();
        let params = plan.topk_params.unwrap();
        assert_eq!(params.len(), 1);
        assert_eq!(params[0].inverse_temperature, 1.0);
        assert_eq!(params[0].top_k, 20);
        assert_eq!(params[0].top_p, 0.95);
        assert_eq!(params[0].min_p, 0.0);
        assert_eq!(params[0].uniform, expected_uniform);
        assert_eq!(
            sampled.sampling_rng(&fallback).lock().unwrap().next_u64(),
            expected_next
        );

        let mut greedy = sampled_test_sequence(43, 1, 0.95);
        let plan = prepare_cuda_token_batch(&[&mut greedy], &fallback).unwrap();
        assert!(plan.topk_params.is_none());
        let mut reference = Isaac64Rng::seed_from_u64(43);
        assert_eq!(
            greedy.sampling_rng(&fallback).lock().unwrap().next_u64(),
            reference.next_u64()
        );

        let mut categorical = stochastic_test_sequence(44);
        assert!(!live_rows_sample_on_device(&[&mut categorical], false));
    }

    fn weather_tool() -> Tool {
        Tool::from(Function {
            description: Some("Get the current weather for a city.".to_string()),
            name: "get_weather".to_string(),
            ..Default::default()
        })
    }

    #[test]
    fn gemma4_tool_call_suppresses_raw_content_without_suffix() {
        let tool = weather_tool();
        let mut state = ToolCallState::new(ToolChoice::Auto, Some(&[tool]), None).unwrap();
        let raw = r#"<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}"#;

        let (content, tool_calls) = parse_text_and_tool_calls(raw, Some(&mut state)).unwrap();

        assert_eq!(content, None);
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "get_weather");
        assert_eq!(tool_calls[0].function.arguments, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn canonical_tool_call_preserves_text_before_call() {
        let tool = weather_tool();
        let mut state = ToolCallState::new(ToolChoice::Auto, Some(&[tool]), None).unwrap();
        let raw = r#"I'll check that.<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#;

        let (content, tool_calls) = parse_text_and_tool_calls(raw, Some(&mut state)).unwrap();

        assert_eq!(content, Some("I'll check that.".to_string()));
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "get_weather");
        assert_eq!(tool_calls[0].function.arguments, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn reasoning_stream_does_not_fallback_to_raw_delta() {
        let tool = weather_tool();
        let mut state = ToolCallState::new(ToolChoice::Auto, Some(&[tool]), None).unwrap();
        let raw = r#"<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}"#;

        let (content, tool_calls) =
            parse_streaming_text_and_tool_calls(None, raw, true, Some(&mut state)).unwrap();

        assert_eq!(content, None);
        assert!(tool_calls.is_empty());
    }

    #[test]
    fn non_reasoning_stream_uses_raw_delta() {
        let tool = weather_tool();
        let mut state = ToolCallState::new(ToolChoice::Auto, Some(&[tool]), None).unwrap();
        let raw = r#"<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}"#;

        let (content, tool_calls) =
            parse_streaming_text_and_tool_calls(None, raw, false, Some(&mut state)).unwrap();

        assert_eq!(content, None);
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "get_weather");
    }

    #[test]
    fn stack_final_logits_honors_view_offsets_and_order() {
        let backing = Tensor::from_vec(
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
            (3, 1, 1, 4),
            &inference_tensor::Device::Cpu,
        )
        .unwrap();
        let rows = vec![backing.i(2).unwrap(), backing.i(0).unwrap()];

        let packed = stack_final_logits(&rows).unwrap().to_vec2::<f32>().unwrap();

        assert_eq!(
            packed,
            vec![vec![8.0, 9.0, 10.0, 11.0], vec![0.0, 1.0, 2.0, 3.0]]
        );
    }

    #[test]
    fn final_batched_logits_flattens_singleton_axes() {
        let logits = Tensor::from_vec(
            vec![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            (2, 1, 1, 4),
            &inference_tensor::Device::Cpu,
        )
        .unwrap();

        let packed = final_batched_logits(&logits)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();

        assert_eq!(
            packed,
            vec![vec![0.0, 1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0, 7.0]]
        );
    }

    #[test]
    fn final_batched_logits_preserves_dtype() {
        let logits =
            Tensor::zeros((2, 1, 1, 4), DType::BF16, &inference_tensor::Device::Cpu).unwrap();

        let packed = final_batched_logits(&logits).unwrap();

        assert_eq!(packed.dtype(), DType::BF16);
    }

    #[test]
    fn lookahead_stops_before_known_length_boundaries() {
        assert!(one_token_stays_within_limits(4, 8, 12, 16));
        assert!(!one_token_stays_within_limits(7, 8, 12, 16));
        assert!(!one_token_stays_within_limits(4, 8, 16, 16));
    }

    #[test]
    fn greedy_terminal_prediction_matches_sequence_stop_rules() {
        let mut seq = terminal_test_sequence(vec![], None, false);
        let seqs = [&mut seq];
        assert!(
            token_batch_will_finish_with_metadata(&seqs, &[42], &[true], &[42], 1024, false,)
                .unwrap()
        );
        assert!(
            !token_batch_will_finish_with_metadata(&seqs, &[42], &[true], &[42], 1024, true,)
                .unwrap()
        );

        let mut seq = terminal_test_sequence(vec![9], None, false);
        let seqs = [&mut seq];
        assert!(
            token_batch_will_finish_with_metadata(&seqs, &[9], &[true], &[], 1024, false,).unwrap()
        );
        assert!(
            !token_batch_will_finish_with_metadata(&seqs, &[9], &[false], &[], 1024, false,)
                .unwrap()
        );

        let mut seq = terminal_test_sequence(vec![], Some(1), false);
        let seqs = [&mut seq];
        assert!(
            token_batch_will_finish_with_metadata(&seqs, &[7], &[true], &[], 1024, false,).unwrap()
        );
    }

    #[test]
    fn greedy_terminal_prediction_rejects_mismatched_rows() {
        let mut seq = terminal_test_sequence(vec![], None, false);
        let seqs = [&mut seq];
        assert!(
            token_batch_will_finish_with_metadata(&seqs, &[], &[true], &[], 1024, false,).is_err()
        );
        assert!(
            token_batch_will_finish_with_metadata(&seqs, &[7], &[], &[], 1024, false,).is_err()
        );
    }

    #[test]
    fn response_logprobs_carry_the_text_and_exact_bytes_of_each_token() {
        let words = [b"a".to_vec(), vec![0xc3], b"\xff<think>".to_vec()];
        let info = toktrie::TokRxInfo::new(3, 0);
        let trie = TokTrie::from(&info, &words);
        let top = |token, logprob| crate::sampler::TopLogprob { token, logprob };
        let logprobs = Logprobs {
            token: 1,
            logprob: -0.5,
            top_logprobs: Some(vec![top(1, -0.5), top(2, -1.5), top(0, f32::NEG_INFINITY)]),
        };
        let wire = response_logprob(&trie, &logprobs, trie.decode(&[logprobs.token]));
        assert_eq!(
            serde_json::to_value(&wire).unwrap(),
            serde_json::json!({
                "token": "\u{fffd}",
                "logprob": -0.5,
                "bytes": [0xc3],
                "top_logprobs": [
                    {"token": "\u{fffd}", "token_id": 1, "logprob": -0.5, "bytes": [0xc3]},
                    {"token": "<think>", "token_id": 2, "logprob": -1.5, "bytes": b"<think>"},
                    {"token": "a", "token_id": 0, "logprob": MIN_WIRE_LOGPROB, "bytes": b"a"},
                ],
            })
        );
    }
}
