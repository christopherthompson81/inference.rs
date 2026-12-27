//! Scoring a prompt: the log-probability of each of its tokens, and on request the raw logits behind them.

pub use inference_core::logits_reference::{
    Divergence, KldBase, KldBaseJob, KldBaseWriter, KldRun, KldScore, LogitsReference, base_record,
};
use inference_core::logits_reference::{
    ReferenceScorer, RowScorer, RowScorerHandle, base_records, divergence_rows, score_rows_host,
};
use inference_core::{
    InferenceRs, ModelCategory, NormalRequest, Request, RequestMessage, Response, SamplingParams,
    TeacherForcing,
};
use inference_tensor::{DType, Device, Tensor};
use serde::Serialize;
use std::sync::Arc;
use utoipa::ToSchema;

use crate::{
    api_error::{ApiError, ApiErrorKind, ModelErrorMessage},
    dispatch::send_request_with_model,
    lora_routing::DEFAULT_MODEL_ID,
    models::loaded_model,
    operations::{self, TokenizeRequest},
    types::SharedInferenceRsState,
};

const SCORING_FAILED: &str = "prompt scoring did not return logits";
// the driver's name for a failed device allocation, as an error displays it
const DEVICE_OUT_OF_MEMORY: &str = "CUDA_ERROR_OUT_OF_MEMORY";
// prompt rows scored at once: one slice of f32 logits, not the whole prompt's, on the device at a time
const SCORE_ROWS: usize = 512;

/// The prompt to score, as text (tokenized with the model's special tokens) or as token ids.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
#[serde(untagged)]
pub enum PromptInput {
    Text(String),
    Tokens(Vec<u32>),
}

/// What a scored prompt carries besides the token log-probabilities.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, inference_json::FromJson, Serialize, ToSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum LogitsOutput {
    #[default]
    Logprobs,
    /// Also every position's full logits, `tokens.len() * vocab_size` floats.
    Logits,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct PromptLogitsRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: PromptInput,
    #[serde(default)]
    pub output: LogitsOutput,
    /// Audio clips (`data:` URLs, or sources the server's fetcher resolves) for the prompt's audio placeholders, in
    /// order; a multimodal model expands each placeholder as a chat's.
    #[serde(default)]
    pub audio: Vec<String>,
    /// A reference distribution to score the logits against where they were computed; Rust callers only.
    #[serde(skip)]
    pub reference: Option<LogitsReference>,
    /// Encodes each predicting row from this one on as a KL-divergence base record (llama-perplexity's), returned in
    /// `records`, a slice at a time where the logits are computed; Rust callers only.
    #[serde(skip)]
    pub record_from: Option<usize>,
    /// Scores the rows from this one on through decode steps instead: the prompt's tokens before it prefill, then
    /// each later token is fed one a step as generation feeds its sampled ones (teacher forcing); Rust callers only.
    #[serde(skip)]
    pub decode_from: Option<usize>,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct PromptLogits {
    pub tokens: Vec<u32>,
    pub vocab_size: usize,
    /// `log p(tokens[i] | tokens[..i])`; null for the first token, which nothing predicts, and for tokens past the
    /// vocabulary (an audio placeholder the model replaces).
    pub token_logprobs: Vec<Option<f32>>,
    /// Row-major `[tokens.len(), vocab_size]`, present when the request asked for `logits`.
    #[serde(skip)]
    pub logits: Option<Vec<f32>>,
    /// Present when the request carried a reference.
    #[serde(skip)]
    pub divergence: Option<Divergence>,
    /// Present when the request asked for records: each predicting row's from the requested one on, concatenated.
    #[serde(skip)]
    pub records: Option<Vec<u8>>,
}

// What a request asks of its logits besides their log-probabilities.
#[derive(Clone, Copy)]
struct Scoring<'a> {
    output: LogitsOutput,
    reference: Option<&'a LogitsReference>,
    record_from: Option<usize>,
}

pub(crate) async fn prompt_logits(
    state: &SharedInferenceRsState,
    mut request: PromptLogitsRequest,
) -> Result<PromptLogits, ApiError> {
    let model = request
        .model
        .as_deref()
        .filter(|model| *model != DEFAULT_MODEL_ID);
    if let Some(model) = model {
        loaded_model(state, model)?;
    }
    match state.get_model_category(model) {
        Ok(ModelCategory::Text | ModelCategory::Multimodal { .. }) => {}
        Ok(_) => {
            return Err(ApiError::invalid_request(
                "prompt scoring needs a text or multimodal model",
            ));
        }
        Err(error) => return Err(ApiError::from_error(&error, ApiErrorKind::Internal)),
    }
    let tokens = match request.prompt {
        PromptInput::Tokens(tokens) => tokens,
        PromptInput::Text(text) => {
            let tokenized = TokenizeRequest {
                text,
                add_special_tokens: true,
                model: model.map(str::to_string),
            };
            operations::tokenize(state, tokenized).await?.tokens
        }
    };
    if tokens.len() < 2 {
        return Err(ApiError::invalid_request(
            "a prompt to score needs at least two tokens",
        ));
    }
    // The whole prompt runs in one forward pass, so it must fit the model's context.
    if let Ok(Some(max)) = state.max_sequence_length(model)
        && tokens.len() > max
    {
        return Err(ApiError::invalid_request(format!(
            "the prompt has {} tokens; the model accepts {max}",
            tokens.len()
        )));
    }
    if let Some(reference) = &request.reference {
        reference
            .check_finite()
            .map_err(|error| ApiError::invalid_request(error.to_string()))?;
    }
    if let Some(from) = request.decode_from {
        if request.output != LogitsOutput::Logprobs || !request.audio.is_empty() {
            return Err(ApiError::invalid_request(
                "decode scoring returns log-probabilities of a text prompt",
            ));
        }
        let scorer = ReferenceScorer::new(
            tokens.clone(),
            request.reference.take(),
            request.record_from,
        )
        .from_row(from);
        return decode_logits(state, model, tokens, scorer, from).await;
    }
    let mut audios = Vec::with_capacity(request.audio.len());
    for source in &request.audio {
        audios.push(
            crate::util::parse_audio_url(source, &crate::media_source::MediaAttachments::default())
                .await
                .map_err(|error| ApiError::invalid_request(format!("audio `{source}`: {error}")))?,
        );
    }
    // a reference scored where the head computes the logits, unless the caller wants the logits themselves
    let scorer = ((request.reference.is_some() || request.record_from.is_some())
        && request.output == LogitsOutput::Logprobs)
        .then(|| {
            Arc::new(ReferenceScorer::new(
                tokens.clone(),
                request.reference.take(),
                request.record_from,
            ))
        });
    let message = if audios.is_empty() {
        RequestMessage::CompletionTokens(tokens)
    } else {
        RequestMessage::MultimodalTokens {
            tokens,
            images: Vec::new(),
            audios,
        }
    };
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    // A raw-logits request ends after its prefill pass; one token only satisfies the generation limit's check.
    let sampling = SamplingParams {
        max_len: Some(1),
        ..SamplingParams::deterministic()
    };
    let mut normal =
        NormalRequest::new_simple(message, sampling, tx, state.next_request_id(), None, None);
    normal.return_raw_logits = true;
    normal.raw_logits_on_device = request.reference.is_some() || scorer.is_some();
    normal.row_scorer = scorer
        .clone()
        .map(|scorer| RowScorerHandle(scorer as Arc<dyn RowScorer>));
    send_request_with_model(state, Request::Normal(Box::new(normal)), model)
        .await
        .map_err(|error| ApiError::from_error(&error, ApiErrorKind::Internal))?;
    let (chunks, tokens) = match rx.recv().await {
        Some(Response::Raw {
            logits_chunks,
            tokens,
        }) => (logits_chunks, tokens),
        Some(Response::ValidationError(error)) => {
            return Err(ApiError::from_error(
                error.as_ref(),
                ApiErrorKind::InvalidRequest,
            ));
        }
        Some(Response::InternalError(error)) => {
            InferenceRs::maybe_log_error(state.clone(), error.as_ref());
            return Err(ApiError::from_error(error.as_ref(), ApiErrorKind::Internal));
        }
        Some(Response::ModelError(message, _) | Response::CompletionModelError(message, _)) => {
            let error = ApiError::model_failure(&message);
            InferenceRs::maybe_log_error(state.clone(), &ModelErrorMessage(message));
            return Err(error);
        }
        _ => {
            return Err(ApiError::new(
                ApiErrorKind::Internal,
                SCORING_FAILED,
                None,
                None,
            ));
        }
    };
    // a failure here is the model's output (non-finite logits, a row count off), which the client is told
    if let Some(rows) = scorer.as_ref().and_then(|scorer| scorer.finish()) {
        if rows.logprobs.iter().flatten().any(|lp| !lp.is_finite()) {
            let message = "the model's logits are not finite".to_string();
            InferenceRs::maybe_log_error(state.clone(), &ModelErrorMessage(message.clone()));
            return Err(ApiError::model_failure(&message));
        }
        return Ok(PromptLogits {
            tokens,
            vocab_size: rows.vocab,
            token_logprobs: std::iter::once(None).chain(rows.logprobs).collect(),
            logits: None,
            divergence: rows.divergence,
            records: rows.records,
        });
    }
    let reference = request
        .reference
        .as_ref()
        .or_else(|| scorer.as_ref().and_then(|scorer| scorer.reference()));
    let scoring = Scoring {
        output: request.output,
        reference,
        record_from: request.record_from,
    };
    scored(chunks, tokens, scoring).map_err(|error| {
        let message = error.to_string();
        InferenceRs::maybe_log_error(state.clone(), &ModelErrorMessage(message.clone()));
        ApiError::model_failure(&message)
    })
}

// `decode_from`: the rows from `from` on scored as decode steps compute them, the given tokens fed in place of sampled
async fn decode_logits(
    state: &SharedInferenceRsState,
    model: Option<&str>,
    tokens: Vec<u32>,
    scorer: ReferenceScorer,
    from: usize,
) -> Result<PromptLogits, ApiError> {
    if from == 0 || from + 1 >= tokens.len() {
        return Err(ApiError::invalid_request(format!(
            "decode scoring from row {from} of a {}-token prompt leaves no prompt or no decode step",
            tokens.len()
        )));
    }
    let scorer = Arc::new(scorer);
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let sampling = SamplingParams {
        max_len: Some(tokens.len() - from),
        ignore_eos: true,
        ..SamplingParams::deterministic()
    };
    let mut normal = NormalRequest::new_simple(
        RequestMessage::CompletionTokens(tokens[..from].to_vec()),
        sampling,
        tx,
        state.next_request_id(),
        None,
        None,
    );
    normal.teacher = Some(TeacherForcing {
        tokens: tokens[from..].to_vec(),
        scorer: RowScorerHandle(scorer.clone() as Arc<dyn RowScorer>),
    });
    send_request_with_model(state, Request::Normal(Box::new(normal)), model)
        .await
        .map_err(|error| ApiError::from_error(&error, ApiErrorKind::Internal))?;
    loop {
        match rx.recv().await {
            Some(Response::CompletionDone(_)) => break,
            Some(Response::CompletionChunk(_)) => {}
            Some(Response::ValidationError(error)) => {
                return Err(ApiError::from_error(
                    error.as_ref(),
                    ApiErrorKind::InvalidRequest,
                ));
            }
            Some(Response::InternalError(error)) => {
                InferenceRs::maybe_log_error(state.clone(), error.as_ref());
                return Err(ApiError::from_error(error.as_ref(), ApiErrorKind::Internal));
            }
            Some(Response::CompletionModelError(message, _)) => {
                InferenceRs::maybe_log_error(state.clone(), &ModelErrorMessage(message.clone()));
                return Err(ApiError::model_failure(&message));
            }
            _ => {
                return Err(ApiError::new(
                    ApiErrorKind::Internal,
                    SCORING_FAILED,
                    None,
                    None,
                ));
            }
        }
    }
    let Some(rows) = scorer.finish() else {
        return Err(ApiError::model_failure(
            "the decode steps did not score every row",
        ));
    };
    if rows.logprobs.iter().flatten().any(|lp| !lp.is_finite()) {
        let message = "the model's logits are not finite".to_string();
        InferenceRs::maybe_log_error(state.clone(), &ModelErrorMessage(message.clone()));
        return Err(ApiError::model_failure(&message));
    }
    // token_logprobs[i] scores token i, which row i - 1 predicts: none before the first decode row's
    Ok(PromptLogits {
        tokens,
        vocab_size: rows.vocab,
        token_logprobs: std::iter::repeat_n(None, from + 1)
            .chain(rows.logprobs)
            .collect(),
        logits: None,
        divergence: rows.divergence,
        records: rows.records,
    })
}

// Scores on the logits' device; a device that runs out of memory for the whole prompt's softmax (its free memory spent
// on cached experts) scores them on the host instead.
fn scored(
    chunks: Vec<Tensor>,
    tokens: Vec<u32>,
    scoring: Scoring<'_>,
) -> inference_tensor::Result<PromptLogits> {
    match scored_on(&chunks, tokens.clone(), scoring) {
        Err(error)
            if chunks.iter().any(|c| c.device().is_cuda())
                && error.to_string().contains(DEVICE_OUT_OF_MEMORY) =>
        {
            let host = chunks
                .iter()
                .map(|c| c.to_device(&Device::Cpu))
                .collect::<inference_tensor::Result<Vec<_>>>()?;
            scored_on(&host, tokens, scoring)
        }
        scored => scored,
    }
}

fn scored_on(
    chunks: &[Tensor],
    tokens: Vec<u32>,
    scoring: Scoring<'_>,
) -> inference_tensor::Result<PromptLogits> {
    let Scoring {
        output,
        reference,
        record_from,
    } = scoring;
    let Some(first) = chunks.first() else {
        inference_tensor::bail!("the model returned no logits");
    };
    let (vocab_size, device) = (first.dim(1)?, first.device().clone());
    let rows = chunks
        .iter()
        .map(|c| c.dim(0))
        .sum::<inference_tensor::Result<usize>>()?;
    if rows != tokens.len() {
        inference_tensor::bail!("{rows} rows of logits for {} prompt tokens", tokens.len());
    }
    // rows start..start + len across the chunks, in f32: a long prompt's whole matrix need not fit at once
    let slice = |start: usize, len: usize| -> inference_tensor::Result<Tensor> {
        let mut pieces = Vec::new();
        let mut offset = 0;
        for chunk in chunks {
            let n = chunk.dim(0)?;
            let (lo, hi) = (start.max(offset), (start + len).min(offset + n));
            if lo < hi {
                pieces.push(chunk.narrow(0, lo - offset, hi - lo)?);
            }
            offset += n;
        }
        Tensor::cat(&pieces, 0)?.to_dtype(DType::F32)
    };
    if device.is_cpu() {
        return scored_host(&slice, rows, vocab_size, tokens, scoring);
    }
    // a placeholder past the vocabulary is gathered as token 0, then scored as null
    let in_vocab = |token: u32| (token as usize) < vocab_size;
    let mut scores = Vec::with_capacity(rows - 1);
    // row i - 1 predicts token i, so the last row predicts nothing in the prompt
    for start in (0..rows - 1).step_by(SCORE_ROWS) {
        let len = SCORE_ROWS.min(rows - 1 - start);
        let predicting = slice(start, len)?;
        let max = predicting.max_keepdim(1)?;
        let log_sum_exp = predicting
            .broadcast_sub(&max)?
            .exp()?
            .sum_keepdim(1)?
            .log()?
            .add(&max)?;
        let targets = &tokens[start + 1..start + 1 + len];
        let gathered = targets
            .iter()
            .map(|&token| if in_vocab(token) { token } else { 0 })
            .collect::<Vec<_>>();
        let gathered = Tensor::new(gathered.as_slice(), &device)?.unsqueeze(1)?;
        let block = predicting
            .gather(&gathered, 1)?
            .sub(&log_sum_exp)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        scores.extend(
            block
                .into_iter()
                .zip(targets)
                .map(|(score, &token)| in_vocab(token).then_some(score)),
        );
    }
    if scores.iter().flatten().any(|score| !score.is_finite()) {
        inference_tensor::bail!("the model's logits are not finite");
    }
    let divergence = reference
        .map(|reference| divergence_rows(rows, vocab_size, &device, &slice, &tokens, reference))
        .transpose()?;
    let logits = match output {
        LogitsOutput::Logits => Some(slice(0, rows)?.flatten_all()?.to_vec1::<f32>()?),
        LogitsOutput::Logprobs => None,
    };
    Ok(PromptLogits {
        tokens,
        vocab_size,
        token_logprobs: std::iter::once(None).chain(scores).collect(),
        logits,
        divergence,
        records: record_from
            .map(|from| records(&slice, rows, vocab_size, from))
            .transpose()?,
    })
}

// Host logits scored a slice at a time by one fused pass a row, in parallel; tensor ops would make several full passes
// over the slice and allocate each one's result.
fn scored_host(
    slice: &dyn Fn(usize, usize) -> inference_tensor::Result<Tensor>,
    rows: usize,
    vocab_size: usize,
    tokens: Vec<u32>,
    scoring: Scoring<'_>,
) -> inference_tensor::Result<PromptLogits> {
    let Scoring {
        output,
        reference,
        record_from,
    } = scoring;
    if let Some(reference) = reference
        && (reference.first_row + reference.scales.len() >= rows
            || reference.width < vocab_size
            || reference.codes.len() != 2 * reference.scales.len() * reference.width)
    {
        inference_tensor::bail!(
            "a reference of {} rows of {} from row {} does not fit {rows} rows of {vocab_size}",
            reference.scales.len(),
            reference.width,
            reference.first_row
        );
    }
    let mut scores = Vec::with_capacity(rows - 1);
    let mut divergence = reference.map(|_| Divergence::default());
    for start in (0..rows - 1).step_by(SCORE_ROWS) {
        let len = SCORE_ROWS.min(rows - 1 - start);
        let logits = slice(start, len)?.flatten_all()?.to_vec1::<f32>()?;
        for row in score_rows_host(&logits, start, vocab_size, &tokens, reference) {
            scores.push(row.logprob);
            if let (Some(out), Some((kld, same, reference_logprob))) =
                (divergence.as_mut(), row.divergence)
            {
                out.kld.push(kld);
                out.same_top.push(same);
                out.reference_logprobs.push(reference_logprob);
            }
        }
    }
    if scores.iter().flatten().any(|score| !score.is_finite()) {
        inference_tensor::bail!("the model's logits are not finite");
    }
    let logits = match output {
        LogitsOutput::Logits => Some(slice(0, rows)?.flatten_all()?.to_vec1::<f32>()?),
        LogitsOutput::Logprobs => None,
    };
    Ok(PromptLogits {
        tokens,
        vocab_size,
        token_logprobs: std::iter::once(None).chain(scores).collect(),
        logits,
        divergence,
        records: record_from
            .map(|from| records(&slice, rows, vocab_size, from))
            .transpose()?,
    })
}

// Each predicting row's base record from `from` on, a slice of host logits at a time.
fn records(
    slice: &dyn Fn(usize, usize) -> inference_tensor::Result<Tensor>,
    rows: usize,
    vocab_size: usize,
    from: usize,
) -> inference_tensor::Result<Vec<u8>> {
    let mut out = Vec::new();
    for start in (from..rows - 1).step_by(SCORE_ROWS) {
        let len = SCORE_ROWS.min(rows - 1 - start);
        let logits = slice(start, len)?.flatten_all()?.to_vec1::<f32>()?;
        out.extend(base_records(&logits, vocab_size)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOGPROBS: Scoring<'static> = Scoring {
        output: LogitsOutput::Logprobs,
        reference: None,
        record_from: None,
    };

    #[test]
    fn a_token_outside_the_vocabulary_scores_null() -> inference_tensor::Result<()> {
        let logits = Tensor::new(
            &[[0.0_f32, 2.0], [5.0, 0.0], [1.0, 0.0]],
            &inference_tensor::Device::Cpu,
        )?;
        let scored = scored(vec![logits], vec![0, 7, 1], LOGPROBS)?;
        assert_eq!(scored.token_logprobs[1], None);
        let expected = -(1.0_f32 + 5.0_f32.exp()).ln();
        assert!((scored.token_logprobs[2].unwrap() - expected).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn each_token_is_scored_by_the_row_before_it() -> inference_tensor::Result<()> {
        // Two positions over a vocabulary of two; row 0 predicts token 1, which is the second prompt token.
        let logits = Tensor::new(
            &[[0.0_f32, 2.0], [5.0, 0.0]],
            &inference_tensor::Device::Cpu,
        )?;
        let scored = scored(
            vec![logits],
            vec![0, 1],
            Scoring {
                output: LogitsOutput::Logits,
                ..LOGPROBS
            },
        )?;
        assert_eq!(scored.token_logprobs[0], None);
        let expected = 2.0 - (1.0_f32 + 2.0_f32.exp()).ln();
        assert!((scored.token_logprobs[1].unwrap() - expected).abs() < 1e-6);
        assert_eq!(scored.logits.map(|logits| logits.len()), Some(4));
        Ok(())
    }

    #[test]
    fn a_reference_row_scores_its_divergence_and_top_token() -> inference_tensor::Result<()> {
        let device = inference_tensor::Device::Cpu;
        let logits = Tensor::new(
            &[[0.0_f32, 2.0], [5.0, 0.0], [3.0, 3.0], [0.0, 0.0]],
            &device,
        )?;
        // rows 1 and 2 against reference log-probs [-1, 0] (codes 0 and 1) and [-0.5, -0.5] (a tie, codes 1 and 1)
        let reference = LogitsReference {
            first_row: 1,
            width: 2,
            scales: vec![1.0, 0.0],
            floors: vec![-1.0, -0.5],
            codes: vec![0, 0, 1, 0, 1, 0, 1, 0],
        };
        let scored = scored(
            vec![logits],
            vec![0, 1, 0, 1],
            Scoring {
                reference: Some(&reference),
                ..LOGPROBS
            },
        )?;
        let divergence = scored.divergence.expect("a reference was given");
        let ours = [
            -(1.0_f32 + (-5.0_f32).exp()).ln(),
            -5.0 - (1.0 + (-5.0_f32).exp()).ln(),
        ];
        let expected = (-1.0_f32).exp() * (-1.0 - ours[0]) + (0.0 - ours[1]);
        assert!((divergence.kld[0] - expected).abs() < 1e-5);
        let tie = 2.0 * (-0.5_f32).exp() * (-0.5 + 2.0_f32.ln());
        assert!((divergence.kld[1] - tie).abs() < 1e-5);
        assert_eq!(divergence.same_top, [false, true]);
        assert_eq!(divergence.reference_logprobs, [-1.0, -0.5]);
        Ok(())
    }
}
