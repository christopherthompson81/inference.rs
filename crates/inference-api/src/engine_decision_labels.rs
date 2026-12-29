//! Decisions on a chat model with a GGUF decision profile, as engine passes: the prompts its format renders, scored
//! by label logits, a pointer head, marker logits or the joint head.

use std::sync::{Arc, Mutex};

use futures::future::join_all;
use indexmap::IndexMap;
use inference_core::decision::{DecisionMedia, DecisionPrompt, LabelDecision};
use inference_core::logits_reference::{RowScorer, RowScorerHandle};
use inference_core::{
    CustomLogitsProcessor, InferenceRs, JointDecisionRequest, NormalRequest, Request,
    RequestMessage, Response, SamplingParams,
};
use inference_models_decision::{
    ValueQuestion,
    labels::{self, LabelQuestion, Prompt, Reading},
};
use inference_tensor::{DType, Tensor};
use serde_json::{Value, json};

use crate::media_source::MediaAttachments;
use crate::{
    api_error::{ApiError, ApiErrorKind, ModelErrorMessage},
    dispatch::send_request_with_model,
    engine_decision::invalid,
    engine_embeddings::{EmbeddingError, fetch},
    openai::{DecisionAnswer, DecisionRequest},
    operations::{self, DetokenizeRequest, TokenizeRequest},
    types::SharedInferenceRsState,
};

const SCORING_FAILED: &str = "the decision pass returned no label logits";
const MAX_MEDIA: usize = 8;
const DATA_URL: &str = "data:";
const DATA_AUDIO: &str = "data:audio/";
const DEFAULT_AUDIO_FORMAT: &str = "wav";
// MiniCPM-OCR's `infer_vllm.py` pads a longer image to this ratio, short of the 200 its image processor refuses
const MAX_ASPECT_RATIO: f64 = 199.0;
const PAD_ROUND_UP: f64 = 0.999_999;
// rows scored at once in f32, which bounds the copy
const POINTER_ROWS: usize = 4096;
const POINTER_FAILED: &str = "the decision pass returned no hidden states";

/// The logits of the labels at the prompt's last position, kept as the engine samples its one token.
struct LabelCapture {
    groups: Vec<Vec<u32>>,
    scores: Arc<Mutex<Option<Vec<f32>>>>,
}

impl CustomLogitsProcessor for LabelCapture {
    fn apply(&self, logits: &Tensor, _context: &[u32]) -> inference_tensor::Result<Tensor> {
        let scores = labels::label_scores(&logits.to_vec1::<f32>()?, &self.groups);
        *self
            .scores
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(scores);
        Ok(logits.clone())
    }
}

/// The logits of the prompt's `last` rows at a few tokens, taken where the head computes them.
struct LabelRows {
    tokens: Vec<u32>,
    last: usize,
    rows: Mutex<Vec<Vec<f32>>>,
}

impl RowScorer for LabelRows {
    fn score(&self, logits: &Tensor) -> inference_tensor::Result<()> {
        let tokens = Tensor::new(self.tokens.as_slice(), logits.device())?;
        // the head hands its rows over in slices: a row this far from a slice's end is as far from the prompt's
        let n = logits.dim(0)?;
        let kept = n.min(self.last);
        let rows = logits
            .narrow(0, n - kept, kept)?
            .index_select(&tokens, 1)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        self.rows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend(rows);
        Ok(())
    }
}

/// Scores every row of a prompt against a few slots near its end, on their hidden states: the dot product over the
/// square root of the width.
struct PointerRows {
    // how far each slot is from the prompt's last row
    from_end: Vec<usize>,
    scores: Mutex<Vec<Vec<f32>>>,
}

impl RowScorer for PointerRows {
    fn reads_hidden(&self) -> bool {
        true
    }

    fn score(&self, hidden: &Tensor) -> inference_tensor::Result<()> {
        let (rows, width) = hidden.dims2()?;
        let slots = self
            .from_end
            .iter()
            .map(|back| match rows.checked_sub(back + 1) {
                Some(row) => hidden.narrow(0, row, 1),
                None => inference_tensor::bail!("{rows} rows do not reach a slot"),
            });
        let slots = slots.collect::<inference_tensor::Result<Vec<_>>>()?;
        let slots = Tensor::cat(&slots, 0)?.to_dtype(DType::F32)?.t()?;
        let mut scores = vec![Vec::with_capacity(rows); self.from_end.len()];
        for first in (0..rows).step_by(POINTER_ROWS) {
            let keys = hidden.narrow(0, first, POINTER_ROWS.min(rows - first))?;
            let part = keys.to_dtype(DType::F32)?.matmul(&slots)?;
            for row in part.to_vec2::<f32>()? {
                for (slot, z) in scores.iter_mut().zip(row) {
                    slot.push(z / (width as f32).sqrt());
                }
            }
        }
        *self
            .scores
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = scores;
        Ok(())
    }
}

/// What a question's pass gives.
enum Pass {
    Scores(Vec<f32>),
    Answer(DecisionAnswer),
}

/// The state as h2o-lightning reads it, once per request: compact JSON, cut to its token budget, quoted.
async fn h2o_state(
    state: &SharedInferenceRsState,
    model: Option<&str>,
    profile: &LabelDecision,
    value: &Value,
) -> Result<Value, EmbeddingError> {
    let mut text = labels::h2o_state_text(value);
    // a byte-level BPE never has more tokens than bytes
    if text.len() > labels::H2O_MAX_STATE_TOKENS {
        let tokens = tokenize(state, model, text.clone()).await?;
        if tokens.len() > labels::H2O_MAX_STATE_TOKENS {
            let half = labels::H2O_MAX_STATE_TOKENS / 2;
            let piece = |tokens: &[u32]| {
                operations::detokenize(
                    state,
                    DetokenizeRequest {
                        tokens: tokens.to_vec(),
                        skip_special_tokens: false,
                        model: model.map(str::to_string),
                    },
                )
            };
            let head = piece(&tokens[..half]).await;
            let tail = piece(&tokens[tokens.len() - half..]).await;
            let failed = |e: ApiError| EmbeddingError::Internal(e.into());
            text = labels::h2o_cut(&head.map_err(failed)?.text, &tail.map_err(failed)?.text);
        }
    }
    Ok(json!(labels::h2o_quote(profile, &text)))
}

/// d1-omni's prompt for one question: the format's pieces tokenized one by one, then cut to their budgets.
async fn d1omni_prompt(
    state: &SharedInferenceRsState,
    profile: &LabelDecision,
    request_state: &Value,
    question: &LabelQuestion,
    media: Option<&Arc<DecisionMedia>>,
    model: Option<&str>,
) -> Result<DecisionPrompt, EmbeddingError> {
    let n_media = media.map_or(0, |media| media.images.len() + media.audios.len());
    let is_audio = media.is_some_and(|media| !media.audios.is_empty());
    let (pieces, max_tokens) =
        labels::d1omni_pieces(profile, request_state, question, n_media, is_audio)?;
    let mut tokenized = Vec::with_capacity(pieces.len());
    for (text, role) in pieces {
        tokenized.push((tokenize(state, model, text).await?, role));
    }
    let (ids, markers) =
        labels::d1omni_ids(profile, tokenized, max_tokens, question.options.len())?;
    Ok(DecisionPrompt {
        media: media.cloned(),
        ids,
        markers,
        kind: question.kind,
    })
}

/// d1-omni's marker logits for one question, from the model's decision pass over its prompt.
async fn score_markers(
    state: &SharedInferenceRsState,
    profile: &LabelDecision,
    request_state: &Value,
    question: &LabelQuestion,
    media: Option<&Arc<DecisionMedia>>,
    model: Option<&str>,
) -> Result<(Vec<f32>, usize), EmbeddingError> {
    let prompt = d1omni_prompt(state, profile, request_state, question, media, model).await?;
    let result = fetch(
        state.clone(),
        RequestMessage::DecisionTokens { prompt },
        model,
        false,
    )
    .await
    .map_err(EmbeddingError::Internal)?;
    let logits = result
        .embedding
        .get(..question.options.len())
        .ok_or_else(|| EmbeddingError::Internal(anyhow::anyhow!(SCORING_FAILED)))?
        .to_vec();
    // the media rows are the model's, ahead of the prompt it was sent
    let media_rows = media.map_or(0, |media| media.rows());
    Ok((logits, result.prompt_tokens + media_rows))
}

/// clef: the questions decided together, one prompt and one pass, then the joint head over the prompt's hidden states.
async fn decide_joint(
    state: &SharedInferenceRsState,
    profile: &LabelDecision,
    prompt: &Prompt<'_>,
    questions: &[LabelQuestion],
    media: &Media,
    model: Option<&str>,
) -> Result<(Vec<Vec<f32>>, usize), EmbeddingError> {
    // the model was trained with the pieces tokenized one by one
    let mut pieces = Vec::new();
    for (text, role) in labels::joint_pieces(profile, prompt.state, questions, &prompt.images)? {
        pieces.push((tokenize(state, model, text).await?, role));
    }
    let layout = labels::joint_layout(pieces, questions)?;
    let message = match media.is_empty() {
        true => RequestMessage::CompletionTokens(layout.tokens.clone()),
        false => RequestMessage::MultimodalTokens {
            tokens: layout.tokens.clone(),
            images: media.images.clone(),
            audios: media.audios.clone(),
        },
    };
    let Response::Raw {
        logits_chunks,
        tokens,
    } = run(state, model, message, |request| {
        request.return_raw_logits = true;
    })
    .await?
    else {
        return Err(EmbeddingError::Internal(anyhow::anyhow!(POINTER_FAILED)));
    };
    let layout = labels::shift_layout(layout, tokens)?;
    let n_tokens = layout.tokens.len();
    let hidden = Tensor::cat(&logits_chunks, 0).map_err(|e| EmbeddingError::Internal(e.into()))?;
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let request = Request::JointDecision(JointDecisionRequest {
        hidden,
        layout,
        response: tx,
    });
    send_request_with_model(state, request, model)
        .await
        .map_err(|e| EmbeddingError::Internal(e.into()))?;
    let scores = rx
        .recv()
        .await
        .ok_or_else(|| EmbeddingError::Internal(anyhow::anyhow!(POINTER_FAILED)))?
        .map_err(EmbeddingError::Internal)?;
    Ok((labels::split_scores(&scores, questions), n_tokens))
}

async fn tokenize(
    state: &SharedInferenceRsState,
    model: Option<&str>,
    prompt: String,
) -> Result<Vec<u32>, EmbeddingError> {
    Ok(operations::tokenize(
        state,
        TokenizeRequest {
            text: prompt,
            add_special_tokens: false,
            model: model.map(str::to_string),
        },
    )
    .await
    .map_err(|e| EmbeddingError::Validation(e.into()))?
    .tokens)
}

/// A one-token pass over the prompt, set up by `configure`; its final response, or the error it carried.
async fn run(
    state: &SharedInferenceRsState,
    model: Option<&str>,
    message: RequestMessage,
    configure: impl FnOnce(&mut NormalRequest),
) -> Result<Response, EmbeddingError> {
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let mut request = NormalRequest::new_simple(
        message,
        SamplingParams {
            max_len: Some(1),
            ..SamplingParams::deterministic()
        },
        tx,
        state.next_request_id(),
        None,
        None,
    );
    configure(&mut request);
    send_request_with_model(state, Request::Normal(Box::new(request)), model)
        .await
        .map_err(|e| EmbeddingError::Internal(e.into()))?;
    let failed = |error: ApiError| EmbeddingError::Internal(error.into());
    match rx.recv().await {
        Some(Response::ValidationError(error)) => Err(EmbeddingError::Validation(anyhow::anyhow!(
            error.to_string()
        ))),
        Some(Response::InternalError(error)) => {
            InferenceRs::maybe_log_error(state.clone(), error.as_ref());
            Err(failed(ApiError::from_error(
                error.as_ref(),
                ApiErrorKind::Internal,
            )))
        }
        Some(Response::ModelError(message, _) | Response::CompletionModelError(message, _)) => {
            Err(failed(ApiError::from_error(
                &ModelErrorMessage(message),
                ApiErrorKind::Internal,
            )))
        }
        Some(response) => Ok(response),
        None => Err(EmbeddingError::Internal(anyhow::anyhow!(SCORING_FAILED))),
    }
}

/// One prompt's label logits, from a one-token pass whose sampler reads them.
async fn score(
    state: &SharedInferenceRsState,
    model: Option<&str>,
    tokens: Vec<u32>,
    groups: Vec<Vec<u32>>,
    media: &Media,
) -> Result<(Vec<f32>, usize), EmbeddingError> {
    let scores = Arc::new(Mutex::new(None));
    let capture = LabelCapture {
        groups,
        scores: scores.clone(),
    };
    let message = match media.is_empty() {
        true => RequestMessage::CompletionTokens(tokens),
        false => RequestMessage::MultimodalTokens {
            tokens,
            images: media.images.clone(),
            audios: media.audios.clone(),
        },
    };
    let n_tokens = match run(state, model, message, |request| {
        request.logits_processors = Some(vec![Arc::new(capture)]);
    })
    .await?
    {
        // the prompt as the model read it, with each image's tokens in place of its placeholder
        Response::CompletionDone(done) => done.usage.prompt_tokens,
        Response::Done(done) => done.usage.prompt_tokens,
        _ => return Err(EmbeddingError::Internal(anyhow::anyhow!(SCORING_FAILED))),
    };
    let scores = scores
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take()
        .ok_or_else(|| EmbeddingError::Internal(anyhow::anyhow!(SCORING_FAILED)))?;
    Ok((scores, n_tokens))
}

/// The tokens of an answer that stands open, and how far from the last of them each of its slots is.
async fn answer_lines(
    state: &SharedInferenceRsState,
    model: Option<&str>,
    labels::TypedPrompt {
        answer, ends, more, ..
    }: &labels::TypedPrompt,
) -> Result<(Vec<u32>, Vec<usize>), EmbeddingError> {
    // the answer opens with a control token, so it tokenizes apart from the text as it does after it
    let mut lines = tokenize(state, model, answer.clone()).await?;
    if *more {
        // the last colon is the token it is before another line, which may hold the line break
        let broken = tokenize(state, model, format!("{answer}\n")).await?;
        if labels::line_end(&broken, &lines)? == 0 {
            lines = broken;
        }
    }
    let mut from_end = Vec::with_capacity(ends.len());
    for line in join_all(ends.iter().map(|&end| {
        let line = answer[..end].to_string();
        tokenize(state, model, line)
    }))
    .await
    {
        from_end.push(labels::line_end(&lines, &line?)?);
    }
    Ok((lines, from_end))
}

/// A pass over the prompt whose rows `scorer` takes; the rows it was not handed, and the prompt as the model read it.
async fn score_rows(
    state: &SharedInferenceRsState,
    model: Option<&str>,
    tokens: Vec<u32>,
    media: &Media,
    scorer: Arc<dyn RowScorer>,
) -> Result<(Vec<Tensor>, Vec<u32>), EmbeddingError> {
    let message = match media.is_empty() {
        true => RequestMessage::CompletionTokens(tokens),
        false => RequestMessage::MultimodalTokens {
            tokens,
            images: media.images.clone(),
            audios: media.audios.clone(),
        },
    };
    let response = run(state, model, message, |request| {
        request.return_raw_logits = true;
        request.raw_logits_on_device = true;
        request.row_scorer = Some(RowScorerHandle(scorer));
    });
    match response.await? {
        Response::Raw {
            logits_chunks,
            tokens,
        } => Ok((logits_chunks, tokens)),
        _ => Err(EmbeddingError::Internal(anyhow::anyhow!(SCORING_FAILED))),
    }
}

/// The scores of each slot of an answer, read where its line ends: yes and no for an option of a `multiple` choice and for
/// the presence of a box, a score per value for its edges.
async fn score_slots(
    state: &SharedInferenceRsState,
    profile: &LabelDecision,
    prompt: &Prompt<'_>,
    question: &LabelQuestion,
    media: &Media,
    model: Option<&str>,
) -> Result<(Vec<f32>, usize), EmbeddingError> {
    let failed = || EmbeddingError::Internal(anyhow::anyhow!(SCORING_FAILED));
    let asked = labels::render_typed(profile, prompt, question)?;
    let (lines, from_end) = answer_lines(state, model, &asked).await?;
    let mut tokens = tokenize(state, model, asked.text).await?;
    tokens.extend(lines);

    // slots of one kind share their columns of the scored rows
    let mut kinds: Vec<&[Vec<u32>]> = Vec::new();
    for slot in 0..from_end.len() {
        let groups = question.slot_groups(slot);
        if !kinds.contains(&groups) {
            kinds.push(groups);
        }
    }
    let scorer = Arc::new(LabelRows {
        tokens: kinds.concat().concat(),
        last: from_end.iter().max().map_or(0, |back| back + 1),
        rows: Mutex::default(),
    });
    let (logits_chunks, tokens) = score_rows(state, model, tokens, media, scorer.clone()).await?;
    let taken = |scorer: &LabelRows| {
        std::mem::take(
            &mut *scorer
                .rows
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    };
    let mut rows = taken(&scorer);
    if rows.is_empty() {
        // a head that does not hand its rows over returns them
        for chunk in &logits_chunks {
            scorer
                .score(chunk)
                .map_err(|e| EmbeddingError::Internal(e.into()))?;
        }
        rows = taken(&scorer);
    }
    let mut scores = Vec::new();
    for (slot, back) in from_end.into_iter().enumerate() {
        let row = rows.iter().rev().nth(back).ok_or_else(failed)?;
        let groups = question.slot_groups(slot);
        let before = kinds.iter().take_while(|kind| **kind != groups);
        let skipped = before.copied().flatten().map(Vec::len).sum::<usize>();
        let mut rest = &row[skipped..];
        for group in groups {
            let (own, tail) = rest.split_at(group.len());
            scores.push(own.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            rest = tail;
        }
    }
    Ok((scores, tokens.len()))
}

/// The answer of a question for a value of the state, which its two slots point at the ends of.
async fn read_value(
    state: &SharedInferenceRsState,
    profile: &LabelDecision,
    prompt: &Prompt<'_>,
    question: &LabelQuestion,
    value: &ValueQuestion,
    media: &Media,
    model: Option<&str>,
) -> Result<(DecisionAnswer, usize), EmbeddingError> {
    let failed = || EmbeddingError::Internal(anyhow::anyhow!(POINTER_FAILED));
    let asked = labels::render_typed(profile, prompt, question)?;
    let (lines, from_end) = answer_lines(state, model, &asked).await?;
    let text = TokenizeRequest {
        text: asked.text,
        add_special_tokens: false,
        model: model.map(str::to_string),
    };
    let text = operations::tokenize_as(state, text, true)
        .await
        .map_err(|e| EmbeddingError::Validation(e.into()))?;
    let state_text = asked.state.as_ref();
    let places = state_text.map_or(Vec::new(), |state| state.places(&text.offsets));
    let mut tokens = text.tokens;
    tokens.extend(lines);
    let asked_tokens = tokens.len();
    let scorer = Arc::new(PointerRows {
        from_end,
        scores: Mutex::default(),
    });
    let (_, tokens) = score_rows(state, model, tokens, media, scorer.clone()).await?;
    let scores = std::mem::take(
        &mut *scorer
            .scores
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
    // media take rows of their own, all before the state's
    let media_rows = tokens.len().checked_sub(asked_tokens).ok_or_else(failed)?;
    let pointed = |scores: &Vec<f32>| {
        let rows = places.iter().map(|place| place.row + media_rows);
        let scores = std::iter::once(0).chain(rows).map(|row| scores.get(row));
        scores
            .map(|z| z.copied().map(f64::from))
            .collect::<Option<Vec<_>>>()
    };
    let scores = scores.iter().map(pointed).collect::<Option<Vec<_>>>();
    let scores = scores
        .and_then(|scores| scores.try_into().ok())
        .ok_or_else(failed)?;
    let answer = value.answer(profile, state_text, &places, &scores);
    Ok((answer, tokens.len()))
}

/// The score of each value a number can take, at the prompt's end.
async fn score_estimate(
    state: &SharedInferenceRsState,
    profile: &LabelDecision,
    prompt: &Prompt<'_>,
    question: &LabelQuestion,
    media: &Media,
    model: Option<&str>,
) -> Result<(Vec<f32>, usize), EmbeddingError> {
    let asked = labels::render_typed(profile, prompt, question)?;
    let tokens = tokenize(state, model, asked.text + &asked.answer).await?;
    score(state, model, tokens, question.label_groups.clone(), media).await
}

/// The scores of a prompt's classes, the model's output row at its last token.
async fn score_classes(
    state: &SharedInferenceRsState,
    model: Option<&str>,
    prompt: String,
    groups: &[Vec<u32>],
    media: &Media,
) -> Result<(Vec<f32>, usize), EmbeddingError> {
    let message = RequestMessage::MultimodalTokens {
        tokens: tokenize(state, model, prompt).await?,
        images: media.images.clone(),
        audios: media.audios.clone(),
    };
    let Response::Raw {
        logits_chunks,
        tokens,
    } = run(state, model, message, |request| {
        request.return_raw_logits = true;
    })
    .await?
    else {
        return Err(EmbeddingError::Internal(anyhow::anyhow!(SCORING_FAILED)));
    };
    let row = logits_chunks
        .last()
        .ok_or_else(|| EmbeddingError::Internal(anyhow::anyhow!(SCORING_FAILED)))
        .and_then(|rows| last_row(rows).map_err(|e| EmbeddingError::Internal(e.into())))?;
    Ok((labels::label_scores(&row, groups), tokens.len()))
}

fn last_row(rows: &Tensor) -> inference_tensor::Result<Vec<f32>> {
    let (n, _) = rows.dims2()?;
    rows.get(n.saturating_sub(1))?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()
}

/// An image too long and thin for the image processor, centered on white at the longest ratio it reads.
fn pad_long_image(image: image::DynamicImage) -> image::DynamicImage {
    let (width, height) = (image.width(), image.height());
    let (longest, shortest) = (width.max(height), width.min(height).max(1));
    if f64::from(longest) / f64::from(shortest) <= MAX_ASPECT_RATIO {
        return image;
    }
    let side = shortest.max((f64::from(longest) / MAX_ASPECT_RATIO + PAD_ROUND_UP) as u32);
    let (new_width, new_height) = match width >= height {
        true => (width, side),
        false => (side, height),
    };
    let mut canvas = image::RgbImage::from_pixel(new_width, new_height, image::Rgb([u8::MAX; 3]));
    image::imageops::replace(
        &mut canvas,
        &image.to_rgb8(),
        i64::from((new_width - width) / 2),
        i64::from((new_height - height) / 2),
    );
    canvas.into()
}

/// Nemotron 3.5 Decision's label logits for one question, from a prompt whose pieces are tokenized one by one.
async fn score_mask(
    state: &SharedInferenceRsState,
    profile: &LabelDecision,
    request_state: &Value,
    question: &LabelQuestion,
    model: Option<&str>,
) -> Result<(Vec<f32>, usize), EmbeddingError> {
    let mut pieces = Vec::new();
    for text in labels::nemotron_pieces(profile, request_state, question)? {
        pieces.push(tokenize(state, model, text).await?);
    }
    let tokens = labels::nemotron_ids(profile, pieces)?;
    let groups = question.label_groups.clone();
    score(state, model, tokens, groups, &Media::default()).await
}

/// One prompt's pointer scores: the last token's query against each option end token's key, over the decision head's
/// `[q | k]` rows, scaled by the key width's square root.
async fn score_pointer(
    state: &SharedInferenceRsState,
    model: Option<&str>,
    prompt: String,
    option_end: u32,
    n_options: usize,
) -> Result<(Vec<f32>, usize), EmbeddingError> {
    let tokens = tokenize(state, model, prompt).await?;
    let markers = labels::pointer_markers(&tokens, option_end, n_options)?;
    let n_tokens = tokens.len();
    let Response::Raw { logits_chunks, .. } = run(
        state,
        model,
        RequestMessage::CompletionTokens(tokens),
        |request| {
            request.return_raw_logits = true;
        },
    )
    .await?
    else {
        return Err(EmbeddingError::Internal(anyhow::anyhow!(POINTER_FAILED)));
    };
    let rows = (|| {
        let rows = Tensor::cat(&logits_chunks, 0)?.to_dtype(DType::F32)?;
        let (n, width) = rows.dims2()?;
        if n != n_tokens || width % 2 != 0 {
            inference_tensor::bail!("{n} rows of width {width} for {n_tokens} prompt tokens");
        }
        Ok((rows.to_vec2::<f32>()?, width / 2))
    })();
    let (rows, half) =
        rows.map_err(|e: inference_tensor::Error| EmbeddingError::Internal(e.into()))?;
    Ok((labels::pointer_scores(&rows, half, &markers), n_tokens))
}

/// A request's images and audio clips, decoded.
#[derive(Default)]
struct Media {
    // how the request mixes them, which the prompt keeps
    order: Vec<labels::MediaKind>,
    images: Vec<image::DynamicImage>,
    audios: Vec<inference_core::AudioInput>,
}

impl Media {
    fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    fn len(&self) -> usize {
        self.order.len()
    }
}

/// One data URL as an image, or an audio clip when it says so.
async fn load_media(
    url: &Value,
    media: &mut Media,
    attachments: &MediaAttachments,
) -> Result<(), EmbeddingError> {
    let fail = |message: String| invalid(message, "files".into());
    let Some(url) = url.as_str().filter(|url| url.starts_with(DATA_URL)) else {
        return Err(fail(
            "media must be data URLs (data:image/...;base64,... or data:audio/...;base64,...)"
                .into(),
        ));
    };
    if media.len() >= MAX_MEDIA {
        return Err(fail(format!(
            "too many media files, the maximum is {MAX_MEDIA}"
        )));
    }
    if url.starts_with(DATA_AUDIO) {
        let audio = crate::util::parse_audio_url(url, attachments)
            .await
            .map_err(|e| fail(e.to_string()))?;
        media.audios.push(audio);
        media.order.push(labels::MediaKind::Audio);
    } else {
        let image = crate::util::parse_image_url(url, attachments)
            .await
            .map_err(|e| fail(e.to_string()))?;
        media.images.push(image);
        media.order.push(labels::MediaKind::Image);
    }
    Ok(())
}

/// The request's media: `files` and `images`, then the image and audio parts of a chat-message state, which leave
/// the state (llama.cpp's `parse_state`).
async fn collect_media(
    request: &DecisionRequest,
    attachments: &MediaAttachments,
) -> Result<(Value, Media), EmbeddingError> {
    let mut media = Media::default();
    for url in request.files.iter().chain(&request.images) {
        load_media(&json!(url), &mut media, attachments).await?;
    }
    let wrapped = request.state.get("messages").is_some_and(Value::is_array);
    let messages = match wrapped {
        true => &request.state["messages"],
        false => &request.state,
    };
    let Value::Array(messages) = messages else {
        return Ok((request.state.clone(), media));
    };
    let mut kept = Vec::with_capacity(messages.len());
    for message in messages {
        let Some(Value::Array(parts)) = message.get("content") else {
            kept.push(message.clone());
            continue;
        };
        let mut content = Vec::with_capacity(parts.len());
        for part in parts {
            match part.get("type").and_then(Value::as_str) {
                Some("image_url") if part.get("image_url").is_some() => {
                    let image_url = &part["image_url"];
                    load_media(
                        image_url.get("url").unwrap_or(image_url),
                        &mut media,
                        attachments,
                    )
                    .await?;
                }
                Some("input_audio") if part.get("input_audio").is_some() => {
                    let audio = &part["input_audio"];
                    let format = audio
                        .get("format")
                        .and_then(Value::as_str)
                        .unwrap_or(DEFAULT_AUDIO_FORMAT);
                    let Some(data) = audio.get("data").and_then(Value::as_str) else {
                        return Err(invalid("audio must be base64 data", "state".into()));
                    };
                    load_media(
                        &json!(format!("{DATA_AUDIO}{format};base64,{data}")),
                        &mut media,
                        attachments,
                    )
                    .await?;
                }
                _ => content.push(part.clone()),
            }
        }
        let mut message = message.clone();
        message["content"] = Value::Array(content);
        kept.push(message);
    }
    let state = match wrapped {
        true => {
            let mut state = request.state.clone();
            state["messages"] = Value::Array(kept);
            state
        }
        false => Value::Array(kept),
    };
    Ok((state, media))
}

/// The answers of questions that ran one prompt each, with the prompt tokens read.
fn answer_each(
    profile: &LabelDecision,
    questions: &[LabelQuestion],
    runs: Vec<Result<(Vec<f32>, usize), EmbeddingError>>,
    with_media: bool,
) -> Result<(IndexMap<String, DecisionAnswer>, usize), EmbeddingError> {
    let mut answers = IndexMap::with_capacity(questions.len());
    let mut input_tokens = 0usize;
    for (question, run) in questions.iter().zip(runs) {
        let (logits, n) = run?;
        answers.insert(
            question.id.clone(),
            labels::answer(profile, question, &[logits], with_media),
        );
        input_tokens = input_tokens.saturating_add(n);
    }
    Ok((answers, input_tokens))
}

/// Answers each question with the label logits of its rendered prompts, in the request's order; with the prompt
/// tokens read.
pub(crate) async fn decide(
    state: &SharedInferenceRsState,
    profile: &LabelDecision,
    request: &DecisionRequest,
    model: Option<&str>,
    attachments: &MediaAttachments,
) -> Result<(IndexMap<String, DecisionAnswer>, usize), EmbeddingError> {
    let questions = request
        .questions
        .iter()
        .map(|(id, q)| labels::parse(profile, id, q))
        .collect::<Result<Vec<_>, _>>()?;
    if request.state.is_null() && !profile.family.accepts_null_state() {
        return Err(invalid("`state` must be provided", "state".into()));
    }
    labels::check_request(profile, &request.state, questions.len())?;
    labels::check_closed_request(profile, request)?;
    if profile.family.strict_payloads() && !labels::is_payload(&request.state) {
        return Err(invalid(
            "`state` must be text, an object or an array",
            "state".into(),
        ));
    }
    if profile.family.fills_mask() {
        if !request.files.is_empty() || !request.images.is_empty() {
            labels::check_media(profile, request.files.len() + request.images.len(), 0)?;
        }
        // the state is JSON to the model, chat messages with images in them too
        let runs = questions
            .iter()
            .map(|question| score_mask(state, profile, &request.state, question, model));
        return answer_each(profile, &questions, join_all(runs).await, false);
    }
    let (request_state, mut media) = collect_media(request, attachments).await?;
    if !media.is_empty() || profile.family.images_required().is_some() {
        labels::check_media(profile, media.images.len(), media.audios.len())?;
    }
    labels::check_pictures(&questions, media.images.len())?;
    if profile.family.scores_classes() {
        media.images = media.images.into_iter().map(pad_long_image).collect();
    }
    let with_media = !media.is_empty();
    let (request_state, questions) = match with_media {
        true => labels::strip_media_markers(&request_state, questions),
        false => (request_state, questions),
    };
    let input_state = match profile.family.prepares_texts() {
        true => h2o_state(state, model, profile, &request_state).await?,
        false => request_state,
    };
    if profile.family.scores_markers() {
        let Media { images, audios, .. } = media;
        let media = with_media.then(|| Arc::new(DecisionMedia::new(images, audios)));
        let runs = join_all(questions.iter().map(|question| {
            score_markers(
                state,
                profile,
                &input_state,
                question,
                media.as_ref(),
                model,
            )
        }))
        .await;
        return answer_each(profile, &questions, runs, with_media);
    }
    let shared = Prompt {
        state: &input_state,
        questions: &questions,
        images: labels::media_placeholders(profile, &media.order),
    };
    if profile.family.joint() {
        let (scores, input_tokens) = match profile.family.joint_per_question() {
            // one prompt each, run together
            true => {
                let runs = join_all(questions.iter().map(|question| {
                    decide_joint(
                        state,
                        profile,
                        &shared,
                        std::slice::from_ref(question),
                        &media,
                        model,
                    )
                }))
                .await;
                let mut scores = Vec::with_capacity(questions.len());
                let mut tokens = 0usize;
                for run in runs {
                    let (mut own, n) = run?;
                    scores.append(&mut own);
                    tokens = tokens.saturating_add(n);
                }
                (scores, tokens)
            }
            false => decide_joint(state, profile, &shared, &questions, &media, model).await?,
        };
        let answers = questions
            .iter()
            .zip(scores)
            .map(|(question, scores)| {
                (
                    question.id.clone(),
                    labels::answer(profile, question, &[scores], with_media),
                )
            })
            .collect();
        return Ok((answers, input_tokens));
    }
    let mut prompts = Vec::new();
    for (index, question) in questions.iter().enumerate() {
        if !matches!(question.reading, Reading::One) {
            prompts.push((index, String::new()));
            continue;
        }
        for variant in 0..profile
            .family
            .variants(question.kind, question.options.len())
        {
            let prompt = labels::render(profile, &shared, question, variant)?;
            prompts.push((index, prompt));
        }
    }
    let all = &questions;
    let (media, shared) = (&media, &shared);
    let results = join_all(prompts.into_iter().map(|(index, prompt)| async move {
        let question = &all[index];
        let scored = |run: Result<(Vec<f32>, usize), EmbeddingError>| {
            (index, run.map(|(scores, n)| (Pass::Scores(scores), n)))
        };
        match &question.reading {
            Reading::One => {}
            Reading::Multiple | Reading::Boxes(_) => {
                return scored(score_slots(state, profile, shared, question, media, model).await);
            }
            Reading::Estimate(_) => {
                return scored(
                    score_estimate(state, profile, shared, question, media, model).await,
                );
            }
            Reading::Value(value) => {
                let run = read_value(state, profile, shared, question, value, media, model).await;
                return (index, run.map(|(answer, n)| (Pass::Answer(answer), n)));
            }
        }
        scored(match profile.option_end {
            Some(option_end) => {
                score_pointer(state, model, prompt, option_end, question.options.len()).await
            }
            None if profile.family.scores_classes() => {
                score_classes(state, model, prompt, &question.label_groups, media).await
            }
            None => match tokenize(state, model, prompt).await {
                Ok(tokens) => {
                    score(state, model, tokens, question.label_groups.clone(), media).await
                }
                Err(error) => Err(error),
            },
        })
    }))
    .await;

    let mut scores = vec![Vec::new(); questions.len()];
    let mut read = IndexMap::new();
    let mut input_tokens = 0usize;
    for (index, result) in results {
        let (pass, n_tokens) = result?;
        match pass {
            Pass::Scores(logits) => scores[index].push(logits),
            Pass::Answer(answer) => drop(read.insert(index, answer)),
        }
        input_tokens = input_tokens.saturating_add(n_tokens);
    }
    let answers = questions.iter().enumerate().map(|(index, question)| {
        let answer = read.swap_remove(&index);
        let scores = &scores[index];
        let answer =
            answer.unwrap_or_else(|| labels::answer(profile, question, scores, with_media));
        (question.id.clone(), answer)
    });
    Ok((answers.collect(), input_tokens))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_url() -> String {
        use base64::Engine as _;
        let mut png = Vec::new();
        image::DynamicImage::new_rgb8(2, 2)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png)
        )
    }

    fn wav_url() -> String {
        use base64::Engine as _;
        let clip = inference_core::AudioInput {
            samples: vec![0.0; 16],
            sample_rate: 16_000,
            channels: 1,
        };
        let wav = base64::engine::general_purpose::STANDARD.encode(clip.to_wav().unwrap());
        format!("data:audio/wav;base64,{wav}")
    }

    // a decision model reads its media in the request's order, whatever their kinds
    #[tokio::test]
    async fn media_keep_the_order_of_the_request() {
        use labels::MediaKind::{Audio, Image};
        let request = request(json!("s"), vec![wav_url(), png_url(), wav_url()]);
        let Ok((_, media)) = collect_media(&request, &MediaAttachments::default()).await else {
            panic!("the media load");
        };
        assert_eq!(media.order, [Audio, Image, Audio]);
        assert_eq!((media.images.len(), media.audios.len()), (1, 2));
    }

    fn request(state: Value, images: Vec<String>) -> DecisionRequest {
        serde_json::from_value(json!({
            "state": state,
            "images": images,
            "questions": {"q": {"type": "noul", "instructions": "x"}},
        }))
        .unwrap()
    }

    // MiniCPM-OCR's `to_data_url`: 1000 / 199 rounds up to 6 rows, the image's own in the middle
    #[test]
    fn a_long_image_is_padded_with_white() {
        let black = |w, h| image::DynamicImage::new_rgb8(w, h);
        assert_eq!(pad_long_image(black(995, 5)), black(995, 5));
        for (w, h) in [(1000, 2), (2, 1000)] {
            let padded = pad_long_image(black(w, h)).to_rgb8();
            assert_eq!(padded.width().min(padded.height()), 6);
            let line = (0..6).map(|i| match w > h {
                true => padded[(500, i)][0],
                false => padded[(i, 500)][0],
            });
            assert_eq!(line.collect::<Vec<_>>(), [255, 255, 0, 0, 255, 255]);
        }
    }

    // `images` and a chat state's image parts both load, and the parts leave the state
    #[tokio::test]
    async fn media_come_from_the_request_and_its_chat_state() {
        let state = json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "see"},
            {"type": "image_url", "image_url": {"url": png_url()}},
        ]}]});
        let Ok((state, media)) = collect_media(
            &request(state, vec![png_url()]),
            &MediaAttachments::default(),
        )
        .await
        else {
            panic!("the media load");
        };
        assert_eq!(media.images.len(), 2);
        assert_eq!(
            state,
            json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "see"}]}]})
        );
        let remote = request(json!("s"), vec!["https://example.com/a.png".into()]);
        assert!(
            collect_media(&remote, &MediaAttachments::default())
                .await
                .is_err()
        );
    }
}
