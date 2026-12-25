//! Block-diffusion text generation support (e.g. DiffusionGemma): models that commit a
//! whole denoised block of tokens per engine step instead of sampling one token from logits.

pub use crate::model::BlockDenoisingProgressEmitter;
use {
    crate::{
        NormalRequest, Response,
        model::{BlockDenoisingProgressSink, DenoiserSampling},
        request::Constraint,
        response::BlockDenoisingProgress,
        sequence::Sequence,
    },
    std::sync::Arc,
    tokenizers::Tokenizer,
    tokio::sync::mpsc::Sender,
};

struct ResponseProgressSink {
    response_index: usize,
    tokenizer: Arc<Tokenizer>,
    response: Sender<Response>,
}

impl BlockDenoisingProgressSink for ResponseProgressSink {
    fn emit(
        &self,
        step: usize,
        total_steps: usize,
        tokens: &[u32],
        finished: bool,
        final_block: bool,
    ) {
        let text = self
            .tokenizer
            .decode(tokens, false)
            .map(|text| text.replace('\u{2581}', " "))
            .unwrap_or_default();
        let _ = self
            .response
            .try_send(Response::BlockDenoisingProgress(BlockDenoisingProgress {
                index: self.response_index,
                step,
                total_steps,
                tokens: tokens.to_vec(),
                text,
                finished,
                final_block,
            }));
    }
}

/// Where `seq`'s denoising steps are reported, when its request streams.
pub(crate) fn progress_emitter(
    tokenizer: &Arc<Tokenizer>,
    seq: &Sequence,
    batch_index: usize,
) -> Option<BlockDenoisingProgressEmitter> {
    seq.get_mut_group().is_streaming.then(|| {
        BlockDenoisingProgressEmitter::new(
            batch_index,
            Arc::new(ResponseProgressSink {
                response_index: seq.get_response_index(),
                tokenizer: tokenizer.clone(),
                response: seq.responder(),
            }),
        )
    })
}

pub(crate) fn block_denoising_progress_emitters<S: std::ops::Deref<Target = Sequence>>(
    tokenizer: Option<Arc<Tokenizer>>,
    input_seqs: &[S],
    seq_indices: &[usize],
    return_raw_logits: bool,
) -> Option<Vec<BlockDenoisingProgressEmitter>> {
    if return_raw_logits {
        return None;
    }
    let tokenizer = tokenizer?;
    let emitters = seq_indices
        .iter()
        .enumerate()
        .filter_map(|(batch_index, seq_idx)| {
            progress_emitter(&tokenizer, input_seqs.get(*seq_idx)?, batch_index)
        })
        .collect::<Vec<_>>();
    (!emitters.is_empty()).then_some(emitters)
}

/// What `request` asks of the choice of tokens beyond what a denoising model has `applied`.
pub(crate) fn options_not_denoised_with(
    applied: DenoiserSampling,
    request: &NormalRequest,
) -> Vec<&'static str> {
    let params = &request.sampling_params;
    let by_schedule = applied == DenoiserSampling::Schedule;
    let penalizes = |penalty: Option<f32>, none: f32| penalty.is_some_and(|value| value != none);
    [
        (by_schedule && params.temperature.is_some(), "temperature"),
        (by_schedule && params.top_k.is_some(), "top_k"),
        (
            by_schedule && params.top_p.is_some_and(|p| p < 1.0),
            "top_p",
        ),
        (
            by_schedule && params.min_p.is_some_and(|p| p > 0.0),
            "min_p",
        ),
        (by_schedule && request.seed.is_some(), "seed"),
        (
            penalizes(params.frequency_penalty, 0.0),
            "frequency_penalty",
        ),
        (penalizes(params.presence_penalty, 0.0), "presence_penalty"),
        (
            penalizes(params.repetition_penalty, 1.0),
            "repetition_penalty",
        ),
        (params.dry_params.is_some(), "DRY"),
        (
            params.no_repeat_ngram_size.is_some(),
            "no_repeat_ngram_size",
        ),
        (
            params
                .logits_bias
                .as_ref()
                .is_some_and(|bias| !bias.is_empty()),
            "logit_bias",
        ),
        (
            request
                .logits_processors
                .as_ref()
                .is_some_and(|processors| !processors.is_empty()),
            "logits processors",
        ),
        (params.thinking_budget.is_some(), "a thinking budget"),
        (
            !matches!(request.constraint, Constraint::None),
            "a grammar or response format",
        ),
    ]
    .into_iter()
    .filter_map(|(asked, name)| asked.then_some(name))
    .collect()
}

#[cfg(test)]
mod tests {
    use super::options_not_denoised_with;
    use crate::model::DenoiserSampling::{EachToken, Schedule};
    use crate::{NormalRequest, RequestMessage, SamplingParams, request::Constraint};

    fn request(sampling: SamplingParams) -> NormalRequest {
        let (response, _) = tokio::sync::mpsc::channel(1);
        let prompt = RequestMessage::CompletionTokens(vec![1]);
        NormalRequest::new_simple(prompt, sampling, response, 0, None, None)
    }

    #[test]
    fn only_options_that_would_change_the_choice_of_tokens_are_named() {
        let neutral = SamplingParams {
            top_p: Some(1.0),
            min_p: Some(0.0),
            frequency_penalty: Some(0.0),
            presence_penalty: Some(0.0),
            repetition_penalty: Some(1.0),
            max_len: Some(8),
            ..SamplingParams::neutral()
        };
        let neutral = request(neutral);
        for applied in [Schedule, EachToken] {
            assert!(options_not_denoised_with(applied, &neutral).is_empty());
        }

        let mut asked = request(SamplingParams {
            temperature: Some(0.0),
            top_p: Some(0.9),
            presence_penalty: Some(0.5),
            ..SamplingParams::neutral()
        });
        asked.seed = Some(7);
        asked.constraint = Constraint::Regex("a+".to_string());
        assert_eq!(
            options_not_denoised_with(Schedule, &asked),
            [
                "temperature",
                "top_p",
                "seed",
                "presence_penalty",
                "a grammar or response format"
            ]
        );
        assert_eq!(
            options_not_denoised_with(EachToken, &asked),
            ["presence_penalty", "a grammar or response format"]
        );
    }
}
