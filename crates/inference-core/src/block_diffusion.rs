//! Block-diffusion text generation support (e.g. DiffusionGemma): models that commit a
//! whole denoised block of tokens per engine step instead of sampling one token from logits.

pub use crate::model::BlockDenoisingProgressEmitter;
use {
    crate::{
        Response, model::BlockDenoisingProgressSink, response::BlockDenoisingProgress,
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
