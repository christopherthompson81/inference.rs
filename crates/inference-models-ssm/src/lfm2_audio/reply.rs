//! LFM2.5-Audio answering a chat in text and audio, in the orders `liquid_audio` generates them: `generate_interleaved`
//! and `generate_sequential`.

use std::any::Any;
use std::path::PathBuf;
use std::sync::Arc;

use inference_models_speech::Lfm2AudioSampling;
use inference_nn::media_inputs::{
    audio_reply::{AudioReply, AudioReplyHandle, AudioReplyOptions, AudioReplyOrder},
    media::place_token_features,
    processor::MediaSequence,
};
use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};
use rand::SeedableRng;
use rand_isaac::Isaac64Rng;
use tokenizers::Tokenizer;

use super::{
    MODEL,
    speech::{AUDIO_START, AudioOutput, SAMPLE_RATE, SampleStream, SpeechConfig, ends_audio},
};

/// A frame's place among the tokens: the published code feeds frames back as embeddings and names no token for them.
pub const FRAME_TOKEN: &str = "<|reserved_116|>";
const TEXT_END: &str = "<|text_end|>";
// the published chat demo's sampling of the codes
const TEMPERATURE: f32 = 1.0;
const TOP_K: usize = 4;
/// Frames through the detokenizer at once: the published interleaving's run of audio.
const STREAMED_FRAMES: usize = 12;

#[derive(Clone, Debug, inference_json::FromJson)]
struct ReplyConfig {
    interleaved_n_text: i64,
    interleaved_n_audio: i64,
    /// `inference_nn::loaders::AUDIO_DETOKENIZER_KEY`, where the checkpoint has one
    audio_detokenizer: Option<PathBuf>,
}

/// What a step reads and writes for the replies in it.
pub struct ReplyStep {
    pub frame_token: u32,
    /// for each `frame_token` among the step's tokens, in order, the reply it may be a frame of and its position there
    pub frames: Vec<(Option<AudioReplyHandle>, usize)>,
    pub rows: Vec<ReplyRow>,
}

/// A reply whose next token this step decides.
pub struct ReplyRow {
    pub row: usize,
    pub reply: AudioReplyHandle,
    /// its tokens so far, and the last of them
    pub read: usize,
    pub last: u32,
}

impl ReplyStep {
    /// `None` where no sequence of the step speaks.
    pub(super) fn of(
        seqs: &[&mut dyn MediaSequence],
        tokenizer: &Tokenizer,
        is_prompt: bool,
    ) -> anyhow::Result<Option<Self>> {
        if seqs
            .iter()
            .all(|seq| seq.multimodal().audio_reply.is_none())
        {
            return Ok(None);
        }
        let frame_token = tokenizer
            .token_to_id(FRAME_TOKEN)
            .ok_or_else(|| anyhow::anyhow!("the {MODEL} tokenizer has no `{FRAME_TOKEN}`"))?;
        let mut frames = Vec::new();
        let mut rows = Vec::new();
        for (row, seq) in seqs.iter().enumerate() {
            let whole = seq.whole_prompt_toks();
            let range = match (is_prompt, seq.active_prompt_query_range()) {
                (false, _) => whole.len() - 1..whole.len(),
                (true, Some(range)) => range,
                (true, None) => seq.prefix_cache_len()..whole.len(),
            };
            let reply = &seq.multimodal().audio_reply;
            for position in range.clone().filter(|&i| whole[i] == frame_token) {
                frames.push((reply.clone(), position));
            }
            if let Some(reply) = reply
                && range.end == whole.len()
            {
                rows.push(ReplyRow {
                    row,
                    reply: reply.clone(),
                    read: whole.len(),
                    last: whole[whole.len() - 1],
                });
            }
        }
        Ok(Some(Self {
            frame_token,
            frames,
            rows,
        }))
    }
}

/// The part of the model that speaks its replies.
pub(super) struct ReplySpeaker {
    output: Arc<AudioOutput>,
    interleaved_n_text: i64,
    interleaved_n_audio: i64,
    vocab: usize,
    device: Device,
}

impl ReplySpeaker {
    /// `None` for a checkpoint without the depthformer or the detokenizer (a UQFF, a GGUF, LFM2-Audio's first release).
    pub(super) fn new(config: &str, vb: &ShardedVarBuilder) -> anyhow::Result<Option<Self>> {
        if !vb.contains_tensor("depth_linear.weight") {
            return Ok(None);
        }
        let ReplyConfig {
            interleaved_n_text,
            interleaved_n_audio,
            audio_detokenizer: Some(detokenizer),
        } = serde_json::from_str(config)?
        else {
            return Ok(None);
        };
        let speech: SpeechConfig = serde_json::from_str(config)?;
        Ok(Some(Self {
            output: Arc::new(AudioOutput::new(&speech, vb, &detokenizer)?),
            interleaved_n_text,
            interleaved_n_audio,
            vocab: speech.vocab_size(),
            device: vb.device().clone(),
        }))
    }

    pub(super) fn start(
        &self,
        options: &AudioReplyOptions,
        tokenizer: &Tokenizer,
    ) -> Result<AudioReplyHandle> {
        let special = |token: &str| {
            tokenizer.token_to_id(token).ok_or_else(|| {
                inference_tensor::Error::msg(format!("the {MODEL} tokenizer has no `{token}`"))
            })
        };
        let sampling = Lfm2AudioSampling {
            temperature: options.temperature.unwrap_or(TEMPERATURE),
            top_k: options.top_k.unwrap_or(TOP_K),
            ..Lfm2AudioSampling::default()
        };
        let frame = special(FRAME_TOKEN)?;
        let mask = |at_frame: f32, elsewhere: f32| {
            let mut mask = vec![elsewhere; self.vocab];
            mask[frame as usize] = at_frame;
            Tensor::from_vec(mask, (1, 1, self.vocab), &self.device)
        };
        Ok(AudioReplyHandle::new(Lfm2AudioReply {
            output: self.output.clone(),
            turn: Turn {
                order: options.order,
                n_text: self.interleaved_n_text,
                n_audio: self.interleaved_n_audio,
                left: self.interleaved_n_text,
                text_done: false,
                speaking: false,
            },
            audio_start: special(AUDIO_START)?,
            text_end: special(TEXT_END)?,
            only_frame: mask(0.0, f32::NEG_INFINITY)?,
            no_frame: mask(f32::NEG_INFINITY, 0.0)?,
            sampling,
            rng: Isaac64Rng::seed_from_u64(options.seed.unwrap_or_else(rand::random)),
            read: 0,
            spoke: false,
            frames: Vec::new(),
            stream: SampleStream::default(),
            queued: Vec::new(),
        }))
    }

    /// `embeds` with each frame's embedding over its placeholder. `plain` is the placeholder's own, for a prompt that
    /// writes it out.
    pub(super) fn place_frames(
        &self,
        embeds: Tensor,
        input_ids: &Tensor,
        step: &ReplyStep,
        plain: &Tensor,
    ) -> Result<Tensor> {
        let features = step
            .frames
            .iter()
            .map(|(reply, position)| {
                let Some(reply) = reply else {
                    return Ok(plain.clone());
                };
                match lfm2_reply(&mut *reply.lock()).frame_at(*position) {
                    Some(frame) => self.output.embed(frame)?.to_dtype(plain.dtype()),
                    None => Ok(plain.clone()),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let features = Tensor::cat(&features, 0)?;
        place_token_features(&embeds, input_ids, step.frame_token, &features, MODEL)
    }
}

/// Speaks the frames due after `hidden`, `(rows, 1, width)`, and leaves the sampler their placeholder alone; a reply's
/// text cannot take it.
pub(super) fn speak(hidden: &Tensor, logits: &Tensor, step: &ReplyStep) -> Result<Tensor> {
    let mut rows = (0..logits.dim(0)?)
        .map(|row| logits.narrow(0, row, 1))
        .collect::<Result<Vec<_>>>()?;
    for due in &step.rows {
        let mut reply = due.reply.lock();
        let reply = lfm2_reply(&mut *reply);
        let logits = &mut rows[due.row];
        let to_logits = |mask: &Tensor| mask.to_device(logits.device())?.to_dtype(logits.dtype());
        *logits = if reply.speaks_next(&hidden.narrow(0, due.row, 1)?, due)? {
            to_logits(&reply.only_frame)?
        } else {
            (&*logits + to_logits(&reply.no_frame)?)?
        };
    }
    Tensor::cat(&rows, 0)
}

fn lfm2_reply(reply: &mut dyn AudioReply) -> &mut Lfm2AudioReply {
    reply
        .as_any_mut()
        .downcast_mut()
        .expect("this model started the reply")
}

/// Whose turn it is, as the published loops keep it.
struct Turn {
    order: AudioReplyOrder,
    n_text: i64,
    n_audio: i64,
    /// steps left of the running part; audio that ends early leaves it, below zero too
    left: i64,
    text_done: bool,
    speaking: bool,
}

impl Turn {
    fn begin_step(&mut self) {
        self.left -= 1;
    }

    fn after_text(&mut self, ends_text: bool, starts_audio: bool) {
        match self.order {
            AudioReplyOrder::Interleaved => {
                self.text_done |= ends_text;
                if self.left == 0 || self.text_done {
                    self.speaking = true;
                    self.left = self.n_audio;
                }
            }
            AudioReplyOrder::Sequential => self.speaking = starts_audio,
        }
    }

    fn after_frame(&mut self, ends_audio: bool) {
        if self.order == AudioReplyOrder::Interleaved && self.left == 0 && !self.text_done {
            self.speaking = false;
            self.left = self.n_text;
        }
        if ends_audio {
            self.speaking = false;
        }
    }
}

struct Lfm2AudioReply {
    output: Arc<AudioOutput>,
    turn: Turn,
    audio_start: u32,
    text_end: u32,
    only_frame: Tensor,
    no_frame: Tensor,
    sampling: Lfm2AudioSampling,
    rng: Isaac64Rng,
    /// the tokens before the last step's, and whether that step gave a frame
    read: usize,
    spoke: bool,
    /// each frame's codes and position, one that ends the audio included
    frames: Vec<(usize, Vec<u32>)>,
    stream: SampleStream,
    /// frames the detokenizer has not read
    queued: Vec<Vec<u32>>,
}

impl Lfm2AudioReply {
    fn frame_at(&self, position: usize) -> Option<&[u32]> {
        let i = self
            .frames
            .binary_search_by_key(&position, |(at, _)| *at)
            .ok()?;
        Some(&self.frames[i].1)
    }

    /// Whether the token after `due` is a frame, spoken here from the hidden state that precedes it.
    fn speaks_next(&mut self, hidden: &Tensor, due: &ReplyRow) -> Result<bool> {
        // a step run again gives what it gave
        if due.read == self.read {
            return Ok(self.spoke);
        }
        if self.read > 0 && !self.spoke {
            self.turn
                .after_text(due.last == self.text_end, due.last == self.audio_start);
        }
        self.read = due.read;
        self.turn.begin_step();
        self.spoke = self.turn.speaking;
        if self.spoke {
            let frame = self.output.frame(hidden, &self.sampling, &mut self.rng)?;
            let ends = ends_audio(&frame);
            self.turn.after_frame(ends);
            if !ends {
                self.queued.push(frame.clone());
            }
            self.frames.push((due.read, frame));
        }
        Ok(self.spoke)
    }
}

impl AudioReply for Lfm2AudioReply {
    fn sample_rate(&self) -> usize {
        SAMPLE_RATE
    }

    fn take_samples(&mut self, last: bool) -> Result<Vec<f32>> {
        let whole = self.queued.len() - self.queued.len() % STREAMED_FRAMES;
        let ready = if last { self.queued.len() } else { whole };
        let mut samples = Vec::new();
        for frames in self.queued[..ready].chunks(STREAMED_FRAMES) {
            samples.extend(self.output.push(&mut self.stream, frames)?);
        }
        self.queued.drain(..ready);
        if last {
            samples.extend(self.output.finish(std::mem::take(&mut self.stream)));
        }
        Ok(samples)
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
