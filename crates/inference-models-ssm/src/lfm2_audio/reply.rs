//! LFM2-Audio answering a chat in text and audio, in the orders `liquid_audio` generates them: `generate_interleaved`
//! and `generate_sequential`. LFM3 answers with the same parts, in the order its own markers set.

use std::any::Any;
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

use crate::utils::unvarbuilder::UnVarBuilder;

use super::{
    MODEL,
    speech::{
        AUDIO_START, AudioOutput, CodecSource, SAMPLE_RATE, SampleStream, SpeechConfig, TEXT_END,
    },
};

/// A frame's place among the tokens: the published code feeds frames back as embeddings and names no token for them.
pub const FRAME_TOKEN: &str = "<|reserved_116|>";
// the published chat demo's sampling of the codes
const TEMPERATURE: f32 = 1.0;
const TOP_K: usize = 4;
/// Frames through the codec at once: the published interleaving's run of audio.
const STREAMED_FRAMES: usize = 12;

#[derive(Clone, Debug, inference_json::FromJson)]
struct ReplyConfig {
    interleaved_n_text: i64,
    interleaved_n_audio: i64,
    /// `inference_nn::loaders::AUDIO_DETOKENIZER_KEY`, where the model has one
    audio_detokenizer: Option<serde_json::Value>,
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
    /// `None` where no sequence of the step speaks. `frame_token` stands for a frame among a sequence's tokens.
    pub(crate) fn of(
        seqs: &[&mut dyn MediaSequence],
        frame_token: &str,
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
            .token_to_id(frame_token)
            .ok_or_else(|| anyhow::anyhow!("the tokenizer has no `{frame_token}`"))?;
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

type StartTurn =
    fn(&ReplyStyle, AudioReplyOrder, &dyn Fn(&str) -> Result<u32>) -> Result<Box<dyn Turn>>;

/// How a model orders its replies and samples their audio.
pub(crate) struct ReplyStyle {
    pub model: &'static str,
    /// a frame's place among the tokens
    pub frame_token: &'static str,
    /// more tokens no reply's text may take
    pub never_text: &'static [&'static str],
    /// the tokens that order a reply, which its transcript leaves out
    pub markers: &'static [&'static str],
    pub n_text: i64,
    pub n_audio: i64,
    /// the order's turn, its markers looked up by the function given
    pub turn: StartTurn,
    pub sampling: Lfm2AudioSampling,
}

/// The part of the model that speaks its replies.
pub(crate) struct ReplySpeaker {
    output: Arc<AudioOutput>,
    style: ReplyStyle,
    vocab: usize,
    device: Device,
}

impl ReplySpeaker {
    /// `None` for weights without the depthformer or a codec (a GGUF pair without its `vocoder` and `tokenizer` files).
    pub(super) fn new(config: &str, vb: &ShardedVarBuilder) -> anyhow::Result<Option<Self>> {
        if !vb.contains_tensor("depth_linear.weight") {
            return Ok(None);
        }
        let ReplyConfig {
            interleaved_n_text,
            interleaved_n_audio,
            audio_detokenizer: Some(codec),
        } = serde_json::from_str(config)?
        else {
            return Ok(None);
        };
        let speech: SpeechConfig = serde_json::from_str(config)?;
        let output = AudioOutput::new(&speech, vb, &CodecSource::new(codec))?;
        let style = ReplyStyle {
            model: MODEL,
            frame_token: FRAME_TOKEN,
            never_text: &[],
            markers: &[TEXT_END, AUDIO_START],
            n_text: interleaved_n_text,
            n_audio: interleaved_n_audio,
            turn: OrderedTurn::start,
            sampling: Lfm2AudioSampling {
                temperature: TEMPERATURE,
                top_k: TOP_K,
                ..Lfm2AudioSampling::default()
            },
        };
        let speaker = Self::with(output, style, speech.vocab_size(), vb.device());
        Ok(Some(speaker))
    }

    pub(crate) fn with(
        output: AudioOutput,
        style: ReplyStyle,
        vocab: usize,
        device: &Device,
    ) -> Self {
        Self {
            output: Arc::new(output),
            style,
            vocab,
            device: device.clone(),
        }
    }

    pub(crate) fn residual_tensors(&self, uvb: &UnVarBuilder) {
        self.output.residual_tensors(uvb);
    }

    pub(crate) fn start(
        &self,
        options: &AudioReplyOptions,
        tokenizer: &Tokenizer,
    ) -> Result<AudioReplyHandle> {
        let style = &self.style;
        let special = |token: &str| {
            tokenizer.token_to_id(token).ok_or_else(|| {
                inference_tensor::Error::msg(format!(
                    "the {} tokenizer has no `{token}`",
                    style.model
                ))
            })
        };
        let sampling = Lfm2AudioSampling {
            temperature: options.temperature.unwrap_or(style.sampling.temperature),
            top_k: options.top_k.unwrap_or(style.sampling.top_k),
            ..style.sampling
        };
        let frame = special(style.frame_token)?;
        let mut never_text = vec![frame];
        for token in style.never_text {
            never_text.push(special(token)?);
        }
        let mut markers = vec![frame];
        for token in style.markers {
            markers.push(special(token)?);
        }
        Ok(AudioReplyHandle::new(Lfm2AudioReply {
            markers,
            output: self.output.clone(),
            turn: (style.turn)(style, options.order, &special)?,
            vocab: self.vocab,
            only_frame: only_token(frame, self.vocab, &self.device)?,
            text: without_tokens(&never_text, self.vocab, &self.device)?,
            sampling,
            rng: Isaac64Rng::seed_from_u64(options.seed.unwrap_or_else(rand::random)),
            wrote_text: false,
            frames: Vec::new(),
            spoken: Vec::new(),
            stream: SampleStream::default(),
            queued: Vec::new(),
        }))
    }

    /// `embeds` with each frame's embedding over its placeholder. `plain` is the placeholder's own, for a prompt that
    /// writes it out.
    pub(crate) fn place_frames(
        &self,
        embeds: Tensor,
        input_ids: &Tensor,
        step: &ReplyStep,
        plain: &Tensor,
    ) -> Result<Tensor> {
        let mut frames = Vec::with_capacity(step.frames.len());
        let mut slots = Vec::with_capacity(step.frames.len());
        for (reply, position) in &step.frames {
            let slot = reply.as_ref().and_then(|reply| {
                lfm2_reply(&mut *reply.lock())
                    .frame_at(*position)
                    .map(|frame| {
                        let idx = frames.len();
                        frames.push(frame.to_vec());
                        idx
                    })
            });
            slots.push(slot);
        }
        let features = if frames.len() == step.frames.len() && !frames.is_empty() {
            self.output.embed_batch(&frames)?.to_dtype(plain.dtype())?
        } else if frames.is_empty() {
            Tensor::cat(&vec![plain; step.frames.len()], 0)?
        } else {
            let embedded = self.output.embed_batch(&frames)?.to_dtype(plain.dtype())?;
            let parts = slots
                .into_iter()
                .map(|slot| match slot {
                    Some(idx) => embedded.narrow(0, idx, 1),
                    None => Ok(plain.clone()),
                })
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&parts, 0)?
        };
        place_token_features(
            &embeds,
            input_ids,
            step.frame_token,
            &features,
            self.style.model,
        )
    }
}

/// What to add to logits, `(rows, 1, vocab)`, that leaves the sampler `token` alone.
fn only_token(token: u32, vocab: usize, device: &Device) -> Result<Tensor> {
    let mut mask = vec![f32::NEG_INFINITY; vocab];
    mask[token as usize] = 0.0;
    Tensor::from_vec(mask, (1, 1, vocab), device)
}

/// What to add to logits that keeps the sampler from `tokens`.
pub(crate) fn without_tokens(tokens: &[u32], vocab: usize, device: &Device) -> Result<Tensor> {
    let mut mask = vec![0f32; vocab];
    for &token in tokens {
        mask[token as usize] = f32::NEG_INFINITY;
    }
    Tensor::from_vec(mask, (1, 1, vocab), device)
}

/// Speaks the frames due after `hidden`, `(rows, 1, width)`, and leaves the sampler their placeholder alone; a reply's
/// text cannot take it.
/// `unspoken` changes the logits of the sequences that do not speak.
pub(crate) fn speak(
    hidden: &Tensor,
    logits: &Tensor,
    step: &ReplyStep,
    unspoken: impl Fn(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let mut rows = (0..logits.dim(0)?)
        .map(|row| logits.narrow(0, row, 1))
        .collect::<Result<Vec<_>>>()?;
    for (row, logits) in rows.iter_mut().enumerate() {
        if step.rows.iter().all(|due| due.row != row) {
            *logits = unspoken(logits)?;
        }
    }
    for due in &step.rows {
        let mut reply = due.reply.lock();
        let reply = lfm2_reply(&mut *reply);
        let logits = &mut rows[due.row];
        let to_logits = |mask: &Tensor| mask.to_device(logits.device())?.to_dtype(logits.dtype());
        *logits = match reply.next(&hidden.narrow(0, due.row, 1)?, due)? {
            Next::Frame => to_logits(&reply.only_frame)?,
            Next::Token(token) => to_logits(&only_token(token, reply.vocab, logits.device())?)?,
            Next::Text => (&*logits + to_logits(&reply.text)?)?,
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

/// What the next step of a reply writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Next {
    Text,
    Frame,
    /// this token, whatever the model would say
    Token(u32),
}

/// Whose turn it is, as a model's published loop keeps it.
pub(crate) trait Turn: Send {
    fn begin_step(&mut self) -> Next;
    fn after_text(&mut self, token: u32);
    fn after_frame(&mut self, ends_audio: bool);
    /// Whether `token`, one that ends a turn, leaves this reply to go on.
    fn goes_on_after(&self, _token: u32) -> bool {
        false
    }
}

/// LFM2-Audio's: a few tokens and a few frames in turn, or its text and then its audio.
struct OrderedTurn {
    order: AudioReplyOrder,
    audio_start: u32,
    text_end: u32,
    n_text: i64,
    n_audio: i64,
    /// steps left of the running part; audio that ends early leaves it, below zero too
    left: i64,
    text_done: bool,
    speaking: bool,
}

impl OrderedTurn {
    fn start(
        style: &ReplyStyle,
        order: AudioReplyOrder,
        special: &dyn Fn(&str) -> Result<u32>,
    ) -> Result<Box<dyn Turn>> {
        Ok(Box::new(Self {
            order,
            audio_start: special(AUDIO_START)?,
            text_end: special(TEXT_END)?,
            n_text: style.n_text,
            n_audio: style.n_audio,
            left: style.n_text,
            text_done: false,
            speaking: false,
        }))
    }
}

impl Turn for OrderedTurn {
    fn begin_step(&mut self) -> Next {
        self.left -= 1;
        match self.speaking {
            true => Next::Frame,
            false => Next::Text,
        }
    }

    fn after_text(&mut self, token: u32) {
        match self.order {
            AudioReplyOrder::Interleaved => {
                self.text_done |= token == self.text_end;
                if self.left == 0 || self.text_done {
                    self.speaking = true;
                    self.left = self.n_audio;
                }
            }
            AudioReplyOrder::Sequential => self.speaking = token == self.audio_start,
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
    turn: Box<dyn Turn>,
    vocab: usize,
    markers: Vec<u32>,
    only_frame: Tensor,
    /// what a step of text may not take
    text: Tensor,
    sampling: Lfm2AudioSampling,
    rng: Isaac64Rng,
    /// whether the last step left a token of text to read
    wrote_text: bool,
    /// each frame's codes and position, one that ends the audio included
    frames: Vec<(usize, Vec<u32>)>,
    /// the codes of the frames that are audio
    spoken: Vec<Vec<u32>>,
    stream: SampleStream,
    /// frames the codec has not read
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

    /// What comes after `due`; a frame is spoken here, from the hidden state that precedes it.
    fn next(&mut self, hidden: &Tensor, due: &ReplyRow) -> Result<Next> {
        if self.wrote_text {
            self.turn.after_text(due.last);
        }
        let next = self.turn.begin_step();
        self.wrote_text = next != Next::Frame;
        if next == Next::Frame {
            let frame = self
                .output
                .frame(hidden, &self.spoken, &self.sampling, &mut self.rng)?;
            let ends = self.output.ends_audio(&frame);
            self.turn.after_frame(ends);
            if !ends {
                self.queued.push(frame.clone());
                self.spoken.push(frame.clone());
            }
            self.frames.push((due.read, frame));
        }
        Ok(next)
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

    fn goes_on_after(&self, token: u32) -> bool {
        self.turn.goes_on_after(token)
    }

    fn is_marker(&self, token: u32) -> bool {
        self.markers.contains(&token)
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
