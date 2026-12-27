//! LFM3 answering a chat in text and audio, in the order of the published `generate`: markers among its tokens open and
//! close its speech.

use inference_nn::media_inputs::audio_reply::AudioReplyOrder;
use inference_quant::ShardedVarBuilder;
use inference_tensor::Result;

use super::{config::AudioConfig, maskgit::MaskGit};
use crate::lfm2_audio::{
    reply::{Next, ReplySpeaker, ReplyStyle, Turn},
    speech::{AUDIO_START, AudioOutput, CodecSource, TEXT_END},
};

/// A frame's place among the tokens.
pub const FRAME_TOKEN: &str = "<|audio_out|>";
const MIXED_START: &str = "<|mixed_start|>";
/// What stands for media in a prompt, which no text may hold.
pub(crate) const MEDIA_TOKENS: [&str; 3] = ["<|audio|>", "<|image|>", "<|video|>"];
/// What opens speech, which a reply of text alone may not.
pub(crate) const SPEECH_MARKERS: [&str; 2] = [AUDIO_START, MIXED_START];

/// What spells frames and turns them into samples, `None` where the weights or the config lack a part of it.
pub(crate) fn audio_output(
    cfg: &AudioConfig,
    codec: Option<serde_json::Value>,
    vb: &ShardedVarBuilder,
) -> anyhow::Result<Option<AudioOutput>> {
    let names = &cfg.names;
    let spells = names.depth_vb(vb).contains_tensor("depth_linear.weight");
    let (Some(codec), Some(speech)) = (codec.filter(|_| spells), &cfg.speech) else {
        return Ok(None);
    };
    let width = cfg.text.hidden_size;
    let codes = vb
        .pp(names.codes)
        .get((speech.codebooks * speech.rows, width), "weight")?;
    let speller = Box::new(MaskGit::new(speech, width, names, vb)?);
    let codec = CodecSource::new(codec);
    AudioOutput::with(speller, (names.codes, codes), vb, &codec).map(Some)
}

pub(crate) fn speaker(
    model: &'static str,
    cfg: &AudioConfig,
    codec: Option<serde_json::Value>,
    vb: &ShardedVarBuilder,
) -> anyhow::Result<Option<ReplySpeaker>> {
    let (Some(output), Some(speech)) = (audio_output(cfg, codec, vb)?, &cfg.speech) else {
        return Ok(None);
    };
    let style = ReplyStyle {
        model,
        frame_token: FRAME_TOKEN,
        never_text: &MEDIA_TOKENS,
        markers: &[AUDIO_START, MIXED_START, TEXT_END],
        n_text: i64::try_from(speech.interleaved_text)?,
        n_audio: i64::try_from(speech.interleaved_audio)?,
        turn: MarkedTurn::start,
        sampling: speech.sampling,
    };
    Ok(Some(ReplySpeaker::with(
        output,
        style,
        cfg.text.vocab_size,
        vb.device(),
    )))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Text,
    Speech,
    /// a few tokens and a few frames in turn, until the text ends and its speech catches up
    Mixed,
}

struct MarkedTurn {
    mode: Mode,
    /// the marker a reply that must be spoken opens with, as the model card's prompt does
    opening: Option<u32>,
    audio_start: u32,
    mixed_start: u32,
    text_end: u32,
    n_text: i64,
    n_audio: i64,
    /// steps left of the running part
    left: i64,
    speaking: bool,
    text_done: bool,
}

impl MarkedTurn {
    fn start(
        style: &ReplyStyle,
        order: AudioReplyOrder,
        special: &dyn Fn(&str) -> Result<u32>,
    ) -> Result<Box<dyn Turn>> {
        let mixed_start = special(MIXED_START)?;
        Ok(Box::new(Self {
            mode: Mode::Text,
            opening: (order == AudioReplyOrder::Interleaved).then_some(mixed_start),
            audio_start: special(AUDIO_START)?,
            mixed_start,
            text_end: special(TEXT_END)?,
            n_text: style.n_text,
            n_audio: style.n_audio,
            left: style.n_text,
            speaking: false,
            text_done: false,
        }))
    }

    fn count(&mut self) {
        if self.mode != Mode::Mixed || self.text_done {
            return;
        }
        self.left -= 1;
        if self.left == 0 {
            self.speaking = !self.speaking;
            self.left = match self.speaking {
                true => self.n_audio,
                false => self.n_text,
            };
        }
    }
}

impl Turn for MarkedTurn {
    fn begin_step(&mut self) -> Next {
        match (self.opening.take(), self.mode) {
            (Some(marker), _) => Next::Token(marker),
            (None, Mode::Speech) => Next::Frame,
            (None, Mode::Mixed) if self.speaking => Next::Frame,
            _ => Next::Text,
        }
    }

    fn after_text(&mut self, token: u32) {
        if self.mode == Mode::Mixed {
            if token == self.text_end {
                self.text_done = true;
                self.speaking = true;
            }
            self.count();
        } else if token == self.audio_start {
            self.mode = Mode::Speech;
        } else if token == self.mixed_start {
            self.mode = Mode::Mixed;
            self.left = self.n_text;
            self.speaking = false;
            self.text_done = false;
        }
    }

    fn after_frame(&mut self, ends_audio: bool) {
        self.count();
        if ends_audio {
            self.mode = Mode::Text;
        }
    }

    // the text of a mixed reply ends before its speech does
    fn goes_on_after(&self, token: u32) -> bool {
        self.mode == Mode::Mixed && token == self.text_end
    }
}
