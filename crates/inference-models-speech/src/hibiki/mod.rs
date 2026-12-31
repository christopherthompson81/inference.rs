//! Hibiki, Kyutai's speech translator: it writes and speaks English while it hears French, a step for each 80 ms of both.
//! Here a finished clip is translated, by the protocol Kyutai's own runner has for a file.

use std::sync::{Mutex, PoisonError};

use inference_nn::decoder::{DecoderSpec, DecoderStack, RopeKind};
use inference_nn::ops::TopKLastDimOp;
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};
use rand::{Rng, SeedableRng, rngs::StdRng};

use crate::cohere_asr::chunks;
use crate::layers::Activation;
use crate::mimi::{Decoder, DecoderStream, Encoder, EncoderStream, FRAME};
use crate::stack::{self, StackCache};
use crate::{Spoken, TimedText, Transcription, TranscriptionOptions};

pub mod llama_cpp;
mod writer;

use writer::Writer;

pub const SAMPLE_RATE: u32 = 24_000;
const LANGUAGE: &str = "en";
// what a stream hears before it begins, and once when it has ended: the entry past the codec's codes
const NO_CODE: u32 = 2048;
const CODES: usize = NO_CODE as usize + 1;
/// Frames that a frame's codes but the first come after it.
const DELAY: usize = 2;
const CODE_TEMPERATURE: f64 = 0.8;
const CODE_TOP_K: usize = 250;
const SEED: u64 = 0;
// it was trained on streams of two minutes; a longer clip is translated in pieces, each cut where it is quiet
const PIECE_SECONDS: usize = 90;
const SEARCH_SECONDS: usize = 20;
// for the translation to end after the clip has
const TAIL_FRAMES: usize = 370;
const FRAME_SECONDS: f64 = FRAME as f64 / SAMPLE_RATE as f64;
const HEARD_AT_ONCE: usize = 32;
// the control tokens, which say when to speak and not what
const FIRST_TEXT: u32 = 4;
const WORD_START: char = '\u{2581}';

pub struct Shape {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub window: usize,
    pub theta: f64,
    pub eps: f64,
    pub writer_heads: usize,
    pub writer_layers: usize,
    pub writer_eps: f64,
    pub text_temperature: f64,
    pub text_top_k: usize,
}

pub struct Parts {
    pub shape: Shape,
    /// The token a stream's text begins with.
    pub start: u32,
    pub end: u32,
    pub weights: ShardedVarBuilder,
    pub codec: ShardedVarBuilder,
    /// Each token's text, a byte's as `<0xNN>`.
    pub pieces: Vec<String>,
}

pub struct Hibiki {
    backbone: DecoderStack,
    text_head: Linear,
    // a row for each code of each codebook, one codebook after another
    heard: Tensor,
    spoken: Tensor,
    writer: Writer,
    encoder: Encoder,
    decoder: Decoder,
    cache: Mutex<StackCache>,
    pieces: Vec<String>,
    start: u32,
    end: u32,
    text_temperature: f64,
    text_top_k: usize,
    dtype: DType,
    device: Device,
}

// what one stream wrote: a token for each frame, and the codes of the frames it spoke
struct Said {
    tokens: Vec<u32>,
    frames: Vec<Vec<u32>>,
}

struct Draws {
    rng: StdRng,
    // over the file's, for text and codes alike
    temperature: Option<f64>,
}

fn stacked(vb: &ShardedVarBuilder, name: &str) -> Result<Tensor> {
    vb.get_unchecked(name)?.flatten(0, 1)
}

// the row of each codebook's code in the stacked tables
fn rows(codes: impl Iterator<Item = u32>) -> Vec<u32> {
    codes
        .zip((0u32..).step_by(CODES))
        .map(|(code, first)| first + code)
        .collect()
}

fn likeliest(logits: &Tensor, top_k: usize, temperature: f64, noise: &Tensor) -> Result<Tensor> {
    let top = logits.topk(top_k)?;
    let scores = ((top.values / temperature)? + noise.unsqueeze(0)?)?;
    let at = scores.argmax_keepdim(D::Minus1)?;
    top.indices
        .to_dtype(DType::U32)?
        .gather(&at, D::Minus1)?
        .flatten_all()
}

impl Hibiki {
    pub fn new(parts: Parts) -> Result<Self> {
        let Parts {
            shape,
            start,
            end,
            weights: vb,
            codec,
            pieces,
        } = parts;
        let device = vb.device().clone();
        let spec = DecoderSpec {
            vocab_size: pieces.len(),
            hidden_size: shape.hidden,
            intermediate_size: shape.intermediate,
            num_heads: shape.heads,
            num_kv_heads: shape.heads,
            head_dim: shape.hidden / shape.heads,
            hidden_act: Activation::Silu,
            rms_norm_eps: shape.eps,
            #[allow(clippy::cast_possible_truncation)]
            rope: RopeKind::Default {
                theta: shape.theta as f32,
            },
            adjacent_rope: true,
            max_position_embeddings: shape.window,
            // a stream ends before its window does
            layer_windows: vec![None; shape.layers],
            ..Default::default()
        };
        let writer = Writer::new(&shape, &vb.pp("writer"))?;
        let codebooks = writer.codebooks();
        Ok(Self {
            backbone: stack::load(&spec, vb.pp("backbone"), &device)?,
            text_head: Linear::new(vb.get_unchecked("text_head.weight")?, None),
            heard: stacked(&vb, "heard.weight")?,
            spoken: stacked(&vb, "spoken.weight")?,
            writer,
            encoder: Encoder::new(codebooks, &codec)?,
            decoder: Decoder::new(codebooks, &codec)?,
            cache: Mutex::new(StackCache::new(shape.layers, shape.window)),
            pieces,
            start,
            end,
            text_temperature: shape.text_temperature,
            text_top_k: shape.text_top_k,
            dtype: vb.dtype(),
            device,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The English of French speech, spoken as well when `options` ask for that.
    pub fn translate(
        &self,
        pcm: &[f32],
        rate: u32,
        options: &TranscriptionOptions,
    ) -> anyhow::Result<Transcription> {
        anyhow::ensure!(
            options.translate,
            "Hibiki translates speech into English; it does not transcribe (use `/v1/audio/translations`)"
        );
        let pcm = inference_audio::mel::resample(pcm, rate, SAMPLE_RATE)?;
        let seconds = |n: usize| n * SAMPLE_RATE as usize;
        let mut draws = Draws {
            rng: StdRng::seed_from_u64(SEED),
            temperature: options.temperature.map(f64::from),
        };
        let mut out = Transcription {
            #[allow(clippy::cast_precision_loss)]
            duration: pcm.len() as f64 / f64::from(SAMPLE_RATE),
            language: Some(LANGUAGE.to_string()),
            ..Default::default()
        };
        let mut samples = Vec::new();
        for (from, to) in chunks(&pcm, seconds(PIECE_SECONDS), seconds(SEARCH_SECONDS)) {
            let said = self.stream(&pcm[from..to], &mut draws)?;
            // a piece's translation goes on after its speech, so the next one's follows it
            #[allow(clippy::cast_precision_loss)]
            let begins = if options.speak {
                samples.len() as f64 / f64::from(SAMPLE_RATE)
            } else {
                from as f64 / f64::from(SAMPLE_RATE)
            };
            out.words.extend(self.words(&said.tokens, begins));
            if options.speak {
                let mut stream = DecoderStream::default();
                for frames in said.frames.chunks(HEARD_AT_ONCE) {
                    samples.extend(self.decoder.push(&mut stream, frames)?);
                }
            }
        }
        let words = out.words.iter().map(|word| word.text.as_str());
        out.text = words.collect::<Vec<_>>().join(" ");
        out.tokens.clone_from(&out.words);
        out.spoken = options.speak.then_some(Spoken {
            samples,
            sample_rate: SAMPLE_RATE,
        });
        Ok(out)
    }

    // the codes of every frame it hears of `pcm`: the first twice, as the backbone does not see a stream's first frame
    fn hear(&self, pcm: &[f32]) -> Result<Vec<Vec<u32>>> {
        let mut pcm = pcm.to_vec();
        pcm.resize(pcm.len().next_multiple_of(FRAME), 0.0);
        let clip = pcm.len() / FRAME;
        pcm.resize(pcm.len() + TAIL_FRAMES * FRAME, 0.0);
        let mut stream = EncoderStream::default();
        let mut heard = Vec::with_capacity(clip + TAIL_FRAMES + DELAY);
        for samples in pcm.chunks(HEARD_AT_ONCE * FRAME) {
            heard.extend(self.encoder.push(&mut stream, samples)?);
        }
        heard.insert(clip, vec![NO_CODE; self.writer.codebooks()]);
        heard.insert(0, heard[0].clone());
        Ok(heard)
    }

    fn stream(&self, pcm: &[f32], draws: &mut Draws) -> Result<Said> {
        let heard = self.hear(pcm)?;
        let codebooks = self.writer.codebooks();
        // from here on the translation may end: what the reference writes once it has heard the clip's
        let ended = heard.len() - TAIL_FRAMES - DELAY - 1;
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        cache.reset();
        let mut text = Tensor::new(&[self.start], &self.device)?;
        let mut before: Option<Vec<Tensor>> = None;
        let (mut tokens, mut written) = (Vec::new(), Vec::new());
        let mut last = heard.len();
        for at in 0..heard.len() {
            if at >= last {
                break;
            }
            let codes = (0..codebooks).map(|k| {
                let delay = if k == 0 { 0 } else { DELAY };
                if at <= delay {
                    NO_CODE
                } else {
                    heard[at - delay][k]
                }
            });
            let row = self.row(&text, rows(codes), before.as_deref(), at)?;
            let thought = self
                .backbone
                .forward_cached(row, &mut cache.0, at)?
                .squeeze(0)?;
            let logits = self.text_head.forward(&thought)?.to_dtype(DType::F32)?;
            let noise = draws.noise(self.text_top_k + codebooks * CODE_TOP_K, &self.device)?;
            let draw = |logits: &Tensor, top_k, temperature, from| match draws.temperature {
                Some(t) if t <= 0.0 => logits.argmax(D::Minus1)?.to_dtype(DType::U32),
                t => {
                    let noise = noise.narrow(0, from, top_k)?;
                    likeliest(logits, top_k, t.unwrap_or(temperature), &noise)
                }
            };
            text = draw(&logits, self.text_top_k, self.text_temperature, 0)?;
            let codes = self.writer.write(&thought, &text, |k, logits| {
                let from = self.text_top_k + k * CODE_TOP_K;
                draw(logits, CODE_TOP_K, CODE_TEMPERATURE, from)
            })?;
            let mut all = vec![text.clone()];
            all.extend(codes.iter().cloned());
            let mut drawn = Tensor::cat(&all, 0)?.to_vec1::<u32>()?;
            written.push(drawn.split_off(1));
            before = Some(codes);
            tokens.push(drawn[0]);
            // an end before the clip's is a pause; the codes of its frame come after it
            if last == heard.len() && drawn[0] == self.end && at >= ended {
                last = at + DELAY + 1;
            }
        }
        if last == heard.len() {
            tracing::warn!(
                "Hibiki's translation did not end within {TAIL_FRAMES} frames of the clip's end"
            );
        }
        let frames = (0..written.len().saturating_sub(DELAY)).map(|at| {
            let mut frame = written[at + DELAY].clone();
            frame[0] = written[at][0];
            frame
        });
        let frames = frames.collect::<Vec<_>>();
        tokens.truncate(frames.len());
        Ok(Said { tokens, frames })
    }

    // what the backbone reads at step `at`, `(1, 1, width)`: the text and the codes it wrote, and those it hears
    fn row(
        &self,
        text: &Tensor,
        heard: Vec<u32>,
        before: Option<&[Tensor]>,
        at: usize,
    ) -> Result<Tensor> {
        let codes = heard.len();
        let sum = |table: &Tensor, rows: &Tensor| {
            table
                .index_select(rows, 0)?
                .to_dtype(DType::F32)?
                .sum_keepdim(0)
        };
        let mut row = self
            .backbone
            .embed(&text.unsqueeze(0)?)?
            .squeeze(0)?
            .to_dtype(DType::F32)?;
        row = (row + sum(&self.heard, &Tensor::new(heard, &self.device)?)?)?;
        // the first token's row already has what the stream spoke before it began
        if let Some(before) = before {
            let first = rows(std::iter::repeat_n(0, codes));
            let mut spoken = Tensor::cat(before, 0)?;
            if at <= DELAY {
                let none = Tensor::full(NO_CODE, codes - 1, &self.device)?;
                spoken = Tensor::cat(&[&spoken.narrow(0, 0, 1)?, &none], 0)?;
            }
            let spoken = (spoken + Tensor::new(first, &self.device)?)?;
            row = (row + sum(&self.spoken, &spoken)?)?;
        }
        row.unsqueeze(0)?.to_dtype(self.dtype)
    }

    fn words(&self, tokens: &[u32], begins: f64) -> Vec<TimedText> {
        // a word's bytes, which one token alone may not make a character of
        let mut words: Vec<(Vec<u8>, usize, usize)> = Vec::new();
        for (at, &token) in tokens.iter().enumerate() {
            if token < FIRST_TEXT || token == self.start {
                continue;
            }
            let piece = &self.pieces[token as usize];
            let byte = piece
                .strip_prefix("<0x")
                .and_then(|hex| u8::from_str_radix(hex.strip_suffix('>')?, 16).ok());
            let (new, bytes) = match (byte, piece.strip_prefix(WORD_START)) {
                (Some(byte), _) => (false, vec![byte]),
                (None, Some(rest)) => (true, rest.as_bytes().to_vec()),
                (None, None) => (false, piece.as_bytes().to_vec()),
            };
            match words.last_mut() {
                Some((word, _, to)) if !new => {
                    word.extend(bytes);
                    *to = at + 1;
                }
                _ => words.push((bytes, at, at + 1)),
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let time = |at: usize| begins + at as f64 * FRAME_SECONDS;
        words
            .into_iter()
            .filter(|(word, ..)| !word.is_empty())
            .map(|(word, from, to)| TimedText {
                text: String::from_utf8_lossy(&word).into_owned(),
                start: time(from),
                end: time(to),
            })
            .collect()
    }
}

impl Draws {
    // what makes the likeliest of the noisy scores a draw from their distribution
    fn noise(&mut self, len: usize, device: &Device) -> Result<Tensor> {
        let noise = (0..len).map(|_| {
            let u: f32 = self.rng.random_range(f32::EPSILON..1.0);
            -(-u.ln()).ln()
        });
        Tensor::from_vec(noise.collect::<Vec<_>>(), len, device)
    }
}
