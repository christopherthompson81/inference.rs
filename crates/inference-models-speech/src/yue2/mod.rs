//! YuE2 (`m-a-p/YuE2-3B`): a Qwen3 that writes a score and then a song's codes from its style and lyrics, a second set of
//! layers beside its own that draws latents from noise after them, and a decoder of the latents to 48 kHz stereo.

mod config;
mod flow;
mod prompt;
mod vae;

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use inference_nn::decoder::DecoderStack;
use inference_quant::{ShardedSafeTensors, ShardedVarBuilder};
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{DType, Device, Result, Tensor};
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use rand_isaac::Isaac64Rng;

pub use config::{Draw, MODEL_TYPE, VaeConfig, Yue2Config, Yue2Sampling};
use flow::{EDGES, FlowDecoder, Heard};
use prompt::{CODES, FIRST_CODE, SCORE_END, SONG_END, TEXT_IDS, default_guidance};
pub use prompt::{Song, TextReader};
pub use vae::AudioVae;

use crate::stack::{self, StackCache};
use crate::utils::{likeliest, penalize, sample_among};
use crate::{GeneratedMusic, MUSIC_STOPPED, MusicOptions, ScoreMode, Stopped};

pub const CONFIG: &str = "config.json";
pub const WEIGHTS: &str = "model.safetensors";
pub const TOKENIZER: &str = "qwen.tiktoken";
/// What a repo must hold beside its config.
pub const FILES: [&str; 2] = [WEIGHTS, TOKENIZER];
/// Where the audio decoder is published.
pub const VAE_REPO: &str = "m-a-p/YuE2-Vae";
pub const CODES_PER_SECOND: usize = 25;
/// The folder of a local checkpoint the audio decoder can be in.
pub const VAE_DIR: &str = "YuE2-Vae";
const MAX_GUIDANCE: f32 = 20.0;

/// Fills latents with standard normal draws.
pub type Noise<'a> = &'a mut dyn FnMut(&mut [f32]);

fn unless(stopped: Stopped) -> anyhow::Result<()> {
    anyhow::ensure!(!stopped(), MUSIC_STOPPED);
    Ok(())
}

/// The kinds of token there are to write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Written {
    Score,
    Codes,
}

impl Written {
    // the ids whose likelihood is computed, which the end is one of
    fn rows(self) -> Range<u32> {
        match self {
            Self::Score => 0..SCORE_END + 1,
            Self::Codes => SONG_END..FIRST_CODE + CODES,
        }
    }

    fn end(self) -> u32 {
        match self {
            Self::Score => SCORE_END,
            Self::Codes => SONG_END,
        }
    }

    /// The ids of tokens counted from the first of their kind.
    pub fn ids(self, tokens: &[u32]) -> Vec<u32> {
        let first = match self {
            Self::Score => 0,
            Self::Codes => FIRST_CODE,
        };
        tokens.iter().map(|token| first + token).collect()
    }

    /// Leaves in `logits`, a row for each id, what can come after the rows `before`.
    fn weigh(self, logits: &mut [f32], before: &[u32], draw: &Draw) {
        let end = (self.end() - self.rows().start) as usize;
        if self == Self::Score {
            logits[TEXT_IDS as usize..end].fill(f32::NEG_INFINITY);
        }
        if before.len() < draw.min_tokens {
            logits[end] = f32::NEG_INFINITY;
        }
        let recent = before.len().saturating_sub(draw.penalty_window);
        penalize(logits, &before[recent..], draw.repetition_penalty);
    }

    /// The ids that can come after `before` by `draw`, the likeliest first, with their probabilities.
    pub fn chances(self, mut logits: Vec<f32>, before: &[u32], draw: &Draw) -> Vec<(u32, f32)> {
        let first = self.rows().start;
        let before = before.iter().map(|id| id - first).collect::<Vec<_>>();
        self.weigh(&mut logits, &before, draw);
        let (kept, chances) = likeliest(&logits, &draw.among);
        #[allow(clippy::cast_possible_truncation)]
        let ids = kept.iter().map(|(row, _)| first + *row as u32);
        ids.zip(chances).collect()
    }
}

pub struct Yue2 {
    writer: DecoderStack,
    // `(vocab, width)`
    head: Tensor,
    flow: FlowDecoder,
    vae: AudioVae,
    reader: TextReader,
    cfg: Yue2Config,
    device: Device,
}

/// Tokens being written, after a prompt and, for guidance, after what is left of it with nothing asked for.
pub struct Writing<'a> {
    model: &'a Yue2,
    head: Linear,
    rows: Range<u32>,
    guidance: f32,
    caches: Vec<StackCache>,
    likelihoods: Vec<f32>,
}

impl Writing<'_> {
    fn read(&mut self, prompts: &[&[u32]]) -> Result<()> {
        let mut logits = Vec::new();
        for (ids, cache) in prompts.iter().zip(&mut self.caches) {
            let hidden = self.model.read(ids, cache)?;
            let last = hidden.narrow(1, hidden.dim(1)? - 1, 1)?;
            logits.push(self.head.forward(&last)?.to_dtype(DType::F32)?);
        }
        let logits = match logits.as_slice() {
            [asked, unasked] => (unasked + ((asked - unasked)? * f64::from(self.guidance))?)?,
            _ => logits.swap_remove(0),
        };
        self.likelihoods = logits.flatten_all()?.to_vec1()?;
        Ok(())
    }

    /// The logits of the ids that can come next, from the first of [`Written::rows`].
    pub fn logits(&self) -> &[f32] {
        &self.likelihoods
    }

    pub fn push(&mut self, id: u32) -> Result<()> {
        let id: &[u32] = &[id];
        self.read(&vec![id; self.caches.len()])
    }
}

/// A song as latents, and what was written before them.
#[derive(Clone, Debug)]
pub struct Composed {
    /// The score's tokens, those given or those written.
    pub score: Vec<u32>,
    pub codes: Vec<u32>,
    /// Whether the song, or its score, ran to its limit before its end was written.
    pub cut: bool,
    /// `(1, frames, latent)`
    pub latents: Tensor,
}

impl Yue2 {
    /// The directories of a checkpoint and of its audio decoder.
    pub fn load(dir: &Path, vae: &Path, dtype: DType, device: &Device) -> anyhow::Result<Self> {
        let cfg = Yue2Config::from_json(&std::fs::read_to_string(dir.join(CONFIG))?)?;
        // SAFETY: the weights are read-only for the model's life; a file changed underneath it is undefined
        let vb: ShardedVarBuilder = unsafe {
            ShardedSafeTensors::sharded(
                &[dir.join(WEIGHTS)],
                dtype,
                device,
                None,
                Arc::new(|_| true),
            )?
        };
        Ok(Self {
            writer: stack::load(&cfg.writer(), vb.pp("model"), device)?,
            head: vb.get((cfg.vocab_size, cfg.hidden_size), "lm_head.weight")?,
            flow: FlowDecoder::new(&cfg, &vb, device)?,
            vae: AudioVae::load(vae, device)?,
            reader: TextReader::load(&dir.join(TOKENIZER))?,
            cfg,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn vae(&self) -> &AudioVae {
        &self.vae
    }

    pub fn reader(&self) -> &TextReader {
        &self.reader
    }

    fn cache(&self) -> StackCache {
        StackCache::new(self.cfg.num_hidden_layers, self.cfg.max_position_embeddings)
    }

    fn read(&self, ids: &[u32], cache: &mut StackCache) -> Result<Tensor> {
        let offset = cache.0[0].current_seq_len();
        let ids = Tensor::from_slice(ids, (1, ids.len()), &self.device)?;
        self.writer
            .forward_cached(self.writer.embed(&ids)?, &mut cache.0, offset)
    }

    /// Starts writing after `prompt`; `unasked` is the prompt guidance leads away from, by its factor.
    pub fn after(
        &self,
        written: Written,
        prompt: &[u32],
        unasked: Option<(&[u32], f32)>,
    ) -> Result<Writing<'_>> {
        let rows = written.rows();
        let head = self.head.narrow(0, rows.start as usize, rows.len())?;
        let prompts = std::iter::once(prompt)
            .chain(unasked.map(|(ids, _)| ids))
            .collect::<Vec<_>>();
        let mut writing = Writing {
            model: self,
            head: Linear::new(head, None),
            rows,
            guidance: unasked.map_or(1.0, |(_, guidance)| guidance),
            caches: prompts.iter().map(|_| self.cache()).collect(),
            likelihoods: Vec::new(),
        };
        writing.read(&prompts)?;
        Ok(writing)
    }

    /// Writes to the end or to the most tokens of `draw`, and whether that was the end.
    fn write(
        &self,
        written: Written,
        prompt: &[u32],
        unasked: Option<(&[u32], f32)>,
        draw: &Draw,
        rng: &mut Isaac64Rng,
        stopped: Stopped,
    ) -> anyhow::Result<(Vec<u32>, bool)> {
        let longest = prompt.len().max(unasked.map_or(0, |(ids, _)| ids.len()));
        anyhow::ensure!(
            longest + draw.max_tokens <= self.cfg.max_position_embeddings,
            "the style, the lyrics and the score are too long: {longest} of YuE2's {} positions, {} of which the song may \
             take",
            self.cfg.max_position_embeddings,
            draw.max_tokens
        );
        unless(stopped)?;
        let mut writing = self.after(written, prompt, unasked)?;
        let first = writing.rows.start;
        let end = written.end() - first;
        // rows, not ids
        let mut tokens: Vec<u32> = Vec::new();
        loop {
            unless(stopped)?;
            let mut logits = writing.logits().to_vec();
            written.weigh(&mut logits, &tokens, draw);
            let token = sample_among(&logits, &draw.among, rng);
            let ended = token == end;
            if !ended {
                tokens.push(token);
            }
            if ended || tokens.len() == draw.max_tokens {
                let ids = tokens.into_iter().map(|token| token + first).collect();
                return Ok((ids, ended));
            }
            writing.push(token + first)?;
        }
    }

    /// The most codes drawn as latents at once after `prompt`: both have to fit beside it, the end and the edges.
    fn part(&self, prompt: &[u32]) -> anyhow::Result<usize> {
        let positions = self.cfg.max_position_embeddings;
        let room = positions.saturating_sub(prompt.len() + 1 + EDGES);
        let part = (room / 2).min(self.cfg.max_latent_frames.saturating_sub(EDGES));
        anyhow::ensure!(
            part > 0,
            "the style, the lyrics and the score are too long: {} of YuE2's {positions} positions, which leaves no room \
             for a song",
            prompt.len()
        );
        Ok(part)
    }

    /// The latents `(1, frames, latent)` of `codes` after `prompt`, from one `noise` for them all.
    pub fn latents(
        &self,
        prompt: &[u32],
        codes: &[u32],
        noise: &Tensor,
        steps: usize,
        stopped: Stopped,
    ) -> anyhow::Result<Tensor> {
        let most = self.part(prompt)?;
        let mut cache = self.cache();
        let mut parts = Vec::new();
        for (i, part) in codes.chunks(most).enumerate() {
            unless(stopped)?;
            cache.reset();
            let read = [prompt, part, &[SONG_END]].concat();
            self.read(&read, &mut cache)?;
            let mut heard = Heard {
                cache: &mut cache,
                len: read.len(),
            };
            let noise = noise.narrow(1, i * most, part.len())?;
            parts.push(self.flow.solve(&mut heard, noise, steps, stopped)?);
        }
        Ok(Tensor::cat(&parts, 1)?)
    }

    /// Where the flow moves `xs` at `time`, after `prompt` and `codes`.
    pub fn velocity(
        &self,
        prompt: &[u32],
        codes: &[u32],
        xs: &Tensor,
        time: f64,
    ) -> Result<Tensor> {
        let mut cache = self.cache();
        let read = [prompt, codes, &[SONG_END]].concat();
        self.read(&read, &mut cache)?;
        let mut heard = Heard {
            cache: &mut cache,
            len: read.len(),
        };
        self.flow.velocity(&mut heard, xs, time)
    }

    /// Writes `song`, over the score's tokens when they are given.
    pub fn compose(
        &self,
        song: &Song,
        score: Option<Vec<u32>>,
        sampling: &Yue2Sampling,
        rng: &mut Isaac64Rng,
        noise: Noise,
        stopped: Stopped,
    ) -> anyhow::Result<Composed> {
        let (score, scored) = match score {
            Some(score) => (score, true),
            None if song.mode == ScoreMode::Off => (Vec::new(), true),
            None => {
                let prompt = self.reader.before_score(song)?;
                self.write(Written::Score, &prompt, None, &sampling.score, rng, stopped)?
            }
        };
        let prompt = self.reader.before_codes(song, &score)?;
        self.part(&prompt)?;
        let guidance = sampling
            .guidance_scale
            .unwrap_or_else(|| default_guidance(song.mode));
        let unasked = if guidance == 1.0 {
            None
        } else {
            Some(self.reader.unasked(song.mode, &score)?)
        };
        let unasked = unasked.as_ref().map(|ids| (ids.as_slice(), guidance));
        let draw = sampling.codes.for_mode(song.mode);
        let (codes, ended) = self.write(Written::Codes, &prompt, unasked, &draw, rng, stopped)?;
        anyhow::ensure!(!codes.is_empty(), "YuE2 ended the song before it began");
        let latent = self.cfg.latent_dim;
        let mut draws = vec![0f32; codes.len() * latent];
        noise(&mut draws);
        let noise = Tensor::from_vec(draws, (1, codes.len(), latent), &self.device)?;
        let latents = self.latents(&prompt, &codes, &noise, sampling.steps, stopped)?;
        Ok(Composed {
            score,
            codes,
            cut: !scored || !ended,
            latents,
        })
    }

    /// How a song of `options` is drawn, `sampling` standing for what they leave out, or why YuE2 refuses them.
    pub fn draws(options: &MusicOptions, sampling: &Yue2Sampling) -> anyhow::Result<Yue2Sampling> {
        anyhow::ensure!(
            options.lyrics.is_some(),
            "YuE2 sings: it needs `lyrics`, which can be an empty text"
        );
        if let Some(score) = &options.score {
            anyhow::ensure!(
                options.score_mode != Some(ScoreMode::Off),
                "a song without a score has no use for `score`"
            );
            anyhow::ensure!(!score.trim().is_empty(), "`score` is empty");
        }
        let mut sampling = *sampling;
        if let Some(seconds) = options.max_duration {
            #[allow(clippy::cast_precision_loss)]
            let longest = sampling.codes.max_tokens as f64 / CODES_PER_SECOND as f64;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let codes = (seconds * CODES_PER_SECOND as f64) as usize;
            anyhow::ensure!(
                codes > 0 && seconds <= longest,
                "`max_duration` must be from {} to {longest} seconds",
                1.0 / CODES_PER_SECOND as f64
            );
            sampling.codes.max_tokens = codes;
            sampling.codes.min_tokens = sampling.codes.min_tokens.min(codes);
        }
        if let Some(guidance) = options.guidance_scale {
            anyhow::ensure!(
                (0.0..=MAX_GUIDANCE).contains(&guidance),
                "`guidance_scale` must be from 0 to {MAX_GUIDANCE}"
            );
            sampling.guidance_scale = Some(guidance);
        }
        if let Some(steps) = options.steps {
            anyhow::ensure!(steps > 0, "`steps` must be at least 1");
            sampling.steps = steps;
        }
        Ok(sampling)
    }

    /// Writes and plays a song in `style`.
    pub fn generate(
        &self,
        style: &str,
        options: &MusicOptions,
        sampling: &Yue2Sampling,
        stopped: Stopped,
    ) -> anyhow::Result<GeneratedMusic> {
        let sampling = Self::draws(options, sampling)?;
        let song = Song {
            style,
            lyrics: options.lyrics.as_deref().unwrap_or_default(),
            mode: options.score_mode.unwrap_or_default(),
        };
        let given = options.score.as_deref();
        let given = given.map(|abc| self.reader.ids(abc)).transpose()?;
        let seed = options.seed.unwrap_or_else(rand::random);
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        // a stream of its own, for the same noise whatever was written
        let mut noise = Isaac64Rng::seed_from_u64(!seed);
        let composed = self.compose(
            &song,
            given,
            &sampling,
            &mut rng,
            &mut |draws| draws.fill_with(|| StandardNormal.sample(&mut noise)),
            stopped,
        )?;
        let score = match (&options.score, song.mode) {
            (_, ScoreMode::Off) => None,
            (Some(given), _) => Some(given.clone()),
            (None, _) => Some(self.reader.text(&composed.score)?),
        };
        Ok(GeneratedMusic {
            pcm: Arc::new(self.vae.decode(&composed.latents, stopped)?),
            rate: self.vae.sample_rate(),
            channels: self.vae.out_channels(),
            score,
            cut: composed.cut,
        })
    }
}
