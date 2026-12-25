//! How Flash says a text: blocks of masks, each unmasked in a few steps, first where a token is likelier than it would be of
//! no text at all.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use inference_tensor::{DType, Result, Tensor};
use rand::{Rng, SeedableRng};
use rand_isaac::Isaac64Rng;

use super::{Backbone, Guide, MAX_POSITIONS, START_SPEECH, STOP_SPEECH, T3};
use crate::chatterbox::ChatterboxSampling;
use crate::stack::StackCache;

const BLOCK: usize = 16;
const STEPS: usize = 10;
// how much slower than evenly the least number of tokens unmasked grows
const LEAST_SHIFT: f64 = 0.5;
// the part of the masks unmasked by the last step for being the best of them
const BEST: f64 = 0.1;
// what a text may take: tokens for each of its own, and at least
const TOKENS_PER_TEXT: usize = 6;
const LEAST_LIMIT: usize = 300;
const LEAST_LIKELY: f32 = 1e-8;
// keeps the noise on the ranking finite
const TINY: f32 = 1e-10;

/// The logarithms of the likelihoods of a block's tokens, a row for each place.
type Likelihoods = Vec<Vec<f32>>;

/// A text being said: what each pass has read, and the last hidden state of it, which the next block's first token follows.
struct Blocks<'a> {
    t3: &'a T3,
    guide: &'a Guide,
    caches: Vec<StackCache>,
    last: Vec<Tensor>,
    guidance: f32,
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total = max + logits.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
    logits.iter().map(|x| x - total).collect()
}

/// The index drawn of `logits`; a temperature of 0 takes the likeliest.
fn drawn(logits: &[f32], temperature: f32, rng: &mut Isaac64Rng) -> usize {
    if temperature <= 0.0 {
        return (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap_or(0);
    }
    let logits = logits.iter().map(|x| x / temperature).collect::<Vec<_>>();
    let mut left: f32 = rng.random();
    let found = log_softmax(&logits).iter().position(|p| {
        left -= p.exp();
        left <= 0.0
    });
    found.unwrap_or(0)
}

fn last(hidden: &Tensor) -> Result<Tensor> {
    hidden.narrow(1, hidden.dim(1)? - 1, 1)?.contiguous()
}

/// How many of `masks` tokens each step but the last unmasks at least.
fn least_unmasked(masks: usize) -> [usize; STEPS] {
    let by = |step: usize| {
        let even = step as f64 / STEPS as f64;
        let part = LEAST_SHIFT * even / (1.0 + (LEAST_SHIFT - 1.0) * even);
        (masks as f64 * part).round_ties_even() as usize
    };
    std::array::from_fn(|step| by(step + 1) - by(step))
}

/// How many of `masks` tokens are the best of them at `step`.
fn best(masks: usize, step: usize) -> usize {
    let below = 1.0 - BEST * (step + 1) as f64 / STEPS as f64;
    masks - (below * (masks - 1) as f64).ceil() as usize
}

impl<'a> Blocks<'a> {
    fn new(t3: &'a T3, prompt: &Tensor, guidance: f32) -> Result<Self> {
        let Backbone::Llama(guide) = &t3.backbone else {
            inference_tensor::bail!("only a Llama T3 fills in masks")
        };
        let mut caches = t3.caches(prompt.dim(0)?);
        let rows = prompt.chunk(caches.len(), 0)?;
        let read = |(xs, cache): (Tensor, &mut StackCache)| {
            last(&t3.stack.forward_cached(xs, &mut cache.0, 0)?)
        };
        let last = rows.into_iter().zip(&mut caches).map(read);
        Ok(Self {
            last: last.collect::<Result<_>>()?,
            t3,
            guide,
            caches,
            guidance,
        })
    }

    /// The hidden states of a block whose tokens all read each other, kept in the caches.
    fn forward(&mut self, block: &[u32]) -> Result<Vec<Tensor>> {
        // each block counts its positions anew
        let xs = T3::placed(&self.t3.speech, &self.guide.speech_positions, block)?;
        let mut hidden = Vec::new();
        for (cache, last) in self.caches.iter_mut().zip(&self.last) {
            let offset = cache.0[0].current_seq_len();
            let xs = xs.repeat((last.dim(0)?, 1, 1))?;
            hidden.push(self.t3.stack.forward_block(xs, &mut cache.0, offset)?);
        }
        Ok(hidden)
    }

    /// How likely each token is at each place of `block`, with the text and without; the caches stay as they are.
    fn read(&mut self, block: &[u32]) -> Result<Vec<Likelihoods>> {
        let offset = self.caches[0].0[0].current_seq_len();
        let mut rows = Vec::new();
        for (hidden, last) in self.forward(block)?.iter().zip(&self.last) {
            // a token is told from the state before it
            let before = Tensor::cat(&[last, &hidden.narrow(1, 0, block.len() - 1)?], 1)?;
            rows.extend(self.t3.likelihoods(&before)?);
        }
        for cache in self.caches.iter_mut().flat_map(|cache| &mut cache.0) {
            cache.set_len(offset)?;
        }
        Ok(rows)
    }

    fn keep(&mut self, block: &[u32]) -> Result<()> {
        let hidden = self.forward(block)?;
        self.last = hidden.iter().map(last).collect::<Result<_>>()?;
        Ok(())
    }

    /// The logarithm of a likelihood led away from that without the text.
    fn guided(&self, rows: &[Likelihoods], place: usize, token: usize, least: f32) -> f32 {
        let of = |rows: &Likelihoods| rows[place][token].max(least);
        match rows {
            [said, unsaid] => of(said) + self.guidance * (of(said) - of(unsaid)),
            _ => of(&rows[0]),
        }
    }
}

impl T3 {
    /// What each token at each place of `(batch, places, hidden)` is likely to be.
    fn likelihoods(&self, hidden: &Tensor) -> Result<Vec<Likelihoods>> {
        let logits = hidden.contiguous()?.broadcast_matmul(&self.head.t()?)?;
        let logits = logits.to_dtype(DType::F32)?.to_vec3::<f32>()?;
        let softmaxed = |rows: Vec<Vec<f32>>| rows.iter().map(|row| log_softmax(row)).collect();
        Ok(logits.into_iter().map(softmaxed).collect())
    }

    /// How likely each token is in a block of masks that follows nothing.
    pub fn unprompted(&self, mask: u32) -> Result<Vec<f32>> {
        let Backbone::Llama(guide) = &self.backbone else {
            inference_tensor::bail!("only a Llama T3 fills in masks")
        };
        let mut ids = vec![mask; BLOCK + 1];
        ids[0] = START_SPEECH;
        let xs = Self::placed(&self.speech, &guide.speech_positions, &ids)?;
        let mut cache = StackCache::new(self.layers, MAX_POSITIONS);
        let hidden = self.stack.forward_cached(xs, &mut cache.0, 0)?;
        let rows = self.likelihoods(&hidden.narrow(1, 0, BLOCK)?)?;
        let mut mean = vec![0.0; rows[0][0].len()];
        for row in &rows[0] {
            for (mean, p) in mean.iter_mut().zip(row) {
                *mean += p.exp() / BLOCK as f32;
            }
        }
        Ok(mean)
    }

    /// For each block of `(seen, said)`, the guided logarithms of the likelihoods at each place of what it is `seen` as, in
    /// turn, before it is `said`.
    pub fn read_blocks(
        &self,
        prompt: &Tensor,
        said: &[(Vec<Vec<u32>>, Vec<u32>)],
        guidance: f32,
    ) -> Result<Vec<Vec<f32>>> {
        let mut blocks = Blocks::new(self, prompt, guidance)?;
        let mut all = Vec::new();
        for (seen, said) in said {
            for block in seen {
                let rows = blocks.read(block)?;
                let tokens = rows[0][0].len();
                all.extend((0..block.len()).map(|place| {
                    (0..tokens)
                        .map(|token| blocks.guided(&rows, place, token, f32::NEG_INFINITY))
                        .collect()
                }));
            }
            // the last block may end at once
            if !said.is_empty() {
                blocks.keep(said)?;
            }
        }
        Ok(all)
    }

    /// As [`T3::say`], for a T3 that fills in `mask`; a token still masked as the speech ends is left so.
    pub(super) fn fill_in(
        &self,
        prompt: &Tensor,
        sampling: &ChatterboxSampling,
        mask: u32,
        seed: u64,
    ) -> Result<(Vec<u32>, bool)> {
        let mut draws = Draws {
            rng: Isaac64Rng::seed_from_u64(seed),
            mask,
            prior: self.unprompted(mask)?,
            temperature: self.temperature(sampling),
        };
        let mut blocks = Blocks::new(self, prompt, self.guidance(sampling))?;
        let text = prompt.dim(1)? - blocks.guide.conditions()? - 1;
        let most = LEAST_LIMIT.max(TOKENS_PER_TEXT * text);
        let most = most.min(sampling.max_new_tokens);
        let mut said = Vec::new();
        while said.len() < most {
            let mut block = vec![mask; BLOCK.min(most - said.len())];
            for (step, least) in least_unmasked(block.len()).into_iter().enumerate() {
                self.unmask(&mut blocks, &mut block, (step, least), &mut draws)?;
                if block.contains(&STOP_SPEECH) || !block.contains(&mask) {
                    break;
                }
            }
            if let Some(end) = block.iter().position(|&token| token == STOP_SPEECH) {
                said.extend(&block[..end]);
                return Ok((said, true));
            }
            said.extend(&block);
            if said.len() < most {
                blocks.keep(&block)?;
            }
        }
        Ok((said, false))
    }

    /// Draws every masked place's token and unmasks the best.
    fn unmask(
        &self,
        blocks: &mut Blocks,
        block: &mut [u32],
        (step, least): (usize, usize),
        draw: &mut Draws,
    ) -> Result<()> {
        let rows = blocks.read(block)?;
        let mut unmasked = Vec::new();
        for (place, _) in block
            .iter()
            .enumerate()
            .filter(|(_, token)| **token == draw.mask)
        {
            let logits = (0..draw.prior.len())
                .map(|token| blocks.guided(&rows, place, token, f32::NEG_INFINITY))
                .collect::<Vec<_>>();
            let token = drawn(&logits, draw.temperature, &mut draw.rng);
            let mut better = blocks.guided(&rows, place, token, LEAST_LIKELY.ln())
                - draw.prior[token].max(LEAST_LIKELY).ln();
            if draw.temperature > 0.0 {
                let chance: f32 = draw.rng.random();
                better -= (-(chance + TINY).ln() + TINY).ln();
            }
            unmasked.push((better, place, token));
        }
        unmasked.sort_by(|a, b| b.0.total_cmp(&a.0));
        if step + 1 < STEPS {
            unmasked.truncate(least.max(best(unmasked.len(), step)));
        }
        for (_, place, token) in unmasked {
            block[place] = u32::try_from(token).map_err(inference_tensor::Error::wrap)?;
        }
        Ok(())
    }
}

/// What a text's tokens are drawn with.
struct Draws {
    rng: Isaac64Rng,
    mask: u32,
    /// How likely each token is of no text at all.
    prior: Vec<f32>,
    temperature: f32,
}
