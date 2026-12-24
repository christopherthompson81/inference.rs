//! T3, the Llama that says text as speech tokens in a voice.

use inference_nn::decoder::{DecoderSpec, DecoderStack, EMBEDS_ONLY, RopeKind};
use inference_nn::layers::{Activation, Llama3RopeConfig, Llama3RopeType};
use inference_nn::model::NormalLoadingMetadata;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{LayerNorm, Linear, Module};
use inference_tensor::{DType, Device, Result, Tensor};
use rand::SeedableRng;
use rand_isaac::Isaac64Rng;

use super::{ChatterboxSampling, Voice};
use crate::bidirectional::Attention;
use crate::mimi::linear;
use crate::stack::StackCache;
use crate::utils::sample_token;

const START_TEXT: u32 = 255;
const STOP_TEXT: u32 = 0;
const START_SPEECH: u32 = 6561;
const STOP_SPEECH: u32 = 6562;
const HEAD_DIM: usize = 64;
const PERCEIVER_HEADS: usize = 4;
const EPS: f64 = 1e-5;
const THETA: f32 = 500_000.0;
const MAX_POSITIONS: usize = 8192;

/// Reads a voice's speech tokens into a fixed number of embeddings, with the same attention twice.
struct Perceiver {
    queries: Tensor,
    norm: LayerNorm,
    attn: Attention,
}

impl Perceiver {
    fn new(width: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let attn = vb.pp("attn");
        let norm = attn.pp("norm");
        let read = |name| linear(width, width, true, &attn.pp(name));
        Ok(Self {
            queries: vb.get_unchecked("pre_attention_query")?,
            norm: LayerNorm::new(norm.get(width, "weight")?, norm.get(width, "bias")?, EPS),
            attn: Attention {
                q: read("to_q")?,
                k: read("to_k")?,
                v: read("to_v")?,
                out: read("proj_out")?,
                heads: PERCEIVER_HEADS,
            },
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let read = |to: &Tensor, from: &Tensor| {
            to + self
                .attn
                .forward(&self.norm.forward(to)?, &self.norm.forward(from)?)?
        };
        let heard = read(&self.queries, xs)?;
        read(&heard, &heard)
    }
}

pub struct T3 {
    stack: DecoderStack,
    layers: usize,
    text: Tensor,
    text_positions: Tensor,
    speech: Tensor,
    speech_positions: Tensor,
    head: Tensor,
    speaker: Linear,
    emotion: Tensor,
    perceiver: Perceiver,
    device: Device,
}

impl T3 {
    pub fn new(vb: &ShardedVarBuilder, device: &Device) -> Result<Self> {
        let backbone = vb.pp("tfmr");
        let layers = (0..)
            .take_while(|i| {
                let layer = backbone.pp("layers").pp(i);
                layer.contains_tensor("input_layernorm.weight")
            })
            .count();
        let table = |name: &str| vb.pp(name).get_unchecked("weight");
        let text = table("text_emb")?;
        let width = text.dim(1)?;
        let ffn = backbone.pp("layers").pp(0).pp("mlp").pp("up_proj");
        let spec = DecoderSpec {
            vocab_size: EMBEDS_ONLY,
            hidden_size: width,
            intermediate_size: ffn.get_unchecked("weight")?.dim(0)?,
            num_heads: width / HEAD_DIM,
            num_kv_heads: width / HEAD_DIM,
            head_dim: HEAD_DIM,
            hidden_act: Activation::Silu,
            rms_norm_eps: EPS,
            rope: RopeKind::Llama3 {
                theta: THETA,
                scaling: Some(Llama3RopeConfig {
                    factor: 8.0,
                    low_freq_factor: Some(1.0),
                    high_freq_factor: Some(4.0),
                    original_max_position_embeddings: Some(8192),
                    rope_type: Llama3RopeType::Llama3,
                }),
            },
            max_position_embeddings: MAX_POSITIONS,
            layer_windows: vec![None; layers],
            ..Default::default()
        };
        let stack = DecoderStack::new(
            &spec,
            backbone,
            None,
            true,
            NormalLoadingMetadata::single_device(device),
            &AttentionImplementation::Eager,
        )?;
        let conditions = vb.pp("cond_enc");
        let speaker = conditions.pp("spkr_enc");
        let from = speaker.get_unchecked("weight")?.dim(1)?;
        Ok(Self {
            stack,
            layers,
            text,
            text_positions: table("text_pos_emb.emb")?,
            speech: table("speech_emb")?,
            speech_positions: table("speech_pos_emb.emb")?,
            head: table("speech_head")?,
            speaker: linear(from, width, true, &speaker)?,
            emotion: conditions.pp("emotion_adv_fc").get((width, 1), "weight")?,
            perceiver: Perceiver::new(width, &conditions.pp("perceiver"))?,
            device: device.clone(),
        })
    }

    /// Whether it was trained on every language's characters rather than English alone.
    pub fn text_vocab(&self) -> usize {
        self.text.dims()[0]
    }

    fn embed(table: &Tensor, ids: &[u32]) -> Result<Tensor> {
        table
            .index_select(&Tensor::new(ids, table.device())?, 0)?
            .unsqueeze(0)
    }

    fn placed(table: &Tensor, positions: &Tensor, ids: &[u32]) -> Result<Tensor> {
        Self::embed(table, ids)? + positions.narrow(0, 0, ids.len())?.unsqueeze(0)?
    }

    /// The embeddings before the first token: the voice, the text and the start of speech; with guidance a second row
    /// whose text is only its positions.
    pub fn prompt(
        &self,
        text: &[u32],
        voice: &Voice,
        sampling: &ChatterboxSampling,
    ) -> anyhow::Result<Tensor> {
        let ids = [&[START_TEXT], text, &[STOP_TEXT]].concat();
        let most = self.text_positions.dim(0)?;
        anyhow::ensure!(
            ids.len() <= most,
            "the text is {} tokens long and Chatterbox reads at most {}; speak it in parts",
            text.len(),
            most - 2
        );
        let speaker = self
            .speaker
            .forward(&voice.speaker.to_dtype(self.text.dtype())?)?
            .unsqueeze(0)?;
        let heard = Self::placed(&self.speech, &self.speech_positions, &voice.prompt)?;
        let heard = self.perceiver.forward(&heard)?;
        let emotion = (self.emotion.t()? * f64::from(sampling.exaggeration))?.unsqueeze(0)?;
        // the authors' code starts speech twice
        let start = Self::placed(&self.speech, &self.speech_positions, &[START_SPEECH])?;
        let row =
            |text: Tensor| Tensor::cat(&[&speaker, &heard, &emotion, &text, &start, &start], 1);
        let said = row(Self::placed(&self.text, &self.text_positions, &ids)?)?;
        if sampling.cfg_weight == 0.0 {
            return Ok(said);
        }
        let unsaid = row(self.text_positions.narrow(0, 0, ids.len())?.unsqueeze(0)?)?;
        Ok(Tensor::cat(&[said, unsaid], 0)?)
    }

    // the CPU packs a whole F32 weight for two rows, and reads it as it is for one
    fn caches(&self, rows: usize) -> Vec<StackCache> {
        let packs = self.device.is_cpu() && self.text.dtype() == DType::F32;
        let passes = if packs { rows } else { 1 };
        (0..passes)
            .map(|_| StackCache::new(self.layers, MAX_POSITIONS))
            .collect()
    }

    // the next token's logits, led away from those of the row without text
    fn logits(&self, xs: &Tensor, caches: &mut [StackCache], guidance: f32) -> Result<Vec<f32>> {
        let mut rows = Vec::new();
        for (xs, cache) in xs.chunk(caches.len(), 0)?.into_iter().zip(caches) {
            let offset = cache.0[0].current_seq_len();
            let hidden = self.stack.forward_cached(xs, &mut cache.0, offset)?;
            let last = hidden
                .narrow(1, hidden.dim(1)? - 1, 1)?
                .squeeze(1)?
                .contiguous()?;
            let logits = last.matmul(&self.head.t()?)?.to_dtype(DType::F32)?;
            rows.extend(logits.to_vec2::<f32>()?);
        }
        Ok(match rows.as_slice() {
            [said, unsaid] => said
                .iter()
                .zip(unsaid)
                .map(|(said, unsaid)| said + guidance * (said - unsaid))
                .collect(),
            _ => rows.concat(),
        })
    }

    /// The logits of each of `tokens` in turn after `prompt`, then of what follows them.
    pub fn read(&self, prompt: &Tensor, tokens: &[u32], guidance: f32) -> Result<Vec<Vec<f32>>> {
        let mut caches = self.caches(prompt.dim(0)?);
        let mut all = vec![self.logits(prompt, &mut caches, guidance)?];
        for (i, &token) in tokens.iter().enumerate() {
            let xs = self.next(token, i + 1, prompt.dim(0)?)?;
            all.push(self.logits(&xs, &mut caches, guidance)?);
        }
        Ok(all)
    }

    fn next(&self, token: u32, position: usize, rows: usize) -> Result<Tensor> {
        let xs = (Self::embed(&self.speech, &[token])?
            + self.speech_positions.narrow(0, position, 1)?.unsqueeze(0)?)?;
        xs.repeat((rows, 1, 1))
    }

    /// The speech tokens said after `prompt`, and whether it ended them itself.
    pub fn say(
        &self,
        prompt: Tensor,
        sampling: &ChatterboxSampling,
        seed: u64,
    ) -> Result<(Vec<u32>, bool)> {
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        let rows = prompt.dim(0)?;
        let mut caches = self.caches(rows);
        let most = sampling
            .max_new_tokens
            .min(self.speech_positions.dim(0)? - 1);
        let mut said = Vec::new();
        let mut seen = vec![START_SPEECH];
        let mut xs = prompt;
        for i in 0..most {
            let mut logits = self.logits(&xs, &mut caches, sampling.cfg_weight)?;
            penalize(&mut logits, &seen, sampling.repetition_penalty);
            keep_likely(&mut logits, sampling);
            let token = sample_token(&logits, sampling.temperature, 0, sampling.top_p, &mut rng);
            if token == STOP_SPEECH {
                return Ok((said, true));
            }
            said.push(token);
            if !seen.contains(&token) {
                seen.push(token);
            }
            xs = self.next(token, i + 1, rows)?;
        }
        Ok((said, false))
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
}

fn penalize(logits: &mut [f32], seen: &[u32], penalty: f32) {
    for &id in seen {
        let logit = &mut logits[id as usize];
        *logit = if *logit < 0.0 {
            *logit * penalty
        } else {
            *logit / penalty
        };
    }
}

// min-p: what is less than that part as likely as the likeliest is never drawn
fn keep_likely(logits: &mut [f32], sampling: &ChatterboxSampling) {
    if sampling.min_p <= 0.0 || sampling.temperature <= 0.0 {
        return;
    }
    let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let least = best + sampling.min_p.ln() * sampling.temperature;
    for logit in logits {
        if *logit < least {
            *logit = f32::NEG_INFINITY;
        }
    }
}
