//! T3, the decoder that says text as speech tokens in a voice: a Llama, or Turbo's GPT-2.

mod blocks;

use inference_nn::amoe::AnyMoeLoraTarget;
use inference_nn::decoder::{
    DecoderSpec, DecoderStack, EMBEDS_ONLY, MlpKind, ModuleNames, NormKind, NormNames, RopeKind,
};
use inference_nn::layers::{Activation, Llama3RopeConfig, Llama3RopeType};
use inference_nn::model::NormalLoadingMetadata;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::{ShardedVarBuilder, StoredLayout};
use inference_tensor::nn::{LayerNorm, Linear, Module};
use inference_tensor::{DType, Device, Result, Tensor};
use rand::SeedableRng;
use rand_isaac::Isaac64Rng;

use super::{ChatterboxSampling, Heard, Voice};
use crate::bidirectional::Attention;
use crate::mimi::linear;
use crate::stack::StackCache;
use crate::utils::{keep_top, penalize, sample_token};

const START_TEXT: u32 = 255;
const STOP_TEXT: u32 = 0;
const START_SPEECH: u32 = 6561;
/// What T3 says last.
pub const STOP_SPEECH: u32 = 6562;
pub(super) const HEAD_DIM: usize = 64;
const PERCEIVER_HEADS: usize = 4;
const EPS: f64 = 1e-5;
const THETA: f32 = 500_000.0;
const MAX_POSITIONS: usize = 8192;
const CONV1D_MODULES: [(&str, StoredLayout); 3] = [
    ("c_attn", StoredLayout::Transposed),
    ("c_proj", StoredLayout::Transposed),
    ("c_fc", StoredLayout::Transposed),
];
const GPT_MLP: [AnyMoeLoraTarget; 2] = [
    AnyMoeLoraTarget::up("c_fc"),
    AnyMoeLoraTarget::down("c_proj"),
];
// what Turbo's tokenizer cuts a text to
const TURBO_TEXT: usize = 1024;
const TURBO_TOP_K: usize = 1000;
const TURBO_TOP_P: f32 = 0.95;
const TEMPERATURE: f32 = 0.8;
const GUIDANCE: f32 = 0.5;
const FLASH_TEMPERATURE: f32 = 0.6;
const FLASH_GUIDANCE: f32 = 1.0;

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

/// What only the Llama's prompt has: positions for the text and the speech, a feeling, and the voice's tokens condensed.
struct Guide {
    text_positions: Tensor,
    speech_positions: Tensor,
    emotion: Tensor,
    perceiver: Perceiver,
    /// The token of a place still to say, when it says them in blocks.
    mask: Option<u32>,
}

impl Guide {
    /// How many embeddings stand before the text.
    fn conditions(&self) -> Result<usize> {
        Ok(self.perceiver.queries.dim(1)? + 2)
    }
}

enum Backbone {
    Llama(Guide),
    /// A GPT-2, and its positions of all it reads.
    Gpt(Tensor),
}

pub struct T3 {
    stack: DecoderStack,
    layers: usize,
    text: Tensor,
    speech: Tensor,
    head: Tensor,
    head_bias: Option<Tensor>,
    speaker: Linear,
    backbone: Backbone,
    device: Device,
}

fn llama(width: usize, vb: &ShardedVarBuilder) -> Result<DecoderSpec> {
    let layers = layers(&vb.pp("layers"), "input_layernorm.weight");
    let ffn = vb.pp("layers").pp(0).pp("mlp").pp("up_proj");
    Ok(DecoderSpec {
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
    })
}

fn gpt(width: usize, positions: usize, vb: &ShardedVarBuilder) -> Result<DecoderSpec> {
    let layers = layers(&vb.pp("h"), "ln_1.weight");
    let ffn = vb.pp("h").pp(0).pp("mlp").pp("c_fc");
    Ok(DecoderSpec {
        vocab_size: EMBEDS_ONLY,
        hidden_size: width,
        intermediate_size: ffn.get_unchecked("bias")?.dim(0)?,
        num_heads: width / HEAD_DIM,
        num_kv_heads: width / HEAD_DIM,
        head_dim: HEAD_DIM,
        hidden_act: Activation::NewGelu,
        rms_norm_eps: EPS,
        max_position_embeddings: positions,
        layer_windows: vec![None; layers],
        no_rope_layers: (0..layers).collect(),
        qkv_bias: true,
        o_bias: true,
        fused_qkv: true,
        o_proj_name: Some("c_proj"),
        mlp: MlpKind::Plain {
            projections: &GPT_MLP,
            bias: true,
        },
        norm: NormKind::Layer,
        norm_names: NormNames {
            input: Some("ln_1"),
            pre_ffn: Some("ln_2"),
            last: "ln_f",
            ..NormNames::PRE
        },
        module_names: ModuleNames {
            layers: "h",
            self_attn: "attn",
            qkv_proj: "c_attn",
            ..ModuleNames::HF
        },
        ..Default::default()
    })
}

fn layers(vb: &ShardedVarBuilder, name: &str) -> usize {
    (0..).take_while(|i| vb.pp(i).contains_tensor(name)).count()
}

impl T3 {
    pub fn new(vb: &ShardedVarBuilder, device: &Device) -> Result<Self> {
        let table = |name: &str| vb.pp(name).get_unchecked("weight");
        let text = table("text_emb")?;
        let width = text.dim(1)?;
        let positions = vb.pp("tfmr").pp("wpe");
        let positions = positions
            .contains_tensor("weight")
            .then(|| positions.get_unchecked("weight"))
            .transpose()?;
        let (spec, decoder) = match &positions {
            None => (llama(width, &vb.pp("tfmr"))?, vb.pp("tfmr")),
            Some(positions) => (
                gpt(width, positions.dim(0)?, &vb.pp("tfmr"))?,
                vb.pp("tfmr").with_stored_layouts(&CONV1D_MODULES),
            ),
        };
        let stack = DecoderStack::new(
            &spec,
            decoder,
            None,
            true,
            NormalLoadingMetadata::single_device(device),
            &AttentionImplementation::Eager,
        )?;
        let conditions = vb.pp("cond_enc");
        let speaker = conditions.pp("spkr_enc");
        let from = speaker.get_unchecked("weight")?.dim(1)?;
        let speech = table("speech_emb")?;
        let head = vb.pp("speech_head");
        let heads = head.get_unchecked("weight")?;
        let said = heads.dim(0)?;
        let mask = (speech.dim(0)? > said)
            .then(|| u32::try_from(said).map_err(inference_tensor::Error::wrap))
            .transpose()?;
        Ok(Self {
            stack,
            layers: spec.layer_windows.len(),
            text,
            speech,
            head: heads,
            head_bias: head
                .contains_tensor("bias")
                .then(|| head.get_unchecked("bias"))
                .transpose()?,
            speaker: linear(from, width, true, &speaker)?,
            backbone: match positions {
                Some(positions) => Backbone::Gpt(positions),
                None => Backbone::Llama(Guide {
                    text_positions: table("text_pos_emb.emb")?,
                    speech_positions: table("speech_pos_emb.emb")?,
                    emotion: conditions.pp("emotion_adv_fc").get((width, 1), "weight")?,
                    perceiver: Perceiver::new(width, &conditions.pp("perceiver"))?,
                    // Flash embeds one token more than it says
                    mask,
                }),
            },
            device: device.clone(),
        })
    }

    /// The text tokens it knows.
    pub fn text_vocab(&self) -> usize {
        self.text.dims()[0]
    }

    /// The token of a place Flash has still to say.
    pub fn mask(&self) -> Option<u32> {
        match &self.backbone {
            Backbone::Llama(guide) => guide.mask,
            Backbone::Gpt(_) => None,
        }
    }

    fn temperature(&self, sampling: &ChatterboxSampling) -> f32 {
        sampling.temperature.unwrap_or(match self.mask() {
            Some(_) => FLASH_TEMPERATURE,
            None => TEMPERATURE,
        })
    }

    /// How far to lead away from saying nothing.
    pub fn guidance(&self, sampling: &ChatterboxSampling) -> f32 {
        sampling.cfg_weight.unwrap_or(match self.mask() {
            Some(_) => FLASH_GUIDANCE,
            None => GUIDANCE,
        })
    }

    fn embed(table: &Tensor, ids: &[u32]) -> Result<Tensor> {
        table
            .index_select(&Tensor::new(ids, table.device())?, 0)?
            .unsqueeze(0)
    }

    fn placed(table: &Tensor, positions: &Tensor, ids: &[u32]) -> Result<Tensor> {
        Self::embed(table, ids)? + positions.narrow(0, 0, ids.len())?.unsqueeze(0)?
    }

    // the embeddings of a voice's speaker and of what it said
    fn heard(&self, heard: &Heard) -> anyhow::Result<(Tensor, Tensor)> {
        let (speaker, prompt) = match heard {
            Heard::Clip { speaker, prompt } => (speaker, prompt),
            Heard::Rows(rows) => {
                let feeling = usize::from(matches!(self.backbone, Backbone::Llama(_)));
                let rows = rows.to_dtype(self.text.dtype())?.unsqueeze(0)?;
                let heard = rows.narrow(1, 1, rows.dim(1)? - 1 - feeling)?;
                return Ok((rows.narrow(1, 0, 1)?, heard));
            }
        };
        let speaker = speaker.to_dtype(self.text.dtype())?;
        let speaker = self.speaker.forward(&speaker)?.unsqueeze(0)?;
        let heard = match &self.backbone {
            Backbone::Llama(guide) => {
                let placed = Self::placed(&self.speech, &guide.speech_positions, prompt)?;
                guide.perceiver.forward(&placed)?
            }
            Backbone::Gpt(_) => Self::embed(&self.speech, prompt)?,
        };
        Ok((speaker, heard))
    }

    /// The embeddings before the first token: the voice, the text and the start of speech; with guidance a second row
    /// whose text is only its positions.
    pub fn prompt(
        &self,
        text: &[u32],
        voice: &Voice,
        sampling: &ChatterboxSampling,
    ) -> anyhow::Result<Tensor> {
        let (ids, most) = match &self.backbone {
            Backbone::Llama(guide) => (
                [&[START_TEXT], text, &[STOP_TEXT]].concat(),
                guide.text_positions.dim(0)?,
            ),
            Backbone::Gpt(_) => (text.to_vec(), TURBO_TEXT),
        };
        let marks = ids.len() - text.len();
        anyhow::ensure!(
            ids.len() <= most,
            "the text is {} tokens long and Chatterbox reads at most {}; speak it in parts",
            text.len(),
            most - marks
        );
        let (speaker, heard) = self.heard(&voice.heard)?;
        let guide = match &self.backbone {
            Backbone::Llama(guide) => guide,
            Backbone::Gpt(_) => {
                let text = Self::embed(&self.text, &ids)?;
                let start = Self::embed(&self.speech, &[START_SPEECH])?;
                return Ok(Tensor::cat(&[speaker, heard, text, start], 1)?);
            }
        };
        let emotion = (guide.emotion.t()? * f64::from(sampling.exaggeration))?.unsqueeze(0)?;
        // the authors' code starts speech twice
        let start = Self::placed(&self.speech, &guide.speech_positions, &[START_SPEECH])?;
        let text = Self::placed(&self.text, &guide.text_positions, &ids)?;
        let guided = self.guidance(sampling) != 0.0;
        if guide.mask.is_some() {
            let before = Tensor::cat(&[&speaker, &heard, &emotion, &text], 1)?;
            let said = Tensor::cat(&[&before, &start], 1)?;
            if !guided {
                return Ok(said);
            }
            let unsaid = Tensor::cat(&[&before.zeros_like()?, &start], 1)?;
            return Ok(Tensor::cat(&[said, unsaid], 0)?);
        }
        let row =
            |text: Tensor| Tensor::cat(&[&speaker, &heard, &emotion, &text, &start, &start], 1);
        let said = row(text)?;
        if !guided {
            return Ok(said);
        }
        let positions = guide.text_positions.narrow(0, 0, ids.len())?;
        let unsaid = row(positions.unsqueeze(0)?)?;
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
            let xs = match &self.backbone {
                Backbone::Llama(_) => xs,
                Backbone::Gpt(positions) => {
                    xs.broadcast_add(&positions.narrow(0, offset, xs.dim(1)?)?)?
                }
            };
            let hidden = self.stack.forward_cached(xs, &mut cache.0, offset)?;
            let last = hidden
                .narrow(1, hidden.dim(1)? - 1, 1)?
                .squeeze(1)?
                .contiguous()?;
            let mut logits = last.matmul(&self.head.t()?)?;
            if let Some(bias) = &self.head_bias {
                logits = logits.broadcast_add(bias)?;
            }
            let logits = logits.to_dtype(DType::F32)?;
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
        let mut xs = Self::embed(&self.speech, &[token])?;
        if let Backbone::Llama(guide) = &self.backbone {
            xs = (xs
                + guide
                    .speech_positions
                    .narrow(0, position, 1)?
                    .unsqueeze(0)?)?;
        }
        xs.repeat((rows, 1, 1))
    }

    /// The speech tokens said after `prompt`, and whether it ended them itself.
    pub fn say(
        &self,
        prompt: Tensor,
        sampling: &ChatterboxSampling,
        seed: u64,
    ) -> Result<(Vec<u32>, bool)> {
        if let Some(mask) = self.mask() {
            return self.fill_in(&prompt, sampling, mask, seed);
        }
        let (temperature, guidance) = (self.temperature(sampling), self.guidance(sampling));
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        let rows = prompt.dim(0)?;
        let mut caches = self.caches(rows);
        let (positions, turbo) = match &self.backbone {
            Backbone::Llama(guide) => (guide.speech_positions.dim(0)? - 1, false),
            Backbone::Gpt(positions) => (positions.dim(0)? - prompt.dim(1)?, true),
        };
        let most = sampling.max_new_tokens.min(positions);
        let mut said = Vec::new();
        let mut seen = vec![START_SPEECH];
        let mut xs = prompt;
        for i in 0..most {
            let mut logits = self.logits(&xs, &mut caches, guidance)?;
            let (top_k, top_p) = if turbo {
                let top_k = sampling.top_k.unwrap_or(TURBO_TOP_K);
                let top_p = sampling.top_p.unwrap_or(TURBO_TOP_P);
                keep_top(&mut logits, temperature, top_k, top_p);
                penalize(&mut logits, &seen, sampling.repetition_penalty);
                (0, 1.0)
            } else {
                penalize(&mut logits, &seen, sampling.repetition_penalty);
                keep_likely(&mut logits, sampling.min_p, temperature);
                (sampling.top_k.unwrap_or(0), sampling.top_p.unwrap_or(1.0))
            };
            let token = sample_token(&logits, temperature, top_k, top_p, &mut rng);
            if token == STOP_SPEECH {
                return Ok((said, true));
            }
            if turbo && said.is_empty() {
                // only what was said counts from here on
                seen.clear();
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

// min-p: what is less than that part as likely as the likeliest is never drawn
fn keep_likely(logits: &mut [f32], min_p: f32, temperature: f32) {
    if min_p <= 0.0 || temperature <= 0.0 {
        return;
    }
    let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let least = best + min_p.ln() * temperature;
    for logit in logits {
        if *logit < least {
            *logit = f32::NEG_INFINITY;
        }
    }
}
