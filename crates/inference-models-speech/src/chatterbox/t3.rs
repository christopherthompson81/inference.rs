//! T3 speech-token LM: Llama-shaped transformer driven with `inputs_embeds`,
//! separate text/speech embeddings with learned positions, speaker + emotion
//! exaggeration prefix, Perceiver resampler for reference prompt tokens, CFG
//! (cond + text-zeroed uncond batch), repetition/min_p/top_p sampling, and
//! attention-weight extraction for `AlignmentStreamAnalyzer`.

use std::sync::Arc;

use inference_quant::{QuantMethod, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{
    D, DType, Device, Module, Result, Tensor,
    nn::{Embedding, ops},
};
use rand::{Rng, SeedableRng};
use rand_isaac::Isaac64Rng;

use crate::chatterbox::alignment::AlignmentStreamAnalyzer;
use crate::chatterbox::config::{ChatterboxSampling, T3Config};
use crate::layers::{RmsNorm, RotaryEmbedding};

struct PerceiverResampler {
    queries: Tensor,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    hidden_size: usize,
}

impl PerceiverResampler {
    fn load(cfg: &T3Config, vb: ShardedVarBuilder) -> Result<Self> {
        let q = cfg.perceiver_query_tokens;
        let h = cfg.hidden_size;
        Ok(Self {
            queries: vb.get((1, q, h), "queries")?,
            q_proj: linear_no_bias(h, h, &None, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(h, h, &None, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(h, h, &None, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(h, h, &None, vb.pp("o_proj"))?,
            hidden_size: h,
        })
    }

    fn forward(&self, mem: &Tensor) -> Result<Tensor> {
        let q = self.q_proj.forward(&self.queries)?;
        let k = self.k_proj.forward(mem)?;
        let v = self.v_proj.forward(mem)?;
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (self.hidden_size as f64).sqrt();
        let scores = (q
            .to_dtype(DType::F32)?
            .matmul(&k.to_dtype(DType::F32)?.transpose(1, 2)?)?
            * scale)?;
        let probs = ops::softmax(&scores, D::Minus1)?;
        let out = probs
            .matmul(&v.to_dtype(DType::F32)?)?
            .to_dtype(mem.dtype())?;
        self.o_proj.forward(&out)
    }
}

struct T3Layer {
    input_layernorm: RmsNorm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    post_attention_layernorm: RmsNorm,
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    rotary_emb: Arc<RotaryEmbedding>,
    num_heads: usize,
    head_dim: usize,
}

impl T3Layer {
    fn load(
        cfg: &T3Config,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let attn = vb.pp("self_attn");
        let mlp = vb.pp("mlp");
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            q_proj: linear_no_bias(cfg.hidden_size, q_dim, &None, attn.pp("q_proj"))?,
            k_proj: linear_no_bias(cfg.hidden_size, q_dim, &None, attn.pp("k_proj"))?,
            v_proj: linear_no_bias(cfg.hidden_size, q_dim, &None, attn.pp("v_proj"))?,
            o_proj: linear_no_bias(q_dim, cfg.hidden_size, &None, attn.pp("o_proj"))?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            gate_proj: linear_no_bias(
                cfg.hidden_size,
                cfg.intermediate_size,
                &None,
                mlp.pp("gate_proj"),
            )?,
            up_proj: linear_no_bias(
                cfg.hidden_size,
                cfg.intermediate_size,
                &None,
                mlp.pp("up_proj"),
            )?,
            down_proj: linear_no_bias(
                cfg.intermediate_size,
                cfg.hidden_size,
                &None,
                mlp.pp("down_proj"),
            )?,
            rotary_emb,
            num_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim,
        })
    }

    /// Runs causal self-attention and returns `(hidden, optional last-token mean attention row)`.
    fn forward(&self, xs: &Tensor, capture_attn: bool) -> Result<(Tensor, Option<Vec<f32>>)> {
        let orig = xs.dtype();
        let (bs, seq_len, _) = xs.dims3()?;
        let h = self.input_layernorm.forward(xs)?;
        let q = self
            .q_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;

        #[allow(clippy::cast_possible_truncation)]
        let positions = Tensor::arange(0u32, seq_len as u32, xs.device())?
            .unsqueeze(0)?
            .expand((bs, seq_len))?
            .to_dtype(DType::U32)?;
        let (q, k) = self.rotary_emb.forward(&q, &k, &positions)?;

        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut scores = (q
            .to_dtype(DType::F32)?
            .matmul(&k.to_dtype(DType::F32)?.transpose(2, 3)?)?
            * scale)?;

        // Causal mask.
        let mut mask = vec![0.0_f32; seq_len * seq_len];
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                mask[i * seq_len + j] = f32::NEG_INFINITY;
            }
        }
        let mask_t = Tensor::from_vec(mask, (1, 1, seq_len, seq_len), xs.device())?;
        scores = scores.broadcast_add(&mask_t)?;

        let probs = ops::softmax(&scores, D::Minus1)?;
        let last_attn = if capture_attn {
            // Mean over heads for the last query token: [seq_len].
            let row = probs
                .narrow(0, 0, 1)?
                .narrow(2, seq_len - 1, 1)?
                .mean(1)?
                .squeeze(0)?
                .squeeze(0)?
                .to_vec1::<f32>()?;
            Some(row)
        } else {
            None
        };

        let attn = probs
            .matmul(&v.to_dtype(DType::F32)?)?
            .to_dtype(orig)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bs, seq_len, self.num_heads * self.head_dim))?;
        let xs = (xs + self.o_proj.forward(&attn)?)?;

        let h = self.post_attention_layernorm.forward(&xs)?;
        let g = self.gate_proj.forward(&h)?.silu()?;
        let u = self.up_proj.forward(&h)?;
        Ok(((xs + self.down_proj.forward(&(g * u)?)?)?, last_attn))
    }
}

/// T3 autoregressive speech-token language model.
pub struct T3Model {
    cfg: T3Config,
    text_emb: Embedding,
    text_pos_emb: Embedding,
    speech_emb: Embedding,
    speech_pos_emb: Embedding,
    speaker_proj: Arc<dyn QuantMethod>,
    emotion_proj: Arc<dyn QuantMethod>,
    perceiver: PerceiverResampler,
    layers: Vec<T3Layer>,
    norm: RmsNorm,
    speech_head: Arc<dyn QuantMethod>,
    alignment_layer: usize,
    device: Device,
}

impl T3Model {
    pub fn load(cfg: &T3Config, vb: ShardedVarBuilder, device: &Device) -> Result<Self> {
        let h = cfg.hidden_size;
        let text_emb = Embedding::new(
            vb.pp("text_emb")
                .get((cfg.text_tokens_dict_size, h), "weight")?,
            h,
        );
        let text_pos_emb = Embedding::new(
            vb.pp("text_pos_emb")
                .get((cfg.max_text_tokens, h), "weight")?,
            h,
        );
        let speech_emb = Embedding::new(
            vb.pp("speech_emb")
                .get((cfg.speech_tokens_dict_size, h), "weight")?,
            h,
        );
        let speech_pos_emb = Embedding::new(
            vb.pp("speech_pos_emb")
                .get((cfg.max_speech_tokens, h), "weight")?,
            h,
        );
        let speaker_proj = linear_no_bias(cfg.speaker_embed_size, h, &None, vb.pp("speaker_proj"))?;
        let emotion_proj = linear_no_bias(1, h, &None, vb.pp("emotion_proj"))?;
        let perceiver = PerceiverResampler::load(cfg, vb.pp("perceiver"))?;

        let dtype = text_emb.embeddings().dtype();
        let rotary_emb = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta,
            cfg.head_dim,
            cfg.max_text_tokens + cfg.max_speech_tokens,
            device,
            true,
            dtype,
        )?);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(T3Layer::load(
                cfg,
                vb.pp("layers").pp(i),
                Arc::clone(&rotary_emb),
            )?);
        }
        let norm = RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("norm"))?;
        let speech_head =
            linear_no_bias(h, cfg.speech_tokens_dict_size, &None, vb.pp("speech_head"))?;
        let alignment_layer = cfg
            .alignment_layer
            .unwrap_or(cfg.num_hidden_layers / 2)
            .min(cfg.num_hidden_layers.saturating_sub(1));

        Ok(Self {
            cfg: cfg.clone(),
            text_emb,
            text_pos_emb,
            speech_emb,
            speech_pos_emb,
            speaker_proj,
            emotion_proj,
            perceiver,
            layers,
            norm,
            speech_head,
            alignment_layer,
            device: device.clone(),
        })
    }

    fn build_prefix(
        &self,
        speaker_embed: &Tensor,
        prompt_tokens: Option<&[u32]>,
        exaggeration: f32,
    ) -> Result<Tensor> {
        let spk = self.speaker_proj.forward(&speaker_embed.reshape((
            1,
            1,
            self.cfg.speaker_embed_size,
        ))?)?;
        let emo_val =
            Tensor::from_vec(vec![exaggeration], (1, 1, 1), &self.device)?.to_dtype(spk.dtype())?;
        let emo = self.emotion_proj.forward(&emo_val)?;
        if let Some(tokens) = prompt_tokens.filter(|t| !t.is_empty()) {
            let mem_ids = Tensor::from_vec(tokens.to_vec(), (1, tokens.len()), &self.device)?;
            let mem = self.speech_emb.forward(&mem_ids)?;
            let compressed = self.perceiver.forward(&mem)?;
            Tensor::cat(&[spk, emo, compressed], 1)
        } else {
            Tensor::cat(&[spk, emo], 1)
        }
    }

    fn embed_text(&self, text_ids: &[u32]) -> Result<Tensor> {
        let len = text_ids.len();
        let ids = Tensor::from_vec(text_ids.to_vec(), (1, len), &self.device)?;
        #[allow(clippy::cast_possible_truncation)]
        let pos = Tensor::arange(0u32, len as u32, &self.device)?.unsqueeze(0)?;
        self.text_emb.forward(&ids)? + self.text_pos_emb.forward(&pos)?
    }

    fn embed_speech(&self, speech_ids: &[u32]) -> Result<Tensor> {
        let len = speech_ids.len();
        let ids = Tensor::from_vec(speech_ids.to_vec(), (1, len), &self.device)?;
        #[allow(clippy::cast_possible_truncation)]
        let pos = Tensor::arange(0u32, len as u32, &self.device)?.unsqueeze(0)?;
        self.speech_emb.forward(&ids)? + self.speech_pos_emb.forward(&pos)?
    }

    fn forward_last_logits(
        &self,
        embeds: &Tensor,
        capture_attn: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let mut xs = embeds.clone();
        let mut captured = None;
        for (i, layer) in self.layers.iter().enumerate() {
            let (next, attn) = layer.forward(&xs, capture_attn && i == self.alignment_layer)?;
            xs = next;
            if attn.is_some() {
                captured = attn;
            }
        }
        let h = self.norm.forward(&xs)?;
        let last = h.narrow(1, h.dim(1)? - 1, 1)?;
        let logits = self
            .speech_head
            .forward(&last)?
            .squeeze(0)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        Ok((logits, captured))
    }

    /// Generates speech tokens autoregressively with CFG, repetition penalty, min_p/top_p
    /// sampling, and `AlignmentStreamAnalyzer` EOS guarding.
    pub fn generate(
        &self,
        text_ids: &[u32],
        speaker_embed: &Tensor,
        prompt_tokens: Option<&[u32]>,
        sampling: &ChatterboxSampling,
        seed: u64,
    ) -> Result<Vec<u32>> {
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        let prefix = self.build_prefix(speaker_embed, prompt_tokens, sampling.exaggeration)?;
        let prefix_len = prefix.dim(1)?;
        let cond_text = self.embed_text(text_ids)?;
        let uncond_text = Tensor::zeros(cond_text.shape(), cond_text.dtype(), &self.device)?;
        let mut speech_ids = vec![self.cfg.start_speech_token];
        let mut generated = Vec::new();
        let mut analyzer = AlignmentStreamAnalyzer::new(text_ids.len());

        for _ in 0..sampling.max_new_tokens {
            let speech_e = self.embed_speech(&speech_ids)?;
            let cond_in = Tensor::cat(&[prefix.clone(), cond_text.clone(), speech_e.clone()], 1)?;
            let (cond_logits, attn_opt) = self.forward_last_logits(&cond_in, true)?;

            let mut logits = if sampling.cfg_weight > 0.0 {
                let uncond_in = Tensor::cat(&[prefix.clone(), uncond_text.clone(), speech_e], 1)?;
                let (uncond_logits, _) = self.forward_last_logits(&uncond_in, false)?;
                cond_logits
                    .iter()
                    .zip(uncond_logits.iter())
                    .map(|(&c, &u)| c + sampling.cfg_weight * (c - u))
                    .collect()
            } else {
                cond_logits
            };

            // Repetition penalty over already generated tokens.
            if sampling.repetition_penalty > 1.0 {
                for &tok in &generated {
                    if let Some(slot) = logits.get_mut(tok as usize) {
                        if *slot > 0.0 {
                            *slot /= sampling.repetition_penalty;
                        } else {
                            *slot *= sampling.repetition_penalty;
                        }
                    }
                }
            }

            let next_tok = sample_token(&mut logits, sampling, &mut rng);
            if next_tok == self.cfg.stop_speech_token {
                break;
            }
            generated.push(next_tok);
            speech_ids.push(next_tok);

            if let Some(attn_row) = attn_opt {
                let end = (prefix_len + text_ids.len()).min(attn_row.len());
                let text_attn = if prefix_len < end {
                    &attn_row[prefix_len..end]
                } else {
                    &[]
                };
                if analyzer.step(text_attn, next_tok) {
                    break;
                }
            }
        }
        Ok(generated)
    }
}

fn sample_token(logits: &mut [f32], sampling: &ChatterboxSampling, rng: &mut Isaac64Rng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if sampling.temperature <= 1e-5 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        return best_i as u32;
    }
    let inv_t = 1.0 / sampling.temperature;
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, ((v - max_l) * inv_t).exp()))
        .collect();
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let max_p = probs[0].1;
    let total: f32 = probs.iter().map(|(_, p)| *p).sum();
    let min_thresh = max_p * sampling.min_p;
    let mut filtered = Vec::new();
    let mut cum = 0.0_f32;
    for &(i, p) in &probs {
        if p < min_thresh && !filtered.is_empty() {
            break;
        }
        filtered.push((i, p));
        cum += p / total.max(1e-8);
        if cum >= sampling.top_p {
            break;
        }
    }
    let f_sum: f32 = filtered.iter().map(|(_, p)| *p).sum();
    let mut r = rng.random_range(0.0_f32..f_sum.max(1e-8));
    for &(i, p) in &filtered {
        if r <= p {
            #[allow(clippy::cast_possible_truncation)]
            return i as u32;
        }
        r -= p;
    }
    #[allow(clippy::cast_possible_truncation)]
    let fallback = filtered[0].0 as u32;
    fallback
}
