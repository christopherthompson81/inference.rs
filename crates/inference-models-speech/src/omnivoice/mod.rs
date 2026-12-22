//! OmniVoice (`k2-fsa/OmniVoice`): non-autoregressive masked-diffusion TTS over a
//! bidirectional Qwen3 backbone with 8-codebook audio heads and the Higgs Audio v2 codec.

pub mod config;
pub mod duration;
pub mod higgs_codec;
pub mod prompt;

use std::sync::Arc;

use inference_quant::{QuantMethod, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{
    D, DType, Device, Module, Result, Tensor,
    nn::{Embedding, ops},
};
use rand::{Rng, SeedableRng};
use rand_isaac::Isaac64Rng;

use crate::layers::{RmsNorm, RotaryEmbedding};

pub use config::{HiggsCodecConfig, OmniVoiceConfig, OmniVoiceLlmConfig, OmniVoiceSampling};
pub use duration::RuleDurationEstimator;
pub use higgs_codec::HiggsAudioV2Codec;
pub use prompt::{
    OmniVoicePrompt, OmniVoiceRequest, build_prompt, encode_text_ids, format_prompt_text,
};

struct OmniVoiceAttention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_emb: Arc<RotaryEmbedding>,
}

impl OmniVoiceAttention {
    fn load(
        cfg: &OmniVoiceLlmConfig,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        Ok(Self {
            q_proj: linear_no_bias(cfg.hidden_size, q_dim, &None, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(cfg.hidden_size, kv_dim, &None, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(cfg.hidden_size, kv_dim, &None, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(q_dim, cfg.hidden_size, &None, vb.pp("o_proj"))?,
            q_norm: RmsNorm::new(cfg.head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::new(cfg.head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rotary_emb,
        })
    }

    /// Bidirectional multi-head attention (no causal mask, no KV cache).
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let orig = xs.dtype();
        let (bs, seq_len, _) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?;
        let k =
            self.k_proj
                .forward(xs)?
                .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let q = self.q_norm.forward(&q)?.transpose(1, 2)?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?;

        #[allow(clippy::cast_possible_truncation)]
        let positions = Tensor::arange(0u32, seq_len as u32, xs.device())?
            .unsqueeze(0)?
            .expand((bs, seq_len))?
            .to_dtype(DType::U32)?;
        let (q, k) = self.rotary_emb.forward(&q, &k, &positions)?;

        // Expand KV heads for GQA.
        let n_rep = self.num_heads / self.num_kv_heads;
        let (k, v) = if n_rep > 1 {
            let k = k
                .unsqueeze(2)?
                .expand((bs, self.num_kv_heads, n_rep, seq_len, self.head_dim))?
                .reshape((bs, self.num_heads, seq_len, self.head_dim))?;
            let v = v
                .unsqueeze(2)?
                .expand((bs, self.num_kv_heads, n_rep, seq_len, self.head_dim))?
                .reshape((bs, self.num_heads, seq_len, self.head_dim))?;
            (k, v)
        } else {
            (k, v)
        };

        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let scores = (q
            .to_dtype(DType::F32)?
            .matmul(&k.to_dtype(DType::F32)?.transpose(2, 3)?)?
            * scale)?;
        let probs = ops::softmax(&scores, D::Minus1)?;
        let attn = probs
            .matmul(&v.to_dtype(DType::F32)?)?
            .to_dtype(orig)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bs, seq_len, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&attn)
    }
}

struct OmniVoiceLayer {
    input_layernorm: RmsNorm,
    attn: OmniVoiceAttention,
    post_attention_layernorm: RmsNorm,
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl OmniVoiceLayer {
    fn load(
        cfg: &OmniVoiceLlmConfig,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let mlp_vb = vb.pp("mlp");
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            attn: OmniVoiceAttention::load(cfg, vb.pp("self_attn"), rotary_emb)?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            gate_proj: linear_no_bias(
                cfg.hidden_size,
                cfg.intermediate_size,
                &None,
                mlp_vb.pp("gate_proj"),
            )?,
            up_proj: linear_no_bias(
                cfg.hidden_size,
                cfg.intermediate_size,
                &None,
                mlp_vb.pp("up_proj"),
            )?,
            down_proj: linear_no_bias(
                cfg.intermediate_size,
                cfg.hidden_size,
                &None,
                mlp_vb.pp("down_proj"),
            )?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.input_layernorm.forward(xs)?;
        let xs = (xs + self.attn.forward(&h)?)?;
        let h = self.post_attention_layernorm.forward(&xs)?;
        let g = self.gate_proj.forward(&h)?.silu()?;
        let u = self.up_proj.forward(&h)?;
        xs + self.down_proj.forward(&(g * u)?)?
    }
}

/// Complete OmniVoice model: bidirectional Qwen3 denoiser + Higgs Audio v2 codec.
pub struct OmniVoiceModel {
    cfg: OmniVoiceConfig,
    text_embed: Embedding,
    audio_embeds: Vec<Embedding>,
    layers: Vec<OmniVoiceLayer>,
    norm: RmsNorm,
    audio_heads: Vec<Arc<dyn QuantMethod>>,
    codec: HiggsAudioV2Codec,
    duration_estimator: RuleDurationEstimator,
    device: Device,
}

impl OmniVoiceModel {
    pub fn load(cfg: &OmniVoiceConfig, vb: ShardedVarBuilder, device: &Device) -> Result<Self> {
        let llm = &cfg.llm_config;
        let llm_vb = vb.pp("llm");
        let text_embed = Embedding::new(
            llm_vb
                .pp("embed_tokens")
                .get((llm.vocab_size, llm.hidden_size), "weight")?,
            llm.hidden_size,
        );
        let mut audio_embeds = Vec::with_capacity(cfg.num_audio_codebooks);
        let mut audio_heads = Vec::with_capacity(cfg.num_audio_codebooks);
        for cb in 0..cfg.num_audio_codebooks {
            audio_embeds.push(Embedding::new(
                vb.pp("audio_embeddings")
                    .pp(cb)
                    .get((cfg.audio_vocab_size, llm.hidden_size), "weight")?,
                llm.hidden_size,
            ));
            audio_heads.push(linear_no_bias(
                llm.hidden_size,
                cfg.audio_vocab_size,
                &None,
                vb.pp("audio_heads").pp(cb),
            )?);
        }
        let dtype = text_embed.embeddings().dtype();
        let rotary_emb = Arc::new(RotaryEmbedding::new(
            llm.rope_theta,
            llm.head_dim,
            llm.max_position_embeddings,
            device,
            true,
            dtype,
        )?);
        let mut layers = Vec::with_capacity(llm.num_hidden_layers);
        for i in 0..llm.num_hidden_layers {
            layers.push(OmniVoiceLayer::load(
                llm,
                llm_vb.pp("layers").pp(i),
                Arc::clone(&rotary_emb),
            )?);
        }
        let norm = RmsNorm::new(llm.hidden_size, llm.rms_norm_eps, llm_vb.pp("norm"))?;
        let codec =
            HiggsAudioV2Codec::load(&cfg.audio_tokenizer, vb.pp("audio_tokenizer"), device)?;
        let duration_estimator = RuleDurationEstimator {
            frame_rate: cfg.audio_tokenizer.frame_rate(),
            ..RuleDurationEstimator::default()
        };
        Ok(Self {
            cfg: cfg.clone(),
            text_embed,
            audio_embeds,
            layers,
            norm,
            audio_heads,
            codec,
            duration_estimator,
            device: device.clone(),
        })
    }

    pub fn config(&self) -> &OmniVoiceConfig {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn codec(&self) -> &HiggsAudioV2Codec {
        &self.codec
    }

    /// `_prepare_embed_inputs`: merges Qwen3 text embeddings on `audio_mask == false`
    /// with the sum of the 8 per-codebook audio embeddings on `audio_mask == true`.
    fn prepare_embed_inputs(&self, input_ids: &[Vec<u32>], audio_mask: &[bool]) -> Result<Tensor> {
        let seq_len = audio_mask.len();
        let text_ids = Tensor::from_vec(input_ids[0].clone(), (1, seq_len), &self.device)?;
        let text_h = self.text_embed.forward(&text_ids)?;

        let mut audio_h = Tensor::zeros(text_h.shape(), text_h.dtype(), &self.device)?;
        for (cb, embed) in self.audio_embeds.iter().enumerate() {
            let masked_ids: Vec<u32> = input_ids[cb]
                .iter()
                .zip(audio_mask.iter())
                .map(|(&id, &is_audio)| if is_audio { id } else { 0 })
                .collect();
            let ids = Tensor::from_vec(masked_ids, (1, seq_len), &self.device)?;
            audio_h = (audio_h + embed.forward(&ids)?)?;
        }

        let mask_u8: Vec<u8> = audio_mask.iter().map(|&m| u8::from(m)).collect();
        let mask_t =
            Tensor::from_vec(mask_u8, (1, seq_len, 1), &self.device)?.expand(text_h.shape())?;
        mask_t.where_cond(&audio_h, &text_h)
    }

    /// Runs one bidirectional denoiser forward pass, returning logits `[num_codebooks, seq_len, audio_vocab_size]`.
    pub fn forward_logits(
        &self,
        input_ids: &[Vec<u32>],
        audio_mask: &[bool],
    ) -> Result<Vec<Tensor>> {
        let mut xs = self.prepare_embed_inputs(input_ids, audio_mask)?;
        for layer in &self.layers {
            xs = layer.forward(&xs)?;
        }
        let h = self.norm.forward(&xs)?;
        let mut logits = Vec::with_capacity(self.audio_heads.len());
        for head in &self.audio_heads {
            logits.push(head.forward(&h)?.squeeze(0)?);
        }
        Ok(logits)
    }

    /// Runs fixed-step masked-diffusion sampling with classifier-free guidance (cond/uncond),
    /// time-shifted cosine schedule, and confidence-based unmasking across all 8 codebooks.
    pub fn sample_codes(
        &self,
        cond_prompt: &OmniVoicePrompt,
        uncond_prompt: &OmniVoicePrompt,
        sampling: &OmniVoiceSampling,
        seed: u64,
    ) -> Result<Vec<Vec<u32>>> {
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        let num_cb = self.cfg.num_audio_codebooks;
        let audio_bins = self
            .cfg
            .audio_mask_id
            .min(self.cfg.audio_vocab_size.saturating_sub(1));
        let steps = sampling.num_step.max(1);
        let target_frames = cond_prompt.target_frames;
        let total_slots = num_cb * target_frames;

        let mut cond_ids = cond_prompt.input_ids.clone();
        let mut uncond_ids = uncond_prompt.input_ids.clone();
        let mut committed = vec![vec![false; target_frames]; num_cb];
        let mut remaining = total_slots;

        for step in 0..steps {
            // Time-shifted unmasking ratio.
            #[allow(clippy::cast_precision_loss)]
            let progress = (step + 1) as f32 / steps as f32;
            let t = progress.powf((1.0 - sampling.t_shift).max(0.05));
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let target_unmasked = ((t * total_slots as f32).ceil() as usize).min(total_slots);
            let k_unmask = if step + 1 == steps {
                remaining
            } else {
                target_unmasked
                    .saturating_sub(total_slots - remaining)
                    .min(remaining)
            };
            if k_unmask == 0 {
                continue;
            }

            let cond_logits = self.forward_logits(&cond_ids, &cond_prompt.audio_mask)?;
            let uncond_logits = if sampling.guidance_scale != 1.0 {
                Some(self.forward_logits(&uncond_ids, &uncond_prompt.audio_mask)?)
            } else {
                None
            };

            let mut candidates: Vec<(f32, usize, usize, u32)> = Vec::with_capacity(remaining);
            for cb in 0..num_cb {
                let c_mat = cond_logits[cb].to_dtype(DType::F32)?.to_vec2::<f32>()?;
                let u_mat = if let Some(ul) = &uncond_logits {
                    Some(ul[cb].to_dtype(DType::F32)?.to_vec2::<f32>()?)
                } else {
                    None
                };
                for t_idx in 0..target_frames {
                    if committed[cb][t_idx] {
                        continue;
                    }
                    let c_row = &c_mat[cond_prompt.target_start + t_idx];
                    let u_row = u_mat
                        .as_ref()
                        .map(|m| &m[uncond_prompt.target_start + t_idx]);
                    let mut best_id = 0usize;
                    let mut best_val = f32::NEG_INFINITY;
                    let mut max_logit = f32::NEG_INFINITY;
                    for bin in 0..audio_bins {
                        let logit = if let Some(ur) = u_row {
                            ur[bin] + sampling.guidance_scale * (c_row[bin] - ur[bin])
                        } else {
                            c_row[bin]
                        };
                        let noise = if sampling.class_temperature > 0.0 {
                            gumbel(&mut rng) * sampling.class_temperature
                        } else {
                            0.0
                        };
                        let score = logit + noise;
                        if score > best_val {
                            best_val = score;
                            best_id = bin;
                        }
                        if logit > max_logit {
                            max_logit = logit;
                        }
                    }
                    let pos_noise = if sampling.position_temperature > 0.0 {
                        gumbel(&mut rng) * sampling.position_temperature
                    } else {
                        0.0
                    };
                    #[allow(clippy::cast_possible_truncation)]
                    candidates.push((max_logit + pos_noise, cb, t_idx, best_id as u32));
                }
            }

            candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
            for &(_, cb, t_idx, code) in candidates.iter().take(k_unmask) {
                committed[cb][t_idx] = true;
                cond_ids[cb][cond_prompt.target_start + t_idx] = code;
                uncond_ids[cb][uncond_prompt.target_start + t_idx] = code;
                remaining -= 1;
            }
        }

        let mut codes = Vec::with_capacity(num_cb);
        for cb_row in &cond_ids {
            codes.push(
                cb_row[cond_prompt.target_start..cond_prompt.target_start + target_frames].to_vec(),
            );
        }
        Ok(codes)
    }

    /// Synthesizes mono PCM at the codec's sample rate (`24_000` Hz).
    pub fn synthesize(
        &self,
        req: &OmniVoiceRequest<'_>,
        sampling: &OmniVoiceSampling,
        seed: u64,
        ref_rms: Option<f32>,
    ) -> Result<Vec<f32>> {
        let ref_frames = req.ref_codes.and_then(|c| c.first()).map(Vec::len);
        let target_frames = if req.target_frames > 0 {
            req.target_frames
        } else {
            self.duration_estimator
                .estimate(req.text, req.ref_text, ref_frames)
        };
        let prompt_str = format_prompt_text(req);
        let text_ids = encode_text_ids(&prompt_str, self.cfg.llm_config.vocab_size);
        let uncond_ids = vec![1u32];
        #[allow(clippy::cast_possible_truncation)]
        let mask_id = self.cfg.audio_mask_id as u32;
        let cond_prompt = build_prompt(
            &text_ids,
            req.ref_codes,
            target_frames,
            self.cfg.num_audio_codebooks,
            mask_id,
        );
        let uncond_prompt = build_prompt(
            &uncond_ids,
            None,
            target_frames,
            self.cfg.num_audio_codebooks,
            mask_id,
        );
        let codes = self.sample_codes(&cond_prompt, &uncond_prompt, sampling, seed)?;
        let mut pcm = self.codec.decode_codes(&codes)?;
        if let Some(target_rms) = ref_rms {
            scale_to_rms(&mut pcm, target_rms);
        }
        Ok(pcm)
    }
}

fn gumbel(rng: &mut Isaac64Rng) -> f32 {
    let u: f32 = rng.random_range(1e-6_f32..1.0_f32);
    -(-u.ln()).ln()
}

/// Computes root-mean-square loudness of a PCM buffer.
pub fn rms(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = pcm.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    let out = (sum_sq / pcm.len() as f64).sqrt() as f32;
    out
}

/// Scales `pcm` in-place so its RMS matches `target_rms`, capped to avoid clipping spikes.
pub fn scale_to_rms(pcm: &mut [f32], target_rms: f32) {
    let cur = rms(pcm);
    if cur <= 1e-6 || target_rms <= 0.0 {
        return;
    }
    let gain = (target_rms / cur).clamp(0.1, 10.0);
    for s in pcm.iter_mut() {
        *s = (*s * gain).clamp(-1.0, 1.0);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use inference_quant::ShardedSafeTensors;

    fn zeros(shape: &[usize], device: &Device) -> Tensor {
        Tensor::zeros(shape, DType::F32, device).unwrap()
    }

    fn ones(shape: &[usize], device: &Device) -> Tensor {
        Tensor::ones(shape, DType::F32, device).unwrap()
    }

    fn tiny_cfg() -> OmniVoiceConfig {
        OmniVoiceConfig {
            llm_config: OmniVoiceLlmConfig {
                vocab_size: 256,
                hidden_size: 16,
                intermediate_size: 24,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: 2,
                head_dim: 8,
                max_position_embeddings: 64,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                tie_word_embeddings: false,
            },
            num_audio_codebooks: 2,
            audio_vocab_size: 9,
            audio_mask_id: 8,
            audio_codebook_weights: vec![8.0, 4.0],
            audio_tokenizer: HiggsCodecConfig {
                sample_rate: 24_000,
                hop_length: 8,
                num_codebooks: 2,
                codebook_size: 8,
                codebook_dim: 8,
                hidden_size: 16,
                ratios: vec![2, 2],
                semantic_hidden_size: Some(4),
            },
        }
    }

    fn tiny_vb(cfg: &OmniVoiceConfig, device: &Device) -> ShardedVarBuilder {
        let mut t = HashMap::new();
        let llm = &cfg.llm_config;
        t.insert(
            "llm.embed_tokens.weight".to_string(),
            zeros(&[llm.vocab_size, llm.hidden_size], device),
        );
        t.insert(
            "llm.norm.weight".to_string(),
            ones(&[llm.hidden_size], device),
        );
        for cb in 0..cfg.num_audio_codebooks {
            t.insert(
                format!("audio_embeddings.{cb}.weight"),
                zeros(&[cfg.audio_vocab_size, llm.hidden_size], device),
            );
            t.insert(
                format!("audio_heads.{cb}.weight"),
                zeros(&[cfg.audio_vocab_size, llm.hidden_size], device),
            );
        }
        let lp = "llm.layers.0";
        t.insert(
            format!("{lp}.input_layernorm.weight"),
            ones(&[llm.hidden_size], device),
        );
        t.insert(
            format!("{lp}.post_attention_layernorm.weight"),
            ones(&[llm.hidden_size], device),
        );
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            t.insert(
                format!("{lp}.self_attn.{name}.weight"),
                zeros(&[llm.hidden_size, llm.hidden_size], device),
            );
        }
        t.insert(
            format!("{lp}.self_attn.q_norm.weight"),
            ones(&[llm.head_dim], device),
        );
        t.insert(
            format!("{lp}.self_attn.k_norm.weight"),
            ones(&[llm.head_dim], device),
        );
        for name in ["gate_proj", "up_proj"] {
            t.insert(
                format!("{lp}.mlp.{name}.weight"),
                zeros(&[llm.intermediate_size, llm.hidden_size], device),
            );
        }
        t.insert(
            format!("{lp}.mlp.down_proj.weight"),
            zeros(&[llm.hidden_size, llm.intermediate_size], device),
        );

        // Higgs Audio v2 codec.
        let cc = &cfg.audio_tokenizer;
        for cb in 0..cc.num_codebooks {
            t.insert(
                format!("audio_tokenizer.quantizer.codebooks.{cb}.weight"),
                zeros(&[cc.codebook_size, cc.codebook_dim], device),
            );
        }
        t.insert(
            "audio_tokenizer.quantizer.in_proj.weight".to_string(),
            zeros(&[cc.codebook_dim, cc.hidden_size], device),
        );
        t.insert(
            "audio_tokenizer.quantizer.out_proj.weight".to_string(),
            zeros(&[cc.hidden_size, cc.codebook_dim], device),
        );
        t.insert(
            "audio_tokenizer.decoder.blocks.0.snake.alpha".to_string(),
            ones(&[1, 16, 1], device),
        );
        t.insert(
            "audio_tokenizer.decoder.blocks.0.conv.weight".to_string(),
            zeros(&[16, 16, 4], device),
        );
        t.insert(
            "audio_tokenizer.decoder.blocks.0.conv.bias".to_string(),
            zeros(&[16], device),
        );
        t.insert(
            "audio_tokenizer.decoder.blocks.1.snake.alpha".to_string(),
            ones(&[1, 16, 1], device),
        );
        t.insert(
            "audio_tokenizer.decoder.blocks.1.conv.weight".to_string(),
            zeros(&[16, 16, 4], device),
        );
        t.insert(
            "audio_tokenizer.decoder.blocks.1.conv.bias".to_string(),
            zeros(&[16], device),
        );
        t.insert(
            "audio_tokenizer.decoder.out_conv.weight".to_string(),
            zeros(&[1, 16, 7], device),
        );
        t.insert(
            "audio_tokenizer.decoder.out_conv.bias".to_string(),
            zeros(&[1], device),
        );
        t.insert(
            "audio_tokenizer.encoder.in_conv.weight".to_string(),
            zeros(&[16, 1, 7], device),
        );
        t.insert(
            "audio_tokenizer.encoder.in_conv.bias".to_string(),
            zeros(&[16], device),
        );
        for i in 0..2 {
            t.insert(
                format!("audio_tokenizer.encoder.blocks.{i}.conv.weight"),
                zeros(&[16, 16, 4], device),
            );
            t.insert(
                format!("audio_tokenizer.encoder.blocks.{i}.conv.bias"),
                zeros(&[16], device),
            );
            t.insert(
                format!("audio_tokenizer.encoder.blocks.{i}.snake.alpha"),
                ones(&[1, 16, 1], device),
            );
        }
        t.insert(
            "audio_tokenizer.semantic_proj.weight".to_string(),
            zeros(&[16, 20], device),
        );

        ShardedSafeTensors::wrap(t, DType::F32, device.clone())
    }

    #[test]
    fn duration_estimator_scales_with_reference_rate() {
        let est = RuleDurationEstimator::default();
        let base = est.estimate("hello world", None, None);
        assert!(base >= est.min_frames);
        let slow = est.estimate("hello world", Some("hello world"), Some(100));
        let fast = est.estimate("hello world", Some("hello world"), Some(25));
        assert!(slow > fast);
    }

    #[test]
    fn omnivoice_tiny_synthesize_and_codec_encode() {
        let device = Device::Cpu;
        let cfg = tiny_cfg();
        let vb = tiny_vb(&cfg, &device);
        let model = OmniVoiceModel::load(&cfg, vb, &device).unwrap();

        let ref_pcm = vec![0.1_f32; 16];
        let sem = zeros(&[1, 4, 4], &device);
        let ref_codes = model.codec().encode_pcm(&ref_pcm, Some(&sem)).unwrap();
        assert_eq!(ref_codes.len(), 2);
        assert_eq!(ref_codes[0].len(), 4);

        let req = OmniVoiceRequest {
            text: "hi",
            language: Some("en"),
            instructions: Some("whisper"),
            ref_text: Some("ref"),
            ref_codes: Some(&ref_codes),
            target_frames: 4,
        };
        let sampling = OmniVoiceSampling {
            num_step: 2,
            guidance_scale: 1.5,
            class_temperature: 0.0,
            position_temperature: 0.0,
            t_shift: 0.1,
            top_k: None,
        };
        let pcm = model
            .synthesize(&req, &sampling, 42, Some(rms(&ref_pcm)))
            .unwrap();
        assert_eq!(pcm.len(), 16);
    }
}
