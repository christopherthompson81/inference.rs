//! Chatterbox TTS (`ResembleAI/chatterbox`): T3 Llama-backbone speech-token LM with
//! `AlignmentStreamAnalyzer` EOS guarding, followed by the S3Gen flow-matching
//! token-to-mel decoder and HiFT ISTFT vocoder at 24 kHz.

pub mod alignment;
pub mod config;
pub mod s3gen;
pub mod t3;

use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Result, Tensor};

pub use alignment::AlignmentStreamAnalyzer;
pub use config::{ChatterboxConfig, ChatterboxSampling, S3GenConfig, T3Config};
pub use s3gen::S3GenModel;
pub use t3::T3Model;

/// Combined Chatterbox synthesis model: T3 + S3Gen.
pub struct ChatterboxModel {
    cfg: ChatterboxConfig,
    t3: T3Model,
    s3gen: S3GenModel,
    device: Device,
}

impl ChatterboxModel {
    pub fn load(cfg: &ChatterboxConfig, vb: ShardedVarBuilder, device: &Device) -> Result<Self> {
        let t3 = T3Model::load(&cfg.t3, vb.pp("t3"), device)?;
        let s3gen = S3GenModel::load(&cfg.s3gen, vb.pp("s3gen"), device)?;
        Ok(Self {
            cfg: cfg.clone(),
            t3,
            s3gen,
            device: device.clone(),
        })
    }

    pub fn config(&self) -> &ChatterboxConfig {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn t3(&self) -> &T3Model {
        &self.t3
    }

    pub fn s3gen(&self) -> &S3GenModel {
        &self.s3gen
    }

    /// Encodes text into token IDs bounded by `t3.text_tokens_dict_size` using a
    /// byte-level fallback when no external tokenizer is provided.
    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        let cap = self.cfg.t3.text_tokens_dict_size.saturating_sub(1).max(1);
        #[allow(clippy::cast_possible_truncation)]
        let out: Vec<u32> = text
            .bytes()
            .map(|b| (usize::from(b) % cap + 1) as u32)
            .collect();
        if out.is_empty() { vec![1] } else { out }
    }

    /// Synthesizes mono 24 kHz PCM from `text` using optional speaker embedding,
    /// reference prompt speech tokens, and CAMPPlus x-vector.
    pub fn synthesize(
        &self,
        text: &str,
        speaker_embed: Option<&Tensor>,
        prompt_tokens: Option<&[u32]>,
        xvector: Option<&Tensor>,
        sampling: &ChatterboxSampling,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let text_ids = self.encode_text(text);
        let default_spk;
        let spk = if let Some(s) = speaker_embed {
            s
        } else {
            default_spk =
                Tensor::zeros((self.cfg.t3.speaker_embed_size,), DType::F32, &self.device)?;
            &default_spk
        };
        let default_xvec;
        let xvec = if let Some(x) = xvector {
            x
        } else {
            default_xvec = Tensor::zeros((self.cfg.s3gen.xvector_dim,), DType::F32, &self.device)?;
            &default_xvec
        };
        let tokens = self
            .t3
            .generate(&text_ids, spk, prompt_tokens, sampling, seed)?;
        self.s3gen
            .synthesize(&tokens, xvec, sampling.cfm_steps, sampling.cfg_weight, None)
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

    fn tiny_cfg() -> ChatterboxConfig {
        ChatterboxConfig {
            t3: T3Config {
                hidden_size: 16,
                intermediate_size: 24,
                num_hidden_layers: 2,
                num_attention_heads: 2,
                head_dim: 8,
                text_tokens_dict_size: 32,
                speech_tokens_dict_size: 16,
                start_speech_token: 14,
                stop_speech_token: 15,
                max_text_tokens: 32,
                max_speech_tokens: 32,
                speaker_embed_size: 8,
                perceiver_query_tokens: 2,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                alignment_layer: Some(1),
            },
            s3gen: S3GenConfig {
                speech_vocab_size: 16,
                hidden_size: 12,
                num_cfm_layers: 1,
                n_mels: 8,
                xvector_dim: 6,
                sample_rate: 24_000,
                hop_size: 4,
                istft_n_fft: 16,
                cfm_steps: 2,
                meanflow: false,
            },
        }
    }

    fn tiny_vb(cfg: &ChatterboxConfig, device: &Device) -> ShardedVarBuilder {
        let mut t = HashMap::new();
        let t3 = &cfg.t3;
        t.insert(
            "t3.text_emb.weight".to_string(),
            zeros(&[t3.text_tokens_dict_size, t3.hidden_size], device),
        );
        t.insert(
            "t3.text_pos_emb.weight".to_string(),
            zeros(&[t3.max_text_tokens, t3.hidden_size], device),
        );
        t.insert(
            "t3.speech_emb.weight".to_string(),
            zeros(&[t3.speech_tokens_dict_size, t3.hidden_size], device),
        );
        t.insert(
            "t3.speech_pos_emb.weight".to_string(),
            zeros(&[t3.max_speech_tokens, t3.hidden_size], device),
        );
        t.insert(
            "t3.speaker_proj.weight".to_string(),
            zeros(&[t3.hidden_size, t3.speaker_embed_size], device),
        );
        t.insert(
            "t3.emotion_proj.weight".to_string(),
            zeros(&[t3.hidden_size, 1], device),
        );
        t.insert(
            "t3.perceiver.queries".to_string(),
            zeros(&[1, t3.perceiver_query_tokens, t3.hidden_size], device),
        );
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            t.insert(
                format!("t3.perceiver.{name}.weight"),
                zeros(&[t3.hidden_size, t3.hidden_size], device),
            );
        }
        for i in 0..t3.num_hidden_layers {
            let lp = format!("t3.layers.{i}");
            t.insert(
                format!("{lp}.input_layernorm.weight"),
                ones(&[t3.hidden_size], device),
            );
            t.insert(
                format!("{lp}.post_attention_layernorm.weight"),
                ones(&[t3.hidden_size], device),
            );
            for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                t.insert(
                    format!("{lp}.self_attn.{name}.weight"),
                    zeros(&[t3.hidden_size, t3.hidden_size], device),
                );
            }
            for name in ["gate_proj", "up_proj"] {
                t.insert(
                    format!("{lp}.mlp.{name}.weight"),
                    zeros(&[t3.intermediate_size, t3.hidden_size], device),
                );
            }
            t.insert(
                format!("{lp}.mlp.down_proj.weight"),
                zeros(&[t3.hidden_size, t3.intermediate_size], device),
            );
        }
        t.insert(
            "t3.norm.weight".to_string(),
            ones(&[t3.hidden_size], device),
        );
        t.insert(
            "t3.speech_head.weight".to_string(),
            zeros(&[t3.speech_tokens_dict_size, t3.hidden_size], device),
        );

        let s3 = &cfg.s3gen;
        t.insert(
            "s3gen.token_emb.weight".to_string(),
            zeros(&[s3.speech_vocab_size, s3.hidden_size], device),
        );
        t.insert(
            "s3gen.upsample_proj.weight".to_string(),
            zeros(&[s3.hidden_size * 2, s3.hidden_size], device),
        );
        t.insert(
            "s3gen.xvec_proj.weight".to_string(),
            zeros(&[s3.hidden_size, s3.xvector_dim], device),
        );
        t.insert(
            "s3gen.time_proj.weight".to_string(),
            zeros(&[s3.hidden_size, 1], device),
        );
        t.insert(
            "s3gen.cfm_in.weight".to_string(),
            zeros(&[s3.hidden_size, s3.n_mels + s3.hidden_size], device),
        );
        t.insert(
            "s3gen.cfm_blocks.0.norm.weight".to_string(),
            ones(&[s3.hidden_size], device),
        );
        t.insert(
            "s3gen.cfm_blocks.0.in_proj.weight".to_string(),
            zeros(&[s3.hidden_size * 2, s3.hidden_size], device),
        );
        t.insert(
            "s3gen.cfm_blocks.0.out_proj.weight".to_string(),
            zeros(&[s3.hidden_size, s3.hidden_size * 2], device),
        );
        t.insert(
            "s3gen.cfm_out.weight".to_string(),
            zeros(&[s3.n_mels, s3.hidden_size], device),
        );
        let n_bins = s3.istft_n_fft / 2 + 1;
        t.insert(
            "s3gen.hift_proj.weight".to_string(),
            zeros(&[n_bins * 2, s3.n_mels], device),
        );

        ShardedSafeTensors::wrap(t, DType::F32, device.clone())
    }

    #[test]
    fn alignment_analyzer_stops_on_long_tail_and_repetition() {
        let mut a = AlignmentStreamAnalyzer::new(2);
        let end_attn = [0.1_f32, 0.9];
        let mut stopped = false;
        for _ in 0..16 {
            if a.step(&end_attn, 5) {
                stopped = true;
                break;
            }
        }
        assert!(stopped);
        assert!(a.is_completed());
    }

    #[test]
    fn chatterbox_tiny_synthesize() {
        let device = Device::Cpu;
        let cfg = tiny_cfg();
        let vb = tiny_vb(&cfg, &device);
        let model = ChatterboxModel::load(&cfg, vb, &device).unwrap();
        let sampling = ChatterboxSampling {
            max_new_tokens: 4,
            cfg_weight: 0.5,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.05,
            repetition_penalty: 1.2,
            exaggeration: 0.5,
            cfm_steps: 2,
        };
        let pcm = model
            .synthesize("hello", None, Some(&[1, 2, 3]), None, &sampling, 7)
            .unwrap();
        assert!(!pcm.is_empty());
    }
}
