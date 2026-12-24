//! `config.json` of an OmniVoice checkpoint, and its sampling.

pub const MODEL_TYPE: &str = "omnivoice";

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct RopeParameters {
    pub rope_theta: f64,
}

/// The Qwen3 the model denoises with.
#[derive(Clone, Debug, inference_json::FromJson)]
pub struct LlmConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_act: crate::layers::Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_parameters: RopeParameters,
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct OmniVoiceConfig {
    pub model_type: String,
    pub llm_config: LlmConfig,
    pub num_audio_codebook: usize,
    pub audio_vocab_size: usize,
    pub audio_mask_id: u32,
}

impl OmniVoiceConfig {
    pub fn from_json(json: &str) -> anyhow::Result<Self> {
        let cfg: Self = serde_json::from_str(json)?;
        anyhow::ensure!(cfg.model_type == MODEL_TYPE, "not an OmniVoice config");
        anyhow::ensure!(
            cfg.audio_mask_id as usize + 1 == cfg.audio_vocab_size,
            "OmniVoice's mask is its last audio code, not {} of {}",
            cfg.audio_mask_id,
            cfg.audio_vocab_size
        );
        Ok(cfg)
    }
}

/// How the masked frames are filled in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OmniVoiceSampling {
    /// Passes over the whole utterance, each committing the codes it is surest of.
    pub steps: usize,
    /// Classifier-free guidance; 0 leaves it out.
    pub guidance_scale: f32,
    /// Below 1 commits fewer codes in the first passes.
    pub t_shift: f32,
    /// What a code's score loses for each codebook before its own, so the coarse ones settle first.
    pub layer_penalty: f32,
    /// Noise in which codes are committed first; 0 has none, and the speech is then the same for every seed.
    pub position_temperature: f32,
}

impl Default for OmniVoiceSampling {
    // the package's `OmniVoiceGenerationConfig`
    fn default() -> Self {
        Self {
            steps: 32,
            guidance_scale: 2.0,
            t_shift: 0.1,
            layer_penalty: 5.0,
            position_temperature: 5.0,
        }
    }
}
