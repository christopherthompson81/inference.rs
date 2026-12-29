//! `config.json` of a VoxCPM2 checkpoint, and its sampling.

use inference_nn::decoder::{DecoderSpec, EMBEDS_ONLY, RopeKind};
use inference_nn::layers::{Activation, PhiRopeConfig, PhiRopeScalingConfig, ScaledRopeType};

pub const ARCHITECTURE: &str = "voxcpm2";

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct RopeScaling {
    pub short_factor: Vec<f64>,
    pub original_max_position_embeddings: usize,
}

/// The language model, whose heads and norms every stack of the model shares.
#[derive(Clone, Debug, inference_json::FromJson)]
pub struct LmConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub kv_channels: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub rope_scaling: RopeScaling,
    pub use_mup: bool,
}

/// The stacks that read and draw one patch.
#[derive(Clone, Debug, inference_json::FromJson)]
pub struct LocalConfig {
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub kv_channels: usize,
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct VaeConfig {
    pub encoder_dim: usize,
    pub encoder_rates: Vec<usize>,
    pub latent_dim: usize,
    pub decoder_dim: usize,
    pub decoder_rates: Vec<usize>,
    pub sr_bin_boundaries: Vec<usize>,
    pub sample_rate: usize,
    pub out_sample_rate: usize,
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct VoxCpm2Config {
    pub architecture: String,
    pub lm_config: LmConfig,
    pub patch_size: usize,
    pub feat_dim: usize,
    pub scalar_quantization_latent_dim: usize,
    pub scalar_quantization_scale: usize,
    pub residual_lm_num_layers: usize,
    pub residual_lm_no_rope: bool,
    pub encoder_config: LocalConfig,
    pub dit_config: LocalConfig,
    pub audio_vae_config: VaeConfig,
    /// Positions of the prompt and the speech together.
    pub max_length: usize,
}

impl VoxCpm2Config {
    pub fn from_json(json: &str) -> anyhow::Result<Self> {
        let cfg: Self = serde_json::from_str(json)?;
        anyhow::ensure!(cfg.architecture == ARCHITECTURE, "not a VoxCPM2 config");
        let lm = &cfg.lm_config;
        anyhow::ensure!(
            !lm.use_mup && cfg.residual_lm_no_rope,
            "a VoxCPM2 with scaled residuals (`use_mup`) or positions in its residual language model is not supported"
        );
        anyhow::ensure!(
            lm.max_position_embeddings <= lm.rope_scaling.original_max_position_embeddings,
            "a VoxCPM2 with a context past its RoPE's original one is not supported"
        );
        anyhow::ensure!(
            cfg.feat_dim == cfg.audio_vae_config.latent_dim,
            "VoxCPM2 speaks latents of its codec's width, not {} for {}",
            cfg.feat_dim,
            cfg.audio_vae_config.latent_dim
        );
        Ok(cfg)
    }

    fn rope(&self, positions: usize) -> RopeKind {
        let lm = &self.lm_config;
        let factors = &lm.rope_scaling.short_factor;
        RopeKind::Phi(PhiRopeConfig {
            rope_scaling: Some(PhiRopeScalingConfig::Classic {
                short_factor: factors.clone(),
                long_factor: factors.clone(),
                scaling_type: ScaledRopeType::Su,
            }),
            scaling_attn_factor: None,
            max_position_embeddings: positions,
            original_max_position_embeddings: positions,
            rope_theta: lm.rope_theta,
            head_dim: lm.kv_channels,
            partial_rotary_factor: None,
        })
    }

    /// The language model that reads text and speech.
    pub fn base_lm(&self) -> DecoderSpec {
        let lm = &self.lm_config;
        DecoderSpec {
            vocab_size: lm.vocab_size,
            hidden_size: lm.hidden_size,
            intermediate_size: lm.intermediate_size,
            num_heads: lm.num_attention_heads,
            num_kv_heads: lm.num_key_value_heads,
            head_dim: lm.kv_channels,
            hidden_act: Activation::Silu,
            rms_norm_eps: lm.rms_norm_eps,
            rope: self.rope(self.max_length),
            max_position_embeddings: self.max_length,
            layer_windows: vec![None; lm.num_hidden_layers],
            ..Default::default()
        }
    }

    /// The one after it, which hears what the first one's rounded states leave out.
    pub fn residual_lm(&self) -> DecoderSpec {
        DecoderSpec {
            vocab_size: EMBEDS_ONLY,
            rope: RopeKind::default(),
            no_rope_layers: (0..self.residual_lm_num_layers).collect(),
            layer_windows: vec![None; self.residual_lm_num_layers],
            ..self.base_lm()
        }
    }

    /// A stack over the `positions` around one patch.
    pub fn local(&self, local: &LocalConfig, positions: usize) -> DecoderSpec {
        DecoderSpec {
            vocab_size: EMBEDS_ONLY,
            hidden_size: local.hidden_dim,
            intermediate_size: local.ffn_dim,
            num_heads: local.num_heads,
            head_dim: local.kv_channels,
            rope: self.rope(positions),
            max_position_embeddings: positions,
            layer_windows: vec![None; local.num_layers],
            ..self.base_lm()
        }
    }
}

/// How the speech is drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxCpm2Sampling {
    /// The flow's steps for a patch.
    pub steps: usize,
    /// Classifier-free guidance; 1 has none.
    pub guidance_scale: f32,
    /// Scales the noise a patch starts from; 0 says the same for every seed.
    pub temperature: f32,
    /// Caps the 160 ms patches, below the length the text allows.
    pub max_patches: usize,
}

impl Default for VoxCpm2Sampling {
    // the package's `VoxCPM.generate`
    fn default() -> Self {
        Self {
            steps: 10,
            guidance_scale: 2.0,
            temperature: 1.0,
            max_patches: 4096,
        }
    }
}
