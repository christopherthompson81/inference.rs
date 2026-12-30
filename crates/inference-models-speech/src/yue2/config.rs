//! `config.json` of a YuE2 checkpoint and of its audio decoder, and how a song is drawn.

use inference_nn::decoder::{DecoderSpec, EMBEDS_ONLY, ModuleNames, NormNames};

use crate::ScoreMode;
use crate::layers::Activation;
use crate::stack::Qwen3Stack;
use crate::utils::Likeliest;

pub const MODEL_TYPE: &str = "yue2";
const VAE_MODEL_TYPE: &str = "yue2_vae";
const VAE_LATENTS: &str = "vae";
// what the publisher keeps of the codes' likeliest without a score, whatever their mass
const LEAST_WITHOUT_SCORE: usize = 3;

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct Yue2Config {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    pub latent_type: String,
    pub latent_dim: usize,
    pub max_latent_frames: usize,
    pub timestep_shift: f64,
}

impl Yue2Config {
    pub fn from_json(json: &str) -> anyhow::Result<Self> {
        let cfg: Self = serde_json::from_str(json)?;
        anyhow::ensure!(cfg.model_type == MODEL_TYPE, "not a YuE2 config");
        anyhow::ensure!(
            cfg.latent_type == VAE_LATENTS,
            "a YuE2 of `{}` latents is not supported",
            cfg.latent_type
        );
        Ok(cfg)
    }

    fn stack(&self) -> Qwen3Stack {
        Qwen3Stack {
            layers: self.num_hidden_layers,
            hidden: self.hidden_size,
            intermediate: self.intermediate_size,
            heads: self.num_attention_heads,
            kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            act: Activation::Silu,
            eps: self.rms_norm_eps,
            theta: self.rope_theta,
            max_positions: self.max_position_embeddings,
            vocab: self.vocab_size,
        }
    }

    /// The layers that write the score and the song's codes.
    pub fn writer(&self) -> DecoderSpec {
        self.stack().spec(ModuleNames::HF.embed_tokens, None)
    }

    /// The layers beside them that move the latents, reading the writer's keys and values.
    pub fn flow(&self) -> DecoderSpec {
        DecoderSpec {
            vocab_size: EMBEDS_ONLY,
            module_names: ModuleNames {
                self_attn: "nar_self_attn",
                ffn: "nar_mlp",
                ..ModuleNames::HF
            },
            norm_names: NormNames {
                input: Some("nar_input_layernorm"),
                pre_ffn: Some("nar_pre_mlp_layernorm"),
                ..NormNames::PRE
            },
            ..self.writer()
        }
    }
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct VaeDecoderConfig {
    pub out_channels: usize,
    pub channels: usize,
    pub latent_dim: usize,
    pub c_mults: Vec<usize>,
    /// From the samples to the latents.
    pub strides: Vec<usize>,
    pub use_snake: bool,
    pub final_tanh: bool,
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct VaeConfig {
    pub model_type: String,
    pub decoder_config: VaeDecoderConfig,
    pub sample_rate: usize,
    pub downsampling_ratio: usize,
    /// Latents decoded on each side of a tile for it to come out as it would of the whole song.
    pub decode_halo_frames: usize,
}

impl VaeConfig {
    pub fn from_json(json: &str) -> anyhow::Result<Self> {
        let cfg: Self = serde_json::from_str(json)?;
        anyhow::ensure!(
            cfg.model_type == VAE_MODEL_TYPE,
            "not a YuE2 audio decoder's config"
        );
        let decoder = &cfg.decoder_config;
        let doubling = (0..decoder.strides.len()).map(|i| 1 << i);
        anyhow::ensure!(
            decoder.use_snake
                && !decoder.final_tanh
                && decoder.c_mults.iter().copied().eq(doubling),
            "a YuE2 audio decoder without Snake, with a last tanh or whose blocks do not double is not supported"
        );
        anyhow::ensure!(
            decoder.strides.iter().product::<usize>() == cfg.downsampling_ratio,
            "the YuE2 audio decoder's strides are not its `downsampling_ratio`"
        );
        Ok(cfg)
    }
}

/// How one kind of token is drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draw {
    pub among: Likeliest,
    /// Divides the likelihood of each of the last `penalty_window` tokens.
    pub repetition_penalty: f32,
    pub penalty_window: usize,
    /// Before these the end is not drawn.
    pub min_tokens: usize,
    pub max_tokens: usize,
}

impl Draw {
    /// The codes' draw in `mode`.
    pub fn for_mode(mut self, mode: ScoreMode) -> Self {
        if mode == ScoreMode::Off {
            self.among.least = LEAST_WITHOUT_SCORE;
        }
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yue2Sampling {
    pub score: Draw,
    /// The song's codes, 25 a second.
    pub codes: Draw,
    /// The flow's midpoint steps.
    pub steps: usize,
    /// Classifier-free guidance of the codes; 1 has none, unset is what the score mode takes.
    pub guidance_scale: Option<f32>,
}

impl Default for Yue2Sampling {
    // yue2_generation_config.json
    fn default() -> Self {
        Self {
            score: Draw {
                among: Likeliest {
                    temperature: 0.7,
                    top_k: 30,
                    top_p: 0.9,
                    least: 1,
                },
                repetition_penalty: 1.005,
                penalty_window: 100,
                min_tokens: 32,
                max_tokens: 4096,
            },
            codes: Draw {
                among: Likeliest {
                    temperature: 1.0,
                    top_k: 100,
                    top_p: 0.95,
                    least: 1,
                },
                repetition_penalty: 1.2,
                penalty_window: 50,
                min_tokens: 200,
                max_tokens: 9000,
            },
            steps: 32,
            guidance_scale: None,
        }
    }
}
