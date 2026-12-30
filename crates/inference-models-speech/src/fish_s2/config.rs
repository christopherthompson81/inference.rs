//! Fish Audio S2 Pro's config, and how its speech is drawn.

use inference_nn::decoder::{DecoderSpec, EMBEDS_ONLY, ModuleNames, NormNames, QkNorm, RopeKind};
use inference_nn::moe::ExpertProjNames;

use crate::layers::Activation;

pub const MODEL_TYPE: &str = "fish_qwen3_omni";

/// How a checkpoint names and stores the layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// The published one: q, k and v in one projection, rotated in adjacent pairs.
    Fish,
    /// Llama's, which llama.cpp's converter turns them into.
    Llama,
}

/// One of the two language models.
#[derive(Clone, Debug, PartialEq, inference_json::FromJson)]
pub struct StackConfig {
    pub dim: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_local_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub norm_eps: f64,
    pub rope_base: f64,
    pub max_seq_len: usize,
    pub vocab_size: usize,
    #[serde(default)]
    pub attention_qk_norm: bool,
    /// The codes of a frame, in the audio decoder's config alone.
    #[serde(default)]
    pub num_codebooks: usize,
}

#[derive(Clone, Debug, PartialEq, inference_json::FromJson)]
pub struct FishS2Config {
    pub model_type: String,
    pub text_config: StackConfig,
    pub audio_decoder_config: StackConfig,
    pub semantic_start_token_id: usize,
    pub eos_token_id: usize,
}

impl FishS2Config {
    pub fn from_json(json: &str) -> anyhow::Result<Self> {
        let cfg: Self = serde_json::from_str(json)?;
        anyhow::ensure!(
            cfg.model_type == MODEL_TYPE,
            "`{}` is not a Fish Audio S2 model",
            cfg.model_type
        );
        cfg.checked()
    }

    pub(super) fn checked(self) -> anyhow::Result<Self> {
        let (text, audio) = (&self.text_config, &self.audio_decoder_config);
        anyhow::ensure!(
            text.dim == audio.dim,
            "a Fish Audio S2 whose audio decoder is {} wide and its language model {} is not supported",
            audio.dim,
            text.dim
        );
        anyhow::ensure!(
            audio.num_codebooks > 1 && audio.num_codebooks <= audio.max_seq_len,
            "a Fish Audio S2 frame has {} codes, and its audio decoder {} positions",
            audio.num_codebooks,
            audio.max_seq_len
        );
        anyhow::ensure!(
            self.semantic_start_token_id + audio.vocab_size <= text.vocab_size
                && self.eos_token_id < text.vocab_size,
            "the semantic tokens lie past the vocabulary"
        );
        Ok(self)
    }
}

impl StackConfig {
    pub(super) fn spec(&self, layout: Layout, embeds_text: bool) -> DecoderSpec {
        let fish = layout == Layout::Fish;
        DecoderSpec {
            vocab_size: if embeds_text {
                self.vocab_size
            } else {
                EMBEDS_ONLY
            },
            hidden_size: self.dim,
            intermediate_size: self.intermediate_size,
            num_heads: self.n_head,
            num_kv_heads: self.n_local_heads,
            head_dim: self.head_dim,
            hidden_act: Activation::Silu,
            rms_norm_eps: self.norm_eps,
            #[allow(clippy::cast_possible_truncation)]
            rope: RopeKind::Default {
                theta: self.rope_base as f32,
            },
            adjacent_rope: fish,
            max_position_embeddings: self.max_seq_len,
            qk_norm: self.attention_qk_norm.then_some(QkNorm::BEFORE_ROPE),
            fused_qkv: fish,
            o_proj_name: fish.then_some("wo"),
            norm_names: if fish {
                NormNames {
                    input: Some("attention_norm"),
                    pre_ffn: Some("ffn_norm"),
                    ..NormNames::PRE
                }
            } else {
                NormNames::PRE
            },
            module_names: if fish {
                ModuleNames {
                    embed_tokens: "embeddings",
                    self_attn: "attention",
                    qkv_proj: "wqkv",
                    ffn: "feed_forward",
                    mlp: ExpertProjNames::MIXTRAL,
                    ..ModuleNames::HF
                }
            } else {
                ModuleNames::HF
            },
            layer_windows: vec![None; self.n_layer],
            ..Default::default()
        }
    }
}

/// How the first code of a frame is drawn; the others are the likeliest ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FishS2Sampling {
    /// 0 takes the likeliest.
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    /// These stand in when one of the last few codes came twice.
    pub repeat_temperature: f32,
    pub repeat_top_p: f32,
    /// Makes the codes of the last frames less likely.
    pub repetition_penalty: f32,
    /// Caps the 46 ms frames, below the length the text allows.
    pub max_frames: usize,
}

impl Default for FishS2Sampling {
    // llama.cpp's
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_p: 0.8,
            top_k: 30,
            repeat_temperature: 1.0,
            repeat_top_p: 0.9,
            repetition_penalty: 1.1,
            max_frames: 32768,
        }
    }
}
