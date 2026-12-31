//! The configs of MiniMax-Music3's parts, and how a song is drawn.

use inference_nn::decoder::{DecoderSpec, EMBEDS_ONLY, ModuleNames, NormKind, NormNames, RopeKind};
use inference_quant::StoredPart;

use crate::layers::Activation;
use crate::stack::Qwen3Stack;
use crate::utils::Likeliest;

pub const MODEL_TYPE: &str = "minimax_music3";
const DEPTH_EPS: f64 = 1e-6;
const FLOW_EPS: f64 = 1e-5;
const FLOW_ROPE_BASE: f32 = 10_000.0;
/// The time, a token before the latents.
pub const TIMES: usize = 1;

/// The depth decoder's attention, by the names the shared stack has for it.
pub const DEPTH_PARTS: [StoredPart; 3] = [
    StoredPart::whole("q_proj", "to_q"),
    StoredPart::whole("k_proj", "to_k"),
    StoredPart::whole("v_proj", "to_v"),
];
/// The flow's layers likewise: `ff_in` has the values in its first half and their gate in its second.
pub const FLOW_PARTS: [StoredPart; 6] = [
    StoredPart::whole("q_proj", "to_q"),
    StoredPart::whole("k_proj", "to_k"),
    StoredPart::whole("v_proj", "to_v"),
    StoredPart {
        module: "up_proj",
        within: "ff_in",
        index: 0,
        of: 2,
        runs: 1,
    },
    StoredPart {
        module: "gate_proj",
        within: "ff_in",
        index: 1,
        of: 2,
        runs: 1,
    },
    StoredPart::whole("down_proj", "ff_out"),
];

/// Whether `config.json` is MiniMax-Music3's.
pub fn is_config(json: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(json)
        .is_ok_and(|config| config["model_type"] == MODEL_TYPE)
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct WriterRope {
    pub rope_theta: f64,
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct WriterConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub rope_parameters: WriterRope,
    pub max_position_embeddings: usize,
}

impl WriterConfig {
    pub fn spec(&self) -> DecoderSpec {
        Qwen3Stack {
            layers: self.num_hidden_layers,
            hidden: self.hidden_size,
            intermediate: self.intermediate_size,
            heads: self.num_attention_heads,
            kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            act: Activation::Silu,
            eps: self.rms_norm_eps,
            theta: self.rope_parameters.rope_theta,
            max_positions: self.max_position_embeddings,
            vocab: self.vocab_size,
        }
        .spec(ModuleNames::HF.embed_tokens, None)
    }
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct DepthConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    /// The codes of each residual codebook.
    pub audio_vocab_size: usize,
    /// The semantic code's among them.
    pub num_codebooks: usize,
    pub max_position_embeddings: usize,
}

impl DepthConfig {
    pub fn spec(&self) -> DecoderSpec {
        DecoderSpec {
            vocab_size: EMBEDS_ONLY,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_attention_heads,
            head_dim: self.hidden_size / self.num_attention_heads,
            hidden_act: Activation::Silu,
            rms_norm_eps: DEPTH_EPS,
            max_position_embeddings: self.max_position_embeddings,
            layer_windows: vec![None; self.num_layers],
            no_rope_layers: (0..self.num_layers).collect(),
            learned_positions: Some("pos_embedding"),
            o_proj_name: Some("to_out"),
            module_names: ModuleNames {
                self_attn: "attn",
                ffn: "",
                ..ModuleNames::HF
            },
            ..Default::default()
        }
    }
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct ConditionConfig {
    pub condition_hidden_dim: usize,
    pub num_condition_layers: usize,
    pub out_dim: usize,
    pub input_sampling_rate: usize,
    pub input_hop_length: usize,
    pub output_sampling_rate: usize,
    pub output_hop_length: usize,
}

impl ConditionConfig {
    /// The latents that `frames` of codes last.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    #[allow(clippy::cast_sign_loss)]
    pub fn latents(&self, frames: usize) -> usize {
        let samples = frames as f64 * self.output_sampling_rate as f64
            / self.input_sampling_rate as f64
            * self.input_hop_length as f64;
        ((samples / self.output_hop_length as f64) as usize).max(1)
    }
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct FlowConfig {
    pub in_channels: usize,
    pub condition_dim: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub ff_inner_dim: usize,
    /// The features of a head that rotate.
    pub rotary_dim: usize,
    pub fourier_embedding_dim: usize,
}

impl FlowConfig {
    pub fn width(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Layers that read at most `positions`.
    pub fn spec(&self, positions: usize) -> DecoderSpec {
        DecoderSpec {
            vocab_size: EMBEDS_ONLY,
            hidden_size: self.width(),
            intermediate_size: self.ff_inner_dim,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_attention_heads,
            head_dim: self.attention_head_dim,
            hidden_act: Activation::Silu,
            rms_norm_eps: FLOW_EPS,
            rope: RopeKind::Partial {
                theta: FLOW_ROPE_BASE,
                rotary_dim: self.rotary_dim,
                is_gpt_neox: Some(true),
            },
            max_position_embeddings: positions,
            layer_windows: vec![None; self.num_layers],
            o_proj_name: Some("to_out.0"),
            mlp_bias: true,
            norm: NormKind::Layer,
            last_norm_kind: Some(NormKind::Absent),
            norm_names: NormNames {
                input: Some("norm1"),
                pre_ffn: Some("norm2"),
                ..NormNames::PRE
            },
            module_names: ModuleNames {
                layers: "transformer_blocks",
                self_attn: "attn",
                ffn: "",
                ..ModuleNames::HF
            },
            ..Default::default()
        }
    }
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct VocoderConfig {
    /// Of both channels.
    pub latent_channels: usize,
    pub decoder_input_dim: usize,
    pub decoder_hidden_dim: usize,
    pub upsampling_ratios: Vec<usize>,
    pub sampling_rate: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MiniMaxMusic3Sampling {
    /// What a frame's codes are drawn from.
    pub among: Likeliest,
    /// The most frames, 25 a second; none is as many as the model can write after the prompt.
    pub max_frames: Option<usize>,
    /// The flow's Euler steps.
    pub steps: usize,
    /// Classifier-free guidance of the flow; 1 has none.
    pub guidance_scale: f32,
}

impl Default for MiniMaxMusic3Sampling {
    // diffusers' MiniMaxMusic3 blocks
    fn default() -> Self {
        Self {
            among: Likeliest {
                temperature: 1.0,
                top_k: 50,
                top_p: 1.0,
                least: 1,
            },
            max_frames: None,
            steps: 30,
            guidance_scale: 1.7,
        }
    }
}
