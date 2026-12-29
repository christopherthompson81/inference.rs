//! `config.json` of a ZONOS3-Mini checkpoint and of its codec, and its sampling.

use inference_nn::gdn::GdnConfig;
use inference_quant::QuantizedConfig;

pub const MODEL_TYPE: &str = "zonos3_mini";
const CODEC_TYPE: &str = "zac";
// the generation config's settings of the repetition penalty
const PENALIZED_FRAMES: usize = 96;
const PENALIZED_CODEBOOKS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq, inference_json::FromJson)]
#[serde(rename_all = "snake_case")]
pub enum Mixer {
    LinearAttention,
    FullAttention,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, inference_json::FromJson)]
#[serde(rename_all = "snake_case")]
pub enum FeedForward {
    Dense,
    Sparse,
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct RopeParameters {
    pub rope_theta: f64,
}

/// The encoder of a clip's speaker; each block as `[residual blocks, channels, bins' stride, frames' stride, expansion]`.
#[derive(Clone, Debug, inference_json::FromJson)]
pub struct SpeakerConfig {
    pub num_mel_bins: usize,
    pub in_channels: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_experts: usize,
    pub bottleneck_size: usize,
    pub embedding_size: usize,
    pub num_conv_pos_embeddings: usize,
    pub layer_norm_eps: f64,
    pub channel_norm_eps: f64,
    pub stage_block_specs: Vec<Vec<[usize; 5]>>,
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct Zonos3Config {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub qk_norm_eps: f64,
    pub rope_parameters: RopeParameters,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub moe_intermediate_size: usize,
    pub moe_latent_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub layer_types: Vec<Mixer>,
    pub mlp_layer_types: Vec<FeedForward>,
    pub num_codebooks: usize,
    pub codebook_size: usize,
    pub audio_stream_eos_id: u32,
    pub audio_stream_bos_id: u32,
    pub condition_bucket_counts: Vec<usize>,
    pub silence_frame: Vec<u32>,
    pub final_logit_softcapping: f64,
    pub speaker_encoder_config: SpeakerConfig,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Zonos3Config {
    pub fn from_json(json: &str) -> anyhow::Result<Self> {
        let cfg: Self = serde_json::from_str(json)?;
        anyhow::ensure!(cfg.model_type == MODEL_TYPE, "not a ZONOS3-Mini config");
        anyhow::ensure!(
            cfg.layer_types.len() == cfg.mlp_layer_types.len(),
            "ZONOS3-Mini names {} mixers and {} feed-forwards for its layers",
            cfg.layer_types.len(),
            cfg.mlp_layer_types.len()
        );
        anyhow::ensure!(
            cfg.silence_frame.len() == cfg.num_codebooks,
            "ZONOS3-Mini's frame of silence needs a code for each of its {} codebooks",
            cfg.num_codebooks
        );
        Ok(cfg)
    }

    /// The ids of each audio codebook: its codes, the end and the padding.
    pub fn audio_vocab(&self) -> usize {
        self.codebook_size + 2
    }
}

impl GdnConfig for Zonos3Config {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }
    fn rms_norm_eps(&self) -> f64 {
        self.rms_norm_eps
    }
    fn linear_conv_kernel_dim(&self) -> usize {
        self.linear_conv_kernel_dim
    }
    fn linear_key_head_dim(&self) -> usize {
        self.linear_key_head_dim
    }
    fn linear_value_head_dim(&self) -> usize {
        self.linear_value_head_dim
    }
    fn linear_num_key_heads(&self) -> usize {
        self.linear_num_key_heads
    }
    fn linear_num_value_heads(&self) -> usize {
        self.linear_num_value_heads
    }
    fn quantization_config(&self) -> &Option<QuantizedConfig> {
        &self.quantization_config
    }
}

/// What the checkpoint asks of a request, in the order of its condition tokens.
#[derive(Clone, Debug, inference_json::FromJson)]
pub struct ConditionEdges {
    pub loudness: Vec<f32>,
    pub fmax: Vec<f32>,
    pub speaking_rate: Vec<f32>,
}

/// The parts of `processor_config.json` the port reads.
#[derive(Clone, Debug, inference_json::FromJson)]
pub struct ProcessorConfig {
    pub condition_edges: ConditionEdges,
    pub reference_max_frames: usize,
    pub headroom_db: f32,
    pub output_limit_dbfs: f32,
}

inference_nn::json_config!(ProcessorConfig);

/// A half of ZAC-1's transformers: stages of causal layers, each with a width and a window of its own.
#[derive(Clone, Debug, inference_json::FromJson)]
pub struct ZacDecoderConfig {
    pub depths: Vec<usize>,
    pub hidden_sizes: Vec<usize>,
    pub sliding_windows: Vec<usize>,
    pub upsampling_ratios: Vec<usize>,
    pub head_dim: usize,
    pub mlp_ratio: usize,
    pub norm_eps: f64,
    pub rope_parameters: RopeParameters,
    pub head_intermediate_size: usize,
    pub head_num_layers: usize,
    pub istft_hop_length: usize,
    pub istft_n_ffts: Vec<usize>,
}

/// The first layers of Wav2Vec2-BERT 2.0, whose features the semantic codebook is read from.
#[derive(Clone, Debug, inference_json::FromJson)]
pub struct TeacherConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub feature_projection_input_dim: usize,
    pub conv_depthwise_kernel_size: usize,
    pub left_max_position_embeddings: usize,
    pub right_max_position_embeddings: usize,
    pub layer_norm_eps: f64,
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct ZacEncoderConfig {
    pub depths: Vec<usize>,
    pub hidden_sizes: Vec<usize>,
    pub sliding_windows: Vec<usize>,
    pub patch_sizes: Vec<usize>,
    pub downsampling_ratios: Vec<usize>,
    pub subsampling_conv_channels: usize,
    pub head_dim: usize,
    pub mlp_ratio: usize,
    pub norm_eps: f64,
    pub rope_parameters: RopeParameters,
    pub chunk_length: usize,
    pub chunk_stride: usize,
    pub semantic_chunk_length: usize,
    pub semantic_adapter_intermediate_size: usize,
    pub semantic_adapter_num_layers: usize,
    pub semantic_model_config: TeacherConfig,
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub struct ZacConfig {
    pub model_type: String,
    pub sampling_rate: usize,
    pub frame_rate: usize,
    pub num_codebooks: usize,
    pub codebook_size: usize,
    pub codebook_dim: usize,
    pub latent_size: usize,
    pub semantic_hidden_size: usize,
    pub semantic_head_intermediate_size: usize,
    pub semantic_head_num_layers: usize,
    pub decoder_config: ZacDecoderConfig,
    pub encoder_config: ZacEncoderConfig,
}

impl ZacConfig {
    pub fn from_json(json: &str) -> anyhow::Result<Self> {
        let cfg: Self = serde_json::from_str(json)?;
        anyhow::ensure!(cfg.model_type == CODEC_TYPE, "not a ZAC-1 config");
        Ok(cfg)
    }

    /// The samples of a frame.
    pub fn hop(&self) -> usize {
        self.sampling_rate / self.frame_rate
    }
}

/// What the model reads of a voice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoicePrompt {
    /// One token, of the speaker's embedding.
    Embedding,
    /// The codes of the clip, which need the codec's encoder for a clip that is not the checkpoint's own.
    Codes,
}

/// How the speech is drawn, and what is asked of it; a condition left out is the model's to choose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Zonos3Sampling {
    /// 0 takes the likeliest code.
    pub temperature: f32,
    /// 0 keeps every code.
    pub top_k: usize,
    pub top_p: f32,
    /// What the first codebooks' codes of the last frames are made less likely by; 1 has none.
    pub repetition_penalty: f32,
    pub repetition_window: usize,
    pub repetition_codebooks: usize,
    /// How far the voice and the conditions are followed past the model's own way; 1 has none, and runs the model once.
    pub guidance_scale: f32,
    pub voice_prompt: VoicePrompt,
    /// UTF-8 bytes of the text a second, from about 6 to 30.
    pub speaking_rate: Option<f32>,
    /// LUFS, from about -30 to -16.
    pub loudness: Option<f32>,
    /// The highest frequency, from about 8,400 to 20,000 Hz.
    pub fmax: Option<f32>,
    /// Caps the frames, 15 a second, below the length the text allows.
    pub max_frames: usize,
}

impl Default for Zonos3Sampling {
    // `generation_config.json`, and the ten minutes the model card allows
    fn default() -> Self {
        Self {
            temperature: 0.75,
            top_k: 80,
            top_p: 0.69,
            repetition_penalty: 2.4,
            repetition_window: PENALIZED_FRAMES,
            repetition_codebooks: PENALIZED_CODEBOOKS,
            guidance_scale: 1.0,
            voice_prompt: VoicePrompt::Embedding,
            speaking_rate: None,
            loudness: None,
            fmax: None,
            max_frames: super::MAX_FRAMES,
        }
    }
}
