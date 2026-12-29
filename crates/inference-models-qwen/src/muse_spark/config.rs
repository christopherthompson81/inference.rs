//! Muse Spark's `config.json`, and the decoder it describes.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;

use crate::{
    decoder::{
        BranchNames, DecoderSpec, EmbedNorm, FULL_ATTENTION, GateAct, GatedResiduals,
        LatentExpertsSpec, LatentNormsSpec, ModuleNames, MoeRouting, MoeSpec, NormKind, NormNames,
        OutputGate, QkNorm, RopeKind, RouterScore, RouterSpec, SLIDING_ATTENTION, ScoredRouting,
        SelectionBias, windows_by_type,
    },
    layers::Activation,
    moe::ExpertProjNames,
    muse_glimmer::Config as VisionSideConfig,
    serde_default_fn,
    vision::omni::inputs::OmniTokens,
};

use super::TEXT;

const DENSE_MLP: &str = "dense";
const SPARSE_MLP: &str = "sparse";
// without `layer_types`, every fourth layer from the last attends in full
const FULL_ATTENTION_PERIOD: usize = 4;

serde_default_fn!(f64, default_output_multiplier, 1.0);
serde_default_fn!(f64, default_routed_scaling_factor, 1.0);
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f64, default_post_norm_eps, 1e-8);
serde_default_fn!(f64, default_residual_gate_temperature, 0.3);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MuseSparkRope {
    pub rope_theta: f64,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MuseSparkTextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_post_norm_eps")]
    pub post_norm_eps: f64,
    pub sliding_window: Option<usize>,
    pub layer_types: Option<Vec<String>>,
    pub rope_parameters: MuseSparkRope,
    /// Zero for a layer without RoPE.
    pub layer_rope_theta: Option<Vec<f64>>,
    pub mlp_layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub final_logit_softcapping: Option<f64>,
    #[serde(default = "default_output_multiplier")]
    pub output_multiplier: f64,
    /// Absent where the checkpoint has q and k norms with weights, which a GGUF folds it into.
    pub qk_scale_factor: Option<f64>,
    #[serde(default = "default_residual_gate_temperature")]
    pub residual_gate_temperature: f64,
    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_hidden_size: usize,
    pub moe_intermediate_size: usize,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f64,
    pub num_shared_experts: Option<usize>,
    pub quantization_config: Option<QuantizedConfig>,
}

impl MuseSparkTextConfig {
    fn layer_types(&self) -> Vec<String> {
        let layers = self.num_hidden_layers;
        self.layer_types.clone().unwrap_or_else(|| {
            (1..=layers)
                .map(
                    |layer| match (layers - layer).is_multiple_of(FULL_ATTENTION_PERIOD) {
                        true => FULL_ATTENTION.to_string(),
                        false => SLIDING_ATTENTION.to_string(),
                    },
                )
                .collect()
        })
    }

    fn no_rope_layers(&self, layer_types: &[String]) -> Result<Vec<usize>> {
        let Some(thetas) = &self.layer_rope_theta else {
            let types = layer_types.iter().enumerate();
            let full = types.filter(|(_, kind)| *kind == FULL_ATTENTION);
            return Ok(full.map(|(layer, _)| layer).collect());
        };
        let shared = self.rope_parameters.rope_theta;
        if thetas.len() != self.num_hidden_layers {
            inference_tensor::bail!(
                "Muse Spark's `layer_rope_theta` has {} entries for {} layers",
                thetas.len(),
                self.num_hidden_layers
            );
        }
        if thetas.iter().any(|&theta| theta != 0. && theta != shared) {
            inference_tensor::bail!("Muse Spark's layers rotate by one base or not at all");
        }
        let thetas = thetas.iter().enumerate();
        Ok(thetas
            .filter(|(_, theta)| **theta == 0.)
            .map(|(layer, _)| layer)
            .collect())
    }

    fn dense_layers(&self) -> Result<Vec<usize>> {
        let mut dense = Vec::new();
        for (layer, kind) in self.mlp_layer_types.iter().flatten().enumerate() {
            match kind.as_str() {
                DENSE_MLP => dense.push(layer),
                SPARSE_MLP => {}
                other => inference_tensor::bail!("unknown Muse Spark MLP type `{other}`"),
            }
        }
        Ok(dense)
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if self.num_shared_experts.is_some_and(|shared| shared > 0) {
            inference_tensor::bail!("Muse Spark has no shared experts");
        }
        let layer_types = self.layer_types();
        // the scale of q, which RoPE leaves where it is
        let head_scale = (self.head_dim as f64).sqrt().recip();
        let qk_scale = self.qk_scale_factor.unwrap_or(1.0);
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::Default {
                theta: self.rope_parameters.rope_theta as f32,
            },
            max_position_embeddings: self.max_position_embeddings,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            qk_norm_kind: Some(match self.qk_scale_factor {
                Some(_) => NormKind::RmsNoWeight,
                None => NormKind::Rms,
            }),
            softmax_scale: Some((qk_scale * head_scale) as f32),
            no_rope_layers: self.no_rope_layers(&layer_types)?,
            heads_norm: true,
            output_gate: Some(OutputGate {
                proj: "gate_proj",
                act: GateAct::Sigmoid,
                per_head: false,
                bias: None,
            }),
            layer_windows: windows_by_type(
                &layer_types,
                self.num_hidden_layers,
                self.sliding_window,
            )?,
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            norm: NormKind::Gemma,
            last_norm_kind: Some(NormKind::Rms),
            norm_names: NormNames {
                pre_ffn: Some("pre_feedforward_layernorm"),
                ..NormNames::PRE
            },
            module_names: ModuleNames {
                model: TEXT,
                ..ModuleNames::HF
            },
            embed_norm: Some(EmbedNorm {
                kind: NormKind::RmsNoWeight,
                name: "",
            }),
            gated_residuals: Some(GatedResiduals {
                attn: BranchNames {
                    gate: "post_attention_residual_gate",
                    scale: None,
                },
                ffn: BranchNames {
                    gate: "post_feedforward_residual_gate",
                    scale: Some("post_feedforward_layernorm"),
                },
                temperature: self.residual_gate_temperature,
                eps: self.post_norm_eps,
            }),
            logit_scale: Some(self.output_multiplier),
            final_logit_softcap: self.final_logit_softcapping.map(|cap| cap as f32),
            router: RouterSpec {
                logit_scale: Some(self.output_multiplier),
                ..Default::default()
            },
            latent_experts: Some(LatentExpertsSpec {
                width: self.moe_hidden_size,
                down: "pre_expert_proj",
                up: "post_expert_proj",
                norms: Some(LatentNormsSpec {
                    input: "pre_expert_norm",
                    expert_scale: "experts.post_expert_norm",
                    expert_eps: self.post_norm_eps,
                }),
            }),
            moe: Some(MoeSpec {
                num_experts: self.num_local_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::Scored(ScoredRouting {
                    k: self.num_experts_per_tok,
                    score: RouterScore::Sigmoid,
                    renormalize: true,
                    scale: self.routed_scaling_factor as f32,
                    softcap: None,
                    bias: Some(SelectionBias::InRouter),
                }),
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: "mlp",
                dense_layers: self.dense_layers()?,
                cuda_decode_graphs: true,
                shared_expert: None,
            }),
            ..Default::default()
        })
    }
}

/// A pyramid of causal convolutions over the waveform itself.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MuseSparkAudioConfig {
    pub patch_sizes: Vec<usize>,
    pub hidden_sizes: Vec<usize>,
    pub depths: Vec<usize>,
    pub conv_kernel_size: usize,
    pub mlp_ratio: f64,
    pub hidden_act: Activation,
    pub rms_norm_eps: f64,
    pub out_hidden_size: usize,
}

impl MuseSparkAudioConfig {
    pub fn samples_per_token(&self) -> usize {
        self.patch_sizes.iter().product()
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    pub(super) fn mlp_width(&self, width: usize) -> usize {
        (width as f64 * self.mlp_ratio) as usize
    }

    pub(crate) fn elems(&self) -> usize {
        let mut input = 1;
        let mut elems = 0;
        for ((&patch, &width), &depth) in self
            .patch_sizes
            .iter()
            .zip(&self.hidden_sizes)
            .zip(&self.depths)
        {
            elems += input * patch * width + depth * 2 * width * self.mlp_width(width);
            input = width;
        }
        elems + input * self.out_hidden_size
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
struct Halves {
    text_config: MuseSparkTextConfig,
    audio_config: Option<MuseSparkAudioConfig>,
    audio_token_id: u32,
    quantization_config: Option<QuantizedConfig>,
}

#[derive(Debug, Clone)]
pub struct MuseSparkConfig {
    pub text: MuseSparkTextConfig,
    pub audio: Option<MuseSparkAudioConfig>,
    /// The fields of the vision side, which are Muse Glimmer's.
    pub vision: VisionSideConfig,
    audio_token_id: u32,
}

impl MuseSparkConfig {
    pub fn from_json(config: &str) -> serde_json::Result<Self> {
        let mut halves = serde_json::from_str::<Halves>(config)?;
        if halves.text_config.quantization_config.is_none() {
            halves.text_config.quantization_config = halves.quantization_config;
        }
        Ok(Self {
            text: halves.text_config,
            audio: halves.audio_config,
            vision: VisionSideConfig::from_json(config)?,
            audio_token_id: halves.audio_token_id,
        })
    }

    pub fn tokens(&self) -> OmniTokens {
        OmniTokens {
            image: self.vision.image_token_id,
            video: self.vision.video_token_id,
            audio: self.audio_token_id,
            sound_ends: None,
        }
    }
}
