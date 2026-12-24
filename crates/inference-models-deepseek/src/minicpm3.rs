//! OpenBMB MiniCPM3 (`MiniCPM3ForCausalLM`): DeepSeek-V2's latent attention over a dense decoder with scaled embeddings,
//! residuals and logits, and LongRoPE.

use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::{DType, Result};
use serde::Serialize;

use crate::{
    decoder::{FoldedResiduals, PHI_ROPE_FACTORS},
    deepseek_family::{
        FamilyConfig, FamilyModel, MlaAttention, MlaConfig, mla_softmax_scale, new_family_model,
    },
    layers::{Activation, DeepSeekV2RopeScaling},
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    serde_default_fn,
};

/// The published attention builds its two inner norms without the config's eps.
const LATENT_NORM_EPS: f64 = 1e-6;

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(f64, default_scale, 1.0);
serde_default_fn!(bool, default_tie_word_embeddings, true);
serde_default_fn!(Activation, default_hidden_act, Activation::Silu);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct LongRope {
    pub short_factor: Vec<f32>,
    pub original_max_position_embeddings: usize,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MiniCpm3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_scaling: Option<LongRope>,
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_scale")]
    pub scale_emb: f64,
    #[serde(default = "default_scale")]
    pub scale_depth: f64,
    #[serde(default = "default_scale")]
    pub dim_model_base: f64,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl MiniCpm3Config {
    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn v_head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// `gguf_factors` are a GGUF's short LongRoPE factors, which its config leaves out.
    #[allow(clippy::cast_precision_loss)]
    fn family(&self, gguf_factors: Option<Vec<f32>>) -> Result<FamilyConfig<MlaConfig>> {
        let folded = FoldedResiduals::new(
            self.scale_emb,
            self.scale_depth / (self.num_hidden_layers as f64).sqrt(),
            self.rms_norm_eps,
        );
        if let Some(scaling) = &self.rope_scaling
            && scaling.original_max_position_embeddings < self.max_position_embeddings
        {
            inference_tensor::bail!(
                "MiniCPM3 with a context past its LongRoPE's original {} is not supported",
                scaling.original_max_position_embeddings
            );
        }
        let factors = self
            .rope_scaling
            .as_ref()
            .map(|scaling| scaling.short_factor.clone())
            .or(gguf_factors);
        Ok(FamilyConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            mtp_layers: 0,
            num_attention_heads: self.num_attention_heads,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: folded.rms_norm_eps,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: Some(folded.embed_scale),
            logit_scale: Some(self.dim_model_base / self.hidden_size as f64),
            streams: None,
            mtp_names: None,
            hidden_act: self.hidden_act,
            quantization_config: self.quantization_config.clone(),
            moe: None,
            window: None,
            windowed: None,
            attn: MlaConfig {
                q_lora_rank: Some(self.q_lora_rank),
                kv_lora_rank: self.kv_lora_rank,
                qk_nope_head_dim: self.qk_nope_head_dim,
                qk_rope_head_dim: self.qk_rope_head_dim,
                v_head_dim: self.v_head_dim(),
                attention_bias: false,
                softmax_scale: mla_softmax_scale(self.q_head_dim(), None),
                rope_theta: self.rope_theta,
                rope_scaling: factors.map(|factors| DeepSeekV2RopeScaling::Factors { factors }),
                half_split_rope: true,
                qk_norm_eps: Some(LATENT_NORM_EPS),
                dsa: None,
                dsa_full_layers: Vec::new(),
                output_gate: None,
                sinks: None,
                rescaled_latents: false,
                rope_key_norm: false,
                attention_temperature: None,
                o_proj_name: crate::deepseek_family::O_PROJ,
                label: "MiniCPM3",
            },
        })
    }
}

pub type Model = FamilyModel<MlaAttention>;

pub fn load(
    cfg: &MiniCpm3Config,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<Model> {
    let vb_m = vb.pp("model");
    let gguf_factors = vb_m
        .contains_tensor(PHI_ROPE_FACTORS.0)
        .then(|| {
            vb_m.get_unchecked_dtype(PHI_ROPE_FACTORS.0, DType::F32)?
                .flatten_all()?
                .to_vec1()
        })
        .transpose()?;
    new_family_model(
        &cfg.family(gguf_factors)?,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )
}
