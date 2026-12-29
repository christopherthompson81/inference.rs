//! Kimi-Linear (`KimiLinearForCausalLM`): mostly Kimi Delta Attention layers (a gated delta rule with a decay per key
//! channel) with one MLA layer in four, whose rope part of the key carries no positions, and DeepSeek-V3's MoE (a dense
//! first layer).

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::deepseek_family::{
    FamilyConfig, MlaConfig, MoeSpec, O_PROJ, SharedExpert, mla_softmax_scale,
};
use crate::gdn::KdaConfig;
use crate::kda_mla::{KdaMlaNames, KdaMlaSpec};
use crate::layers::Activation;
use crate::moe::{CORRECTION_BIAS, GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring};
use crate::serde_default_fn;

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(usize, default_one, 1);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(usize, default_max_positions, 1 << 20);

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct LinearAttnConfig {
    /// One-based, as the checkpoint's config numbers them.
    pub full_attn_layers: Vec<usize>,
    pub head_dim: usize,
    pub num_heads: usize,
    pub short_conv_kernel_size: usize,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default)]
    pub mla_use_nope: bool,
    #[serde(default)]
    pub rope_theta: f32,
    pub num_experts: usize,
    pub num_experts_per_token: usize,
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_one")]
    pub moe_layer_freq: usize,
    #[serde(default = "default_true")]
    pub moe_renormalize: bool,
    pub routed_scaling_factor: f64,
    #[serde(default = "default_one")]
    pub num_expert_group: usize,
    #[serde(default = "default_one")]
    pub topk_group: usize,
    #[serde(default = "default_max_positions")]
    pub model_max_length: usize,
    pub linear_attn_config: LinearAttnConfig,
    pub quantization_config: Option<QuantizedConfig>,
}

impl Config {
    fn is_full_attention(&self, layer: usize) -> bool {
        self.linear_attn_config
            .full_attn_layers
            .contains(&(layer + 1))
    }

    fn kda(&self) -> KdaConfig {
        KdaConfig {
            hidden_size: self.hidden_size,
            heads: self.linear_attn_config.num_heads,
            head_dim: self.linear_attn_config.head_dim,
            conv_kernel: self.linear_attn_config.short_conv_kernel_size,
            norm_eps: self.rms_norm_eps,
            full_rank_forget: false,
            full_rank_gate: false,
            decay_rank: None,
            gate_lower_bound: None,
            rda_write_gate: false,
            quantization_config: self.quantization_config.clone(),
        }
    }

    pub fn spec(&self) -> Result<KdaMlaSpec> {
        if self.q_lora_rank.is_none() && !self.mla_use_nope {
            inference_tensor::bail!("Kimi-Linear's MLA carries no positions (`mla_use_nope`)");
        }
        Ok(KdaMlaSpec {
            family: self.family(),
            kda: self.kda(),
            full_layers: (0..self.num_hidden_layers)
                .map(|layer| self.is_full_attention(layer))
                .collect(),
            rotary: false,
            raon_mhc: None,
            names: KdaMlaNames {
                embed_tokens: "embed_tokens",
                attention: "self_attn",
                moe: "block_sparse_moe",
            },
        })
    }

    fn family(&self) -> FamilyConfig<MlaConfig> {
        let q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim;
        FamilyConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            mtp_layers: 0,
            num_attention_heads: self.num_attention_heads,
            max_position_embeddings: self.model_max_length,
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: None,
            logit_scale: None,
            streams: None,
            mtp_names: None,
            hidden_act: Activation::Silu,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                n_routed_experts: self.num_experts,
                num_experts_per_tok: Some(self.num_experts_per_token),
                moe_intermediate_size: self.moe_intermediate_size,
                first_k_dense_replace: self.first_k_dense_replace,
                moe_layer_freq: Some(self.moe_layer_freq),
                shared_expert: (self.num_shared_experts > 0).then_some(SharedExpert::Sharded(
                    self.moe_intermediate_size * self.num_shared_experts,
                )),
                router: GroupedRouterConfig {
                    scoring: RouterScoring::Sigmoid,
                    method: RouterMethod::NoAuxTc,
                    n_group: self.num_expert_group,
                    topk_group: self.topk_group,
                    routed_scaling_factor: self.routed_scaling_factor,
                    renorm: RouterRenorm::TopkProb {
                        norm_topk_prob: self.moe_renormalize,
                    },
                },
                expert_proj_names: crate::moe::ExpertProjNames::MIXTRAL,
                latent_hidden_size: None,
                selection_bias: CORRECTION_BIAS,
                layer_acts: Vec::new(),
            }),
            window: None,
            windowed: None,
            attn: MlaConfig {
                q_lora_rank: self.q_lora_rank,
                kv_lora_rank: self.kv_lora_rank,
                qk_nope_head_dim: self.qk_nope_head_dim,
                qk_rope_head_dim: self.qk_rope_head_dim,
                v_head_dim: self.v_head_dim,
                attention_bias: false,
                softmax_scale: mla_softmax_scale(q_head_dim, None),
                rope_theta: self.rope_theta,
                rope_scaling: None,
                half_split_rope: false,
                qk_norm_eps: None,
                dsa: None,
                dsa_full_layers: Vec::new(),
                output_gate: None,
                sinks: None,
                rescaled_latents: false,
                rope_key_norm: false,
                attention_temperature: None,
                o_proj_name: O_PROJ,
                label: "Kimi-Linear",
            },
        }
    }
}
