use inference_quant::QuantizedConfig;

use crate::{
    decoder::{MtpSpec, OutputGate},
    deepseek_family::{
        FamilyConfig, MlaConfig, MoeSpec, SharedExpert, VALUE_GATE, WindowedLayers,
        mla_softmax_scale,
    },
    dsa::DsaConfig,
    layers::Activation,
    moe::{GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring},
    serde_default_fn,
};

serde_default_fn!(f64, rms_norm_eps, 1e-5);
serde_default_fn!(f32, rope_theta, 80_000_000.0);
serde_default_fn!(f32, swa_rope_theta, 50_000.0);
serde_default_fn!(f64, routed_scaling_factor, 1.0);
serde_default_fn!(usize, n_shared_experts, 1);
serde_default_fn!(usize, first_k_dense_replace, 1);
serde_default_fn!(usize, index_n_heads, 64);
serde_default_fn!(usize, index_head_dim, 128);
serde_default_fn!(usize, index_topk, 2048);
serde_default_fn!(bool, norm_topk_prob, true);
serde_default_fn!(bool, apply_mla_qkv_lora_rescale, true);

const SLIDING_ATTENTION: &str = "sliding_attention";

const MTP: MtpSpec = MtpSpec {
    dense_block: true,
    mask_first_position: true,
    embeddings: Some("mtp.embed_tokens"),
    ..MtpSpec::DEEPSEEK
};

/// The published config, whose text fields are at its top level.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Dots3NoteConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    #[serde(default = "rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub layer_types: Vec<String>,
    pub quantization_config: Option<QuantizedConfig>,

    // the whole-context layers
    pub num_attention_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default = "rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "index_n_heads")]
    pub index_n_heads: usize,
    #[serde(default = "index_head_dim")]
    pub index_head_dim: usize,
    #[serde(default = "index_topk")]
    pub index_topk: usize,

    // the sliding ones
    #[serde(alias = "sliding_window")]
    pub sliding_window_size: usize,
    pub swa_num_attention_heads: usize,
    pub swa_q_lora_rank: usize,
    pub swa_kv_lora_rank: usize,
    pub swa_qk_nope_head_dim: usize,
    pub swa_qk_rope_head_dim: usize,
    pub swa_v_head_dim: usize,
    #[serde(default = "swa_rope_theta")]
    pub swa_rope_theta: f32,
    #[serde(default = "apply_mla_qkv_lora_rescale")]
    pub apply_mla_qkv_lora_rescale: bool,

    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "n_shared_experts")]
    pub n_shared_experts: usize,
    pub moe_intermediate_size: usize,
    #[serde(default = "first_k_dense_replace")]
    pub first_k_dense_replace: usize,
    #[serde(default = "routed_scaling_factor")]
    pub routed_scaling_factor: f64,
    #[serde(default = "norm_topk_prob")]
    pub norm_topk_prob: bool,
    /// Set when drafting is asked for: the published config does not tell of the draft layer.
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
}

impl Dots3NoteConfig {
    /// Which layers attend over the window; the draft layer after the stack does too.
    pub fn sliding_layers(&self) -> Vec<bool> {
        let types = self.layer_types.iter().take(self.num_hidden_layers);
        types
            .map(|kind| kind == SLIDING_ATTENTION)
            .chain([true])
            .collect()
    }

    pub fn mtp_layers(&self) -> usize {
        usize::from(self.mtp)
    }

    pub fn shared_intermediate_size(&self) -> usize {
        self.moe_intermediate_size * self.n_shared_experts
    }

    /// The indexer of the whole-context layers.
    pub fn dsa_config(&self) -> DsaConfig {
        DsaConfig {
            index_n_heads: self.index_n_heads,
            index_head_dim: self.index_head_dim,
            index_topk: self.index_topk,
            qk_rope_head_dim: self.qk_rope_head_dim,
            interleaved_rope: true,
            index_kpool: 0,
            index_kpool_always_select_tail: false,
            ..DsaConfig::DEEPSEEK
        }
    }

    fn attention(&self, sliding: bool) -> MlaConfig {
        let pick = |full, windowed| if sliding { windowed } else { full };
        let nope = pick(self.qk_nope_head_dim, self.swa_qk_nope_head_dim);
        let rope = pick(self.qk_rope_head_dim, self.swa_qk_rope_head_dim);
        MlaConfig {
            q_lora_rank: Some(pick(self.q_lora_rank, self.swa_q_lora_rank)),
            kv_lora_rank: pick(self.kv_lora_rank, self.swa_kv_lora_rank),
            qk_nope_head_dim: nope,
            qk_rope_head_dim: rope,
            v_head_dim: pick(self.v_head_dim, self.swa_v_head_dim),
            attention_bias: false,
            softmax_scale: mla_softmax_scale(nope + rope, None),
            rope_theta: if sliding {
                self.swa_rope_theta
            } else {
                self.rope_theta
            },
            rope_scaling: None,
            half_split_rope: false,
            qk_norm_eps: None,
            dsa: (!sliding).then(|| self.dsa_config()),
            dsa_full_layers: if sliding {
                Vec::new()
            } else {
                self.sliding_layers()
                    .iter()
                    .map(|sliding| !sliding)
                    .collect()
            },
            output_gate: Some(OutputGate {
                per_head: true,
                ..VALUE_GATE
            }),
            sinks: None,
            rescaled_latents: self.apply_mla_qkv_lora_rescale,
            rope_key_norm: true,
            attention_temperature: None,
            o_proj_name: crate::deepseek_family::O_PROJ,
            label: "dots3-note",
        }
    }

    pub fn family(&self) -> FamilyConfig<MlaConfig> {
        let full = FamilyConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            mtp_layers: self.mtp_layers(),
            num_attention_heads: self.num_attention_heads,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: None,
            logit_scale: None,
            streams: None,
            mtp_names: Some(MTP),
            hidden_act: Activation::Silu,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                n_routed_experts: self.n_routed_experts,
                num_experts_per_tok: Some(self.num_experts_per_tok),
                moe_intermediate_size: self.moe_intermediate_size,
                first_k_dense_replace: self.first_k_dense_replace,
                moe_layer_freq: None,
                shared_expert: Some(SharedExpert::Sharded(self.shared_intermediate_size())),
                router: GroupedRouterConfig {
                    scoring: RouterScoring::Sigmoid,
                    method: RouterMethod::NoAuxTc,
                    n_group: 1,
                    topk_group: 1,
                    routed_scaling_factor: self.routed_scaling_factor,
                    renorm: RouterRenorm::TopkProb {
                        norm_topk_prob: self.norm_topk_prob,
                    },
                },
                expert_proj_names: crate::moe::ExpertProjNames::DEFAULT,
                latent_hidden_size: None,
                selection_bias: crate::moe::CORRECTION_BIAS,
                layer_acts: Vec::new(),
            }),
            attn: self.attention(false),
            window: None,
            windowed: None,
        };
        let sliding = FamilyConfig {
            num_attention_heads: self.swa_num_attention_heads,
            attn: self.attention(true),
            window: Some(self.sliding_window_size),
            ..full.clone()
        };
        FamilyConfig {
            windowed: Some(WindowedLayers {
                layers: self.sliding_layers(),
                cfg: Box::new(sliding),
            }),
            ..full
        }
    }
}
