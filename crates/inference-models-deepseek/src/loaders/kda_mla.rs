//! Weight sizing, paged metadata and the text loaders of the KDA and MLA hybrids, Kimi-Linear and Ling 3.0.

use super::deepseek_family::*;
use super::*;

use crate::deepseek_family::SharedExpert;
use crate::kda_mla::{KdaMlaModel, KdaMlaSpec};

// Mixtral's experts under `block_sparse_moe`, the KDA projections beside MLA's
const KIMI_ISQ: [&str; 7] = [
    LM_HEAD,
    r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj|kv_a_proj_with_mqa|kv_b_proj|k_b_proj|v_b_proj)\.weight$",
    r"layers\.(\d+)\.self_attn\.(f_a_proj|f_b_proj|g_a_proj|g_b_proj|b_proj)\.weight$",
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3)\.weight$",
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(w1|w2|w3)\.weight$",
    r"layers\.(\d+)\.block_sparse_moe\.shared_experts\.(gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
];
const KIMI_MOQE: [&str; 2] = [
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3)\.weight$",
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(w1|w2|w3)\.weight$",
];
const KIMI_PROMOTED: [&str; 2] = [r"^model\.embed_tokens\.weight$", LM_HEAD];
pub(super) const LING_ISQ: [&str; 6] = [
    LM_HEAD,
    r"layers\.(\d+)\.attention\.(q_proj|k_proj|v_proj|o_proj|dense|q_a_proj|q_b_proj|kv_a_proj_with_mqa)\.weight$",
    r"layers\.(\d+)\.attention\.(kv_b_proj|k_b_proj|v_b_proj|f_proj|g_proj|b_proj)\.weight$",
    r"layers\.(\d+)\.mlp\.experts\.((\d+)\.)?(gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
];
const MTP_PROJECTION: &str = r"layers\.(\d+)\.eh_proj\.weight$";
pub(super) const LING_MOQE: [&str; 1] =
    [r"layers\.(\d+)\.mlp\.experts\.((\d+)\.)?(gate_proj|up_proj|down_proj)\.weight$"];
pub(super) const LING_PROMOTED: [&str; 2] = [r"^model\.word_embeddings\.weight$", LM_HEAD];
const RAON1_ISQ: [&str; 7] = [
    LM_HEAD,
    r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj|q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|k_b_proj|v_b_proj)\.weight$",
    r"layers\.(\d+)\.self_attn\.(f_a_proj|f_b_proj|g_proj|b_proj|rda_w_proj)\.weight$",
    r"layers\.(\d+)\.moe\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.moe\.experts\.(gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.moe\.shared_experts\.(gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
];
const RAON1_MOQE: [&str; 2] = [
    r"layers\.(\d+)\.moe\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.moe\.experts\.(gate_proj|up_proj|down_proj)\.weight$",
];
const RAON1_PROMOTED: [&str; 2] = [r"^model\.embed_tokens\.weight$", LM_HEAD];

pub(super) fn isq_patterns(stack: &[&'static str], spec: &KdaMlaSpec) -> Result<Vec<Regex>> {
    let head = (spec.family.mtp_layers > 0).then_some(MTP_PROJECTION);
    isq_regexes(&stack.iter().copied().chain(head).collect::<Vec<_>>())
}

fn family_sizing(spec: &KdaMlaSpec) -> FamilyLoaderSpec {
    let (cfg, mla) = (&spec.family, &spec.family.attn);
    let q_head_dim = mla.qk_rope_head_dim + mla.qk_nope_head_dim;
    FamilyLoaderSpec {
        hidden_size: cfg.hidden_size,
        vocab_size: cfg.vocab_size,
        intermediate_size: cfg.intermediate_size,
        num_hidden_layers: cfg.num_hidden_layers,
        mtp_layers: cfg.mtp_layers,
        num_attention_heads: cfg.num_attention_heads,
        max_position_embeddings: cfg.max_position_embeddings,
        tie_word_embeddings: cfg.tie_word_embeddings,
        num_kv_heads: cfg.num_attention_heads,
        k_head_dim: q_head_dim,
        v_head_dim: mla.v_head_dim,
        attention: AttentionSizing::Mla {
            q_lora_rank: mla.q_lora_rank,
            q_head_dim,
            kv_lora_rank: mla.kv_lora_rank,
            qk_rope_head_dim: mla.qk_rope_head_dim,
            v_head_dim: mla.v_head_dim,
            attention_bias: false,
            dsa: None,
            dsa_full_layers: Vec::new(),
        },
        windowed: None,
        layer_extras: 0,
        moe: cfg.moe.as_ref().map(|moe| MoeSizing {
            n_routed_experts: moe.n_routed_experts,
            moe_intermediate_size: moe.moe_intermediate_size,
            first_k_dense_replace: moe.first_k_dense_replace,
            moe_layer_freq: moe.moe_layer_freq,
            shared_intermediate: moe.shared_expert.map(|shared| match shared {
                SharedExpert::Sharded(size) | SharedExpert::Replicated(size) => size,
            }),
            correction_bias: true,
        }),
        isq_head: Vec::new(),
    }
}

// a KDA layer's q, k, v and o projections, those of its decay and gate, beta's, its convs and vectors
fn kda_elems(spec: &KdaMlaSpec, weight_pack_factor: inference_quant::PackFactor) -> usize {
    let kda = &spec.kda;
    let (h, w, n) = (kda.hidden_size, kda.width(), kda.head_dim);
    let decay_rank = kda.decay_rank.unwrap_or(n);
    let forget = if kda.full_rank_forget {
        h * w
    } else {
        h * decay_rank + decay_rank * w
    };
    let gate = if kda.full_rank_gate {
        h * w
    } else {
        h * n + n * w
    };
    let write_gate = usize::from(kda.rda_write_gate) * h * kda.heads;
    let projections = (4 * h * w + forget + gate + h * kda.heads + write_gate) / weight_pack_factor;
    projections + kda.conv_dim() * kda.conv_kernel + w + kda.heads + n
}

pub(super) fn non_mapped_size(
    spec: &KdaMlaSpec,
    dtype: DType,
    weight_pack_factor: inference_quant::PackFactor,
    quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
) -> Result<usize> {
    family_sizing(spec).non_mapped_size_in_bytes(dtype, weight_pack_factor, quantization)
}

// the family's MLA and MoE sizing, with a KDA layer's own attention in place of MLA's
pub(super) fn layer_sizes(
    spec: &KdaMlaSpec,
    dtype: DType,
    weight_pack_factor: inference_quant::PackFactor,
) -> Vec<usize> {
    let sizing = family_sizing(spec);
    let mla_gate = usize::from(spec.family.attn.output_gate.is_some())
        * sizing.hidden_size
        * sizing.num_attention_heads
        * spec.family.attn.v_head_dim
        / weight_pack_factor;
    let mla = sizing.attention_elems(0, weight_pack_factor) + mla_gate;
    let kda = kda_elems(spec, weight_pack_factor);
    let mhc = spec.raon_mhc.map_or(0, |mhc| {
        let hc = mhc.streams;
        let mix_dim = 2 * hc + (hc - 1) * (hc - 1);
        2 * (hc * sizing.hidden_size * mix_dim + mix_dim + 4)
    });
    spec.full_layers
        .iter()
        .enumerate()
        .map(|(layer, &full)| {
            let attention = if full { mla } else { kda };
            (2 * sizing.hidden_size + mhc + attention + sizing.mlp_elems(layer, weight_pack_factor))
                * dtype.size_in_bytes()
        })
        .collect()
}

pub(super) fn paged_config(spec: &KdaMlaSpec) -> Box<dyn ModelConfigLike> {
    Box::new(
        inference_nn::paged_attention::HybridPagedKvCacheConfig::new(
            family_sizing(spec).metadata(),
            spec.paged_layers(),
        )
        .with_recurrent_state_bytes(spec.recurrent_state_bytes(DType::F32)),
    )
}

macro_rules! kda_mla_loader {
    ($(#[$doc:meta])* $loader:ident, $config:ty, $isq:expr, $moqe:expr, $promoted:expr) => {
        $(#[$doc])*
        pub struct $loader;

        impl $loader {
            fn spec(config: &str) -> Result<KdaMlaSpec> {
                Ok(<$config>::from_json(config)?.spec()?)
            }
        }

        impl NormalModelLoader for $loader {
            fn load(
                &self,
                config: &str,
                vb: ShardedVarBuilder,
                normal_loading_metadata: NormalLoadingMetadata,
                attention_mechanism: AttentionImplementation,
            ) -> Result<Box<dyn NormalModel + Send + Sync>> {
                Ok(Box::new(KdaMlaModel::new(
                    &Self::spec(config)?,
                    vb,
                    normal_loading_metadata,
                    attention_mechanism,
                )?))
            }
            fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
                Ok(Box::new(<$config>::from_json(config)?))
            }
        }

        impl IsqModelLoader for $loader {
            fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
                isq_regexes(&$promoted)
            }
            fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
                isq_patterns(&$isq, &Self::spec(config)?)
            }
            fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
                self.isq_layer_regexes(config)
            }
            fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
                isq_regexes(&$moqe)
            }
            fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
                self.isq_layer_regexes_moqe(config)
            }
        }

        impl DeviceMappedModelLoader for $loader {
            fn non_mapped_size_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
                quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
                _matformer_config: Option<&MatformerSliceConfig>,
            ) -> Result<usize> {
                non_mapped_size(&Self::spec(config)?, dtype, weight_pack_factor, quantization)
            }
            fn layer_sizes_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
                _matformer_config: Option<&MatformerSliceConfig>,
            ) -> Result<Vec<usize>> {
                Ok(layer_sizes(&Self::spec(config)?, dtype, weight_pack_factor))
            }
            fn num_layers(&self, config: &str) -> Result<usize> {
                Ok(<$config>::from_json(config)?.num_hidden_layers)
            }
            fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
                Ok(paged_config(&Self::spec(config)?))
            }
        }
    };
}

kda_mla_loader!(
    /// `NormalLoader` for Kimi-Linear (`KimiLinearForCausalLM`).
    KimiLinearLoader,
    crate::kimi_linear::Config,
    KIMI_ISQ,
    KIMI_MOQE,
    KIMI_PROMOTED
);
kda_mla_loader!(
    /// `NormalLoader` for Ling 3.0 (`BailingMoeV3ForCausalLM`).
    BailingMoeV3Loader,
    crate::bailing_moe_v3::BailingMoeV3Config,
    LING_ISQ,
    LING_MOQE,
    LING_PROMOTED
);
kda_mla_loader!(
    /// `NormalLoader` for Raon-1 mini (`Raon1MiniForCausalLM`).
    Raon1MiniLoader,
    crate::raon1_mini::Config,
    RAON1_ISQ,
    RAON1_MOQE,
    RAON1_PROMOTED
);
