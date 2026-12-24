//! Tensor names of AFMoE, Laguna, Kolibri-1, K2 Horizon, SmallThinker, GroveMoE and Spark 2.5, whose GGUF roles map to
//! names of each one's own.

use anyhow::{Result, bail};
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};

use super::{CanonicalGgufArchitecture, bind, native_block_count, parse_block_tensor};

/// GGUF roles and the modules they name in the checkpoint's layers, over [`COMMON`].
type Roles = &'static [(&'static str, &'static str)];

const COMMON: Roles = &[
    ("attn_norm", "input_layernorm"),
    ("attn_q", "self_attn.q_proj"),
    ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"),
    ("attn_output", "self_attn.o_proj"),
    ("attn_q_norm", "self_attn.q_norm"),
    ("attn_k_norm", "self_attn.k_norm"),
    ("attn_gate", "self_attn.gate_proj"),
    ("ffn_norm", "post_attention_layernorm"),
    ("ffn_gate", "mlp.gate_proj"),
    ("ffn_up", "mlp.up_proj"),
    ("ffn_down", "mlp.down_proj"),
    ("ffn_gate_inp", "mlp.gate"),
    ("ffn_gate_exps", "mlp.experts.gate_proj"),
    ("ffn_up_exps", "mlp.experts.up_proj"),
    ("ffn_down_exps", "mlp.experts.down_proj"),
    ("ffn_gate_shexp", "mlp.shared_experts.gate_proj"),
    ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
    ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
];
const AFMOE: Roles = &[
    ("post_attention_norm", "post_attention_layernorm"),
    ("ffn_norm", "pre_mlp_layernorm"),
    ("post_ffw_norm", "post_mlp_layernorm"),
    ("ffn_gate_inp", "mlp.router.gate"),
];
const KOLIBRI: Roles = &[
    ("post_attention_norm", "post_attn_norm"),
    ("post_ffw_norm", "post_ffn_norm"),
];
const LAGUNA: Roles = &[
    ("attn_gate", "self_attn.g_proj"),
    ("ffn_gate_shexp", "mlp.shared_expert.gate_proj"),
    ("ffn_up_shexp", "mlp.shared_expert.up_proj"),
    ("ffn_down_shexp", "mlp.shared_expert.down_proj"),
];
const K2_HORIZON: Roles = &[
    ("attn_v_gate", "self_attn.v_router"),
    ("attn_v_exps", "self_attn.v_experts"),
];
const SMALLTHINKER: Roles = &[
    ("ffn_gate_inp", "block_sparse_moe.primary_router"),
    ("ffn_gate_exps", "block_sparse_moe.experts.gate_proj"),
    ("ffn_up_exps", "block_sparse_moe.experts.up_proj"),
    ("ffn_down_exps", "block_sparse_moe.experts.down_proj"),
];
const GROVEMOE: Roles = &[
    ("ffn_gate_chexps", "mlp.chunk_experts.gate_proj"),
    ("ffn_up_chexps", "mlp.chunk_experts.up_proj"),
    ("ffn_down_chexps", "mlp.chunk_experts.down_proj"),
];
const SPARK2_5: Roles = &[
    ("attn_qkv", "self_attn.q_k_v_proj"),
    ("attn_output", "self_attn.out_proj"),
    ("attn_gate", "self_attn.g_proj"),
];

const FUSED_GATE_UP: &str = "ffn_gate_up_exps";
const SELECTION_BIAS: &str = "exp_probs_b";

struct Names {
    embedding: &'static str,
    roles: Roles,
    /// The tensor in a layer the router's selection bias is.
    selection_bias: Option<&'static str>,
}

fn names(loader: &NormalLoaderType, architecture: CanonicalGgufArchitecture) -> Option<Names> {
    let (roles, selection_bias) = match loader {
        NormalLoaderType::Afmoe => match architecture {
            CanonicalGgufArchitecture::Laguna => {
                (LAGUNA, Some("mlp.experts.e_score_correction_bias"))
            }
            CanonicalGgufArchitecture::Kolibri1 | CanonicalGgufArchitecture::Bienenelfe1 => {
                (KOLIBRI, Some("moe.router.expert_bias"))
            }
            _ => (AFMOE, Some("mlp.expert_bias")),
        },
        NormalLoaderType::K2Horizon => (K2_HORIZON, Some("mlp.gate.bias")),
        NormalLoaderType::SmallThinker => (SMALLTHINKER, None),
        NormalLoaderType::GroveMoe => (GROVEMOE, None),
        NormalLoaderType::Spark2_5 => (SPARK2_5, None),
        _ => return None,
    };
    let embedding = match loader {
        NormalLoaderType::Spark2_5 => "model.embedding.weight",
        _ => "model.embed_tokens.weight",
    };
    Some(Names {
        embedding,
        roles,
        selection_bias,
    })
}

/// The bindings of the loaders named here, none for any other.
pub(super) fn routed_decoder_bindings(
    archive: &GgufArchive,
    loader: &NormalLoaderType,
    architecture: CanonicalGgufArchitecture,
) -> Result<Option<GgufBindingMap>> {
    let Some(names) = names(loader, architecture) else {
        return Ok(None);
    };
    let module = |role: &str| {
        std::iter::chain(names.roles, COMMON)
            .find(|(gguf, _)| *gguf == role)
            .map(|&(_, native)| native)
    };
    let layers = native_block_count(archive, architecture)?;
    let mut bindings = GgufBindingMap::new();
    bind(archive, &mut bindings, names.embedding, "token_embd.weight");
    bind(
        archive,
        &mut bindings,
        "model.norm.weight",
        "output_norm.weight",
    );
    bind(archive, &mut bindings, "lm_head.weight", "output.weight");
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        if layer >= layers {
            continue;
        }
        let whole = GgufTensorBinding::tensor(name.clone());
        let prefix = format!("model.layers.{layer}");
        if role == SELECTION_BIAS
            && let Some(bias) = names.selection_bias
        {
            bindings.insert(format!("{prefix}.{bias}"), whole);
        } else if role == FUSED_GATE_UP
            && let (Some(gate), Some(up)) = (module("ffn_gate_exps"), module("ffn_up_exps"))
        {
            let shape = archive.tensor_info(name)?.shape();
            let &[_, both, _] = shape else {
                bail!("fused expert gate/up tensor `{name}` has invalid shape {shape:?}");
            };
            let half = both / 2;
            for (module, start) in [(gate, 0), (up, half)] {
                bindings.insert(
                    format!("{prefix}.{module}.{suffix}"),
                    whole.clone().slice(1, start, half),
                );
            }
        } else if let Some(module) = module(role) {
            bindings.insert(format!("{prefix}.{module}.{suffix}"), whole);
        }
    }
    Ok(Some(bindings))
}
