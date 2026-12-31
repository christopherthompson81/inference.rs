mod routed_decoders;

use super::normal_registry::CanonicalGgufArchitecture;
use anyhow::{Context, Result, bail};
use inference_nn::loaders::NormalLoaderType;
use inference_nn::t5::gguf_names::{T5_GGUF_GATE, t5_native_name};
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding, GgufType};
use inference_tensor::{DType, quantized::gguf_file::Value};

pub(crate) fn t5_bindings(archive: &GgufArchive) -> GgufBindingMap {
    let gated = archive.tensors().contains_key(T5_GGUF_GATE);
    archive
        .tensors()
        .keys()
        .filter_map(|name| {
            let native = t5_native_name(name, gated)?;
            Some((native, GgufTensorBinding::tensor(name.clone())))
        })
        .collect()
}

pub fn build_normal_bindings(
    archive: &GgufArchive,
    loader: &NormalLoaderType,
    architecture: CanonicalGgufArchitecture,
) -> Result<GgufBindingMap> {
    let mut bindings = named_bindings(archive, loader, architecture)?;
    bind_nvfp4_scales(archive, &mut bindings)?;
    Ok(bindings)
}

/// NVFP4's second level, `<weight>.scale`, beside each such weight the model takes as the file stores it.
fn bind_nvfp4_scales(archive: &GgufArchive, bindings: &mut GgufBindingMap) -> Result<()> {
    let mut scales = Vec::new();
    for (native, binding) in bindings.iter() {
        let (GgufTensorBinding::Tensor(source), Some(module)) =
            (binding, native.strip_suffix(".weight"))
        else {
            continue;
        };
        let scale = format!("{}.scale", source.trim_end_matches(".weight"));
        let is_nvfp4 = archive.tensor_info(source)?.dtype().gguf_type() == Some(GgufType::Nvfp4);
        if is_nvfp4 && archive.contains_tensor(&scale) {
            scales.push((format!("{module}.scale"), GgufTensorBinding::tensor(scale)));
        }
    }
    for (name, binding) in scales {
        bindings.insert(name, binding);
    }
    Ok(())
}

fn named_bindings(
    archive: &GgufArchive,
    loader: &NormalLoaderType,
    architecture: CanonicalGgufArchitecture,
) -> Result<GgufBindingMap> {
    if matches!(
        loader,
        NormalLoaderType::Qwen3_5
            | NormalLoaderType::Qwen3_5Moe
            | NormalLoaderType::Qwen4Exp
            | NormalLoaderType::CloverMoe
    ) {
        return super::qwen_multimodal_bindings::build_qwen35_text_bindings(archive);
    }
    if matches!(
        loader,
        NormalLoaderType::NemotronH | NormalLoaderType::NemotronHPuzzle
    ) {
        return super::nemotron_h_bindings::build_nemotron_h_bindings(archive, architecture);
    }
    if matches!(
        loader,
        NormalLoaderType::Mamba | NormalLoaderType::FalconMamba
    ) {
        return mamba1_bindings(archive, &MAMBA1_NAMES);
    }
    if matches!(loader, NormalLoaderType::Jamba) {
        return mamba1_bindings(archive, &JAMBA_NAMES);
    }
    if matches!(loader, NormalLoaderType::Plamo2) {
        return plamo2_bindings(archive);
    }
    if matches!(loader, NormalLoaderType::Metis16) {
        return metis_bindings(archive);
    }
    if matches!(loader, NormalLoaderType::Limite) {
        return Ok(limite_bindings(archive));
    }
    if matches!(loader, NormalLoaderType::Quark) {
        return quark_bindings(archive);
    }
    if matches!(loader, NormalLoaderType::Zaya1) {
        return zaya1_bindings(archive);
    }
    if matches!(loader, NormalLoaderType::Rwkv7) {
        return rwkv7_bindings(archive);
    }
    if matches!(loader, NormalLoaderType::Rwkv6) {
        return rwkv6_bindings(archive);
    }
    if matches!(loader, NormalLoaderType::Arwkv) {
        return arwkv7_bindings(archive);
    }
    if matches!(loader, NormalLoaderType::Qrwkv6) {
        return rwkv6qwen2_bindings(archive);
    }
    if matches!(loader, NormalLoaderType::Inkling2Loop) {
        return super::inkling2_bindings::build_inkling2_bindings(archive);
    }
    if matches!(loader, NormalLoaderType::KimiLinear) {
        return kimi_linear_bindings(archive, architecture);
    }
    if matches!(loader, NormalLoaderType::Raon1Mini) {
        return raon1_mini_bindings(archive, architecture);
    }
    if matches!(loader, NormalLoaderType::KimiK3) {
        return kimi_k3_bindings(archive, architecture);
    }
    if matches!(loader, NormalLoaderType::NemoChonk) {
        return super::nemochonk_bindings::build_nemochonk_text_bindings(archive);
    }
    if matches!(loader, NormalLoaderType::Glm5Next) {
        return glm5_next_bindings(archive, architecture);
    }
    if matches!(loader, NormalLoaderType::DeepSeekV4) {
        return deepseek4_bindings(archive, architecture);
    }
    if let Some(bindings) = routed_decoders::routed_decoder_bindings(archive, loader, architecture)?
    {
        return Ok(bindings);
    }
    // Nemotron-H's tensors with no attention or feed-forward, under transformers' `backbone`
    if matches!(loader, NormalLoaderType::Mamba2) {
        let bindings =
            super::nemotron_h_bindings::build_nemotron_h_bindings(archive, architecture)?;
        return Ok(bindings
            .iter()
            .map(|(name, binding)| {
                let name = name
                    .strip_prefix(NEMOTRON_H_ROOT)
                    .map_or_else(|| name.to_string(), |rest| format!("{MAMBA2_ROOT}{rest}"));
                (name, binding.clone())
            })
            .collect());
    }
    if matches!(loader, NormalLoaderType::T5) {
        return Ok(t5_bindings(archive));
    }
    if matches!(loader, NormalLoaderType::Talkie) {
        return talkie_bindings(archive, architecture);
    }
    if matches!(loader, NormalLoaderType::HrmText) {
        return hrm_text_bindings(archive, architecture);
    }
    let mut bindings = GgufBindingMap::new();
    let block_count = native_block_count(archive, architecture)?;
    bind_root_tensors(archive, loader, architecture, &mut bindings);
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        if layer >= block_count {
            continue;
        }
        bind_block_tensor(
            archive,
            loader,
            architecture,
            layer,
            role,
            suffix,
            name,
            &mut bindings,
        )?;
    }
    bind_composite_tensors(archive, loader, architecture, block_count, &mut bindings)?;
    if matches!(
        loader,
        NormalLoaderType::ExaoneMoe | NormalLoaderType::Mellum
    ) {
        bind_root_mtp(archive, loader, architecture, block_count, &mut bindings)?;
    }
    let nextn_tensors = match loader {
        NormalLoaderType::GlmMoeDsa | NormalLoaderType::Dots3Note | NormalLoaderType::Xing4_0 => {
            GLM_DSA_NEXTN_TENSORS
        }
        NormalLoaderType::Hy3 => HY3_NEXTN_TENSORS,
        NormalLoaderType::Step3p5 => STEP35_NEXTN_TENSORS,
        NormalLoaderType::MimoV2 => MIMO2_NEXTN_TENSORS,
        _ => &[],
    };
    if !nextn_tensors.is_empty() {
        bind_mtp_layers(
            archive,
            loader,
            architecture,
            block_count,
            nextn_tensors,
            &mut bindings,
        )?;
    }
    if matches!(loader, NormalLoaderType::MimoV2) {
        return Ok(bindings
            .iter()
            .map(|(name, binding)| (mimo2_name(name, block_count), binding.clone()))
            .collect());
    }
    let checkpoint_names = match loader {
        NormalLoaderType::Qwen => Some(QWEN1_RENAMES),
        NormalLoaderType::Exaone => Some(EXAONE_RENAMES),
        NormalLoaderType::Jais => Some(JAIS_RENAMES),
        NormalLoaderType::Gpt2 | NormalLoaderType::BigCode => Some(GPT2_RENAMES),
        _ => None,
    };
    if let Some(renames) = checkpoint_names {
        return Ok(bindings
            .iter()
            .map(|(name, binding)| (transformer_h_name(name, renames), binding.clone()))
            .collect());
    }
    if matches!(loader, NormalLoaderType::Llada) {
        return Ok(bindings
            .iter()
            .map(|(name, binding)| (llada_name(name), binding.clone()))
            .collect());
    }
    let renames = match loader {
        NormalLoaderType::Apertus => Some(APERTUS_RENAMES),
        NormalLoaderType::GptNeoX => Some(GPT_NEOX_RENAMES),
        NormalLoaderType::Bloom | NormalLoaderType::Falcon => Some(BLOOM_RENAMES),
        NormalLoaderType::Mpt => Some(MPT_RENAMES),
        NormalLoaderType::ChatGlm => Some(CHATGLM_RENAMES),
        NormalLoaderType::Grok => Some(GROK_RENAMES),
        NormalLoaderType::Dbrx => Some(DBRX_RENAMES),
        NormalLoaderType::OpenElm => Some(OPENELM_RENAMES),
        NormalLoaderType::Maincoder => Some(MAINCODER_RENAMES),
        NormalLoaderType::Refact => Some(REFACT_RENAMES),
        _ => None,
    };
    if let Some(renames) = renames {
        return Ok(bindings
            .iter()
            .map(|(name, binding)| (renamed(name, renames), binding.clone()))
            .collect());
    }
    let plamo = match loader {
        NormalLoaderType::Plamo => Some(PLAMO_RENAMES),
        NormalLoaderType::Plamo3 => Some(PLAMO3_RENAMES),
        _ => None,
    };
    if let Some(renames) = plamo {
        return Ok(bindings
            .iter()
            .map(|(name, binding)| (plamo_name(name, renames), binding.clone()))
            .collect());
    }
    if matches!(loader, NormalLoaderType::FalconH1) {
        return Ok(bindings
            .iter()
            .map(|(name, binding)| (falcon_h1_name(name), binding.clone()))
            .collect());
    }
    Ok(bindings)
}

// transformers' names for a Mamba 1 stack: the root, each layer's prefix, its first norm and its mixer, and for
// Jamba its attention, second norm and feed-forward
struct Mamba1Names {
    root: [(&'static str, &'static str); 3],
    layer: &'static str,
    norm: &'static str,
    mixer: &'static str,
    attention: Option<&'static str>,
    ffn: Option<(&'static str, &'static str)>,
}

const MAMBA1_NAMES: Mamba1Names = Mamba1Names {
    root: [
        ("token_embd.weight", "backbone.embeddings.weight"),
        ("output_norm.weight", "backbone.norm_f.weight"),
        ("output.weight", "lm_head.weight"),
    ],
    layer: "backbone.layers",
    norm: "norm",
    mixer: "mixer",
    attention: None,
    ffn: None,
};

const JAMBA_NAMES: Mamba1Names = Mamba1Names {
    root: [
        ("token_embd.weight", "model.embed_tokens.weight"),
        ("output_norm.weight", "model.final_layernorm.weight"),
        ("output.weight", "lm_head.weight"),
    ],
    layer: "model.layers",
    norm: "input_layernorm",
    mixer: "mamba",
    attention: Some("self_attn"),
    ffn: Some(("pre_ff_layernorm", "feed_forward")),
};

// llama.cpp's `mamba` (Mamba 1, Falcon-Mamba) and `jamba` GGUFs under transformers' names; `ssm_dt` is `dt_proj`,
// weight and bias, and Jamba's experts stay stacked as llama.cpp wrote them
fn mamba1_bindings(archive: &GgufArchive, names: &Mamba1Names) -> Result<GgufBindingMap> {
    let mut bindings = GgufBindingMap::new();
    for (source, native) in names.root {
        if archive.tensors().contains_key(source) {
            bindings.insert(native.to_string(), GgufTensorBinding::tensor(source));
        }
    }
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        let p = format!("{}.{layer}", names.layer);
        let m = names.mixer;
        let target = match (role, names.attention, names.ffn) {
            ("attn_norm", ..) => format!("{p}.{}.{suffix}", names.norm),
            ("ssm_in", ..) => format!("{p}.{m}.in_proj.{suffix}"),
            ("ssm_conv1d", ..) => format!("{p}.{m}.conv1d.{suffix}"),
            ("ssm_x", ..) => format!("{p}.{m}.x_proj.{suffix}"),
            ("ssm_dt", ..) => format!("{p}.{m}.dt_proj.{suffix}"),
            ("ssm_dt_norm", ..) => format!("{p}.{m}.dt_layernorm.{suffix}"),
            ("ssm_b_norm", ..) => format!("{p}.{m}.b_layernorm.{suffix}"),
            ("ssm_c_norm", ..) => format!("{p}.{m}.c_layernorm.{suffix}"),
            ("ssm_a", ..) => format!("{p}.{m}.A_log"),
            ("ssm_d", ..) => format!("{p}.{m}.D"),
            ("ssm_out", ..) => format!("{p}.{m}.out_proj.{suffix}"),
            ("attn_q", Some(a), _) => format!("{p}.{a}.q_proj.{suffix}"),
            ("attn_k", Some(a), _) => format!("{p}.{a}.k_proj.{suffix}"),
            ("attn_v", Some(a), _) => format!("{p}.{a}.v_proj.{suffix}"),
            ("attn_output", Some(a), _) => format!("{p}.{a}.o_proj.{suffix}"),
            ("ffn_norm", _, Some((norm, _))) => format!("{p}.{norm}.{suffix}"),
            ("ffn_gate", _, Some((_, f))) => format!("{p}.{f}.gate_proj.{suffix}"),
            ("ffn_up", _, Some((_, f))) => format!("{p}.{f}.up_proj.{suffix}"),
            ("ffn_down", _, Some((_, f))) => format!("{p}.{f}.down_proj.{suffix}"),
            ("ffn_gate_inp", _, Some((_, f))) => format!("{p}.{f}.router.{suffix}"),
            ("ffn_gate_exps", _, Some((_, f))) => format!("{p}.{f}.experts.gate_proj.{suffix}"),
            ("ffn_up_exps", _, Some((_, f))) => format!("{p}.{f}.experts.up_proj.{suffix}"),
            ("ffn_down_exps", _, Some((_, f))) => format!("{p}.{f}.experts.down_proj.{suffix}"),
            _ => continue,
        };
        let mut binding = GgufTensorBinding::tensor(name);
        let shape = archive.tensor_info(name)?.shape().to_vec();
        binding = match role {
            "ssm_conv1d" if shape.len() == 2 => binding.reshape(vec![shape[0], 1, shape[1]]),
            // A per (channel, state item), stored as -exp(A_log)
            "ssm_a" => binding.affine(-1.0, 0.0).log(),
            "ssm_d" => binding.reshape(vec![shape.iter().product()]),
            // transformers routes in f32
            "ffn_gate_inp" => binding.cast(DType::F32),
            _ => binding,
        };
        bindings.insert(target, binding);
    }
    Ok(bindings)
}

const ZAYA1_ROOT: [(&str, &str); 5] = [
    ("token_embd.weight", "model.embed_tokens.weight"),
    ("res_scale_in.weight", "model.input_hidden_states.weight"),
    ("res_scale_in.bias", "model.input_hidden_states.bias"),
    ("output_norm.weight", "model.norm.weight"),
    ("output.weight", "lm_head.weight"),
];

fn zaya1_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let mut bindings = GgufBindingMap::new();
    for (source, native) in ZAYA1_ROOT {
        bind(archive, &mut bindings, native, source);
    }
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        let p = format!("model.layers.{layer}");
        if role == "ffn_gate_up_exps" {
            bind_fused_expert_gate_up(
                archive,
                &NormalLoaderType::Zaya1,
                &p,
                suffix,
                name,
                &mut bindings,
            )?;
            continue;
        }
        let target = match role {
            "attn_norm" => format!("{p}.input_layernorm.{suffix}"),
            "attn_q" => format!("{p}.self_attn.qkv_proj.q_proj.{suffix}"),
            "attn_k" => format!("{p}.self_attn.qkv_proj.k_proj.{suffix}"),
            "attn_v" => format!("{p}.self_attn.qkv_proj.v_proj.{suffix}"),
            "ssm_conv1d" => format!("{p}.self_attn.qkv_proj.conv_qk_depthwise.{suffix}"),
            "cca_conv_grp" => format!("{p}.self_attn.qkv_proj.conv_qk_grouped.{suffix}"),
            "cca_temp" => format!("{p}.self_attn.qk_norm.temp.{suffix}"),
            "attn_output" => format!("{p}.self_attn.o_proj.{suffix}"),
            "attn_res_scale_hs" => {
                format!("{p}.post_attention_residual_scale.hs_scale.{suffix}")
            }
            "attn_resid_scale" => {
                format!("{p}.post_attention_residual_scale.res_scale.{suffix}")
            }
            "ffn_norm" => format!("{p}.post_attention_layernorm.{suffix}"),
            "ffn_gate_inp" => format!("{p}.mlp.gate.down_proj.{suffix}"),
            "ffn_router_eda" => format!("{p}.mlp.gate.router_states_scale.{suffix}"),
            "ffn_router_norm" => format!("{p}.mlp.gate.router_mlp.norm.{suffix}"),
            "ffn_router_fc1" => format!("{p}.mlp.gate.router_mlp.fc1.{suffix}"),
            "ffn_router_fc2" => format!("{p}.mlp.gate.router_mlp.fc2.{suffix}"),
            "ffn_router_out" => format!("{p}.mlp.gate.router_mlp.out_proj.{suffix}"),
            "ffn_exp_probs_b" => format!("{p}.mlp.gate.balancing_biases.{suffix}"),
            "ffn_down_exps" => format!("{p}.mlp.experts.down_proj.{suffix}"),
            "ffn_res_scale_hs" => format!("{p}.post_mlp_residual_scale.hs_scale.{suffix}"),
            "ffn_resid_scale" => format!("{p}.post_mlp_residual_scale.res_scale.{suffix}"),
            _ => continue,
        };
        bindings.insert(target, GgufTensorBinding::tensor(name));
    }
    Ok(bindings)
}

const METIS_ROOT: [(&str, &str); 26] = [
    ("token_embd.weight", "embedding.weight"),
    ("output_norm.weight", "final_norm.weight"),
    ("output.weight", "lm_head.weight"),
    (
        "depth_mem_state_write.weight",
        "depth_memory.state_write.weight",
    ),
    (
        "depth_mem_meta_write.weight",
        "depth_memory.metadata_write.weight",
    ),
    ("depth_mem_entry_bias.weight", "depth_memory.entry_bias"),
    ("depth_mem_query.weight", "depth_memory.query.weight"),
    ("depth_mem_query.bias", "depth_memory.query.bias"),
    ("depth_mem_key.weight", "depth_memory.key.weight"),
    ("depth_mem_key.bias", "depth_memory.key.bias"),
    ("depth_mem_value.weight", "depth_memory.value.weight"),
    ("depth_mem_value.bias", "depth_memory.value.bias"),
    ("depth_mem_out.weight", "depth_memory.output.weight"),
    ("depth_mem_out.bias", "depth_memory.output.bias"),
    (
        "depth_mem_route_state.weight",
        "depth_memory.route_state.weight",
    ),
    (
        "depth_mem_route_retr.weight",
        "depth_memory.route_retr.weight",
    ),
    (
        "depth_mem_route_diff.weight",
        "depth_memory.route_diff.weight",
    ),
    (
        "depth_mem_route_hist.weight",
        "depth_memory.route_hist.weight",
    ),
    ("depth_mem_route.bias", "depth_memory.route_projection.bias"),
    (
        "depth_mem_stream_gate.weight",
        "depth_memory.stream_gate_scaled",
    ),
    (
        "depth_mem_stream_gate.bias",
        "depth_memory.stream_gate_bias",
    ),
    (
        "cont_hidden_state.weight",
        "continuation.hidden_state.weight",
    ),
    ("cont_hidden_retr.weight", "continuation.hidden_retr.weight"),
    ("cont_hidden_diff.weight", "continuation.hidden_diff.weight"),
    (
        "cont_hidden_route.weight",
        "continuation.hidden_route.weight",
    ),
    ("cont_hidden.bias", "continuation.hidden.bias"),
];

fn metis_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let mut bindings = GgufBindingMap::new();
    let outputs = ["weight", "bias"].map(|suffix| {
        (
            format!("cont_output.{suffix}"),
            format!("continuation.output.{suffix}"),
        )
    });
    let root = METIS_ROOT.iter().map(|&(source, native)| (source, native));
    let outputs = outputs
        .iter()
        .map(|(source, native)| (&**source, &**native));
    for (source, native) in root.chain(outputs) {
        bind(archive, &mut bindings, native, source);
    }
    // a row for each stream in the published model, a column here
    bindings.insert(
        "stream_embeddings".to_string(),
        GgufTensorBinding::tensor("stream_embd.weight").transpose(0, 1),
    );
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        let mut binding = GgufTensorBinding::tensor(name);
        if matches!(role, "ssm_a" | "ssm_d" | "ssm_norm" | "ssm_conv1d") {
            binding = granite_ssm_binding(archive, role, name, binding)?;
        }
        let target = match role {
            "attn_norm" => format!("mixer_connection.norm.{suffix}"),
            "ffn_norm" => format!("moe_connection.norm.{suffix}"),
            "hc_attn_mix" | "hc_attn_read" | "hc_attn_write" => {
                format!("mixer_connection.{}", role.trim_start_matches("hc_attn_"))
            }
            "hc_ffn_mix" | "hc_ffn_read" | "hc_ffn_write" => {
                format!("moe_connection.{}", role.trim_start_matches("hc_ffn_"))
            }
            "ssm_in" => format!("mixer.impl.mixer.in_proj.{suffix}"),
            "ssm_conv1d" => format!("mixer.impl.mixer.conv1d.{suffix}"),
            "ssm_dt" => "mixer.impl.mixer.dt_bias".to_string(),
            "ssm_a" => "mixer.impl.mixer.A_log".to_string(),
            "ssm_d" => "mixer.impl.mixer.D".to_string(),
            "ssm_norm" => format!("mixer.impl.mixer.norm.{suffix}"),
            "ssm_out" => format!("mixer.impl.mixer.out_proj.{suffix}"),
            "attn_qkv" => format!("mixer.qkv.{suffix}"),
            "attn_output" => format!("mixer.out.{suffix}"),
            "attn_pass_lora_down" => format!("mixer.pass_lora_down.{suffix}"),
            "attn_pass_lora_up" => format!("mixer.pass_lora_up.{suffix}"),
            "attn_pass_gate" => "mixer.pass_gates_tanh".to_string(),
            "ffn_latent_down" => format!("moe.latent_down.{suffix}"),
            "ffn_latent_up" => format!("moe.latent_up.{suffix}"),
            "ffn_gate_inp" => format!("moe.expert_router.{suffix}"),
            "exp_probs_b" => "moe.selection_bias".to_string(),
            "ffn_exp_embd" => "moe.expert_embeddings".to_string(),
            "ffn_gate_up_exps" => format!("moe.local_experts.gate_up.{suffix}"),
            "ffn_down_exps" => format!("moe.local_experts.down.{suffix}"),
            "ffn_gate_shexp" => format!("moe.shared_expert.gate_proj.{suffix}"),
            "ffn_up_shexp" => format!("moe.shared_expert.up_proj.{suffix}"),
            "ffn_down_shexp" => format!("moe.shared_expert.down.{suffix}"),
            _ => continue,
        };
        bindings.insert(format!("layers.{layer}.{target}"), binding);
    }
    Ok(bindings)
}

fn limite_bindings(archive: &GgufArchive) -> GgufBindingMap {
    let mut bindings = GgufBindingMap::new();
    for (source, native) in [
        ("token_embd.weight", "model.embed_tokens.weight"),
        ("value_embd.weight", "model.value_embeds.weight"),
    ] {
        bind(archive, &mut bindings, native, source);
    }
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        let target = match role {
            "attn_q" => format!("self_attn.q_proj.{suffix}"),
            "attn_k" => format!("self_attn.k_proj.{suffix}"),
            "attn_v" => format!("self_attn.v_proj.{suffix}"),
            "attn_output" => format!("self_attn.o_proj.{suffix}"),
            "attn_gate" => "self_attn.attn_gate".to_string(),
            "attn_ve_gate" => "self_attn.ve_gate".to_string(),
            "attn_xsa_alpha" => "self_attn.xsa_share".to_string(),
            "attn_resid_scale" => "resid_lambda_attn".to_string(),
            "ffn_resid_scale" => "resid_lambda_mlp".to_string(),
            "ffn_gate" => format!("mlp.gate_proj.{suffix}"),
            "ffn_up" => format!("mlp.up_proj.{suffix}"),
            "ffn_down" => format!("mlp.down_proj.{suffix}"),
            "mudd_down" | "mudd_up" => format!("{role}.{suffix}"),
            _ => continue,
        };
        bindings.insert(
            format!("model.layers.{layer}.{target}"),
            GgufTensorBinding::tensor(name),
        );
    }
    bindings
}

const QUARK_ROOT: [(&str, &str); 4] = [
    ("token_embd.weight", "model.embed_tokens.weight"),
    ("token_embd_norm.weight", "model.norm_emb.weight"),
    ("output_norm.weight", "model.norm.weight"),
    ("rope_freqs.weight", "model.rope_freqs.weight"),
];

fn quark_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let mut bindings = GgufBindingMap::new();
    for (source, native) in QUARK_ROOT {
        bind(archive, &mut bindings, native, source);
    }
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        let p = format!("model.layers.{layer}");
        let slides = archive.contains_tensor(&format!("blk.{layer}.local_mix.weight"));
        let attention = if slides { "mixer.swa" } else { "mixer" };
        let mut binding = GgufTensorBinding::tensor(name);
        let target = match role {
            "attn_norm" => format!("norm_mix.{suffix}"),
            "post_attention_norm" => format!("post_mix.{suffix}"),
            "ffn_norm" => format!("norm_mlp.{suffix}"),
            "post_ffw_norm" => format!("post_mlp.{suffix}"),
            "attn_q" => format!("{attention}.q_proj.{suffix}"),
            "attn_k" => format!("{attention}.k_proj.{suffix}"),
            "attn_v" => format!("{attention}.v_proj.{suffix}"),
            "attn_output" => format!("{attention}.o_proj.{suffix}"),
            "attn_q_norm" => format!("{attention}.q_norm.{suffix}"),
            "attn_k_norm" => format!("{attention}.k_norm.{suffix}"),
            "attn_sinks" => format!("{attention}.sink"),
            "attn_value_res_z" => format!("{attention}.mgvr.w_z"),
            "attn_value_res_lambda" => format!("{attention}.mgvr.lam"),
            "local_mix" => "mixer.mix_share".to_string(),
            "shortconv.in_proj" => format!("mixer.conv.in_proj.{suffix}"),
            "shortconv.out_proj" => format!("mixer.conv.out_proj.{suffix}"),
            "shortconv.conv" => {
                let shape = archive.tensor_info(name)?.shape();
                let &[channels, kernel] = shape else {
                    bail!("Quark's convolution `{name}` has the shape {shape:?}");
                };
                binding = binding.reshape(vec![channels, 1, kernel]);
                format!("mixer.conv.conv.{suffix}")
            }
            "ffn_gate" => format!("mlp.gate_proj.{suffix}"),
            "ffn_up" => format!("mlp.up_proj.{suffix}"),
            "ffn_down" => format!("mlp.down_proj.{suffix}"),
            _ => continue,
        };
        bindings.insert(format!("{p}.{target}"), binding);
    }
    Ok(bindings)
}

const PLAMO2_ROOT: [(&str, &str); 3] = [
    ("token_embd.weight", "model.embed_tokens.weight"),
    ("output_norm.weight", "model.norm.weight"),
    ("output.weight", "lm_head.weight"),
];

fn plamo2_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let mut bindings = GgufBindingMap::new();
    for (source, native) in PLAMO2_ROOT {
        bind(archive, &mut bindings, native, source);
    }
    for name in archive.tensors().keys() {
        // the converter leaves the suffix off A, D and most norms
        let bare = format!("{name}.weight");
        let Some((layer, role, suffix)) =
            parse_block_tensor(name).or_else(|| parse_block_tensor(&bare))
        else {
            continue;
        };
        let target = match (role, suffix) {
            ("attn_norm", _) => "pre_mixer_norm.weight",
            ("post_attention_norm", _) => "post_mixer_norm.weight",
            ("ffn_norm", _) => "pre_mlp_norm.weight",
            ("post_ffw_norm", _) => "post_mlp_norm.weight",
            ("ffn_up", _) => "mlp.gate_up_proj.weight",
            ("ffn_down", _) => "mlp.down_proj.weight",
            ("attn_qkv", _) => "mixer.qkv_proj.weight",
            ("attn_output", _) => "mixer.o_proj.weight",
            ("attn_q_norm", _) => "mixer.q_weight",
            ("attn_k_norm", _) => "mixer.k_weight",
            ("ssm_in", _) => "mixer.in_proj.weight",
            ("ssm_conv1d", _) => "mixer.conv1d.weight",
            ("ssm_x", _) => "mixer.bcdt_proj.weight",
            ("ssm_dt", "bias") => "mixer.dt_bias",
            ("ssm_dt", _) => "mixer.dt_proj.weight",
            ("ssm_dt_norm", _) => "mixer.dt_norm_weight",
            ("ssm_b_norm", _) => "mixer.B_norm_weight",
            ("ssm_c_norm", _) => "mixer.C_norm_weight",
            ("ssm_a", _) => "mixer.A_log",
            ("ssm_d", _) => "mixer.D",
            ("ssm_out", _) => "mixer.out_proj.weight",
            _ => continue,
        };
        let shape = archive.tensor_info(name)?.shape().to_vec();
        let binding = GgufTensorBinding::tensor(name);
        let binding = match role {
            "ssm_conv1d" if shape.len() == 2 => binding.reshape(vec![shape[0], 1, shape[1]]),
            // stored as -exp(A_log)
            "ssm_a" => binding.affine(-1.0, 0.0).log(),
            // one KV head's weights lose their first dimension
            "attn_q_norm" | "attn_k_norm" if shape.len() == 1 => binding.reshape(vec![1, shape[0]]),
            _ => binding,
        };
        bindings.insert(format!("model.layers.layers.{layer}.{target}"), binding);
    }
    Ok(bindings)
}

// llama.cpp fuses the six token-shift mixes along the first dim in this order
const RWKV7_MIXES: [&str; 6] = ["x_r", "x_w", "x_k", "x_v", "x_a", "x_g"];
const RWKV7_ROOT: [(&str, &str); 6] = [
    ("token_embd.weight", "model.embeddings.weight"),
    ("token_embd_norm.weight", "model.layers.0.pre_norm.weight"),
    ("token_embd_norm.bias", "model.layers.0.pre_norm.bias"),
    ("output_norm.weight", "model.norm.weight"),
    ("output_norm.bias", "model.norm.bias"),
    ("output.weight", "lm_head.weight"),
];

// llama.cpp's `rwkv7` GGUF under flash-linear-attention's names; its LoRAs are fla's as they are (`w1` the down
// projection, `w2` the up, `w0` the up's bias)
fn rwkv7_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let head_size = metadata_usize(archive, "rwkv7.wkv.head_size")?;
    let mut bindings = GgufBindingMap::new();
    for (source, native) in RWKV7_ROOT {
        if archive.tensors().contains_key(source) {
            bindings.insert(native.to_string(), GgufTensorBinding::tensor(source));
        }
    }
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        let (p, a) = (
            format!("model.layers.{layer}"),
            format!("model.layers.{layer}.attn"),
        );
        let shape = archive.tensor_info(name)?.shape().to_vec();
        let flat = || GgufTensorBinding::tensor(name).reshape(vec![shape.iter().product()]);
        if role == "time_mix_lerp_fused" {
            let width = shape.iter().product::<usize>() / RWKV7_MIXES.len();
            for (i, mix) in RWKV7_MIXES.iter().enumerate() {
                let binding = GgufTensorBinding::tensor(name)
                    .reshape(vec![RWKV7_MIXES.len(), width])
                    .slice(0, i, 1)
                    .reshape(vec![1, 1, width]);
                bindings.insert(format!("{a}.{mix}"), binding);
            }
            continue;
        }
        let lora = |which: &str, part: &str| format!("{a}.{which}_lora.lora.{part}");
        let (target, binding) = match role {
            "attn_norm" => (
                format!("{p}.attn_norm.{suffix}"),
                GgufTensorBinding::tensor(name),
            ),
            "attn_norm_2" => (
                format!("{p}.ffn_norm.{suffix}"),
                GgufTensorBinding::tensor(name),
            ),
            "time_mix_receptance" => (
                format!("{a}.r_proj.{suffix}"),
                GgufTensorBinding::tensor(name),
            ),
            "time_mix_key" => (
                format!("{a}.k_proj.{suffix}"),
                GgufTensorBinding::tensor(name),
            ),
            "time_mix_value" => (
                format!("{a}.v_proj.{suffix}"),
                GgufTensorBinding::tensor(name),
            ),
            "time_mix_output" => (
                format!("{a}.o_proj.{suffix}"),
                GgufTensorBinding::tensor(name),
            ),
            "time_mix_ln" => (
                format!("{a}.g_norm.{suffix}"),
                GgufTensorBinding::tensor(name),
            ),
            "time_mix_k_k" => (format!("{a}.k_k"), flat()),
            "time_mix_k_a" => (format!("{a}.k_a"), flat()),
            // flattened by the converter, `(heads, head_size)` in the checkpoint
            "time_mix_r_k" => {
                let width = shape.iter().product::<usize>();
                let binding =
                    GgufTensorBinding::tensor(name).reshape(vec![width / head_size, head_size]);
                (format!("{a}.r_k"), binding)
            }
            "channel_mix_key" => (
                format!("{p}.ffn.key.{suffix}"),
                GgufTensorBinding::tensor(name),
            ),
            "channel_mix_value" => (
                format!("{p}.ffn.value.{suffix}"),
                GgufTensorBinding::tensor(name),
            ),
            "channel_mix_lerp_k" => (format!("{p}.ffn.x_k"), flat()),
            role => {
                let Some((which, part)) = role
                    .strip_prefix("time_mix_")
                    .and_then(|rest| rest.split_at_checked(1))
                    .filter(|(which, part)| {
                        matches!(*which, "w" | "a" | "v" | "g") && part.len() == 1
                    })
                else {
                    continue;
                };
                match part {
                    "0" => (format!("{}.bias", lora(which, "2")), flat()),
                    "1" => (
                        format!("{}.weight", lora(which, "0")),
                        GgufTensorBinding::tensor(name),
                    ),
                    "2" => (
                        format!("{}.weight", lora(which, "2")),
                        GgufTensorBinding::tensor(name),
                    ),
                    _ => continue,
                }
            }
        };
        bindings.insert(target, binding);
    }
    Ok(bindings)
}

// the order llama.cpp fuses RWKV-6's five data-dependent mixes in
const RWKV6_MIXES: [&str; 5] = [
    "time_maa_w",
    "time_maa_k",
    "time_maa_v",
    "time_maa_r",
    "time_maa_g",
];
const RWKV6_ROOT: [(&str, &str); 6] = [
    ("token_embd.weight", "rwkv.embeddings.weight"),
    ("token_embd_norm.weight", "rwkv.blocks.0.pre_ln.weight"),
    ("token_embd_norm.bias", "rwkv.blocks.0.pre_ln.bias"),
    ("output_norm.weight", "rwkv.ln_out.weight"),
    ("output_norm.bias", "rwkv.ln_out.bias"),
    ("output.weight", "head.weight"),
];

// llama.cpp's `rwkv6` GGUF under RWKV's HF names: its converter transposed the LoRAs (`w2` permuted) and fused the
// five mixes; its output and channel-mix value weights stay divided, as the config's `rescaled_every` says
fn rwkv6_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let mut bindings = GgufBindingMap::new();
    for (source, native) in RWKV6_ROOT {
        if archive.tensors().contains_key(source) {
            bindings.insert(native.to_string(), GgufTensorBinding::tensor(source));
        }
    }
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        let p = format!("rwkv.blocks.{layer}");
        let (a, f) = (format!("{p}.attention"), format!("{p}.feed_forward"));
        let shape = archive.tensor_info(name)?.shape().to_vec();
        let width = shape.iter().product::<usize>();
        let tensor = || GgufTensorBinding::tensor(name);
        let row = || tensor().reshape(vec![1, 1, width]);
        if role == "time_mix_lerp_fused" {
            let hidden = width / RWKV6_MIXES.len();
            for (i, mix) in RWKV6_MIXES.iter().enumerate() {
                let binding = tensor()
                    .reshape(vec![RWKV6_MIXES.len(), hidden])
                    .slice(0, i, 1)
                    .reshape(vec![1, 1, hidden]);
                bindings.insert(format!("{a}.{mix}"), binding);
            }
            continue;
        }
        let (target, binding) = match role {
            "attn_norm" => (format!("{p}.ln1.{suffix}"), tensor()),
            "attn_norm_2" => (format!("{p}.ln2.{suffix}"), tensor()),
            "time_mix_lerp_x" => (format!("{a}.time_maa_x"), row()),
            "time_mix_w1" => (format!("{a}.time_maa_w1"), tensor().transpose(0, 1)),
            "time_mix_w2" => (format!("{a}.time_maa_w2"), tensor().permute(vec![0, 2, 1])),
            "time_mix_decay" => (format!("{a}.time_decay"), row()),
            "time_mix_decay_w1" => (format!("{a}.time_decay_w1"), tensor().transpose(0, 1)),
            "time_mix_decay_w2" => (format!("{a}.time_decay_w2"), tensor().transpose(0, 1)),
            "time_mix_first" => (format!("{a}.time_faaaa"), tensor()),
            "time_mix_receptance" => (format!("{a}.receptance.{suffix}"), tensor()),
            "time_mix_key" => (format!("{a}.key.{suffix}"), tensor()),
            "time_mix_value" => (format!("{a}.value.{suffix}"), tensor()),
            "time_mix_gate" => (format!("{a}.gate.{suffix}"), tensor()),
            "time_mix_output" => (format!("{a}.output.{suffix}"), tensor()),
            "time_mix_ln" => (format!("{a}.ln_x.{suffix}"), tensor()),
            "channel_mix_lerp_k" => (format!("{f}.time_maa_k"), row()),
            "channel_mix_lerp_r" => (format!("{f}.time_maa_r"), row()),
            "channel_mix_key" => (format!("{f}.key.{suffix}"), tensor()),
            "channel_mix_receptance" => (format!("{f}.receptance.{suffix}"), tensor()),
            "channel_mix_value" => (format!("{f}.value.{suffix}"), tensor()),
            _ => continue,
        };
        bindings.insert(target, binding);
    }
    Ok(bindings)
}

const RWKV_HYBRID_ROOT: [(&str, &str); 3] = [
    ("token_embd.weight", "model.embed_tokens.weight"),
    ("output_norm.weight", "model.norm.weight"),
    ("output.weight", "lm_head.weight"),
];
// ARWKV's fused mixes, the gate's last when the model has one
const ARWKV7_MIXES: [&str; 6] = ["x_r", "x_w", "x_k", "x_v", "x_a", "x_g"];
// QRWKV6's checkpoint stacks its mix LoRAs r, k, v, w, g; llama.cpp's converter reorders them w, k, v, r, g, and
// this permutation (its own inverse) takes either order to the other
const RWKV6_QWEN2_MIX_ORDER: [usize; 5] = [3, 1, 2, 0, 4];

// the hybrids' Qwen2 half: the roots, the two RMSNorms and the MLP; the role's target or `None` for a time-mix tensor
fn rwkv_hybrid_qwen2_target(prefix: &str, role: &str, suffix: &str) -> Option<String> {
    let name = match role {
        "attn_norm" => "input_layernorm",
        "ffn_norm" => "post_attention_layernorm",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        _ => return None,
    };
    Some(format!("{prefix}.{name}.{suffix}"))
}

fn rwkv_hybrid_root(archive: &GgufArchive, bindings: &mut GgufBindingMap) {
    for (source, native) in RWKV_HYBRID_ROOT {
        if archive.tensors().contains_key(source) {
            bindings.insert(native.to_string(), GgufTensorBinding::tensor(source));
        }
    }
}

// llama.cpp's `arwkv7` GGUF under ARWKV's names: BlinkDL's LoRA matrices (`x @ w1`), which the converter transposed,
// and its vectors as `(1, 1, hidden)` rows
fn arwkv7_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let head_size = metadata_usize(archive, "arwkv7.wkv.head_size")?;
    let mut bindings = GgufBindingMap::new();
    rwkv_hybrid_root(archive, &mut bindings);
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        let p = format!("model.layers.{layer}");
        let a = format!("{p}.self_attn.time_mixer");
        let shape = archive.tensor_info(name)?.shape().to_vec();
        let width = shape.iter().product::<usize>();
        let tensor = || GgufTensorBinding::tensor(name);
        let row = || tensor().reshape(vec![1, 1, width]);
        if let Some(target) = rwkv_hybrid_qwen2_target(&p, role, suffix) {
            bindings.insert(target, tensor());
            continue;
        }
        if role == "time_mix_lerp_fused" {
            // five mixes, or six with the gate
            let mixes = shape[0];
            let hidden = width / mixes;
            for (i, mix) in ARWKV7_MIXES.iter().take(mixes).enumerate() {
                let binding = tensor()
                    .reshape(vec![mixes, hidden])
                    .slice(0, i, 1)
                    .reshape(vec![1, 1, hidden]);
                bindings.insert(format!("{a}.{mix}"), binding);
            }
            continue;
        }
        let (target, binding) = match role {
            "time_mix_receptance" => (format!("{a}.receptance.{suffix}"), tensor()),
            "time_mix_key" => (format!("{a}.key.{suffix}"), tensor()),
            "time_mix_value" => (format!("{a}.value.{suffix}"), tensor()),
            "time_mix_output" => (format!("{a}.output.{suffix}"), tensor()),
            "time_mix_ln" => (format!("{a}.ln_x.{suffix}"), tensor()),
            "time_mix_k_k" => (format!("{a}.k_k"), row()),
            "time_mix_k_a" => (format!("{a}.k_a"), row()),
            "time_mix_r_k" => (
                format!("{a}.r_k"),
                tensor().reshape(vec![width / head_size, head_size]),
            ),
            role => {
                let Some((which, part)) = role
                    .strip_prefix("time_mix_")
                    .and_then(|rest| rest.split_at_checked(1))
                    .filter(|(which, part)| {
                        matches!(*which, "w" | "a" | "v" | "g") && part.len() == 1
                    })
                else {
                    continue;
                };
                match part {
                    "0" => (format!("{a}.{which}0"), row()),
                    "1" | "2" => (format!("{a}.{which}{part}"), tensor().transpose(0, 1)),
                    _ => continue,
                }
            }
        };
        bindings.insert(target, binding);
    }
    Ok(bindings)
}

// llama.cpp's `rwkv6qwen2` GGUF under QRWKV6's names: Qwen2's projections with their biases, RWKV-6's LoRAs transposed
// back (`w2` permuted) and the mix LoRAs returned to the checkpoint's order
fn rwkv6qwen2_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let mut bindings = GgufBindingMap::new();
    rwkv_hybrid_root(archive, &mut bindings);
    let mixes = RWKV6_QWEN2_MIX_ORDER.len();
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        let p = format!("model.layers.{layer}");
        let a = format!("{p}.self_attn");
        let shape = archive.tensor_info(name)?.shape().to_vec();
        let width = shape.iter().product::<usize>();
        let tensor = || GgufTensorBinding::tensor(name);
        let row = || tensor().reshape(vec![1, 1, width]);
        if let Some(target) = rwkv_hybrid_qwen2_target(&p, role, suffix) {
            bindings.insert(target, tensor());
            continue;
        }
        if role == "time_mix_lerp_fused" {
            let hidden = width / RWKV6_MIXES.len();
            for (i, mix) in RWKV6_MIXES.iter().enumerate() {
                let binding = tensor()
                    .reshape(vec![RWKV6_MIXES.len(), hidden])
                    .slice(0, i, 1)
                    .reshape(vec![1, 1, hidden]);
                bindings.insert(format!("{a}.{mix}"), binding);
            }
            continue;
        }
        // the mix LoRA's five blocks along `dim` of `binding` (`len` wide), in the checkpoint's order
        let reordered = |binding: GgufTensorBinding, dim: usize, len: usize| {
            let block = len / mixes;
            let parts = RWKV6_QWEN2_MIX_ORDER
                .iter()
                .map(|i| binding.clone().slice(dim, i * block, block))
                .collect();
            GgufTensorBinding::concat(parts, dim)
        };
        let (target, binding) = match role {
            "time_mix_lerp_x" => (format!("{a}.time_maa_x"), row()),
            // `(5 rank, hidden)` stored, `(hidden, 5 rank)` read
            "time_mix_w1" => (
                format!("{a}.time_maa_w1"),
                reordered(tensor().transpose(0, 1), 1, shape[0]),
            ),
            // `(5, hidden, rank)` stored, `(5, rank, hidden)` read
            "time_mix_w2" => (
                format!("{a}.time_maa_w2"),
                reordered(tensor().permute(vec![0, 2, 1]), 0, mixes),
            ),
            "time_mix_decay" => (format!("{a}.time_decay"), row()),
            "time_mix_decay_w1" => (format!("{a}.time_decay_w1"), tensor().transpose(0, 1)),
            "time_mix_decay_w2" => (format!("{a}.time_decay_w2"), tensor().transpose(0, 1)),
            "time_mix_receptance" => (format!("{a}.q_proj.{suffix}"), tensor()),
            "time_mix_key" => (format!("{a}.k_proj.{suffix}"), tensor()),
            "time_mix_value" => (format!("{a}.v_proj.{suffix}"), tensor()),
            "time_mix_gate" => (format!("{a}.gate.{suffix}"), tensor()),
            "time_mix_output" => (format!("{a}.o_proj.{suffix}"), tensor()),
            _ => continue,
        };
        bindings.insert(target, binding);
    }
    Ok(bindings)
}

// Kimi's MoE module where DeepSeek's bindings write `mlp`; stacked GGUF experts keep `gate_proj`/`up_proj`/`down_proj`,
// as Mixtral's do
const KIMI_MOE_RENAMES: [(&str, &str); 3] = [
    (".mlp.experts.", ".block_sparse_moe.experts."),
    (".mlp.shared_experts.", ".block_sparse_moe.shared_experts."),
    (".mlp.gate.", ".block_sparse_moe.gate."),
];
// a KDA layer's tensors the DeepSeek bindings have no names for (or Mamba's), and the checkpoint's
const KIMI_KDA_ROLES: [(&str, &str); 6] = [
    ("ssm_f_a", "f_a_proj"),
    ("ssm_f_b", "f_b_proj"),
    ("ssm_g_a", "g_a_proj"),
    ("ssm_g_b", "g_b_proj"),
    ("ssm_beta", "b_proj"),
    ("ssm_norm", "o_norm"),
];

const DEEPSEEK4_ROOT: [(&str, &str); 6] = [
    ("token_embd.weight", "model.embed_tokens.weight"),
    ("output_norm.weight", "model.norm.weight"),
    ("output.weight", "lm_head.weight"),
    ("output_hc_fn.weight", "model.hc_head.hc_fn.weight"),
    ("output_hc_base.weight", "model.hc_head.hc_base.weight"),
    ("output_hc_scale.weight", "model.hc_head.hc_scale.weight"),
];

const DEEPSEEK4_BLOCK_ROLES: [(&str, &str); 36] = [
    ("attn_norm.weight", "input_layernorm.weight"),
    ("ffn_norm.weight", "post_attention_layernorm.weight"),
    ("hc_attn_fn.weight", "attn_hc.fn.weight"),
    ("hc_attn_base.weight", "attn_hc.base.weight"),
    ("hc_attn_scale.weight", "attn_hc.scale.weight"),
    ("hc_ffn_fn.weight", "ffn_hc.fn.weight"),
    ("hc_ffn_base.weight", "ffn_hc.base.weight"),
    ("hc_ffn_scale.weight", "ffn_hc.scale.weight"),
    ("attn_q_a.weight", "self_attn.q_a_proj.weight"),
    ("attn_q_a_norm.weight", "self_attn.q_a_norm.weight"),
    ("attn_q_b.weight", "self_attn.q_b_proj.weight"),
    ("attn_kv.weight", "self_attn.kv_proj.weight"),
    ("attn_kv_a_norm.weight", "self_attn.kv_norm.weight"),
    ("attn_output_a.weight", "self_attn.o_a_proj.weight"),
    ("attn_output_b.weight", "self_attn.o_b_proj.weight"),
    ("attn_sinks.weight", "self_attn.sinks.weight"),
    (
        "attn_compressor_kv.weight",
        "self_attn.compressor.kv_proj.weight",
    ),
    (
        "attn_compressor_gate.weight",
        "self_attn.compressor.gate_proj.weight",
    ),
    (
        "attn_compressor_ape.weight",
        "self_attn.compressor.position_bias.weight",
    ),
    (
        "attn_compressor_norm.weight",
        "self_attn.compressor.kv_norm.weight",
    ),
    (
        "indexer.attn_q_b.weight",
        "self_attn.compressor.indexer.q_b_proj.weight",
    ),
    (
        "indexer.proj.weight",
        "self_attn.compressor.indexer.scorer.weights_proj.weight",
    ),
    (
        "indexer_compressor_kv.weight",
        "self_attn.compressor.indexer.kv_proj.weight",
    ),
    (
        "indexer_compressor_gate.weight",
        "self_attn.compressor.indexer.gate_proj.weight",
    ),
    (
        "indexer_compressor_ape.weight",
        "self_attn.compressor.indexer.position_bias.weight",
    ),
    (
        "indexer_compressor_norm.weight",
        "self_attn.compressor.indexer.kv_norm.weight",
    ),
    ("ffn_gate_inp.weight", "mlp.gate.weight"),
    ("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),
    ("exp_probs_b_vl.bias", "mlp.gate.bias_vl"),
    ("ffn_gate_tid2eid.weight", "mlp.gate.tid2eid.weight"),
    ("ffn_gate_exps.weight", "mlp.experts.gate_proj.weight"),
    ("ffn_up_exps.weight", "mlp.experts.up_proj.weight"),
    ("ffn_down_exps.weight", "mlp.experts.down_proj.weight"),
    (
        "ffn_gate_shexp.weight",
        "mlp.shared_experts.gate_proj.weight",
    ),
    ("ffn_up_shexp.weight", "mlp.shared_experts.up_proj.weight"),
    (
        "ffn_down_shexp.weight",
        "mlp.shared_experts.down_proj.weight",
    ),
];

// where V4.1's tensors differ from V4's
const DEEPSEEK41_BLOCK_ROLES: [(&str, &str); 9] = [
    (
        "attn_compressor_kv.weight",
        "self_attn.compressor.wkv.weight",
    ),
    (
        "attn_compressor_gate.weight",
        "self_attn.compressor.wgate.weight",
    ),
    (
        "attn_compressor_norm.weight",
        "self_attn.compressor.norm.weight",
    ),
    ("indexer.attn_k.weight", "self_attn.indexer.wk.weight"),
    ("indexer.k_norm.weight", "self_attn.indexer.k_norm.weight"),
    ("indexer.attn_q_b.weight", "self_attn.indexer.wq_b.weight"),
    (
        "indexer.proj.weight",
        "self_attn.indexer.weights_proj.weight",
    ),
    ("engram_kv.weight", "engram.wkv.weight"),
    ("engram_gate.weight", "engram.gate"),
];
const NGRAM_TABLES: &str = "per_layer_token_embd.weight";

const DEEPSEEK4_NEXTN_ROLES: [(&str, &str); 9] = [
    ("nextn.eh_proj.weight", "eh_proj.weight"),
    ("nextn.enorm.weight", "enorm.weight"),
    ("nextn.hnorm.weight", "hnorm.weight"),
    ("nextn.shared_head_norm.weight", "shared_head.norm.weight"),
    ("nextn.shared_head_head.weight", "shared_head.head.weight"),
    ("nextn.embed_tokens.weight", "embed_tokens.weight"),
    ("hc_head_fn.weight", "hc_head.hc_fn.weight"),
    ("hc_head_base.weight", "hc_head.hc_base.weight"),
    ("hc_head_scale.weight", "hc_head.hc_scale.weight"),
];

fn deepseek4_bindings(
    archive: &GgufArchive,
    architecture: CanonicalGgufArchitecture,
) -> Result<GgufBindingMap> {
    let block_count = native_block_count(archive, architecture)?;
    let nextn = metadata_optional_usize(
        archive,
        &format!("{}.nextn_predict_layers", architecture.as_str()),
    )?
    .unwrap_or(0);
    let own_roles: &[(&str, &str)] = match architecture {
        CanonicalGgufArchitecture::DeepSeek41 => &DEEPSEEK41_BLOCK_ROLES,
        _ => &[],
    };
    let mut bindings = GgufBindingMap::new();
    // one tensor with every layer's rows, one layer after another
    if archive.tensors().contains_key(NGRAM_TABLES) {
        let layers = format!("{}.ple.layers", architecture.as_str());
        for layer in super::qwen_multimodal_bindings::metadata_usize_values(archive, &layers)? {
            bindings.insert(
                format!("model.layers.{layer}.engram.embed.weight"),
                GgufTensorBinding::tensor(NGRAM_TABLES),
            );
        }
    }
    for (source, native) in DEEPSEEK4_ROOT {
        if archive.tensors().contains_key(source) {
            bindings.insert(native.to_string(), GgufTensorBinding::tensor(source));
        }
    }
    for name in archive.tensors().keys() {
        let Some(rest) = name.strip_prefix("blk.") else {
            continue;
        };
        let Some((layer_str, suffix)) = rest.split_once('.') else {
            continue;
        };
        let Ok(layer) = layer_str.parse::<usize>() else {
            continue;
        };
        if layer < block_count {
            if let Some((_, target_suffix)) = own_roles
                .iter()
                .chain(&DEEPSEEK4_BLOCK_ROLES)
                .find(|(gguf_suffix, _)| *gguf_suffix == suffix)
            {
                bindings.insert(
                    format!("model.layers.{layer}.{target_suffix}"),
                    GgufTensorBinding::tensor(name),
                );
            }
        } else if nextn > 0
            && layer == block_count
            && let Some((_, target_suffix)) = DEEPSEEK4_NEXTN_ROLES
                .iter()
                .find(|(gguf_suffix, _)| *gguf_suffix == suffix)
                .or_else(|| {
                    DEEPSEEK4_BLOCK_ROLES
                        .iter()
                        .find(|(gguf_suffix, _)| *gguf_suffix == suffix)
                })
        {
            bindings.insert(
                format!("mtp.0.{target_suffix}"),
                GgufTensorBinding::tensor(name),
            );
        }
    }
    Ok(bindings)
}

// a KDA short convolution, which llama.cpp stores as `(1, width, 1, kernel)`
fn kda_conv(archive: &GgufArchive, name: &str, kernel: usize) -> Result<GgufTensorBinding> {
    let width = archive.tensor_info(name)?.shape().iter().product::<usize>() / kernel;
    Ok(GgufTensorBinding::tensor(name).reshape(vec![width, 1, kernel]))
}

// llama.cpp's `kimi-linear` GGUF: DeepSeek's names for the MLA layers and the MoE under Kimi's, and the KDA layers'
// own. The converter stored `-exp(A_log)` and named `dt_bias` `ssm_dt.bias`; the convs are `(1, width, 1, kernel)`.
fn kimi_linear_bindings(
    archive: &GgufArchive,
    architecture: CanonicalGgufArchitecture,
) -> Result<GgufBindingMap> {
    let kernel_key = format!("{}.ssm.conv_kernel", architecture.as_str());
    let kernel = metadata_usize(archive, &kernel_key)?;
    let deepseek = build_normal_bindings(archive, &NormalLoaderType::DeepSeekV3, architecture)?;
    let mut bindings: GgufBindingMap = deepseek
        .iter()
        .filter(|(name, _)| !name.contains(".mamba."))
        .map(|(name, binding)| {
            let renamed = KIMI_MOE_RENAMES
                .iter()
                .find(|(from, _)| name.contains(from))
                .map_or_else(|| name.to_string(), |(from, to)| name.replacen(from, to, 1));
            (renamed, binding.clone())
        })
        .collect();
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        let a = format!("model.layers.{layer}.self_attn");
        let tensor = || GgufTensorBinding::tensor(name);
        let (target, binding) = match role {
            "ssm_conv1d_q" | "ssm_conv1d_k" | "ssm_conv1d_v" => {
                let which = &role[role.len() - 1..];
                (
                    format!("{a}.{which}_conv1d.weight"),
                    kda_conv(archive, name, kernel)?,
                )
            }
            // log(-(-exp(A_log)))
            "ssm_a" => (format!("{a}.A_log"), tensor().affine(-1.0, 0.0).log()),
            "ssm_dt" => (format!("{a}.dt_bias"), tensor()),
            role => {
                let Some((_, module)) = KIMI_KDA_ROLES.iter().find(|(r, _)| *r == role) else {
                    continue;
                };
                (format!("{a}.{module}.{suffix}"), tensor())
            }
        };
        bindings.insert(target, binding);
    }
    Ok(bindings)
}

const RAON1_MOE_RENAMES: [(&str, &str); 3] = [
    (".mlp.experts.", ".moe.experts."),
    (".mlp.shared_experts.", ".moe.shared_experts."),
    (".mlp.gate.", ".moe.gate."),
];

fn raon1_mini_bindings(
    archive: &GgufArchive,
    architecture: CanonicalGgufArchitecture,
) -> Result<GgufBindingMap> {
    let kernel_key = format!("{}.ssm.conv_kernel", architecture.as_str());
    let kernel = metadata_usize(archive, &kernel_key)?;
    let deepseek = build_normal_bindings(archive, &NormalLoaderType::DeepSeekV3, architecture)?;
    let mut bindings: GgufBindingMap = deepseek
        .iter()
        .filter(|(name, _)| !name.contains(".mamba."))
        .map(|(name, binding)| {
            let renamed = RAON1_MOE_RENAMES
                .iter()
                .find(|(from, _)| name.contains(from))
                .map_or_else(|| name.to_string(), |(from, to)| name.replacen(from, to, 1));
            (renamed, binding.clone())
        })
        .collect();
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        let p = format!("model.layers.{layer}");
        let a = format!("{p}.self_attn");
        let tensor = || GgufTensorBinding::tensor(name);
        let (target, binding) = match role {
            "ssm_conv1d_q" | "ssm_conv1d_k" | "ssm_conv1d_v" => {
                let which = &role[role.len() - 1..];
                (
                    format!("{a}.{which}_conv1d.weight"),
                    kda_conv(archive, name, kernel)?,
                )
            }
            "ssm_a" => (format!("{a}.A_log"), tensor().affine(-1.0, 0.0).log()),
            "ssm_dt" => (format!("{a}.dt_bias"), tensor()),
            "ssm_rda" => (format!("{a}.rda_w_proj.{suffix}"), tensor()),
            "ssm_g" | "attn_gate" => (format!("{a}.g_proj.{suffix}"), tensor()),
            "hc_attn_fn" => (format!("{p}.self_attn_raon_mhc.fn.{suffix}"), tensor()),
            "hc_attn_base" => (format!("{p}.self_attn_raon_mhc.base.{suffix}"), tensor()),
            "hc_attn_scale" => (format!("{p}.self_attn_raon_mhc.scale.{suffix}"), tensor()),
            "hc_ffn_fn" => (format!("{p}.mlp_raon_mhc.fn.{suffix}"), tensor()),
            "hc_ffn_base" => (format!("{p}.mlp_raon_mhc.base.{suffix}"), tensor()),
            "hc_ffn_scale" => (format!("{p}.mlp_raon_mhc.scale.{suffix}"), tensor()),
            role => {
                let Some((_, module)) = KIMI_KDA_ROLES.iter().find(|(r, _)| *r == role) else {
                    continue;
                };
                (format!("{a}.{module}.{suffix}"), tensor())
            }
        };
        bindings.insert(target, binding);
    }
    Ok(bindings)
}

// Kimi-K3 extends Kimi-Linear with pre-fused cross-layer residual attention scores, a single
// full-rank KDA gate (`ssm_g`) / MLA output gate (`attn_gate`), and latent MoE projections.
fn kimi_k3_bindings(
    archive: &GgufArchive,
    architecture: CanonicalGgufArchitecture,
) -> Result<GgufBindingMap> {
    let mut bindings = kimi_linear_bindings(archive, architecture)?;
    if archive.tensors().contains_key("output_res_score.weight") {
        bindings.insert(
            "model.output_attn_res_score.weight".to_string(),
            GgufTensorBinding::tensor("output_res_score.weight"),
        );
    }
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        let target = match role {
            "attn_res_score" => format!("model.layers.{layer}.self_attention_res_score.{suffix}"),
            "ffn_res_score" => format!("model.layers.{layer}.mlp_res_score.{suffix}"),
            "ssm_g" | "attn_gate" => format!("model.layers.{layer}.self_attn.g_proj.{suffix}"),
            "ffn_routed_down" => {
                format!("model.layers.{layer}.block_sparse_moe.routed_expert_down_proj.{suffix}")
            }
            "ffn_routed_up" => {
                format!("model.layers.{layer}.block_sparse_moe.routed_expert_up_proj.{suffix}")
            }
            "ffn_routed_norm" => {
                format!("model.layers.{layer}.block_sparse_moe.routed_expert_norm.{suffix}")
            }
            _ => continue,
        };
        bindings.insert(target, GgufTensorBinding::tensor(name));
    }
    Ok(bindings)
}

const GLM5_NEXT_ROOT: [(&str, &str); 3] = [
    ("token_embd.weight", "model.embed_tokens.weight"),
    ("output_norm.weight", "model.norm.weight"),
    ("output.weight", "lm_head.weight"),
];

const GLM5_NEXT_BLOCK_ROLES: [(&str, &str); 31] = [
    ("attn_norm.weight", "input_layernorm.weight"),
    ("ffn_norm.weight", "post_attention_layernorm.weight"),
    ("attn_q.weight", "self_attn.q_proj.weight"),
    ("attn_k.weight", "self_attn.k_proj.weight"),
    ("attn_v.weight", "self_attn.v_proj.weight"),
    ("attn_output.weight", "self_attn.o_proj.weight"),
    ("attn_q_a.weight", "self_attn.q_a_proj.weight"),
    ("attn_q_a_norm.weight", "self_attn.q_a_layernorm.weight"),
    ("attn_q_b.weight", "self_attn.q_b_proj.weight"),
    (
        "attn_kv_a_mqa.weight",
        "self_attn.kv_a_proj_with_mqa.weight",
    ),
    ("attn_kv_a_norm.weight", "self_attn.kv_a_layernorm.weight"),
    ("indexer.k_norm.weight", "self_attn.indexer.k_norm.weight"),
    ("indexer.k_norm.bias", "self_attn.indexer.k_norm.bias"),
    (
        "indexer.proj.weight",
        "self_attn.indexer.weights_proj.weight",
    ),
    ("indexer.attn_k.weight", "self_attn.indexer.wk.weight"),
    ("indexer.attn_q_b.weight", "self_attn.indexer.wq_b.weight"),
    (
        "indexer_compressor_gate.weight",
        "self_attn.indexer.index_kpool_compress_gate.weight",
    ),
    (
        "indexer_compressor_ape.weight",
        "self_attn.indexer.index_kpool_compress_ape.weight",
    ),
    ("ffn_gate.weight", "mlp.gate_proj.weight"),
    ("ffn_up.weight", "mlp.up_proj.weight"),
    ("ffn_down.weight", "mlp.down_proj.weight"),
    ("ffn_gate_inp.weight", "mlp.gate.weight"),
    ("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),
    ("ffn_gate_exps.weight", "mlp.experts.gate_proj.weight"),
    ("ffn_up_exps.weight", "mlp.experts.up_proj.weight"),
    ("ffn_down_exps.weight", "mlp.experts.down_proj.weight"),
    (
        "ffn_gate_shexp.weight",
        "mlp.shared_experts.gate_proj.weight",
    ),
    ("ffn_up_shexp.weight", "mlp.shared_experts.up_proj.weight"),
    (
        "ffn_down_shexp.weight",
        "mlp.shared_experts.down_proj.weight",
    ),
    ("ssm_dt.bias", "self_attn.dt_bias"),
    ("ssm_norm.weight", "self_attn.o_norm.weight"),
];

const GLM5_NEXT_HC_ROLES: [&str; 6] = [
    "hc_attn_fn.weight",
    "hc_attn_base.weight",
    "hc_attn_scale.weight",
    "hc_ffn_fn.weight",
    "hc_ffn_base.weight",
    "hc_ffn_scale.weight",
];

fn glm5_next_bindings(
    archive: &GgufArchive,
    architecture: CanonicalGgufArchitecture,
) -> Result<GgufBindingMap> {
    let block_count = native_block_count(archive, architecture)?;
    let kernel_key = format!("{}.ssm.conv_kernel", architecture.as_str());
    let kernel = metadata_usize(archive, &kernel_key)?;
    let mut bindings = GgufBindingMap::new();
    for (source, target) in GLM5_NEXT_ROOT {
        if archive.tensors().contains_key(source) {
            bindings.insert(target.to_string(), GgufTensorBinding::tensor(source));
        }
    }
    let mut split_layers = std::collections::BTreeSet::new();
    for name in archive.tensors().keys() {
        let Some(rest) = name.strip_prefix("blk.") else {
            continue;
        };
        let Some((layer_str, suffix)) = rest.split_once('.') else {
            continue;
        };
        let Ok(layer) = layer_str.parse::<usize>() else {
            continue;
        };
        if layer > block_count {
            continue;
        }
        if suffix == "attn_k_b.weight" || suffix == "attn_v_b.weight" {
            split_layers.insert(layer);
            continue;
        }
        if layer == block_count
            && let Some((_, target)) = GLM_DSA_NEXTN_TENSORS
                .iter()
                .find(|(source, _)| *source == suffix)
        {
            bindings.insert(
                format!("model.layers.{layer}.{target}"),
                GgufTensorBinding::tensor(name),
            );
            continue;
        }
        if layer < block_count && GLM5_NEXT_HC_ROLES.contains(&suffix) {
            bindings.insert(
                format!("model.layers.{layer}.{suffix}"),
                GgufTensorBinding::tensor(name),
            );
            continue;
        }
        if let Some((_, target)) = GLM5_NEXT_BLOCK_ROLES
            .iter()
            .find(|(source, _)| *source == suffix)
        {
            bindings.insert(
                format!("model.layers.{layer}.{target}"),
                GgufTensorBinding::tensor(name),
            );
            continue;
        }
        if layer < block_count
            && let Some((_, role, role_suffix)) = parse_block_tensor(name)
        {
            let a = format!("model.layers.{layer}.self_attn");
            let tensor = || GgufTensorBinding::tensor(name);
            let (target, binding) = match role {
                "ssm_conv1d_q" | "ssm_conv1d_k" | "ssm_conv1d_v" => {
                    let which = &role[role.len() - 1..];
                    (
                        format!("{a}.{which}_conv1d.weight"),
                        kda_conv(archive, name, kernel)?,
                    )
                }
                "ssm_a" => (format!("{a}.A_log"), tensor().affine(-1.0, 0.0).log()),
                role => {
                    let Some((_, module)) = KIMI_KDA_ROLES.iter().find(|(r, _)| *r == role) else {
                        continue;
                    };
                    (format!("{a}.{module}.{role_suffix}"), tensor())
                }
            };
            bindings.insert(target, binding);
        }
    }
    for layer in split_layers {
        bind_deepseek_kv_b(archive, layer, &mut bindings)?;
    }
    Ok(bindings)
}

const NEMOTRON_H_ROOT: &str = "model.";
const MAMBA2_ROOT: &str = "backbone.";

// Falcon-H1 names its FFN half and final norm its own way, and TII's GGUFs store `ffn_norm` without `.weight`
const FALCON_H1_RENAMES: &[(&str, &str)] = &[
    (".post_attention_layernorm.", ".pre_ff_layernorm."),
    (".mlp.", ".feed_forward."),
    ("model.norm.", "model.final_layernorm."),
];

fn falcon_h1_name(name: &str) -> String {
    let mut renamed = name.to_string();
    for (from, to) in FALCON_H1_RENAMES {
        renamed = renamed.replace(from, to);
    }
    if renamed.ends_with('.') {
        renamed.push_str("weight");
    }
    renamed
}

// llama.cpp's `nextn` block after the stack, under the checkpoint's root-level `mtp.*` (K-EXAONE's and Mellum 2's)
const ROOT_MTP_TENSORS: &[(&str, &str)] = &[
    ("nextn.eh_proj.weight", "mtp.fc.weight"),
    ("nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight"),
    ("nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight"),
    ("nextn.shared_head_norm.weight", "mtp.norm.weight"),
];

fn bind_root_mtp(
    archive: &GgufArchive,
    loader: &NormalLoaderType,
    architecture: CanonicalGgufArchitecture,
    block_count: usize,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let block = format!("blk.{block_count}.");
    let mut layer = GgufBindingMap::new();
    for name in archive.tensors().keys() {
        let Some(rest) = name.strip_prefix(&block) else {
            continue;
        };
        if let Some((_, target)) = ROOT_MTP_TENSORS.iter().find(|(source, _)| *source == rest) {
            let binding = GgufTensorBinding::tensor(name);
            let binding = if rest.contains("norm") {
                norm_binding(architecture, name, binding)
            } else {
                binding
            };
            bindings.insert((*target).to_string(), binding);
            continue;
        }
        if let Some((index, role, suffix)) = parse_block_tensor(name) {
            bind_block_tensor(
                archive,
                loader,
                architecture,
                index,
                role,
                suffix,
                name,
                &mut layer,
            )?;
        }
    }
    let stack_layer = format!("model.layers.{block_count}.");
    for (name, binding) in layer.iter() {
        if let Some(rest) = name.strip_prefix(&stack_layer) {
            bindings.insert(format!("mtp.layers.0.{rest}"), binding.clone());
        }
    }
    Ok(())
}

// the `nextn` tensors of the blocks past the stack, which these checkpoints keep under `model.layers.{block}`
const GLM_DSA_NEXTN_TENSORS: &[(&str, &str)] = &[
    ("nextn.eh_proj.weight", "eh_proj.weight"),
    ("nextn.enorm.weight", "enorm.weight"),
    ("nextn.hnorm.weight", "hnorm.weight"),
    ("nextn.shared_head_norm.weight", "shared_head.norm.weight"),
    ("nextn.shared_head_head.weight", "shared_head.head.weight"),
    ("nextn.embed_tokens.weight", "embed_tokens.weight"),
];

const HY3_NEXTN_TENSORS: &[(&str, &str)] = &[
    ("nextn.eh_proj.weight", "eh_proj.weight"),
    ("nextn.enorm.weight", "enorm.weight"),
    ("nextn.hnorm.weight", "hnorm.weight"),
    ("nextn.shared_head_norm.weight", "final_layernorm.weight"),
];

const STEP35_NEXTN_TENSORS: &[(&str, &str)] = &[
    ("nextn.eh_proj.weight", "eh_proj.weight"),
    ("nextn.enorm.weight", "enorm.weight"),
    ("nextn.hnorm.weight", "hnorm.weight"),
    (
        "nextn.shared_head_norm.weight",
        "transformer.shared_head.norm.weight",
    ),
    (
        "nextn.shared_head_head.weight",
        "transformer.shared_head.output.weight",
    ),
];

const MIMO2_NEXTN_TENSORS: &[(&str, &str)] = &[
    ("nextn.eh_proj.weight", "eh_proj.weight"),
    ("nextn.enorm.weight", "enorm.weight"),
    ("nextn.hnorm.weight", "hnorm.weight"),
    ("nextn.shared_head_norm.weight", "final_layernorm.weight"),
    ("layer_output_norm.weight", "final_layernorm.weight"),
];

// the checkpoints keep the blocks past the stack apart, under names of their own
fn mimo2_name(name: &str, block_count: usize) -> String {
    let block = name
        .strip_prefix("model.layers.")
        .and_then(|rest| rest.split_once('.'));
    match block.and_then(|(block, rest)| Some((block.parse::<usize>().ok()?, rest))) {
        Some((block, rest)) if block >= block_count => format!(
            "model.mtp.layers.{}.{}",
            block - block_count,
            rest.replace("post_attention_layernorm", "pre_mlp_layernorm")
        ),
        _ => name.to_string(),
    }
}

fn bind_mtp_layers(
    archive: &GgufArchive,
    loader: &NormalLoaderType,
    architecture: CanonicalGgufArchitecture,
    block_count: usize,
    nextn_tensors: &[(&str, &str)],
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let mut found = std::collections::BTreeSet::new();
    for name in archive.tensors().keys() {
        let Some((block, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        if block < block_count {
            continue;
        }
        found.insert(block);
        let rest = name.strip_prefix(&format!("blk.{block}."));
        let nextn = (nextn_tensors.iter()).find(|(source, _)| Some(*source) == rest);
        if let Some((_, target)) = nextn {
            let binding = GgufTensorBinding::tensor(name);
            let binding = match target.contains("norm") {
                true => norm_binding(architecture, name, binding),
                false => binding,
            };
            let native = match (loader, *target) {
                (NormalLoaderType::Dots3Note, "embed_tokens.weight") => {
                    format!("model.mtp.{target}")
                }
                _ => format!("model.layers.{block}.{target}"),
            };
            bindings.insert(native, binding);
            continue;
        }
        bind_block_tensor(
            archive,
            loader,
            architecture,
            block,
            role,
            suffix,
            name,
            bindings,
        )?;
    }
    if matches!(
        loader,
        NormalLoaderType::GlmMoeDsa | NormalLoaderType::Dots3Note | NormalLoaderType::Xing4_0
    ) {
        for block in found {
            bind_deepseek_kv_b(archive, block, bindings)?;
        }
    }
    Ok(())
}

// Qwen 1, EXAONE 3, Jais 1 and GPT-2 keep their checkpoints' names (`transformer.h.N.attn.c_attn`), where the bindings above write
// Llama's
const QWEN1_RENAMES: &[(&str, &str)] = &[
    (".input_layernorm.", ".ln_1."),
    (".post_attention_layernorm.", ".ln_2."),
    (".self_attn.qkv_proj.", ".attn.c_attn."),
    (".self_attn.o_proj.", ".attn.c_proj."),
    (".mlp.gate_proj.", ".mlp.w2."),
    (".mlp.up_proj.", ".mlp.w1."),
    (".mlp.down_proj.", ".mlp.c_proj."),
];

const EXAONE_RENAMES: &[(&str, &str)] = &[
    (".input_layernorm.", ".ln_1."),
    (".post_attention_layernorm.", ".ln_2."),
    (".self_attn.o_proj.", ".attn.attention.out_proj."),
    (".self_attn.", ".attn.attention."),
    (".mlp.gate_proj.", ".mlp.c_fc_0."),
    (".mlp.up_proj.", ".mlp.c_fc_1."),
    (".mlp.down_proj.", ".mlp.c_proj."),
];

const LLADA_RENAMES: &[(&str, &str)] = &[
    (".input_layernorm.", ".attn_norm."),
    (".post_attention_layernorm.", ".ff_norm."),
    (".self_attn.o_proj.", ".attn_out."),
    (".self_attn.", "."),
    (".mlp.gate_proj.", ".ff_proj."),
    (".mlp.up_proj.", ".up_proj."),
    (".mlp.down_proj.", ".ff_out."),
];

fn llada_name(name: &str) -> String {
    let roots = [
        ("model.embed_tokens.", "model.transformer.wte."),
        ("model.norm.", "model.transformer.ln_f."),
        ("lm_head.", "model.transformer.ff_out."),
        ("model.layers.", "model.transformer.blocks."),
    ];
    let name = roots
        .iter()
        .find_map(|(from, to)| Some(format!("{to}{}", name.strip_prefix(from)?)))
        .unwrap_or_else(|| name.to_string());
    renamed(&name, LLADA_RENAMES)
}

const GPT2_RENAMES: &[(&str, &str)] = &[
    (".input_layernorm.", ".ln_1."),
    (".post_attention_layernorm.", ".ln_2."),
    (".self_attn.qkv_proj.", ".attn.c_attn."),
    (".self_attn.o_proj.", ".attn.c_proj."),
    (".mlp.up_proj.", ".mlp.c_fc."),
    (".mlp.down_proj.", ".mlp.c_proj."),
];

const GPT_NEOX_RENAMES: &[(&str, &str)] = &[
    ("model.embed_tokens.", "gpt_neox.embed_in."),
    ("model.norm.", "gpt_neox.final_layer_norm."),
    ("lm_head.", "embed_out."),
    ("model.layers.", "gpt_neox.layers."),
    (".self_attn.qkv_proj.", ".attention.query_key_value."),
    (".self_attn.o_proj.", ".attention.dense."),
    (".mlp.up_proj.", ".mlp.dense_h_to_4h."),
    (".mlp.down_proj.", ".mlp.dense_4h_to_h."),
];

const BLOOM_RENAMES: &[(&str, &str)] = &[
    ("model.embed_tokens.", "transformer.word_embeddings."),
    (
        "model.embed_norm.",
        "transformer.word_embeddings_layernorm.",
    ),
    ("model.norm.", "transformer.ln_f."),
    ("model.layers.", "transformer.h."),
    (".self_attn.qkv_proj.", ".self_attention.query_key_value."),
    (".self_attn.o_proj.", ".self_attention.dense."),
    (".mlp.up_proj.", ".mlp.dense_h_to_4h."),
    (".mlp.down_proj.", ".mlp.dense_4h_to_h."),
];

const MPT_RENAMES: &[(&str, &str)] = &[
    ("model.embed_tokens.", "transformer.wte."),
    ("model.wpe.", "transformer.wpe."),
    ("model.norm.", "transformer.norm_f."),
    ("model.layers.", "transformer.blocks."),
    (".input_layernorm.", ".norm_1."),
    (".post_attention_layernorm.", ".norm_2."),
    (".self_attn.qkv_proj.", ".attn.Wqkv."),
    (".self_attn.o_proj.", ".attn.out_proj."),
    (".self_attn.q_norm.", ".attn.q_ln."),
    (".self_attn.k_norm.", ".attn.k_ln."),
    (".mlp.", ".ffn."),
];

const CHATGLM_RENAMES: &[(&str, &str)] = &[
    (
        "model.embed_tokens.",
        "transformer.embedding.word_embeddings.",
    ),
    ("lm_head.", "transformer.output_layer."),
    ("model.norm.", "transformer.encoder.final_layernorm."),
    ("model.layers.", "transformer.encoder.layers."),
    (".self_attn.qkv_proj.", ".self_attention.query_key_value."),
    (".self_attn.o_proj.", ".self_attention.dense."),
    (".self_attn.", ".self_attention."),
];

const GROK_RENAMES: &[(&str, &str)] = &[
    ("model.embed_tokens.", "transformer.in_out_embed."),
    ("model.norm.", "transformer.rms_norm."),
    ("model.layers.", "transformer.decoder_layer."),
    (".input_layernorm.", ".rms_norm."),
    (".post_attention_layernorm.", ".rms_norm_1."),
    (".pre_feedforward_layernorm.", ".rms_norm_2."),
    (".post_feedforward_layernorm.", ".rms_norm_3."),
    (".self_attn.o_proj.", ".multi_head_attention.linear."),
    (".self_attn.", ".multi_head_attention."),
];

const DBRX_RENAMES: &[(&str, &str)] = &[
    ("model.embed_tokens.", "transformer.wte."),
    ("model.norm.", "transformer.norm_f."),
    ("model.layers.", "transformer.blocks."),
    (".input_layernorm.", ".norm_attn_norm.norm_1."),
    (".post_attention_layernorm.", ".norm_attn_norm.norm_2."),
    (".self_attn.qkv_proj.", ".norm_attn_norm.attn.Wqkv."),
    (".self_attn.o_proj.", ".norm_attn_norm.attn.out_proj."),
    (".mlp.gate.", ".ffn.router.layer."),
    (".mlp.experts.", ".ffn.experts.mlp."),
];

const OPENELM_RENAMES: &[(&str, &str)] = &[
    ("model.embed_tokens.", "transformer.token_embeddings."),
    ("model.norm.", "transformer.norm."),
    ("model.layers.", "transformer.layers."),
    (".input_layernorm.", ".attn_norm."),
    (".post_attention_layernorm.", ".ffn_norm."),
    (".self_attn.o_proj.", ".attn.out_proj."),
    (".self_attn.", ".attn."),
    (".mlp.", ".ffn."),
];

fn hrm_text_bindings(
    archive: &GgufArchive,
    architecture: CanonicalGgufArchitecture,
) -> Result<GgufBindingMap> {
    let key = format!("{}.hrm.layers_per_stack", architecture.as_str());
    let lps = metadata_usize(archive, &key)?;
    let mut bindings = GgufBindingMap::new();
    for (target, source) in [
        ("model.embed_tokens.weight", "token_embd.weight"),
        ("lm_head.weight", "output.weight"),
        ("model.z_L_init", "hrm.z_l_init"),
    ] {
        if archive.contains_tensor(source) {
            bindings.insert(target.to_string(), GgufTensorBinding::tensor(source));
        }
    }
    for bid in 0..(2 * lps) {
        let (stack, layer) = if bid < lps {
            ("L_module", bid)
        } else {
            ("H_module", bid - lps)
        };
        let p = format!("model.{stack}.layers.{layer}");
        for (target_rel, source_rel) in [
            ("attn.gate_proj.weight", "attn_gate.weight"),
            ("attn.q_proj.weight", "attn_q.weight"),
            ("attn.k_proj.weight", "attn_k.weight"),
            ("attn.v_proj.weight", "attn_v.weight"),
            ("attn.o_proj.weight", "attn_output.weight"),
            ("mlp.gate_proj.weight", "ffn_gate.weight"),
            ("mlp.up_proj.weight", "ffn_up.weight"),
            ("mlp.down_proj.weight", "ffn_down.weight"),
        ] {
            let source = format!("blk.{bid}.{source_rel}");
            if archive.contains_tensor(&source) {
                bindings.insert(
                    format!("{p}.{target_rel}"),
                    GgufTensorBinding::tensor(source),
                );
            }
        }
    }
    Ok(bindings)
}

fn talkie_bindings(
    archive: &GgufArchive,
    architecture: CanonicalGgufArchitecture,
) -> Result<GgufBindingMap> {
    let block_count = native_block_count(archive, architecture)?;
    let mut bindings = GgufBindingMap::new();
    for (target, source) in [
        ("model.embed.weight", "token_embd.weight"),
        ("lm_head.weight", "output.weight"),
    ] {
        if archive.contains_tensor(source) {
            bindings.insert(target.to_string(), GgufTensorBinding::tensor(source));
        }
    }
    for name in archive.tensors().keys() {
        let Some((layer, role, suffix)) = parse_block_tensor(name) else {
            continue;
        };
        if layer >= block_count {
            continue;
        }
        let p = format!("model.blocks.{layer}");
        let target = match (role, suffix) {
            ("attn_q", "weight") => format!("{p}.attn.attn_query.weight"),
            ("attn_k", "weight") => format!("{p}.attn.attn_key.weight"),
            ("attn_v", "weight") => format!("{p}.attn.attn_value.weight"),
            ("attn_output", "weight") => format!("{p}.attn.attn_resid.weight"),
            ("attn_output.scale", "") => format!("{p}.attn_gain.a_g"),
            ("attn_q_norm", "weight") => format!("{p}.attn.head_gain.head_g"),
            ("ffn_gate", "weight") => format!("{p}.mlp.mlp_gate.weight"),
            ("ffn_up", "weight") => format!("{p}.mlp.mlp_linear.weight"),
            ("ffn_down", "weight") => format!("{p}.mlp.mlp_resid.weight"),
            ("ffn_down.scale", "") => format!("{p}.mlp_gain.a_g"),
            ("layer_output_scale", "weight") => format!("{p}.embed_skip.a_g"),
            _ => continue,
        };
        bindings.insert(target, GgufTensorBinding::tensor(name.clone()));
    }
    Ok(bindings)
}

const MAINCODER_RENAMES: &[(&str, &str)] = &[(".mlp.", ".feed_forward.")];

const REFACT_RENAMES: &[(&str, &str)] = &[
    ("model.embed_tokens.", "transformer.wte."),
    ("model.norm.", "ln_f."),
    ("model.layers.", "transformer.h."),
    (".input_layernorm.", ".ln_1."),
    (".post_attention_layernorm.", ".ln_2."),
    (".self_attn.o_proj.", ".attn.c_proj."),
    (".self_attn.", ".attn."),
    (".mlp.down_proj.", ".mlp.c_proj."),
];

// as the checkpoint's SwiGLU applies SiLU to `c_fc2`
const JAIS_RENAMES: &[(&str, &str)] = &[
    (".input_layernorm.", ".ln_1."),
    (".post_attention_layernorm.", ".ln_2."),
    (".self_attn.qkv_proj.", ".attn.c_attn."),
    (".self_attn.o_proj.", ".attn.c_proj."),
    (".mlp.gate_proj.", ".mlp.c_fc2."),
    (".mlp.up_proj.", ".mlp.c_fc."),
    (".mlp.down_proj.", ".mlp.c_proj."),
];

fn transformer_h_name(name: &str, renames: &[(&str, &str)]) -> String {
    if let Some(rest) = name.strip_prefix("model.embed_tokens.") {
        return format!("transformer.wte.{rest}");
    }
    if let Some(rest) = name.strip_prefix("model.norm.") {
        return format!("transformer.ln_f.{rest}");
    }
    let Some(rest) = name.strip_prefix("model.layers.") else {
        // the stack's own tensors (llama3's `rope_freqs`) sit under its root
        return name
            .strip_prefix("model.")
            .map_or_else(|| name.to_string(), |rest| format!("transformer.{rest}"));
    };
    let mut renamed = format!("transformer.h.{rest}");
    for (from, to) in renames {
        renamed = renamed.replace(from, to);
    }
    renamed
}

const APERTUS_RENAMES: &[(&str, &str)] = &[
    (".input_layernorm.", ".attention_layernorm."),
    (".post_attention_layernorm.", ".feedforward_layernorm."),
];
const PLAMO_RENAMES: &[(&str, &str)] = &[(".input_layernorm.", ".norm.")];
const PLAMO3_RENAMES: &[(&str, &str)] = &[
    (".input_layernorm.", ".pre_mixer_norm."),
    (".post_attention_layernorm.", ".post_mixer_norm."),
    (".pre_feedforward_layernorm.", ".pre_mlp_norm."),
    (".post_feedforward_layernorm.", ".post_mlp_norm."),
    (".self_attn.", ".mixer."),
];

// PLaMo wraps its layers in a decoder module of their own
fn plamo_name(name: &str, renames: &[(&str, &str)]) -> String {
    let Some(rest) = name.strip_prefix("model.layers.") else {
        return name.to_string();
    };
    let mut name = renamed(&format!("model.layers.layers.{rest}"), renames);
    // the converter leaves the suffix off the post norms
    if name.ends_with('.') {
        name.push_str("weight");
    }
    name
}

fn renamed(name: &str, renames: &[(&str, &str)]) -> String {
    renames
        .iter()
        .fold(name.to_string(), |name, (from, to)| name.replace(from, to))
}

const DECISION_HEAD_PREFIX: &str = "decision.";
/// ERNIE 4.5's MTP layer under its Hugging Face names: llama.cpp's converter drops it, so a GGUF carries it only when
/// added afterwards (`scripts/gguf_add_hf_tensors.py`).
pub const ERNIE_MTP_PREFIX: &str = "model.mtp_";
// granite-switch fuses q, k and v into one tensor; Granite's attention takes them apart
const FUSED_QKV_ROLE: &str = "attn_qkv";

fn bind_root_tensors(
    archive: &GgufArchive,
    loader: &NormalLoaderType,
    architecture: CanonicalGgufArchitecture,
    bindings: &mut GgufBindingMap,
) {
    let embedding = match loader {
        NormalLoaderType::Maple => "model.word_embeddings.weight",
        _ => "model.embed_tokens.weight",
    };
    bind(archive, bindings, embedding, "token_embd.weight");
    bind(
        archive,
        bindings,
        "model.rope_freqs.weight",
        "rope_freqs.weight",
    );
    bind(
        archive,
        bindings,
        "model.rope_factors_long.weight",
        "rope_factors_long.weight",
    );
    bind(
        archive,
        bindings,
        "model.rope_factors_short.weight",
        "rope_factors_short.weight",
    );
    if matches!(loader, NormalLoaderType::Bloom) {
        for kind in ["weight", "bias"] {
            let norm = format!("model.embed_norm.{kind}");
            bind(archive, bindings, &norm, &format!("token_embd_norm.{kind}"));
        }
    }
    // older CodeShell files hold the tied matrix as the output alone
    if matches!(loader, NormalLoaderType::BigCode) && !archive.contains_tensor("token_embd.weight")
    {
        bind(archive, bindings, embedding, "output.weight");
    }
    if matches!(loader, NormalLoaderType::GlmLoop) {
        for (idx, suffix) in [(0, "weight"), (0, "bias"), (1, "weight"), (1, "bias")] {
            bind(
                archive,
                bindings,
                &format!("model.loop_region_gate_1_{idx}.{suffix}"),
                &format!("loop_gate_{idx}.{suffix}"),
            );
        }
    }
    bind(archive, bindings, "lm_head.weight", "output.weight");
    bind(archive, bindings, "lm_head.bias", "output.bias");
    if matches!(loader, NormalLoaderType::Hy4 | NormalLoaderType::Hy4Flash) {
        for part in ["fn", "base", "scale"] {
            let native = format!("model.hc_head.hc_head_{part}");
            bind(
                archive,
                bindings,
                &native,
                &format!("output_hc_{part}.weight"),
            );
        }
    }
    if matches!(loader, NormalLoaderType::Hy4Flash) {
        bind(archive, bindings, "per_layer_tok_embd.weight", NGRAM_TABLES);
    }
    // vllm-decision2's option head keeps llama.cpp's names, an added ERNIE MTP layer Hugging Face's
    for name in archive.tensors().keys() {
        let ernie_mtp = matches!(
            loader,
            NormalLoaderType::Ernie4_5 | NormalLoaderType::Ernie4_5Moe
        ) && name.starts_with(ERNIE_MTP_PREFIX);
        if name.starts_with(DECISION_HEAD_PREFIX) || ernie_mtp {
            bindings.insert(name.clone(), GgufTensorBinding::tensor(name.clone()));
        }
    }
    match loader {
        NormalLoaderType::Phi2 => {
            bind(
                archive,
                bindings,
                "model.final_layernorm.weight",
                "output_norm.weight",
            );
            bind(
                archive,
                bindings,
                "model.final_layernorm.bias",
                "output_norm.bias",
            );
        }
        NormalLoaderType::Gpt2 | NormalLoaderType::BigCode | NormalLoaderType::Mpt => {
            let table = "position_embd.weight";
            bind(archive, bindings, "model.wpe.weight", table);
            for kind in ["weight", "bias"] {
                let gguf = format!("output_norm.{kind}");
                bind(archive, bindings, &format!("model.norm.{kind}"), &gguf);
            }
        }
        NormalLoaderType::Lfm2 | NormalLoaderType::Lfm2Moe => bind(
            archive,
            bindings,
            "model.embedding_norm.weight",
            "token_embd_norm.weight",
        ),
        NormalLoaderType::Lfm3 => bind(
            archive,
            bindings,
            "model.embedding_norm.weight",
            "output_norm.weight",
        ),
        _ if archive.contains_tensor("output_norm.weight") => {
            bindings.insert(
                "model.norm.weight",
                norm_binding(
                    architecture,
                    "output_norm.weight",
                    GgufTensorBinding::tensor("output_norm.weight"),
                ),
            );
            bind(archive, bindings, "model.norm.bias", "output_norm.bias");
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn bind_block_tensor(
    archive: &GgufArchive,
    loader: &NormalLoaderType,
    architecture: CanonicalGgufArchitecture,
    layer: usize,
    role: &str,
    suffix: &str,
    source: &str,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let p = format!("model.layers.{layer}");
    if role == FUSED_QKV_ROLE && is_granite(loader) {
        return bind_granite_qkv(archive, &p, suffix, source, bindings);
    }
    let gpt_oss_mxfp4_expert = matches!(loader, NormalLoaderType::GptOss)
        && matches!(role, "ffn_gate_exps" | "ffn_up_exps" | "ffn_down_exps")
        && archive.tensor_info(source)?.dtype().raw() == 39;
    if role == "ffn_gate_up_exps" {
        if is_granite(loader) {
            bindings.insert(
                format!("{p}.block_sparse_moe.input_linear.{suffix}"),
                GgufTensorBinding::tensor(source),
            );
        } else {
            bind_fused_expert_gate_up(archive, loader, &p, suffix, source, bindings)?;
        }
        return Ok(());
    }
    // the attention's norm is the second where a layer has two
    let two_norms = archive.contains_tensor(&format!("blk.{layer}.attn_norm_2.weight"));
    let target = match role {
        "attn_norm_2" if matches!(loader, NormalLoaderType::Falcon) => {
            Some(format!("{p}.ln_attn.{suffix}"))
        }
        "attn_norm" => Some(match loader {
            NormalLoaderType::Falcon if two_norms => format!("{p}.ln_mlp.{suffix}"),
            NormalLoaderType::Lfm2 | NormalLoaderType::Lfm3 | NormalLoaderType::Lfm2Moe => {
                format!("{p}.operator_norm.{suffix}")
            }
            _ => format!("{p}.input_layernorm.{suffix}"),
        }),
        "ffn_norm" => Some(match loader {
            NormalLoaderType::Gemma2
            | NormalLoaderType::Plamo3
            | NormalLoaderType::Beam
            | NormalLoaderType::Grok
            | NormalLoaderType::Ergo
            | NormalLoaderType::Ricursive => {
                format!("{p}.pre_feedforward_layernorm.{suffix}")
            }
            NormalLoaderType::GLM4 => format!("{p}.post_attention_layernorm.{suffix}"),
            NormalLoaderType::Lfm2 | NormalLoaderType::Lfm3 | NormalLoaderType::Lfm2Moe => {
                format!("{p}.ffn_norm.{suffix}")
            }
            NormalLoaderType::Arctic => format!("{p}.residual_layernorm.{suffix}"),
            _ => format!("{p}.post_attention_layernorm.{suffix}"),
        }),
        "ffn_norm_exps" if matches!(loader, NormalLoaderType::Arctic) => {
            Some(format!("{p}.post_attention_layernorm.{suffix}"))
        }
        "attn_output_norm" if matches!(loader, NormalLoaderType::Grok | NormalLoaderType::Dbrx) => {
            Some(format!("{p}.post_attention_layernorm.{suffix}"))
        }
        "layer_output_norm" if matches!(loader, NormalLoaderType::Grok) => {
            Some(format!("{p}.post_feedforward_layernorm.{suffix}"))
        }
        "post_attention_norm" => Some(match loader {
            NormalLoaderType::GLM4 => format!("{p}.post_self_attn_layernorm.{suffix}"),
            NormalLoaderType::Lfm3 => format!("{p}.post_operator_norm.{suffix}"),
            NormalLoaderType::Hy4Flash => format!("{p}.self_attn.post_proj_norm.{suffix}"),
            _ => format!("{p}.post_attention_layernorm.{suffix}"),
        }),
        "post_ffw_norm" => Some(match loader {
            NormalLoaderType::GLM4 => format!("{p}.post_mlp_layernorm.{suffix}"),
            NormalLoaderType::Lfm3 => format!("{p}.post_ffn_norm.{suffix}"),
            NormalLoaderType::Hy4Flash => {
                if archive.contains_tensor(&format!("blk.{layer}.ffn_gate_inp.weight")) {
                    format!("{p}.mlp.combine_output_norm.{suffix}")
                } else {
                    format!("{p}.mlp.post_fc2_norm.{suffix}")
                }
            }
            NormalLoaderType::Gemma2
            | NormalLoaderType::Olmo2
            | NormalLoaderType::Olmo3
            | NormalLoaderType::Exaone4
            | NormalLoaderType::Plamo3
            | NormalLoaderType::Beam
            | NormalLoaderType::Grok
            | NormalLoaderType::Ergo
            | NormalLoaderType::Ricursive => {
                format!("{p}.post_feedforward_layernorm.{suffix}")
            }
            _ => return Ok(()),
        }),
        "attn_q" if !matches!(loader, NormalLoaderType::Phi3) => {
            Some(format!("{p}.self_attn.q_proj.{suffix}"))
        }
        "attn_k" if !matches!(loader, NormalLoaderType::Phi3) => {
            Some(format!("{p}.self_attn.k_proj.{suffix}"))
        }
        "attn_v" if !matches!(loader, NormalLoaderType::Phi3) => {
            Some(format!("{p}.self_attn.v_proj.{suffix}"))
        }
        "attn_qkv"
            if matches!(
                loader,
                NormalLoaderType::Phi3
                    | NormalLoaderType::Qwen
                    | NormalLoaderType::Minimax01
                    | NormalLoaderType::Jais
                    | NormalLoaderType::Gpt2
                    | NormalLoaderType::GptNeoX
                    | NormalLoaderType::Bloom
                    | NormalLoaderType::Falcon
                    | NormalLoaderType::BigCode
                    | NormalLoaderType::ChatGlm
                    | NormalLoaderType::Mpt
                    | NormalLoaderType::Dbrx
                    | NormalLoaderType::OpenElm
                    | NormalLoaderType::Plamo3
                    | NormalLoaderType::MimoV2
                    | NormalLoaderType::Ergo
            ) =>
        {
            Some(format!("{p}.self_attn.qkv_proj.{suffix}"))
        }
        "attn_norm_2" if matches!(loader, NormalLoaderType::Minimax01) => {
            Some(format!("{p}.self_attn.norm.{suffix}"))
        }
        "attn_gate" if matches!(loader, NormalLoaderType::Minimax01) => {
            Some(format!("{p}.self_attn.output_gate.{suffix}"))
        }
        "attn_gate"
            if matches!(
                loader,
                NormalLoaderType::Dots3Note
                    | NormalLoaderType::Step3p5
                    | NormalLoaderType::Ricursive
            ) =>
        {
            Some(format!("{p}.self_attn.g_proj.{suffix}"))
        }
        "attn_vres_lambda" => Some(format!("{p}.self_attn.value_res_lambda")),
        "attn_gate" if matches!(loader, NormalLoaderType::Lfm3) => {
            Some(format!("{p}.self_attn.gate_proj.{suffix}"))
        }
        "attn_gate" if matches!(loader, NormalLoaderType::Hy4 | NormalLoaderType::Hy4Flash) => {
            Some(format!("{p}.self_attn.linear_gate.{suffix}"))
        }
        "attn_gate" if matches!(loader, NormalLoaderType::Beam) => Some(match suffix {
            "bias" => format!("{p}.self_attn.gate_bias"),
            _ => format!("{p}.self_attn.gate_proj.{suffix}"),
        }),
        "attn_output" => Some(format!(
            "{p}.self_attn.{}.{suffix}",
            if matches!(loader, NormalLoaderType::Phi2) {
                "dense"
            } else if matches!(loader, NormalLoaderType::Lfm2 | NormalLoaderType::Lfm2Moe)
                || (matches!(loader, NormalLoaderType::Minimax01)
                    && (archive
                        .tensors()
                        .contains_key(&format!("blk.{layer}.attn_qkv.weight"))
                        || archive
                            .tensors()
                            .contains_key(&format!("blk.{layer}.attn_gate.weight"))))
            {
                "out_proj"
            } else {
                "o_proj"
            }
        )),
        "attn_q_norm" => Some(format!("{p}.self_attn.{}.{suffix}", q_norm_name(loader))),
        "attn_k_norm" => Some(format!("{p}.self_attn.{}.{suffix}", k_norm_name(loader))),
        "attn_sub_norm" => Some(format!("{p}.self_attn.attn_sub_norm.{suffix}")),
        "ffn_sub_norm" => Some(format!("{p}.mlp.ffn_sub_norm.{suffix}")),
        "attn_sinks" if matches!(loader, NormalLoaderType::Hy4 | NormalLoaderType::Hy4Flash) => {
            Some(format!("{p}.self_attn.learnable_sink_param"))
        }
        "attn_sinks" if matches!(loader, NormalLoaderType::MimoV2) => {
            Some(format!("{p}.self_attn.attention_sink_bias"))
        }
        "attn_sinks" if matches!(loader, NormalLoaderType::Flint) => {
            Some(format!("{p}.self_attn.softmax_offset"))
        }
        "attn_sinks" => Some(format!("{p}.self_attn.sinks")),
        "hc_attn_fn" | "hc_attn_base" | "hc_attn_scale"
            if matches!(loader, NormalLoaderType::Hy4 | NormalLoaderType::Hy4Flash) =>
        {
            Some(format!(
                "{p}.hc_attn_layer.hc_pre.{}",
                role.replace("attn_", "")
            ))
        }
        "hc_ffn_fn" | "hc_ffn_base" | "hc_ffn_scale"
            if matches!(loader, NormalLoaderType::Hy4 | NormalLoaderType::Hy4Flash) =>
        {
            Some(format!(
                "{p}.hc_mlp_layer.hc_pre.{}",
                role.replace("ffn_", "")
            ))
        }
        "hc_attn_fn" | "hc_attn_base" | "hc_attn_scale"
            if matches!(loader, NormalLoaderType::Xing4_0) =>
        {
            Some(format!("{p}.attn_hc.{}", role.replace("attn_", "")))
        }
        "hc_ffn_fn" | "hc_ffn_base" | "hc_ffn_scale"
            if matches!(loader, NormalLoaderType::Xing4_0) =>
        {
            Some(format!("{p}.ffn_hc.{}", role.replace("ffn_", "")))
        }
        "ffn_routed_down" if matches!(loader, NormalLoaderType::Hy4Flash) => {
            Some(format!("{p}.mlp.routed_expert_down_proj.{suffix}"))
        }
        "ffn_routed_up" if matches!(loader, NormalLoaderType::Hy4Flash) => {
            Some(format!("{p}.mlp.routed_expert_up_proj.{suffix}"))
        }
        "engram_kv" | "engram_kv_b" | "engram_gate" | "engram_lookup_norm" | "engram_pre_gamma"
        | "engram_hc_scale"
            if matches!(loader, NormalLoaderType::Hy4Flash) =>
        {
            Some(format!("{p}.engram_layer.{role}.{suffix}"))
        }
        "ffn_gate" if !is_granite(loader) => dense_mlp_target(loader, &p, "gate", suffix),
        "ffn_up" if !is_granite(loader) => dense_mlp_target(loader, &p, "up", suffix),
        "ffn_down" if !is_granite(loader) => dense_mlp_target(loader, &p, "down", suffix),
        "ffn_gate_inp" => Some(router_target(loader, &p, suffix)),
        "ffn_gate_exps" if !is_granite(loader) && !gpt_oss_mxfp4_expert => {
            Some(expert_target(loader, &p, "gate", suffix))
        }
        "ffn_up_exps" if !is_granite(loader) && !gpt_oss_mxfp4_expert => {
            Some(expert_target(loader, &p, "up", suffix))
        }
        "ffn_down_exps" if !is_granite(loader) && !gpt_oss_mxfp4_expert => {
            Some(expert_target(loader, &p, "down", suffix))
        }
        "ffn_gate_shexp" if !is_granite(loader) => {
            Some(shared_expert_target(loader, &p, "gate", suffix))
        }
        "ffn_up_shexp" if !is_granite(loader) => {
            Some(shared_expert_target(loader, &p, "up", suffix))
        }
        "ffn_down_shexp" if !is_granite(loader) => {
            Some(shared_expert_target(loader, &p, "down", suffix))
        }
        "ffn_gate_inp_shexp" => Some(format!("{p}.mlp.shared_expert_gate.{suffix}")),
        "attn_resid_scale" if matches!(loader, NormalLoaderType::Ergo) => {
            Some(format!("{p}.attn_resid_scale.{suffix}"))
        }
        "ffn_resid_scale" if matches!(loader, NormalLoaderType::Ergo) => {
            Some(format!("{p}.ffn_resid_scale.{suffix}"))
        }
        "ffn_post_exp_norm" if matches!(loader, NormalLoaderType::Ergo) => {
            Some(format!("{p}.mlp.experts.post_expert_norm.{suffix}"))
        }
        "ffn_post_shexp_norm" if matches!(loader, NormalLoaderType::Ergo) => {
            Some(format!("{p}.mlp.shared_expert.post_norm.{suffix}"))
        }
        "exp_probs_b" => Some(match loader {
            NormalLoaderType::Lfm2 | NormalLoaderType::Lfm2Moe => {
                format!("{p}.feed_forward.expert_bias")
            }
            NormalLoaderType::Ernie4_5Moe => format!("{p}.mlp.moe_statics.e_score_correction_bias"),
            NormalLoaderType::Flint => format!("{p}.mlp.gate.expert_bias"),
            NormalLoaderType::ExaoneMoe => format!("{p}.mlp.e_score_correction_bias"),
            NormalLoaderType::Hy3 => format!("{p}.mlp.expert_bias"),
            NormalLoaderType::Step3p5 => format!("{p}.moe.router_bias"),
            NormalLoaderType::MinimaxM2 | NormalLoaderType::MinimaxM3 => {
                format!("{p}.block_sparse_moe.e_score_correction_bias")
            }
            _ => format!("{p}.mlp.gate.e_score_correction_bias"),
        }),
        "attn_q_a" => Some(format!("{p}.self_attn.q_a_proj.{suffix}")),
        "attn_kv_b" => Some(format!("{p}.self_attn.kv_b_proj.{suffix}")),
        "attn_q_b" => Some(format!("{p}.self_attn.q_b_proj.{suffix}")),
        "attn_q_a_norm" => Some(format!("{p}.self_attn.q_a_layernorm.{suffix}")),
        "attn_kv_a_mqa" => Some(format!("{p}.self_attn.kv_a_proj_with_mqa.{suffix}")),
        "attn_kv_a_norm" => Some(format!("{p}.self_attn.kv_a_layernorm.{suffix}")),
        "indexer.proj" => Some(match loader {
            NormalLoaderType::Hy4Flash => {
                format!("{p}.self_attn.compressed_indexer.head_weight_projection.{suffix}")
            }
            _ => format!("{p}.self_attn.indexer.weights_proj.{suffix}"),
        }),
        "indexer.attn_k" => Some(match loader {
            NormalLoaderType::Hy4Flash => {
                format!("{p}.self_attn.compressed_indexer.token_key_projection.{suffix}")
            }
            _ => format!("{p}.self_attn.indexer.wk.{suffix}"),
        }),
        "indexer.attn_q_b" => Some(match loader {
            NormalLoaderType::Hy4Flash => {
                format!("{p}.self_attn.compressed_indexer.query_projection.{suffix}")
            }
            _ => format!("{p}.self_attn.indexer.wq_b.{suffix}"),
        }),
        "indexer_compressor_value" if matches!(loader, NormalLoaderType::Hy4Flash) => Some(
            format!("{p}.self_attn.compressed_indexer.key_value_projection.{suffix}"),
        ),
        "indexer_compressor_gate" if matches!(loader, NormalLoaderType::Hy4Flash) => Some(format!(
            "{p}.self_attn.compressed_indexer.key_gate_projection.{suffix}"
        )),
        "indexer_compressor_ape" if matches!(loader, NormalLoaderType::Hy4Flash) => {
            Some(format!("{p}.self_attn.compressed_indexer.intra_group_ape"))
        }
        "indexer_compressor_norm" if matches!(loader, NormalLoaderType::Hy4Flash) => Some(format!(
            "{p}.self_attn.compressed_indexer.key_norm.{suffix}"
        )),
        "indexer.q_proj" => Some(format!("{p}.self_attn.index_q_proj.{suffix}")),
        "indexer.k_proj" => Some(format!("{p}.self_attn.index_k_proj.{suffix}")),
        "indexer.q_norm" => Some(match loader {
            NormalLoaderType::MistralLarge4 => format!("{p}.self_attn.indexer.q_norm.{suffix}"),
            _ => format!("{p}.self_attn.index_q_norm.{suffix}"),
        }),
        "indexer.ssmax" => Some(format!("{p}.self_attn.indexer.ssmax.{suffix}")),
        "attn_ssmax" => Some(format!("{p}.self_attn.ssmax.{suffix}")),
        "indexer.k_norm" => Some(match loader {
            NormalLoaderType::MinimaxM3 => format!("{p}.self_attn.index_k_norm.{suffix}"),
            NormalLoaderType::Hy4Flash => {
                format!("{p}.self_attn.compressed_indexer.token_key_norm.{suffix}")
            }
            _ => format!("{p}.self_attn.indexer.k_norm.{suffix}"),
        }),
        "shortconv.in_proj" => Some(format!("{p}.conv.in_proj.{suffix}")),
        "shortconv.out_proj" => Some(format!("{p}.conv.out_proj.{suffix}")),
        "shortconv.conv" => Some(format!("{p}.conv.conv.{suffix}")),
        "ssm_in" if !matches!(loader, NormalLoaderType::Qwen3Next) => {
            Some(format!("{p}.mamba.in_proj.{suffix}"))
        }
        "ssm_conv1d" if !matches!(loader, NormalLoaderType::Qwen3Next) => {
            Some(format!("{p}.mamba.conv1d.{suffix}"))
        }
        "ssm_dt" if !matches!(loader, NormalLoaderType::Qwen3Next) => {
            Some(format!("{p}.mamba.dt_bias"))
        }
        "ssm_a" if !matches!(loader, NormalLoaderType::Qwen3Next) => {
            Some(format!("{p}.mamba.A_log"))
        }
        "ssm_d" if !matches!(loader, NormalLoaderType::Qwen3Next) => Some(format!("{p}.mamba.D")),
        "ssm_norm" if !matches!(loader, NormalLoaderType::Qwen3Next) => {
            Some(format!("{p}.mamba.norm.{suffix}"))
        }
        "ssm_out" if !matches!(loader, NormalLoaderType::Qwen3Next) => {
            Some(format!("{p}.mamba.out_proj.{suffix}"))
        }
        _ => None,
    };
    if let Some(target) = target {
        let mut binding = GgufTensorBinding::tensor(source);
        if role.contains("norm") || target.contains("layernorm") {
            binding = norm_binding(architecture, source, binding);
        }
        if role == "ffn_gate_inp" && matches!(loader, NormalLoaderType::HunYuanMoEV1) {
            binding = binding.cast(DType::F32);
        }
        // ERNIE's checkpoints hold the selection bias as `[1, experts]`, llama.cpp as `[experts]`
        if role == "exp_probs_b" && matches!(loader, NormalLoaderType::Ernie4_5Moe) {
            let shape = archive.tensor_info(source)?.shape();
            if shape.len() == 1 {
                binding = binding.reshape(vec![1, shape[0]]);
            }
        }
        if role == "ffn_gate_inp_shexp"
            && matches!(
                loader,
                NormalLoaderType::Qwen2Moe | NormalLoaderType::Qwen3Next
            )
        {
            let shape = archive.tensor_info(source)?.shape();
            if shape.len() == 1 {
                binding = binding.reshape(vec![1, shape[0]]);
            }
        }
        if role == "shortconv.conv" && suffix == "weight" {
            let shape = archive.tensor_info(source)?.shape();
            if shape.len() == 2 {
                binding = binding.reshape(vec![shape[0], 1, shape[1]]);
            }
        }
        if matches!(role, "ssm_a" | "ssm_d" | "ssm_norm" | "ssm_conv1d")
            && matches!(
                architecture,
                CanonicalGgufArchitecture::Granite
                    | CanonicalGgufArchitecture::GraniteMoe
                    | CanonicalGgufArchitecture::GraniteHybrid
                    | CanonicalGgufArchitecture::FalconH1
            )
        {
            binding = granite_ssm_binding(archive, role, source, binding)?;
        }
        bindings.insert(target, binding);
    }
    Ok(())
}

fn bind_composite_tensors(
    archive: &GgufArchive,
    loader: &NormalLoaderType,
    architecture: CanonicalGgufArchitecture,
    block_count: usize,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    for layer in 0..block_count {
        match loader {
            NormalLoaderType::Phi2 | NormalLoaderType::Phi3_5MoE => {
                bind_split_qkv(archive, architecture, layer, bindings)?;
            }
            NormalLoaderType::GLM4 => {
                bind_split_qkv(archive, architecture, layer, bindings)?;
                bind_fused_gate_up(archive, layer, bindings);
            }
            NormalLoaderType::Phi3 => {
                bind_phi3_qkv(archive, layer, bindings);
                bind_fused_gate_up(archive, layer, bindings);
            }
            NormalLoaderType::DeepSeekV2
            | NormalLoaderType::DeepSeekV3
            | NormalLoaderType::DeepSeekV32
            | NormalLoaderType::GLM4MoeLite
            | NormalLoaderType::GlmMoeDsa
            | NormalLoaderType::GlmLoop
            | NormalLoaderType::Mistral4
            | NormalLoaderType::MistralLarge4
            | NormalLoaderType::Hy4
            | NormalLoaderType::Hy4Flash
            | NormalLoaderType::Xing4_0
            | NormalLoaderType::Dots3Note => {
                bind_deepseek_kv_b(archive, layer, bindings)?;
            }
            NormalLoaderType::Qwen3Next => bind_qwen3_next(archive, architecture, layer, bindings)?,
            NormalLoaderType::GptOss => bind_gpt_oss(archive, layer, bindings)?,
            loader if is_granite(loader) => bind_granite(archive, layer, bindings),
            _ => {}
        }
    }
    Ok(())
}

fn bind_split_qkv(
    archive: &GgufArchive,
    architecture: CanonicalGgufArchitecture,
    layer: usize,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    for suffix in ["weight", "bias"] {
        let source = format!("blk.{layer}.attn_qkv.{suffix}");
        if !archive.contains_tensor(&source) {
            continue;
        }
        let shape = archive.tensor_info(&source)?.shape();
        let output = *shape.first().context("fused QKV tensor has scalar shape")?;
        let prefix = architecture.as_str();
        let hidden = metadata_usize(archive, &format!("{prefix}.embedding_length"))?;
        let head_count = metadata_usize(archive, &format!("{prefix}.attention.head_count"))?;
        let head_count_kv =
            metadata_optional_usize(archive, &format!("{prefix}.attention.head_count_kv"))?
                .unwrap_or(head_count);
        let default_head_dim = fused_qkv_default_head_dim(hidden, head_count)?;
        let key_length =
            metadata_optional_usize(archive, &format!("{prefix}.attention.key_length"))?
                .unwrap_or(default_head_dim);
        let value_length =
            metadata_optional_usize(archive, &format!("{prefix}.attention.value_length"))?
                .unwrap_or(key_length);
        if value_length != key_length {
            bail!(
                "native `{architecture}` loading requires equal key/value head lengths, got {key_length} and {value_length}"
            );
        }
        if matches!(
            architecture,
            CanonicalGgufArchitecture::Phi2 | CanonicalGgufArchitecture::PhiMoe
        ) && key_length != default_head_dim
        {
            bail!(
                "native `{architecture}` loading requires attention key length {default_head_dim}, got {key_length}"
            );
        }
        let q_rows = head_count
            .checked_mul(key_length)
            .context("fused QKV query size overflow")?;
        let k_rows = head_count_kv
            .checked_mul(key_length)
            .context("fused QKV key size overflow")?;
        let v_rows = head_count_kv
            .checked_mul(value_length)
            .context("fused QKV value size overflow")?;
        let expected = q_rows
            .checked_add(k_rows)
            .and_then(|rows| rows.checked_add(v_rows))
            .context("fused QKV output size overflow")?;
        if output != expected {
            bail!(
                "fused QKV tensor `{source}` has {output} rows, expected {q_rows} query + {k_rows} key + {v_rows} value rows"
            );
        }
        let p = format!("model.layers.{layer}.self_attn");
        for (name, start, len) in [
            ("q_proj", 0, q_rows),
            ("k_proj", q_rows, k_rows),
            ("v_proj", q_rows + k_rows, v_rows),
        ] {
            bindings.insert(
                format!("{p}.{name}.{suffix}"),
                GgufTensorBinding::tensor(&source).slice(0, start, len),
            );
        }
    }
    Ok(())
}

fn fused_qkv_default_head_dim(hidden: usize, head_count: usize) -> Result<usize> {
    if head_count == 0 || !hidden.is_multiple_of(head_count) {
        bail!(
            "fused QKV metadata has embedding length {hidden} and attention head count {head_count}"
        );
    }
    Ok(hidden / head_count)
}

fn bind_phi3_qkv(archive: &GgufArchive, layer: usize, bindings: &mut GgufBindingMap) {
    for suffix in ["weight", "bias"] {
        let fused = format!("blk.{layer}.attn_qkv.{suffix}");
        if archive.contains_tensor(&fused) {
            continue;
        }
        let inputs = ["attn_q", "attn_k", "attn_v"]
            .into_iter()
            .map(|role| format!("blk.{layer}.{role}.{suffix}"))
            .collect::<Vec<_>>();
        if inputs.iter().all(|name| archive.contains_tensor(name)) {
            bindings.insert(
                format!("model.layers.{layer}.self_attn.qkv_proj.{suffix}"),
                GgufTensorBinding::concat(
                    inputs.into_iter().map(GgufTensorBinding::tensor).collect(),
                    0,
                ),
            );
        }
    }
}

fn bind_fused_gate_up(archive: &GgufArchive, layer: usize, bindings: &mut GgufBindingMap) {
    for suffix in ["weight", "bias"] {
        let gate = format!("blk.{layer}.ffn_gate.{suffix}");
        let up = format!("blk.{layer}.ffn_up.{suffix}");
        let target = format!("model.layers.{layer}.mlp.gate_up_proj.{suffix}");
        if archive.contains_tensor(&gate) && archive.contains_tensor(&up) {
            bindings.insert(
                target,
                GgufTensorBinding::concat(
                    vec![
                        GgufTensorBinding::tensor(gate),
                        GgufTensorBinding::tensor(up),
                    ],
                    0,
                ),
            );
        } else if archive.contains_tensor(&up) {
            bindings.insert(target, GgufTensorBinding::tensor(up));
        }
    }
}

fn bind_fused_expert_gate_up(
    archive: &GgufArchive,
    loader: &NormalLoaderType,
    prefix: &str,
    suffix: &str,
    source: &str,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let shape = archive.tensor_info(source)?.shape();
    let expected_rank = if suffix == "bias" { 2 } else { 3 };
    if shape.len() != expected_rank || !shape[1].is_multiple_of(2) {
        bail!("fused expert gate/up tensor `{source}` has invalid shape {shape:?}");
    }
    let intermediate = shape[1] / 2;
    for (projection, start) in [("gate", 0), ("up", intermediate)] {
        bindings.insert(
            expert_target(loader, prefix, projection, suffix),
            GgufTensorBinding::tensor(source).slice(1, start, intermediate),
        );
    }
    Ok(())
}

fn bind_deepseek_kv_b(
    archive: &GgufArchive,
    layer: usize,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let key = format!("blk.{layer}.attn_k_b.weight");
    let value = format!("blk.{layer}.attn_v_b.weight");
    if !archive.contains_tensor(&key) || !archive.contains_tensor(&value) {
        return Ok(());
    }
    let ks = archive.tensor_info(&key)?.shape();
    let vs = archive.tensor_info(&value)?.shape();
    if ks.len() != 3 || vs.len() != 3 || ks[0] != vs[0] || ks[1] != vs[2] {
        bail!("DeepSeek layer {layer} has incompatible split MLA KV-B tensors");
    }
    bindings.insert(
        format!("model.layers.{layer}.self_attn.k_b_proj.weight"),
        GgufTensorBinding::tensor(key),
    );
    bindings.insert(
        format!("model.layers.{layer}.self_attn.v_b_proj.weight"),
        GgufTensorBinding::tensor(value),
    );
    Ok(())
}

fn bind_qwen3_next(
    archive: &GgufArchive,
    architecture: CanonicalGgufArchitecture,
    layer: usize,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let p = format!("model.layers.{layer}.linear_attn");
    let projections = match architecture {
        CanonicalGgufArchitecture::Qwen3Next => &[
            ("in_proj_qkv.weight", "attn_qkv.weight"),
            ("in_proj_z.weight", "attn_gate.weight"),
            ("in_proj_ba.weight", "ssm_ba.weight"),
        ][..],
        _ => bail!("native Qwen3Next binding does not support `{architecture}`"),
    };
    for (native, canonical) in projections.iter().copied().chain([
        ("dt_bias", "ssm_dt.bias"),
        ("norm.weight", "ssm_norm.weight"),
        ("out_proj.weight", "ssm_out.weight"),
    ]) {
        bind_named(
            archive,
            bindings,
            format!("{p}.{native}"),
            format!("blk.{layer}.{canonical}"),
        );
    }
    let conv = format!("blk.{layer}.ssm_conv1d.weight");
    if archive.contains_tensor(&conv) {
        let shape = archive.tensor_info(&conv)?.shape();
        let binding = if shape.len() == 2 {
            GgufTensorBinding::tensor(&conv).reshape(vec![shape[0], 1, shape[1]])
        } else {
            GgufTensorBinding::tensor(&conv)
        };
        bindings.insert(format!("{p}.conv1d.weight"), binding);
    }
    let a = format!("blk.{layer}.ssm_a");
    if archive.contains_tensor(&a) {
        bindings.insert(
            format!("{p}.A_log"),
            GgufTensorBinding::tensor(a).affine(-1.0, 0.0).log(),
        );
    }
    Ok(())
}

fn bind_gpt_oss(archive: &GgufArchive, layer: usize, bindings: &mut GgufBindingMap) -> Result<()> {
    let p = format!("model.layers.{layer}.mlp");
    for suffix in ["weight", "bias"] {
        bind_named(
            archive,
            bindings,
            format!("{p}.router.{suffix}"),
            format!("blk.{layer}.ffn_gate_inp.{suffix}"),
        );
    }
    for (native, canonical) in [
        ("down_proj", "ffn_down_exps"),
        ("gate_proj", "ffn_gate_exps"),
        ("up_proj", "ffn_up_exps"),
    ] {
        for suffix in ["weight", "bias"] {
            let source = format!("blk.{layer}.{canonical}.{suffix}");
            if archive.contains_tensor(&source) && archive.tensor_info(&source)?.dtype().raw() != 39
            {
                bindings.insert(
                    format!("{p}.experts.{native}.{suffix}"),
                    GgufTensorBinding::tensor(source),
                );
            }
        }
    }
    let gate = format!("blk.{layer}.ffn_gate_exps.weight");
    let up = format!("blk.{layer}.ffn_up_exps.weight");
    let down = format!("blk.{layer}.ffn_down_exps.weight");
    if archive.contains_tensor(&gate)
        && archive.contains_tensor(&up)
        && archive.tensor_info(&gate)?.dtype().raw() == 39
        && archive.tensor_info(&up)?.dtype().raw() == 39
    {
        let shape = archive.tensor_info(&gate)?.shape();
        let up_shape = archive.tensor_info(&up)?.shape();
        if shape.len() != 3 || up_shape != shape {
            bail!("GPT-OSS layer {layer} has incompatible gate/up expert tensors");
        }
        let output = shape[1]
            .checked_mul(2)
            .context("GPT-OSS gate/up output size overflow")?;
        bindings.insert(
            format!("{p}.experts.gate_up_proj_blocks"),
            GgufTensorBinding::interleave(
                vec![
                    GgufTensorBinding::mxfp4_blocks(&gate),
                    GgufTensorBinding::mxfp4_blocks(&up),
                ],
                1,
            )
            .reshape(vec![shape[0], output, shape[2] / 32, 16]),
        );
        bindings.insert(
            format!("{p}.experts.gate_up_proj_scales"),
            GgufTensorBinding::interleave(
                vec![
                    GgufTensorBinding::mxfp4_scales(&gate),
                    GgufTensorBinding::mxfp4_scales(&up),
                ],
                1,
            ),
        );
        let gate_bias = format!("blk.{layer}.ffn_gate_exps.bias");
        let up_bias = format!("blk.{layer}.ffn_up_exps.bias");
        if archive.contains_tensor(&gate_bias) && archive.contains_tensor(&up_bias) {
            bindings.insert(
                format!("{p}.experts.gate_up_proj_bias"),
                GgufTensorBinding::interleave(
                    vec![
                        GgufTensorBinding::tensor(gate_bias),
                        GgufTensorBinding::tensor(up_bias),
                    ],
                    1,
                ),
            );
        }
    }
    if archive.contains_tensor(&down) && archive.tensor_info(&down)?.dtype().raw() == 39 {
        let shape = archive.tensor_info(&down)?.shape();
        if shape.len() != 3 {
            bail!(
                "GPT-OSS layer {layer} has a rank-{} down expert tensor",
                shape.len()
            );
        }
        bindings.insert(
            format!("{p}.experts.down_proj_blocks"),
            GgufTensorBinding::mxfp4_blocks(&down).reshape(vec![
                shape[0],
                shape[1],
                shape[2] / 32,
                16,
            ]),
        );
        bindings.insert(
            format!("{p}.experts.down_proj_scales"),
            GgufTensorBinding::mxfp4_scales(&down),
        );
        let down_bias = format!("blk.{layer}.ffn_down_exps.bias");
        if archive.contains_tensor(&down_bias) {
            bindings.insert(
                format!("{p}.experts.down_proj_bias"),
                GgufTensorBinding::tensor(down_bias),
            );
        }
    }
    Ok(())
}

/// A fused `attn_qkv` as Granite's q, k and v projections, row slices of the heads' widths.
fn bind_granite_qkv(
    archive: &GgufArchive,
    layer: &str,
    suffix: &str,
    source: &str,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let architecture = match archive.metadata_value("general.architecture") {
        Some(Value::String(architecture)) => architecture.clone(),
        _ => bail!("GGUF metadata is missing `general.architecture`"),
    };
    let key = |name: &str| -> Result<usize> {
        let key = format!("{architecture}.{name}");
        let value = archive
            .metadata_value(&key)
            .with_context(|| format!("a fused attn_qkv needs `{key}`"))?;
        // a per-layer array or one value
        let value = match value {
            Value::Array(values) => values.first().context("an empty head count")?,
            value => value,
        };
        Ok(value.to_u64().or_else(|_| value.to_u32().map(u64::from))? as usize)
    };
    let (heads, kv_heads) = (
        key("attention.head_count")?,
        key("attention.head_count_kv")?,
    );
    let head_dim = key("attention.key_length")
        .or_else(|_| Ok::<_, anyhow::Error>(key("embedding_length")? / heads))?;
    let (q, kv) = (heads * head_dim, kv_heads * head_dim);
    for (name, start, len) in [("q_proj", 0, q), ("k_proj", q, kv), ("v_proj", q + kv, kv)] {
        bindings.insert(
            format!("{layer}.self_attn.{name}.{suffix}"),
            GgufTensorBinding::tensor(source).slice(0, start, len),
        );
    }
    Ok(())
}

fn is_granite(loader: &NormalLoaderType) -> bool {
    matches!(
        loader,
        NormalLoaderType::Granite
            | NormalLoaderType::GraniteMoe
            | NormalLoaderType::GraniteMoeShared
            | NormalLoaderType::GraniteMoeHybrid
            | NormalLoaderType::GraniteSwa
            | NormalLoaderType::GraniteMoeSwa
    )
}

fn bind_granite(archive: &GgufArchive, layer: usize, bindings: &mut GgufBindingMap) {
    for suffix in ["weight", "bias"] {
        let shared_gate = format!("blk.{layer}.ffn_gate_shexp.{suffix}");
        let shared_up = format!("blk.{layer}.ffn_up_shexp.{suffix}");
        let dense_gate = format!("blk.{layer}.ffn_gate.{suffix}");
        let dense_up = format!("blk.{layer}.ffn_up.{suffix}");
        let (gate, up) =
            if archive.contains_tensor(&shared_gate) && archive.contains_tensor(&shared_up) {
                (shared_gate, shared_up.clone())
            } else {
                (dense_gate, dense_up)
            };
        let input_linear = format!("model.layers.{layer}.shared_mlp.input_linear.{suffix}");
        if archive.contains_tensor(&gate) && archive.contains_tensor(&up) {
            bindings.insert(
                input_linear,
                GgufTensorBinding::concat(
                    vec![
                        GgufTensorBinding::tensor(gate),
                        GgufTensorBinding::tensor(up),
                    ],
                    0,
                ),
            );
        } else if archive.contains_tensor(&shared_up) {
            // granite_swa keeps the shared expert's gate and up fused in ffn_up_shexp
            bindings.insert(input_linear, GgufTensorBinding::tensor(shared_up));
        }
        bind_named(
            archive,
            bindings,
            format!("model.layers.{layer}.shared_mlp.output_linear.{suffix}"),
            if archive.contains_tensor(&format!("blk.{layer}.ffn_down_shexp.{suffix}")) {
                format!("blk.{layer}.ffn_down_shexp.{suffix}")
            } else {
                format!("blk.{layer}.ffn_down.{suffix}")
            },
        );

        let expert_gate = format!("blk.{layer}.ffn_gate_exps.{suffix}");
        let expert_up = format!("blk.{layer}.ffn_up_exps.{suffix}");
        if archive.contains_tensor(&expert_gate) && archive.contains_tensor(&expert_up) {
            bindings.insert(
                format!("model.layers.{layer}.block_sparse_moe.input_linear.{suffix}"),
                GgufTensorBinding::concat(
                    vec![
                        GgufTensorBinding::tensor(expert_gate),
                        GgufTensorBinding::tensor(expert_up),
                    ],
                    1,
                ),
            );
        }
        bind_named(
            archive,
            bindings,
            format!("model.layers.{layer}.block_sparse_moe.output_linear.{suffix}"),
            format!("blk.{layer}.ffn_down_exps.{suffix}"),
        );
    }
}

fn dense_mlp_target(
    loader: &NormalLoaderType,
    p: &str,
    projection: &str,
    suffix: &str,
) -> Option<String> {
    let name = match loader {
        NormalLoaderType::Phi2 => match projection {
            "up" => "fc1",
            "down" => "fc2",
            _ => return None,
        },
        NormalLoaderType::Starcoder2 => match projection {
            "up" => "c_fc",
            "down" => "c_proj",
            _ => return None,
        },
        NormalLoaderType::Phi3
        | NormalLoaderType::GLM4
        | NormalLoaderType::ChatGlm
        | NormalLoaderType::Plamo3 => match projection {
            "up" => "gate_up_proj",
            "down" => "down_proj",
            _ => return None,
        },
        NormalLoaderType::Arctic => {
            let w = match projection {
                "gate" => "w1",
                "up" => "w3",
                "down" => "w2",
                _ => return None,
            };
            return Some(format!("{p}.residual_mlp.{w}.{suffix}"));
        }
        NormalLoaderType::Lfm2 | NormalLoaderType::Lfm3 | NormalLoaderType::Lfm2Moe => {
            match projection {
                "gate" => "w1",
                "up" => "w3",
                "down" => "w2",
                _ => unreachable!(),
            }
        }
        _ => match projection {
            "gate" => "gate_proj",
            "up" => "up_proj",
            "down" => "down_proj",
            _ => unreachable!(),
        },
    };
    let module = if matches!(
        loader,
        NormalLoaderType::Lfm2 | NormalLoaderType::Lfm3 | NormalLoaderType::Lfm2Moe
    ) {
        "feed_forward"
    } else {
        "mlp"
    };
    Some(format!("{p}.{module}.{name}.{suffix}"))
}

fn router_target(loader: &NormalLoaderType, p: &str, suffix: &str) -> String {
    match loader {
        NormalLoaderType::Phi3_5MoE
        | NormalLoaderType::Mixtral
        | NormalLoaderType::Arctic
        | NormalLoaderType::Minimax01
        | NormalLoaderType::MinimaxM2
        | NormalLoaderType::MinimaxM3 => {
            format!("{p}.block_sparse_moe.gate.{suffix}")
        }
        loader if is_granite(loader) => format!("{p}.block_sparse_moe.router.layer.{suffix}"),
        NormalLoaderType::HunYuanMoEV1 => format!("{p}.mlp.gate.wg.{suffix}"),
        NormalLoaderType::Lfm2 | NormalLoaderType::Lfm2Moe => {
            format!("{p}.feed_forward.gate.{suffix}")
        }
        NormalLoaderType::GptOss => format!("{p}.mlp.router.{suffix}"),
        NormalLoaderType::Grok => format!("{p}.router.{suffix}"),
        NormalLoaderType::Hy3 => format!("{p}.mlp.router.gate.{suffix}"),
        NormalLoaderType::Step3p5 => format!("{p}.moe.gate.{suffix}"),
        _ => format!("{p}.mlp.gate.{suffix}"),
    }
}

fn expert_target(loader: &NormalLoaderType, p: &str, projection: &str, suffix: &str) -> String {
    if matches!(loader, NormalLoaderType::Step3p5 | NormalLoaderType::Grok) {
        return format!("{p}.moe.{projection}_proj.{suffix}");
    }
    let module = match loader {
        NormalLoaderType::Phi3_5MoE
        | NormalLoaderType::Mixtral
        | NormalLoaderType::Arctic
        | NormalLoaderType::Minimax01
        | NormalLoaderType::MinimaxM2
        | NormalLoaderType::MinimaxM3 => "block_sparse_moe",
        NormalLoaderType::Lfm2 | NormalLoaderType::Lfm2Moe => "feed_forward",
        _ => "mlp",
    };
    format!("{p}.{module}.experts.{projection}_proj.{suffix}")
}

fn shared_expert_target(
    loader: &NormalLoaderType,
    p: &str,
    projection: &str,
    suffix: &str,
) -> String {
    if matches!(loader, NormalLoaderType::MinimaxM3) {
        return format!("{p}.block_sparse_moe.shared_experts.{projection}_proj.{suffix}");
    }
    if matches!(loader, NormalLoaderType::Step3p5) {
        return format!("{p}.share_expert.{projection}_proj.{suffix}");
    }
    let module = match loader {
        NormalLoaderType::GLM4Moe | NormalLoaderType::GLM4MoeLite => "shared_experts",
        NormalLoaderType::HunYuanMoEV1 | NormalLoaderType::Hy3 => "shared_mlp",
        NormalLoaderType::Qwen2Moe | NormalLoaderType::Qwen3Next | NormalLoaderType::Flint => {
            "shared_expert"
        }
        _ => "shared_experts",
    };
    format!("{p}.mlp.{module}.{projection}_proj.{suffix}")
}

fn q_norm_name(loader: &NormalLoaderType) -> &'static str {
    match loader {
        NormalLoaderType::HunYuanDenseV1 | NormalLoaderType::HunYuanMoEV1 => "query_layernorm",
        NormalLoaderType::Lfm2
        | NormalLoaderType::Lfm2Moe
        | NormalLoaderType::Phi2
        | NormalLoaderType::StableLm => "q_layernorm",
        _ => "q_norm",
    }
}

fn k_norm_name(loader: &NormalLoaderType) -> &'static str {
    match loader {
        NormalLoaderType::HunYuanDenseV1 | NormalLoaderType::HunYuanMoEV1 => "key_layernorm",
        NormalLoaderType::Lfm2
        | NormalLoaderType::Lfm2Moe
        | NormalLoaderType::Phi2
        | NormalLoaderType::StableLm => "k_layernorm",
        NormalLoaderType::Dots3Note => "k_rope_only_layernorm",
        _ => "k_norm",
    }
}

fn norm_binding(
    architecture: CanonicalGgufArchitecture,
    source: &str,
    binding: GgufTensorBinding,
) -> GgufTensorBinding {
    if source.ends_with(".weight")
        && matches!(
            architecture,
            CanonicalGgufArchitecture::Gemma
                | CanonicalGgufArchitecture::Gemma2
                | CanonicalGgufArchitecture::Qwen3Next
                | CanonicalGgufArchitecture::MinimaxM3
                | CanonicalGgufArchitecture::Step35
        )
    {
        binding.affine(1.0, -1.0)
    } else {
        binding
    }
}

pub(super) fn granite_ssm_binding(
    archive: &GgufArchive,
    role: &str,
    source: &str,
    mut binding: GgufTensorBinding,
) -> Result<GgufTensorBinding> {
    let shape = archive.tensor_info(source)?.shape();
    match role {
        "ssm_conv1d" if shape.len() == 2 => {
            binding = binding.reshape(vec![shape[0], 1, shape[1]]);
        }
        "ssm_a" => {
            binding = binding
                .reshape(vec![shape.iter().product()])
                .affine(-1.0, 0.0)
                .log();
        }
        "ssm_d" | "ssm_norm" => binding = binding.reshape(vec![shape.iter().product()]),
        _ => {}
    }
    Ok(binding)
}

pub(super) fn parse_block_tensor(name: &str) -> Option<(usize, &str, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, rest) = rest.split_once('.')?;
    let (role, suffix) = match rest.rsplit_once('.') {
        Some((role, suffix)) if matches!(suffix, "weight" | "bias") => (role, suffix),
        _ => (rest, ""),
    };
    Some((layer.parse().ok()?, role, suffix))
}

pub(super) fn metadata_usize(archive: &GgufArchive, key: &str) -> Result<usize> {
    let value = archive
        .metadata_value(key)
        .with_context(|| format!("GGUF metadata is missing `{key}`"))?;
    metadata_value_usize(value, key)
}

pub(super) fn metadata_optional_usize(archive: &GgufArchive, key: &str) -> Result<Option<usize>> {
    archive
        .metadata_value(key)
        .map(|value| metadata_value_usize(value, key))
        .transpose()
}

fn metadata_value_usize(value: &Value, key: &str) -> Result<usize> {
    let value = match value {
        Value::U8(v) => *v as u64,
        Value::U16(v) => *v as u64,
        Value::U32(v) => *v as u64,
        Value::U64(v) => *v,
        Value::I8(v) if *v >= 0 => *v as u64,
        Value::I16(v) if *v >= 0 => *v as u64,
        Value::I32(v) if *v >= 0 => *v as u64,
        Value::I64(v) if *v >= 0 => *v as u64,
        _ => bail!("GGUF metadata `{key}` is not a nonnegative integer"),
    };
    usize::try_from(value).with_context(|| format!("GGUF metadata `{key}` does not fit usize"))
}

fn native_block_count(
    archive: &GgufArchive,
    architecture: CanonicalGgufArchitecture,
) -> Result<usize> {
    let prefix = architecture.as_str();
    let block_count = metadata_usize(archive, &format!("{prefix}.block_count"))?;
    let nextn_predict_layers =
        metadata_optional_usize(archive, &format!("{prefix}.nextn_predict_layers"))?.unwrap_or(0);
    subtract_mtp_layers(block_count, nextn_predict_layers)
}

fn subtract_mtp_layers(block_count: usize, nextn_predict_layers: usize) -> Result<usize> {
    block_count.checked_sub(nextn_predict_layers).with_context(|| {
        format!(
            "GGUF next-token prediction layer count {nextn_predict_layers} exceeds block count {block_count}"
        )
    })
}

fn bind(archive: &GgufArchive, bindings: &mut GgufBindingMap, native: &str, canonical: &str) {
    if archive.contains_tensor(canonical) {
        bindings.insert(native, GgufTensorBinding::tensor(canonical));
    }
}

fn bind_named(
    archive: &GgufArchive,
    bindings: &mut GgufBindingMap,
    native: String,
    canonical: String,
) {
    if archive.contains_tensor(&canonical) {
        bindings.insert(native, GgufTensorBinding::tensor(canonical));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_block_tensor_names() {
        assert_eq!(
            parse_block_tensor("blk.17.shortconv.in_proj.weight"),
            Some((17, "shortconv.in_proj", "weight"))
        );
        assert_eq!(
            parse_block_tensor("blk.2.ffn_gate_up_exps.weight"),
            Some((2, "ffn_gate_up_exps", "weight"))
        );
        assert_eq!(parse_block_tensor("token_embd.weight"), None);
    }

    #[test]
    fn moe_targets_match_native_prefixes() {
        let prefix = "model.layers.3";
        assert_eq!(
            expert_target(&NormalLoaderType::Mixtral, prefix, "gate", "weight"),
            "model.layers.3.block_sparse_moe.experts.gate_proj.weight"
        );
        assert_eq!(
            expert_target(&NormalLoaderType::Lfm2Moe, prefix, "up", "weight"),
            "model.layers.3.feed_forward.experts.up_proj.weight"
        );
        assert_eq!(
            router_target(&NormalLoaderType::GraniteMoeHybrid, prefix, "weight"),
            "model.layers.3.block_sparse_moe.router.layer.weight"
        );
    }

    #[test]
    fn mtp_tail_layers_are_excluded_from_native_block_count() {
        assert_eq!(subtract_mtp_layers(41, 1).unwrap(), 40);
        assert!(subtract_mtp_layers(1, 2).is_err());
    }

    #[test]
    fn fused_qkv_default_head_dimension_is_exact() {
        assert_eq!(fused_qkv_default_head_dim(4096, 32).unwrap(), 128);
        assert!(fused_qkv_default_head_dim(4096, 0).is_err());
        assert!(fused_qkv_default_head_dim(4097, 32).is_err());
    }

    #[test]
    fn glm_dsa_mtp_block_binds_nextn_and_split_kv_b() {
        use inference_tensor::quantized::{GgmlDType, QTensor, gguf_file};
        use std::io::Write;

        let make_tensor = |shape: Vec<usize>| -> QTensor {
            let count: usize = shape.iter().product();
            let t =
                inference_tensor::Tensor::zeros(shape, DType::F32, &inference_tensor::Device::Cpu)
                    .unwrap();
            assert_eq!(t.elem_count(), count);
            QTensor::quantize(&t, GgmlDType::F32).unwrap()
        };
        let specs: [(&str, Vec<usize>); 8] = [
            ("blk.2.nextn.eh_proj.weight", vec![16, 32]),
            ("blk.2.nextn.enorm.weight", vec![16]),
            ("blk.2.nextn.hnorm.weight", vec![16]),
            ("blk.2.nextn.shared_head_norm.weight", vec![16]),
            ("blk.2.attn_k_b.weight", vec![2, 8, 4]),
            ("blk.2.attn_v_b.weight", vec![2, 4, 8]),
            ("blk.2.ffn_gate_inp.weight", vec![4, 16]),
            ("blk.2.exp_probs_b.bias", vec![4]),
        ];
        let owned: Vec<(&str, QTensor)> = specs
            .iter()
            .map(|(name, shape)| (*name, make_tensor(shape.clone())))
            .collect();
        let tensor_refs: Vec<(&str, &QTensor)> =
            owned.iter().map(|(name, qt)| (*name, qt)).collect();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        let arch = Value::String("glm-dsa".to_string());
        gguf_file::write(
            file.as_file_mut(),
            &[("general.architecture", &arch)],
            &tensor_refs,
        )
        .unwrap();
        file.as_file_mut().flush().unwrap();
        let archive = GgufArchive::open_file(file.path()).unwrap();

        let mut bindings = GgufBindingMap::new();
        bind_mtp_layers(
            &archive,
            &NormalLoaderType::GlmMoeDsa,
            CanonicalGgufArchitecture::GlmDsa,
            2,
            GLM_DSA_NEXTN_TENSORS,
            &mut bindings,
        )
        .unwrap();
        assert_eq!(
            bindings.get("model.layers.2.eh_proj.weight"),
            Some(&GgufTensorBinding::tensor("blk.2.nextn.eh_proj.weight"))
        );
        assert_eq!(
            bindings.get("model.layers.2.shared_head.norm.weight"),
            Some(&GgufTensorBinding::tensor(
                "blk.2.nextn.shared_head_norm.weight"
            ))
        );
        assert_eq!(
            bindings.get("model.layers.2.self_attn.k_b_proj.weight"),
            Some(&GgufTensorBinding::tensor("blk.2.attn_k_b.weight"))
        );
        assert_eq!(
            bindings.get("model.layers.2.self_attn.v_b_proj.weight"),
            Some(&GgufTensorBinding::tensor("blk.2.attn_v_b.weight"))
        );
        assert_eq!(
            bindings.get("model.layers.2.mlp.gate.e_score_correction_bias"),
            Some(&GgufTensorBinding::tensor("blk.2.exp_probs_b.bias"))
        );
    }

    #[test]
    fn glm5_next_bindings_cover_kda_mhc_kpool_and_nextn() {
        use inference_tensor::quantized::{GgmlDType, QTensor, gguf_file};
        use std::io::Write;

        let make_tensor = |shape: Vec<usize>| -> QTensor {
            let t =
                inference_tensor::Tensor::zeros(shape, DType::F32, &inference_tensor::Device::Cpu)
                    .unwrap();
            QTensor::quantize(&t, GgmlDType::F32).unwrap()
        };
        let specs: Vec<(&str, Vec<usize>)> = vec![
            ("token_embd.weight", vec![16, 8]),
            ("output_norm.weight", vec![8]),
            ("output.weight", vec![16, 8]),
            ("blk.0.attn_norm.weight", vec![8]),
            ("blk.0.ffn_norm.weight", vec![8]),
            ("blk.0.hc_attn_fn.weight", vec![32, 24]),
            ("blk.0.hc_attn_base.weight", vec![24]),
            ("blk.0.hc_attn_scale.weight", vec![3]),
            ("blk.0.hc_ffn_fn.weight", vec![32, 24]),
            ("blk.0.hc_ffn_base.weight", vec![24]),
            ("blk.0.hc_ffn_scale.weight", vec![3]),
            ("blk.0.ssm_conv1d_q.weight", vec![1, 8, 1, 2]),
            ("blk.0.ssm_conv1d_k.weight", vec![1, 8, 1, 2]),
            ("blk.0.ssm_conv1d_v.weight", vec![1, 8, 1, 2]),
            ("blk.0.ssm_f_a.weight", vec![8, 4]),
            ("blk.0.ssm_f_b.weight", vec![4, 8]),
            ("blk.0.ssm_g_a.weight", vec![8, 4]),
            ("blk.0.ssm_g_b.weight", vec![4, 8]),
            ("blk.0.ssm_beta.weight", vec![8, 2]),
            ("blk.0.ssm_norm.weight", vec![4]),
            ("blk.0.ssm_dt.bias", vec![8]),
            ("blk.0.ssm_a", vec![2]),
            ("blk.1.attn_q_a.weight", vec![8, 4]),
            ("blk.1.attn_k_b.weight", vec![2, 4, 4]),
            ("blk.1.attn_v_b.weight", vec![2, 4, 4]),
            ("blk.1.indexer.k_norm.weight", vec![4]),
            ("blk.1.indexer.k_norm.bias", vec![4]),
            ("blk.1.indexer.proj.weight", vec![8, 2]),
            ("blk.1.indexer.attn_k.weight", vec![8, 4]),
            ("blk.1.indexer.attn_q_b.weight", vec![4, 8]),
            ("blk.1.indexer_compressor_gate.weight", vec![8, 4]),
            ("blk.1.indexer_compressor_ape.weight", vec![4, 2]),
            ("blk.2.nextn.eh_proj.weight", vec![16, 8]),
            ("blk.2.nextn.enorm.weight", vec![8]),
            ("blk.2.nextn.hnorm.weight", vec![8]),
            ("blk.2.nextn.shared_head_norm.weight", vec![8]),
            ("blk.2.attn_k_b.weight", vec![2, 4, 4]),
            ("blk.2.attn_v_b.weight", vec![2, 4, 4]),
        ];
        let owned: Vec<(&str, QTensor)> = specs
            .iter()
            .map(|(name, shape)| (*name, make_tensor(shape.clone())))
            .collect();
        let tensor_refs: Vec<(&str, &QTensor)> =
            owned.iter().map(|(name, qt)| (*name, qt)).collect();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        let arch = Value::String("glm5-next".to_string());
        let block_count = Value::U32(3);
        let nextn = Value::U32(1);
        let kernel = Value::U32(2);
        gguf_file::write(
            file.as_file_mut(),
            &[
                ("general.architecture", &arch),
                ("glm5-next.block_count", &block_count),
                ("glm5-next.nextn_predict_layers", &nextn),
                ("glm5-next.ssm.conv_kernel", &kernel),
            ],
            &tensor_refs,
        )
        .unwrap();
        file.as_file_mut().flush().unwrap();
        let archive = GgufArchive::open_file(file.path()).unwrap();
        let bindings = glm5_next_bindings(&archive, CanonicalGgufArchitecture::Glm5Next).unwrap();
        for expected in [
            "model.embed_tokens.weight",
            "model.layers.0.hc_attn_fn.weight",
            "model.layers.0.self_attn.q_conv1d.weight",
            "model.layers.0.self_attn.A_log",
            "model.layers.0.self_attn.dt_bias",
            "model.layers.0.self_attn.g_a_proj.weight",
            "model.layers.1.self_attn.k_b_proj.weight",
            "model.layers.1.self_attn.v_b_proj.weight",
            "model.layers.1.self_attn.indexer.k_norm.weight",
            "model.layers.1.self_attn.indexer.weights_proj.weight",
            "model.layers.1.self_attn.indexer.index_kpool_compress_gate.weight",
            "model.layers.1.self_attn.indexer.index_kpool_compress_ape.weight",
            "model.layers.2.eh_proj.weight",
            "model.layers.2.self_attn.k_b_proj.weight",
            "model.layers.2.self_attn.v_b_proj.weight",
        ] {
            assert!(bindings.get(expected).is_some(), "missing {expected}");
        }
    }

    #[test]
    fn xing4_0_bindings_cover_mhc_mla_and_nextn() {
        use inference_tensor::quantized::{GgmlDType, QTensor, gguf_file};
        use std::io::Write;

        let make_tensor = |shape: Vec<usize>| -> QTensor {
            let t =
                inference_tensor::Tensor::zeros(shape, DType::F32, &inference_tensor::Device::Cpu)
                    .unwrap();
            QTensor::quantize(&t, GgmlDType::F32).unwrap()
        };
        let specs: Vec<(&str, Vec<usize>)> = vec![
            ("token_embd.weight", vec![16, 8]),
            ("output_norm.weight", vec![8]),
            ("output.weight", vec![16, 8]),
            ("blk.0.attn_norm.weight", vec![8]),
            ("blk.0.hc_attn_fn.weight", vec![32, 24]),
            ("blk.0.hc_attn_base.weight", vec![24]),
            ("blk.0.hc_attn_scale.weight", vec![3]),
            ("blk.0.hc_ffn_fn.weight", vec![32, 24]),
            ("blk.0.hc_ffn_base.weight", vec![24]),
            ("blk.0.hc_ffn_scale.weight", vec![3]),
            ("blk.0.attn_k_b.weight", vec![2, 4, 4]),
            ("blk.0.attn_v_b.weight", vec![2, 4, 4]),
            ("blk.2.nextn.eh_proj.weight", vec![8, 16]),
            ("blk.2.nextn.enorm.weight", vec![8]),
            ("blk.2.nextn.hnorm.weight", vec![8]),
            ("blk.2.attn_k_b.weight", vec![2, 4, 4]),
            ("blk.2.attn_v_b.weight", vec![2, 4, 4]),
        ];
        let tensors: Vec<(&str, QTensor)> = specs
            .into_iter()
            .map(|(name, shape)| (name, make_tensor(shape)))
            .collect();
        let tensor_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (*n, t)).collect();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        let arch = gguf_file::Value::String("xing4_0".into());
        let block_count = gguf_file::Value::U32(2);
        let nextn = gguf_file::Value::U32(1);
        gguf_file::write(
            file.as_file_mut(),
            &[
                ("general.architecture", &arch),
                ("xing4_0.block_count", &block_count),
                ("xing4_0.nextn_predict_layers", &nextn),
            ],
            &tensor_refs,
        )
        .unwrap();
        file.as_file_mut().flush().unwrap();
        let archive = GgufArchive::open_file(file.path()).unwrap();
        let bindings = build_normal_bindings(
            &archive,
            &NormalLoaderType::Xing4_0,
            CanonicalGgufArchitecture::Xing4_0,
        )
        .unwrap();
        for expected in [
            "model.embed_tokens.weight",
            "model.layers.0.attn_hc.hc_fn",
            "model.layers.0.attn_hc.hc_base",
            "model.layers.0.attn_hc.hc_scale",
            "model.layers.0.ffn_hc.hc_fn",
            "model.layers.0.ffn_hc.hc_base",
            "model.layers.0.ffn_hc.hc_scale",
            "model.layers.0.self_attn.k_b_proj.weight",
            "model.layers.0.self_attn.v_b_proj.weight",
            "model.layers.2.eh_proj.weight",
            "model.layers.2.enorm.weight",
            "model.layers.2.hnorm.weight",
            "model.layers.2.self_attn.k_b_proj.weight",
            "model.layers.2.self_attn.v_b_proj.weight",
        ] {
            assert!(bindings.get(expected).is_some(), "missing {expected}");
        }
    }
}
