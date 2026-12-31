//! Configs of AFMoE, Aion, Laguna, Kolibri-1, K2 Horizon, SmallThinker, GroveMoE, Flint, MAI-Code, Domyn Edge, Mellum 2, Spark 2.5
//! and Ling from their GGUFs' metadata.

use serde_json::{Map as JsonMap, Value as JsonValue, json};

use super::{
    CanonicalGgufArchitecture, ExpertGating, MetadataView, NormalConfigSynthesisError,
    StandardFields, SynthesisResult, layer_type_names, linear_or_yarn_scaling, require_full_rotary,
};

// llama.cpp's own, for files that state no pattern
const FULL_EVERY: usize = 4;

type Config = JsonMap<String, JsonValue>;

fn extend<const N: usize>(config: &mut Config, entries: [(&str, JsonValue); N]) {
    config.extend(
        entries
            .into_iter()
            .map(|(key, value)| (key.to_string(), value)),
    );
}

fn error<T>(message: String) -> SynthesisResult<T> {
    Err(NormalConfigSynthesisError::new(message))
}

fn insert_experts(metadata: &MetadataView<'_>, config: &mut Config) -> SynthesisResult<()> {
    extend(
        config,
        [
            (
                "num_experts",
                json!(metadata.required_usize("expert_count")?),
            ),
            (
                "num_experts_per_tok",
                json!(metadata.required_usize("expert_used_count")?),
            ),
            (
                "moe_intermediate_size",
                json!(metadata.required_uniform_usize("expert_feed_forward_length")?),
            ),
        ],
    );
    Ok(())
}

/// The gating function's name, sigmoid for a file that states none.
fn score_name(metadata: &MetadataView<'_>) -> SynthesisResult<&'static str> {
    Ok(match metadata.expert_gating()? {
        Some(ExpertGating::Softmax) => "softmax",
        Some(ExpertGating::Sigmoid) | None => "sigmoid",
    })
}

fn require_sigmoid(metadata: &MetadataView<'_>, family: &str) -> SynthesisResult<()> {
    match metadata.expert_gating()? {
        Some(ExpertGating::Softmax) => error(format!(
            "{family}'s router scores with a sigmoid, not a softmax"
        )),
        _ => Ok(()),
    }
}

fn leading_layers(metadata: &MetadataView<'_>) -> SynthesisResult<usize> {
    Ok(metadata
        .optional_usize("leading_dense_block_count")?
        .unwrap_or(0))
}

fn weights_scale(metadata: &MetadataView<'_>) -> SynthesisResult<f64> {
    Ok(metadata
        .optional_f64("expert_weights_scale")?
        .unwrap_or(1.0))
}

fn weights_norm(metadata: &MetadataView<'_>) -> SynthesisResult<bool> {
    Ok(metadata
        .optional_bool("expert_weights_norm")?
        .unwrap_or(false))
}

pub(super) fn build_afmoe_family(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    match metadata.architecture {
        CanonicalGgufArchitecture::Laguna => build_laguna(metadata),
        CanonicalGgufArchitecture::Kolibri1 | CanonicalGgufArchitecture::Bienenelfe1 => {
            build_kolibri(metadata)
        }
        _ => build_afmoe(metadata),
    }
}

fn build_afmoe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    require_full_rotary(metadata, fields.head_dim)?;
    if fields.sliding_window.is_none() {
        return error("AFMoE needs the size of its sliding window".to_string());
    }
    let layers = fields.num_hidden_layers;
    let slides = metadata.sliding_pattern(layers)?.unwrap_or_else(|| {
        (1..=layers)
            .map(|nth| !nth.is_multiple_of(FULL_EVERY))
            .collect()
    });
    let mut config = fields.rms_json();
    insert_experts(metadata, &mut config)?;
    extend(
        &mut config,
        [
            ("model_type", json!("afmoe")),
            ("head_dim", json!(fields.head_dim)),
            ("rope_scaling", linear_or_yarn_scaling(metadata, "AFMoE")?),
            ("layer_types", json!(layer_type_names(slides))),
            (
                "num_shared_experts",
                json!(metadata.required_usize("expert_shared_count")?),
            ),
            ("num_dense_layers", json!(leading_layers(metadata)?)),
            ("score_func", json!(score_name(metadata)?)),
            ("route_norm", json!(weights_norm(metadata)?)),
            ("route_scale", json!(weights_scale(metadata)?)),
            ("mup_enabled", json!(true)),
        ],
    );
    Ok(JsonValue::Object(config))
}

fn build_kolibri(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    require_sigmoid(metadata, "Kolibri-1")?;
    let expert_size = metadata.required_uniform_usize("expert_feed_forward_length")?;
    let fields = StandardFields::read_with_intermediate_size(metadata, None, expert_size)?;
    require_full_rotary(metadata, fields.head_dim)?;
    let Some(slides) = metadata.sliding_pattern(fields.num_hidden_layers)? else {
        return error("Kolibri-1 needs the sliding window pattern of its layers".to_string());
    };
    if fields.sliding_window.is_none() {
        return error("Kolibri-1 needs the size of its sliding window".to_string());
    }
    let mut config = fields.rms_json();
    insert_experts(metadata, &mut config)?;
    extend(
        &mut config,
        [
            ("model_type", json!("bienenelfe1")),
            ("head_dim", json!(fields.head_dim)),
            (
                "rope_scaling",
                linear_or_yarn_scaling(metadata, "Kolibri-1")?,
            ),
            ("layer_types", json!(layer_type_names(slides))),
            (
                "shared_expert_intermediate_size",
                json!(metadata.required_usize("expert_shared_feed_forward_length")?),
            ),
            ("norm_topk_prob", json!(weights_norm(metadata)?)),
        ],
    );
    Ok(JsonValue::Object(config))
}

/// The `rope_parameters` entry of the layers whose keys end in `suffix`.
fn layer_rope(
    metadata: &MetadataView<'_>,
    suffix: &str,
    head_dim: usize,
    scaling: JsonValue,
) -> SynthesisResult<JsonValue> {
    let theta = match metadata.optional_f64(&format!("rope.freq_base{suffix}"))? {
        Some(theta) => theta,
        None => metadata.rope_theta(None)?,
    };
    let rotary = match metadata.optional_usize(&format!("rope.dimension_count{suffix}"))? {
        Some(rotary) => rotary,
        None => metadata
            .optional_usize("rope.dimension_count")?
            .unwrap_or(head_dim),
    };
    let mut rope = match scaling {
        JsonValue::Object(scaling) => scaling,
        _ => Config::new(),
    };
    rope.insert("rope_theta".into(), json!(theta));
    if rotary != head_dim {
        let share = f64::from(count(rotary)?) / f64::from(count(head_dim)?);
        rope.insert("partial_rotary_factor".into(), json!(share));
    }
    Ok(JsonValue::Object(rope))
}

fn count(value: usize) -> SynthesisResult<u32> {
    u32::try_from(value).map_err(|error| NormalConfigSynthesisError::new(error.to_string()))
}

fn build_laguna(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    require_sigmoid(metadata, "Laguna")?;
    if !weights_norm(metadata)? {
        return error("Laguna normalizes its experts' weights".to_string());
    }
    let hidden = metadata.required_usize("embedding_length")?;
    let layers = metadata.required_usize("block_count")?;
    let Some(heads) = metadata.per_layer_usize("attention.head_count", layers)? else {
        return error("Laguna needs its attention head counts".to_string());
    };
    let head_dim = metadata.required_usize("attention.key_length")?;
    let window = metadata.sliding_window()?;
    let slides = match (window, metadata.sliding_pattern(layers)?) {
        (None, _) => vec![false; layers],
        (Some(_), Some(slides)) => slides,
        (Some(_), None) => (0..layers)
            .map(|layer| !layer.is_multiple_of(FULL_EVERY))
            .collect(),
    };
    let dense = leading_layers(metadata)?;
    let mlp_types: Vec<_> = (0..layers)
        .map(|layer| if layer < dense { "dense" } else { "sparse" })
        .collect();
    let mut full_scaling = linear_or_yarn_scaling(metadata, "Laguna")?;
    // the publisher's own files say 1 where its configs have YaRN's factor, which llama.cpp works out itself
    if full_scaling["attention_factor"] == json!(1.0) {
        full_scaling["attention_factor"] = JsonValue::Null;
    }
    let mut config = Config::new();
    insert_experts(metadata, &mut config)?;
    let shared = match metadata.optional_usize("expert_shared_feed_forward_length")? {
        Some(size) => json!(size),
        None => config["moe_intermediate_size"].clone(),
    };
    extend(
        &mut config,
        [
            ("model_type", json!("laguna")),
            ("vocab_size", json!(metadata.vocab_size()?)),
            ("hidden_size", json!(hidden)),
            (
                "intermediate_size",
                json!(metadata.required_uniform_usize("feed_forward_length")?),
            ),
            ("num_hidden_layers", json!(layers)),
            ("num_attention_heads", json!(heads.first())),
            ("num_attention_heads_per_layer", json!(heads)),
            (
                "num_key_value_heads",
                json!(metadata.required_uniform_usize("attention.head_count_kv")?),
            ),
            ("head_dim", json!(head_dim)),
            (
                "max_position_embeddings",
                json!(metadata.required_usize("context_length")?),
            ),
            ("rms_norm_eps", json!(metadata.norm_epsilon()?)),
            ("tie_word_embeddings", json!(metadata.tie_word_embeddings())),
            ("sliding_window", json!(window)),
            ("layer_types", json!(layer_type_names(slides))),
            ("mlp_layer_types", json!(mlp_types)),
            ("shared_expert_intermediate_size", shared),
            ("moe_routed_scaling_factor", json!(weights_scale(metadata)?)),
            (
                "rope_parameters",
                json!({
                    "full_attention": layer_rope(metadata, "", head_dim, full_scaling)?,
                    "sliding_attention": layer_rope(metadata, "_swa", head_dim, JsonValue::Null)?,
                }),
            ),
        ],
    );
    Ok(JsonValue::Object(config))
}

pub(super) fn build_spark2_5(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let layers = fields.num_hidden_layers;
    let slides = match (fields.sliding_window, metadata.sliding_pattern(layers)?) {
        (None, _) => vec![false; layers],
        (Some(_), Some(slides)) => slides,
        (Some(_), None) => {
            return error("Spark 2.5 needs the sliding window pattern of its layers".to_string());
        }
    };
    let head_dim = fields.head_dim;
    let mut config = fields.rms_json();
    extend(
        &mut config,
        [
            ("head_dim", json!(head_dim)),
            ("layer_types", json!(layer_type_names(slides))),
            (
                "headwise_attn_output_gate",
                json!(metadata.has_tensor_marker(".attn_gate.")),
            ),
            (
                "rope_parameters",
                json!({
                    "full_attention": layer_rope(
                        metadata,
                        "",
                        head_dim,
                        linear_or_yarn_scaling(metadata, "Spark 2.5")?,
                    )?,
                    "sliding_attention": layer_rope(metadata, "_swa", head_dim, JsonValue::Null)?,
                }),
            ),
        ],
    );
    Ok(JsonValue::Object(config))
}

pub(super) fn build_smallthinker(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let expert_size = match metadata.optional_usize("expert_feed_forward_length")? {
        Some(size) => size,
        None => metadata.required_uniform_usize("feed_forward_length")?,
    };
    let fields = StandardFields::read_with_intermediate_size(metadata, None, expert_size)?;
    require_full_rotary(metadata, fields.head_dim)?;
    let mut config = fields.rms_json();
    if let Some(window) = fields.sliding_window {
        // the layers that slide are the ones with positions
        let layout: Vec<_> = (0..fields.num_hidden_layers)
            .map(|layer| usize::from(!layer.is_multiple_of(FULL_EVERY)))
            .collect();
        extend(
            &mut config,
            [
                ("sliding_window_size", json!(window)),
                ("sliding_window_layout", json!(layout)),
                ("rope_layout", json!(layout)),
            ],
        );
    }
    let softmax = metadata.expert_gating()? != Some(ExpertGating::Sigmoid);
    extend(
        &mut config,
        [
            ("head_dim", json!(fields.head_dim)),
            (
                "rope_scaling",
                linear_or_yarn_scaling(metadata, "SmallThinker")?,
            ),
            ("moe_ffn_hidden_size", json!(expert_size)),
            (
                "moe_num_primary_experts",
                json!(metadata.required_usize("expert_count")?),
            ),
            (
                "moe_num_active_primary_experts",
                json!(metadata.required_usize("expert_used_count")?),
            ),
            ("moe_primary_router_apply_softmax", json!(softmax)),
        ],
    );
    Ok(JsonValue::Object(config))
}

pub(super) fn build_grovemoe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    require_full_rotary(metadata, fields.head_dim)?;
    let mut config = fields.rms_json();
    insert_experts(metadata, &mut config)?;
    extend(
        &mut config,
        [
            ("head_dim", json!(fields.head_dim)),
            (
                "rope_scaling",
                linear_or_yarn_scaling(metadata, "GroveMoE")?,
            ),
            (
                "chunk_expert_intermediate_size",
                json!(metadata.required_usize("expert_chunk_feed_forward_length")?),
            ),
            (
                "experts_per_group",
                json!(metadata.required_usize("experts_per_group")?),
            ),
            (
                "expert_group_scale",
                json!(metadata.required_f64("expert_group_scale")?),
            ),
        ],
    );
    Ok(JsonValue::Object(config))
}

pub(super) fn build_flint(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    require_full_rotary(metadata, fields.head_dim)?;
    let layers = fields.num_hidden_layers;
    let Some(slides) = metadata.sliding_pattern(layers)? else {
        return error("Flint needs the sliding window pattern of its layers".to_string());
    };
    let Some(rotates) = metadata.bool_array("attention.rope_pattern", layers)? else {
        return error("Flint needs the rotation pattern of its layers".to_string());
    };
    let no_rope: Vec<_> = (0..layers).filter(|&layer| !rotates[layer]).collect();
    let dense: Vec<_> = (0..leading_layers(metadata)?).collect();
    let mut config = fields.rms_json();
    insert_experts(metadata, &mut config)?;
    extend(
        &mut config,
        [
            ("hidden_act", json!("silu")),
            ("head_dim", json!(fields.head_dim)),
            ("layer_types", json!(layer_type_names(slides))),
            ("no_rope_layer_indices", json!(no_rope)),
            ("softmax_type", json!("learnable")),
            ("mlp_only_layers", json!(dense)),
            (
                "shared_expert_intermediate_size",
                json!(metadata.required_usize("expert_shared_feed_forward_length")?),
            ),
            ("norm_topk_prob", json!(weights_norm(metadata)?)),
            ("router_score_function", json!(score_name(metadata)?)),
            (
                "router_expert_bias",
                json!(metadata.has_tensor_marker(".exp_probs_b.")),
            ),
        ],
    );
    Ok(JsonValue::Object(config))
}

pub(super) fn build_maion_coder(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    require_full_rotary(metadata, fields.head_dim)?;
    if metadata.expert_gating()? == Some(ExpertGating::Sigmoid) {
        return error("MAI-Code's router scores with a softmax, not a sigmoid".to_string());
    }
    let Some(slides) = metadata.sliding_pattern(fields.num_hidden_layers)? else {
        return error("MAI-Code needs the sliding window pattern of its layers".to_string());
    };
    let mut config = fields.rms_json();
    insert_experts(metadata, &mut config)?;
    extend(
        &mut config,
        [
            ("head_dim", json!(fields.head_dim)),
            ("layer_types", json!(layer_type_names(slides))),
            (
                "moe_latent_size",
                json!(metadata.required_usize("moe_latent_size")?),
            ),
            (
                "moe_layer_step",
                json!(metadata.required_usize("interleave_moe_layer_step")?),
            ),
        ],
    );
    Ok(JsonValue::Object(config))
}

pub(super) fn build_domyn_edge(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let layers = fields.num_hidden_layers;
    let Some(slides) = metadata.sliding_pattern(layers)? else {
        return error("Domyn Edge needs the sliding window pattern of its layers".to_string());
    };
    let Some(rotates) = metadata.bool_array("attention.rope_pattern", layers)? else {
        return error("Domyn Edge needs the rotation pattern of its layers".to_string());
    };
    let local = metadata.required_usize("attention.key_length_swa")?;
    for key in ["attention.value_length_swa", "rope.dimension_count_swa"] {
        if metadata.required_usize(key)? != local {
            return error(format!(
                "Domyn Edge's `{key}` is not its sliding layers' head size {local}"
            ));
        }
    }
    let head_sizes: Vec<_> = slides
        .iter()
        .map(|&slides| if slides { local } else { fields.head_dim })
        .collect();
    let positions: Vec<_> = rotates
        .iter()
        .map(|&rotates| if rotates { "rope" } else { "nope" })
        .collect();
    let mut config = fields.rms_json();
    extend(
        &mut config,
        [
            ("hidden_act", json!("silu")),
            ("head_sizes", json!(head_sizes)),
            ("position_layers", json!(positions)),
            ("layer_types", json!(layer_type_names(slides))),
        ],
    );
    Ok(JsonValue::Object(config))
}

pub(super) fn build_aion(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let head_dim = fields.head_dim;
    require_full_rotary(metadata, head_dim)?;
    let Some(slides) = metadata.sliding_pattern(fields.num_hidden_layers)? else {
        return error("Aion needs the sliding window pattern of its layers".to_string());
    };
    let full_scaling = linear_or_yarn_scaling(metadata, "Aion")?;
    let mut config = fields.rms_json();
    extend(
        &mut config,
        [
            ("hidden_act", json!("silu")),
            ("head_dim", json!(head_dim)),
            ("layer_types", json!(layer_type_names(slides))),
            (
                "rope_parameters",
                json!({
                    "full_attention": layer_rope(metadata, "", head_dim, full_scaling)?,
                    "sliding_attention": layer_rope(metadata, "_swa", head_dim, JsonValue::Null)?,
                }),
            ),
        ],
    );
    Ok(JsonValue::Object(config))
}

pub(super) fn build_minicpm5_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    require_sigmoid(metadata, "MiniCPM5 MoE")?;
    let fields = StandardFields::read(metadata, None)?;
    let head_dim = fields.head_dim;
    let mut config = fields.rms_json();
    insert_experts(metadata, &mut config)?;
    let experts = config.remove("num_experts").unwrap_or_default();
    let shared = metadata.optional_usize("expert_shared_count")?.unwrap_or(0);
    extend(
        &mut config,
        [
            ("n_routed_experts", experts),
            ("n_shared_experts", json!(shared)),
            ("first_k_dense_replace", json!(leading_layers(metadata)?)),
            ("routed_scaling_factor", json!(weights_scale(metadata)?)),
            ("norm_topk_prob", json!(weights_norm(metadata)?)),
            ("head_dim", json!(head_dim)),
            ("use_gated_attention", json!(true)),
            (
                "rope_parameters",
                linear_or_yarn_scaling(metadata, "MiniCPM5 MoE")?,
            ),
        ],
    );
    Ok(JsonValue::Object(config))
}

pub(super) fn build_ricursive(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let head_dim = fields.head_dim;
    let layers = fields.num_hidden_layers;
    let Some(sliding_window) = metadata
        .optional_usize("attention.sliding_window")?
        .filter(|&w| w > 0)
    else {
        return error("ricursive: attention.sliding_window must be > 0".to_string());
    };
    let slides = match metadata.sliding_pattern(layers)? {
        Some(slides) => slides,
        None => (0..layers).map(|i| i % 5 != 4).collect(),
    };
    if !slides.iter().any(|&s| s) {
        return error("ricursive: no sliding window layer".to_string());
    }
    if let Some(rope_pat) = metadata.bool_array("attention.rope_pattern", layers)?
        && rope_pat != slides
    {
        return error(
            "ricursive: attention.rope_pattern must match sliding_window_pattern".to_string(),
        );
    }
    let rope_theta = metadata
        .optional_f64("rope.freq_base_swa")?
        .or(metadata.optional_f64("rope.freq_base")?)
        .unwrap_or(10_000.0);
    let clamp_key = format!("{}.swiglu_clamp", metadata.architecture.as_str());
    let swiglu_clamp: Option<Vec<f64>> = match metadata.optional_raw_f64_values(&clamp_key)? {
        Some(arr) => Some(arr),
        None => metadata
            .optional_f64("swiglu_clamp")?
            .filter(|&v| v > 0.0)
            .map(|v| vec![v; layers]),
    };
    let mut config = fields.rms_json();
    extend(
        &mut config,
        [
            ("hidden_act", json!("silu")),
            ("head_dim", json!(head_dim)),
            ("sliding_window", json!(sliding_window)),
            ("layer_types", json!(layer_type_names(slides))),
            ("rope_theta", json!(rope_theta)),
            (
                "use_gated_attention",
                json!(metadata.has_tensor_marker(".attn_gate.")),
            ),
            (
                "use_valres",
                json!(metadata.has_tensor_marker(".attn_vres_lambda.")),
            ),
        ],
    );
    if let Some(scale) = metadata.optional_f64("embedding_scale")?
        && scale != 0.0
    {
        config.insert("embed_scale".to_string(), json!(scale));
    }
    if let Some(clamp) = swiglu_clamp {
        config.insert("swiglu_clamp".to_string(), json!(clamp));
    }
    Ok(JsonValue::Object(config))
}

pub(super) fn build_mellum(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    if metadata.expert_gating()? == Some(ExpertGating::Sigmoid) {
        return error("Mellum 2's router scores with a softmax, not a sigmoid".to_string());
    }
    let layers = fields.num_hidden_layers;
    let blocks = metadata.required_usize("block_count")?;
    let slides = match (fields.sliding_window, metadata.sliding_pattern(blocks)?) {
        (None, _) => vec![false; blocks],
        (Some(_), Some(slides)) => slides,
        (Some(_), None) => (1..=blocks)
            .map(|nth| !nth.is_multiple_of(FULL_EVERY))
            .collect(),
    };
    let mut types = layer_type_names(slides);
    let mtp_types = types.split_off(layers);
    let head_dim = fields.head_dim;
    let full_scaling = linear_or_yarn_scaling(metadata, "Mellum 2")?;
    let mut config = fields.rms_json();
    insert_experts(metadata, &mut config)?;
    extend(
        &mut config,
        [
            ("hidden_act", json!("silu")),
            ("head_dim", json!(head_dim)),
            ("layer_types", json!(types)),
            (
                "norm_topk_prob",
                json!(
                    metadata
                        .optional_bool("expert_weights_norm")?
                        .unwrap_or(true)
                ),
            ),
            ("num_nextn_predict_layers", json!(blocks - layers)),
            ("mtp_layer_types", json!(mtp_types)),
            (
                "rope_parameters",
                json!({
                    "full_attention": layer_rope(metadata, "", head_dim, full_scaling)?,
                    "sliding_attention": layer_rope(metadata, "_swa", head_dim, JsonValue::Null)?,
                }),
            ),
        ],
    );
    Ok(JsonValue::Object(config))
}

pub(super) fn build_k2_horizon(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let gate = metadata.has_tensor_marker(".attn_gate.");
    let mut config = fields.rms_json();
    extend(
        &mut config,
        [
            ("head_dim", json!(fields.head_dim)),
            (
                "rope_scaling",
                linear_or_yarn_scaling(metadata, "K2 Horizon")?,
            ),
            (
                "rope_head_dim",
                json!(metadata.optional_usize("rope.dimension_count")?),
            ),
            (
                "layernorm_num_groups",
                json!(
                    metadata
                        .optional_usize("attention.group_norm_groups")?
                        .unwrap_or(1)
                        .max(1)
                ),
            ),
            (
                "query_key_norm",
                json!(metadata.has_tensor_marker(".attn_q_norm.")),
            ),
            ("attention_gate_func", json!(gate.then_some("softplus"))),
        ],
    );
    if metadata.optional_usize("expert_count")?.unwrap_or(0) == 0 {
        return Ok(JsonValue::Object(config));
    }
    insert_experts(metadata, &mut config)?;
    let dense: Vec<_> = (0..leading_layers(metadata)?).collect();
    extend(
        &mut config,
        [
            ("mlp_only_layers", json!(dense)),
            (
                "decoder_sparse_step",
                json!(
                    metadata
                        .optional_usize("moe_every_n_layers")?
                        .unwrap_or(1)
                        .max(1)
                ),
            ),
            (
                "num_shared_experts",
                json!(metadata.optional_usize("expert_shared_count")?.unwrap_or(0)),
            ),
            ("norm_topk_prob", json!(weights_norm(metadata)?)),
            (
                "moe_gate_bias",
                json!(metadata.has_tensor_marker(".exp_probs_b")),
            ),
            ("router_score_func", json!(score_name(metadata)?)),
            ("router_scaling_factor", json!(weights_scale(metadata)?)),
            (
                "mova_num_experts",
                json!(
                    metadata
                        .optional_usize("attention.value_expert_count")?
                        .unwrap_or(0)
                ),
            ),
            (
                "mova_num_experts_per_tok",
                json!(
                    metadata
                        .optional_usize("attention.value_expert_used_count")?
                        .unwrap_or(0)
                ),
            ),
        ],
    );
    Ok(JsonValue::Object(config))
}

fn insert_ling_experts(metadata: &MetadataView<'_>, config: &mut Config) -> SynthesisResult<()> {
    insert_experts(metadata, config)?;
    let shared_count = metadata.optional_usize("expert_shared_count")?.unwrap_or(0);
    // the file has the width of all of a layer's shared experts
    let shared_size = metadata
        .optional_usize("expert_shared_feed_forward_length")?
        .map(|size| size / shared_count.max(1));
    extend(
        config,
        [
            ("num_shared_experts", json!(shared_count)),
            ("moe_shared_expert_intermediate_size", json!(shared_size)),
            ("first_k_dense_replace", json!(leading_layers(metadata)?)),
            ("norm_topk_prob", json!(weights_norm(metadata)?)),
            ("routed_scaling_factor", json!(weights_scale(metadata)?)),
        ],
    );
    Ok(())
}

fn insert_ling_groups(metadata: &MetadataView<'_>, config: &mut Config) -> SynthesisResult<()> {
    let count = |key| Ok(metadata.optional_usize(key)?.unwrap_or(1).max(1));
    extend(
        config,
        [
            ("score_function", json!("sigmoid")),
            ("n_group", json!(count("expert_group_count")?)),
            ("topk_group", json!(count("expert_group_used_count")?)),
        ],
    );
    Ok(())
}

pub(super) fn build_bailing_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let mut config = fields.rms_json();
    insert_ling_experts(metadata, &mut config)?;
    extend(
        &mut config,
        [
            ("head_dim", json!(fields.head_dim)),
            ("rope_scaling", linear_or_yarn_scaling(metadata, "Ling")?),
            (
                "rotary_dim",
                json!(metadata.optional_usize("rope.dimension_count")?),
            ),
            (
                "use_qk_norm",
                json!(metadata.has_tensor_marker(".attn_q_norm.")),
            ),
        ],
    );
    if metadata.architecture == CanonicalGgufArchitecture::BailingMoe2 {
        require_sigmoid(metadata, "Ling 2.0")?;
        insert_ling_groups(metadata, &mut config)?;
    }
    Ok(JsonValue::Object(config))
}

/// The layers in a group, of which the last attends in full: the converter gives the others no key/value heads.
fn ling3_group(metadata: &MetadataView<'_>, layers: usize) -> SynthesisResult<usize> {
    let kv_heads = metadata.required_usize_values("attention.head_count_kv")?;
    let full = |layer: usize| {
        kv_heads
            .get(layer)
            .or(kv_heads.first())
            .is_some_and(|&n| n > 0)
    };
    let group = (0..layers).find(|&layer| full(layer)).unwrap_or(layers) + 1;
    let whole = layers / group * group;
    if (0..layers).any(|layer| full(layer) != (layer >= whole || (layer + 1) % group == 0)) {
        return error(
            "Ling 3.0's full attention layers are not the last of each group".to_string(),
        );
    }
    Ok(group)
}

pub(super) fn build_bailing_moe_v3(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    require_sigmoid(metadata, "Ling 3.0")?;
    let layers = super::transformer_block_count(metadata)?;
    let rope = metadata.required_usize("rope.dimension_count")?;
    let key = metadata.required_usize("attention.key_length_mla")?;
    let Some(nope) = key.checked_sub(rope) else {
        return error(format!("Ling 3.0 rotates {rope} of {key} key features"));
    };
    let mut config = Config::new();
    insert_ling_experts(metadata, &mut config)?;
    insert_ling_groups(metadata, &mut config)?;
    extend(
        &mut config,
        [
            ("vocab_size", json!(metadata.vocab_size()?)),
            (
                "hidden_size",
                json!(metadata.required_usize("embedding_length")?),
            ),
            (
                "intermediate_size",
                json!(metadata.required_uniform_usize("feed_forward_length")?),
            ),
            ("num_hidden_layers", json!(layers)),
            (
                "num_attention_heads",
                json!(metadata.required_uniform_usize("attention.head_count")?),
            ),
            (
                "max_position_embeddings",
                json!(metadata.required_usize("context_length")?),
            ),
            ("rms_norm_eps", json!(metadata.norm_epsilon()?)),
            ("rope_theta", json!(metadata.rope_theta(None)?)),
            (
                "rope_scaling",
                linear_or_yarn_scaling(metadata, "Ling 3.0")?,
            ),
            ("tie_word_embeddings", json!(metadata.tie_word_embeddings())),
            ("layer_group_size", json!(ling3_group(metadata, layers)?)),
            ("head_dim", json!(metadata.required_usize("kda.head_dim")?)),
            (
                "short_conv_kernel_size",
                json!(metadata.required_usize("ssm.conv_kernel")?),
            ),
            (
                "kda_safe_gate",
                json!(metadata.optional_bool("kda.safe_gate")?.unwrap_or(true)),
            ),
            (
                "kda_lower_bound",
                json!(metadata.required_f64("kda.gate_lower_bound")?),
            ),
            (
                "q_lora_rank",
                json!(
                    metadata
                        .optional_usize("attention.q_lora_rank")?
                        .filter(|&rank| rank > 0)
                ),
            ),
            (
                "kv_lora_rank",
                json!(metadata.required_usize("attention.kv_lora_rank")?),
            ),
            ("qk_rope_head_dim", json!(rope)),
            ("qk_nope_head_dim", json!(nope)),
            (
                "v_head_dim",
                json!(metadata.required_usize("attention.value_length_mla")?),
            ),
            (
                "num_nextn_predict_layers",
                json!(
                    metadata
                        .optional_usize("nextn_predict_layers")?
                        .unwrap_or(0)
                ),
            ),
            (
                "expert_swiglu_limit_list",
                json!(metadata.optional_raw_f64_values(&metadata.key("swiglu_clamp_exp"))?),
            ),
            (
                "share_expert_swiglu_limit_list",
                json!(metadata.optional_raw_f64_values(&metadata.key("swiglu_clamp_shexp"))?),
            ),
        ],
    );
    Ok(JsonValue::Object(config))
}
