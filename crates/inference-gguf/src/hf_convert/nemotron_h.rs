//! Nemotron-H as llama.cpp's `NemotronHModel` converts it, through its `GraniteHybridModel`, `GraniteMoeModel`,
//! `LlamaModel` and `TextModel` parents. transformers' config class fills in MoE fields every Nemotron-H config then
//! holds, so llama.cpp takes its MoE path (`nemotron_h_moe`) for dense checkpoints too, as this does. Puzzle's experts
//! differ by block, and Transcribe's decoder has NeMo's names.

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde_json::Value as Json;

use super::metadata::{DefaultValue, Hparams, MetadataWriter, count, write_sampling_metadata};
use super::text::{flatten_text_config, is_multimodal_tensor};
use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp, vocab,
};

const ARCHITECTURE_DENSE: &str = "nemotron_h";
const ARCHITECTURE_MOE: &str = "nemotron_h_moe";
const QUANTIZATION_VERSION: usize = 2;
// NemotronHModel.set_vocab pads the vocabulary to a multiple of this
const VOCAB_PAD: usize = 8;
// GraniteHybridModel looks each hparam up bare, then under this prefix
const HPARAM_PREFIX: &str = "mamba_";
// transformers 5's `NemotronHConfig` defaults for the fields the converter reads
const DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(131_072)),
    ("hidden_size", DefaultValue::Count(4096)),
    ("max_position_embeddings", DefaultValue::Count(4096)),
    ("num_attention_heads", DefaultValue::Count(32)),
    ("num_key_value_heads", DefaultValue::Count(8)),
    ("head_dim", DefaultValue::Count(128)),
    ("layer_norm_epsilon", DefaultValue::Float(1e-5)),
    ("intermediate_size", DefaultValue::Count(21_504)),
    ("n_routed_experts", DefaultValue::Count(8)),
    ("num_experts_per_tok", DefaultValue::Count(2)),
    ("moe_intermediate_size", DefaultValue::Count(7688)),
    (
        "moe_shared_expert_intermediate_size",
        DefaultValue::Count(7688),
    ),
    ("n_shared_experts", DefaultValue::Count(1)),
    ("norm_topk_prob", DefaultValue::Bool(true)),
    ("routed_scaling_factor", DefaultValue::Float(1.0)),
    ("n_group", DefaultValue::Count(1)),
    ("topk_group", DefaultValue::Count(1)),
    ("num_nextn_predict_layers", DefaultValue::Count(0)),
    ("conv_kernel", DefaultValue::Count(4)),
    ("ssm_state_size", DefaultValue::Count(128)),
    ("n_groups", DefaultValue::Count(8)),
    ("mamba_num_heads", DefaultValue::Count(128)),
    ("mamba_head_dim", DefaultValue::Count(64)),
    ("expand", DefaultValue::Count(2)),
];
// Defaults for wrapped dense Nemotron-H checkpoints (where AutoConfig falls back to raw config.json).
const DENSE_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(131_072)),
    ("hidden_size", DefaultValue::Count(4096)),
    ("max_position_embeddings", DefaultValue::Count(4096)),
    ("num_attention_heads", DefaultValue::Count(32)),
    ("num_key_value_heads", DefaultValue::Count(8)),
    ("head_dim", DefaultValue::Count(128)),
    ("layer_norm_epsilon", DefaultValue::Float(1e-5)),
    ("intermediate_size", DefaultValue::Count(21_504)),
    ("num_nextn_predict_layers", DefaultValue::Count(0)),
    ("conv_kernel", DefaultValue::Count(4)),
    ("ssm_state_size", DefaultValue::Count(128)),
    ("n_groups", DefaultValue::Count(8)),
    ("mamba_num_heads", DefaultValue::Count(128)),
    ("mamba_head_dim", DefaultValue::Count(64)),
    ("expand", DefaultValue::Count(2)),
];
// the MTP head's tensors llama.cpp renames as it folds the head in as one more block
const MTP_RENAMES: [(&str, &str); 5] = [
    ("mtp.layers.0.enorm.weight", "nextn.enorm.weight"),
    ("mtp.layers.0.hnorm.weight", "nextn.hnorm.weight"),
    ("mtp.layers.0.eh_proj.weight", "nextn.eh_proj.weight"),
    ("mtp.layers.1.norm.weight", "post_attention_norm.weight"),
    (
        "mtp.layers.1.final_layernorm.weight",
        "nextn.shared_head_norm.weight",
    ),
];
// a block's tensors by their name under `backbone.layers.<i>.`
const BLOCK_TENSORS: [(&str, &str); 23] = [
    ("norm.weight", "attn_norm.weight"),
    ("mixer.in_proj.weight", "ssm_in.weight"),
    ("mixer.conv1d.weight", "ssm_conv1d.weight"),
    ("mixer.conv1d.bias", "ssm_conv1d.bias"),
    ("mixer.dt_bias", "ssm_dt.bias"),
    ("mixer.A_log", "ssm_a"),
    ("mixer.D", "ssm_d"),
    ("mixer.norm.weight", "ssm_norm.weight"),
    ("mixer.out_proj.weight", "ssm_out.weight"),
    ("mixer.q_proj.weight", "attn_q.weight"),
    ("mixer.k_proj.weight", "attn_k.weight"),
    ("mixer.v_proj.weight", "attn_v.weight"),
    ("mixer.o_proj.weight", "attn_output.weight"),
    ("mixer.gate.weight", "ffn_gate_inp.weight"),
    ("mixer.gate.e_score_correction_bias", "exp_probs_b.bias"),
    ("mixer.gate.e_score_correction.bias", "exp_probs_b.bias"),
    ("mixer.shared_experts.up_proj.weight", "ffn_up_shexp.weight"),
    (
        "mixer.shared_experts.down_proj.weight",
        "ffn_down_shexp.weight",
    ),
    ("mixer.fc1_latent_proj.weight", "ffn_latent_down.weight"),
    ("mixer.fc2_latent_proj.weight", "ffn_latent_up.weight"),
    ("mixer.up_proj.weight", "ffn_up.weight"),
    ("mixer.down_proj.weight", "ffn_down.weight"),
    ("mixer.experts", ""),
];
const ROOT_TENSORS: [(&str, &str); 3] = [
    ("backbone.embeddings.weight", "token_embd.weight"),
    ("backbone.norm_f.weight", "output_norm.weight"),
    ("lm_head.weight", "output.weight"),
];
// `_tensor_requires_f32`'s roles a Nemotron-H holds
const F32_ROLES: [&str; 2] = ["ffn_gate_inp", "ssm_conv1d"];
const EXPERT_PROJECTIONS: [(&str, &str); 2] =
    [("down_proj", "ffn_down_exps"), ("up_proj", "ffn_up_exps")];

// Transcribe's stacks of experts, each stored as its transpose
const GROUPED_EXPERTS: [(&str, &str); 2] = [
    ("mixer.experts.gate_and_up_projs", "ffn_up_exps.weight"),
    ("mixer.experts.down_projs", "ffn_down_exps.weight"),
];
const NEMO_DECODER: &str = "llm.";
const NEMO_ROOTS: [(&str, &str); 3] = [
    ("model.embed_tokens.weight", "backbone.embeddings.weight"),
    ("model.norm.weight", "backbone.norm_f.weight"),
    ("lm_head.weight", "lm_head.weight"),
];
const NEMO_AUDIO: [&str; 2] = ["perception.", "ctc_timestamp."];
const NEMO_AUDIO_TOKEN: &str = "<|audio|>";
// the tags Transcribe prints with its text, which are special tokens in its tokenizer
const NEMO_PRINTED_TAGS: [&str; 4] = ["<spk:", "<ev:", "<sty:stt:", "<sty:end:"];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum NemotronFamily {
    NemotronH,
    Puzzle,
    Transcribe,
}

/// Puzzle's experts of one block: their width and how many take a token.
struct PuzzleBlock {
    kind: Block,
    width: usize,
    used: usize,
}

fn puzzle_blocks(hp: &Hparams) -> Result<Vec<PuzzleBlock>> {
    let configs = hp.raw().get("block_configs").and_then(Json::as_array);
    let configs = configs.context("a Puzzle config with no `block_configs`")?;
    configs
        .iter()
        .map(|block| {
            let field = |key: &str| block.get(key).and_then(count).unwrap_or(0);
            let kind = block.get("block_type").and_then(Json::as_str);
            Ok(PuzzleBlock {
                kind: block_kind(kind.context("a Puzzle block with no type")?)?,
                width: field("moe_intermediate_size"),
                used: field("num_experts_per_tok"),
            })
        })
        .collect()
}

/// The name NVIDIA's own checkpoints give a tensor of Transcribe's decoder; nothing for the audio half.
fn nemo_name(source: &str) -> Result<Option<String>> {
    if NEMO_AUDIO.iter().any(|audio| source.starts_with(audio)) || source.contains("_extra_state") {
        return Ok(None);
    }
    let decoder = source.strip_prefix(NEMO_DECODER).with_context(|| {
        format!("`{source}`: of Transcribe's checkpoints only the BF16 one, with its decoder under `llm.`, is converted")
    })?;
    let root = NEMO_ROOTS.iter().find(|(from, _)| *from == decoder);
    let name = match (root, decoder.strip_prefix("model.layers.")) {
        (Some((_, to)), _) => (*to).to_string(),
        (None, Some(layer)) => format!("backbone.layers.{layer}"),
        (None, None) => decoder.to_string(),
    };
    Ok(Some(name.replace("._fp32_params.", ".")))
}

fn is_printed_tag(token: &str) -> bool {
    let named = NEMO_PRINTED_TAGS.iter().find_map(|prefix| {
        let name = token.strip_prefix(prefix)?.strip_suffix('>')?;
        Some((*prefix, name))
    });
    named.is_some_and(|(prefix, name)| {
        let plain = |c: char| match prefix {
            "<spk:" => c.is_ascii_digit(),
            _ => c.is_ascii_lowercase() || c == '_',
        };
        !name.is_empty() && name.chars().all(plain)
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Block {
    Mamba,
    Attention,
    Moe,
    Mlp,
}

fn block_kind(name: &str) -> Result<Block> {
    Ok(match name {
        "M" | "mamba" | "linear_attention" => Block::Mamba,
        "*" | "attention" | "full_attention" => Block::Attention,
        "E" | "moe" => Block::Moe,
        "-" | "mlp" => Block::Mlp,
        other => anyhow::bail!("Nemotron-H block type `{other}`"),
    })
}

fn blocks(hp: &Hparams) -> Result<Vec<Block>> {
    let pattern = hp
        .raw()
        .get("hybrid_override_pattern")
        .or_else(|| hp.raw().get("layers_block_type"))
        .context("Nemotron-H config with no `hybrid_override_pattern` or `layers_block_type`")?;
    match pattern {
        Json::String(pattern) => pattern
            .chars()
            .map(|c| block_kind(c.encode_utf8(&mut [0; 4])))
            .collect(),
        Json::Array(types) => types
            .iter()
            .map(|t| block_kind(t.as_str().context("a block type that is not text")?))
            .collect(),
        _ => anyhow::bail!("`hybrid_override_pattern` is neither text nor a list"),
    }
}

// GraniteHybridModel.find_hparam: the keys bare, then each under the `mamba_` prefix
fn find(hp: &Hparams, keys: &[&str]) -> Option<Json> {
    let prefixed = keys
        .iter()
        .map(|k| format!("{HPARAM_PREFIX}{k}"))
        .collect::<Vec<_>>();
    hp.find(keys)
        .or_else(|| hp.find(&prefixed.iter().map(String::as_str).collect::<Vec<_>>()))
}

fn find_count(hp: &Hparams, keys: &[&str]) -> Result<Option<usize>> {
    find(hp, keys)
        .filter(|v| !v.is_null())
        .map(|v| count(&v).with_context(|| format!("`{}` is not a count", keys[0])))
        .transpose()
}

fn require_count(hp: &Hparams, keys: &[&str]) -> Result<usize> {
    find_count(hp, keys)?.with_context(|| format!("the config has none of {keys:?}"))
}

fn find_float(hp: &Hparams, keys: &[&str]) -> Option<f64> {
    find(hp, keys).and_then(|v| v.as_f64())
}

struct Layout {
    blocks: Vec<Block>,
    // the MTP head folded in as the block after the stack
    mtp: Option<usize>,
    puzzle: Option<Vec<PuzzleBlock>>,
    family: NemotronFamily,
}

impl Layout {
    fn count(&self) -> usize {
        self.blocks.len() + usize::from(self.mtp.is_some())
    }

    fn attention(&self, layer: usize) -> bool {
        self.blocks.get(layer) == Some(&Block::Attention) || self.mtp == Some(layer)
    }

    fn moe(&self, layer: usize) -> bool {
        self.blocks.get(layer) == Some(&Block::Moe) || self.mtp == Some(layer)
    }

    fn mlp(&self, layer: usize) -> bool {
        self.blocks.get(layer) == Some(&Block::Mlp)
    }
}

pub(super) fn convert(
    checkpoint: &Checkpoint,
    family: NemotronFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let config = flatten_text_config(&checkpoint.config);
    // Direct `nemotron_h` checkpoints load through transformers' `NemotronHConfig` (which populates
    // `num_experts_per_tok`), whereas multimodal wrappers fall back to raw config.json.
    let top_model_type = checkpoint
        .config
        .get("model_type")
        .and_then(Json::as_str)
        .unwrap_or_default();
    let is_moe = top_model_type == "nemotron_h"
        || family == NemotronFamily::Puzzle
        || config.get("num_experts_per_tok").is_some();
    let hp = Hparams::new(config, if is_moe { DEFAULTS } else { DENSE_DEFAULTS });
    let puzzle = match family {
        NemotronFamily::Puzzle => Some(puzzle_blocks(&hp)?),
        _ => None,
    };
    let blocks = match &puzzle {
        Some(puzzle) => puzzle.iter().map(|block| block.kind).collect(),
        None => blocks(&hp)?,
    };
    // llama.cpp leaves out Puzzle's MTP head, whose blocks are its own
    let head_blocks = if is_moe && puzzle.is_none() {
        hp.count("num_nextn_predict_layers")?
    } else {
        0
    };
    anyhow::ensure!(
        head_blocks <= 1,
        "Nemotron-H with {head_blocks} MTP blocks: llama.cpp converts one"
    );
    let layout = Layout {
        mtp: (head_blocks == 1).then_some(blocks.len()),
        blocks,
        puzzle,
        family,
    };
    let metadata = metadata(checkpoint, &hp, &layout, is_moe, outtype, options)?;
    let tensors = tensors(checkpoint, &hp, &layout)?;
    Ok(Converted { metadata, tensors })
}

#[allow(clippy::too_many_lines)]
fn metadata(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    layout: &Layout,
    is_moe: bool,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Vec<(String, inference_tensor::quantized::gguf_file::Value)>> {
    let arch = if is_moe {
        ARCHITECTURE_MOE
    } else {
        ARCHITECTURE_DENSE
    };
    let key = |name: &str| format!("{arch}.{name}");
    let mut w = MetadataWriter::default();
    w.string("general.architecture", arch);
    w.string("general.type", "model");
    write_sampling_metadata(&checkpoint.dir, &mut w);
    let layers = layout.count();
    // TextModel
    w.u32(key("block_count"), layers)?;
    if let Some(ctx) = find_count(
        hp,
        &[
            "max_position_embeddings",
            "n_ctx",
            "n_positions",
            "max_length",
            "max_sequence_length",
            "model_max_length",
        ],
    )? {
        w.u32(key("context_length"), ctx)?;
    }
    if let Some(embd) = find_count(hp, &["hidden_size", "n_embd", "dim"])? {
        w.u32(key("embedding_length"), embd)?;
    }
    if let Some(ff) = find_count(
        hp,
        &[
            "prefix_dense_intermediate_size",
            "dense_intermediate_size",
            "intermediate_size",
            "n_inner",
            "hidden_dim",
        ],
    )? {
        w.u32(key("feed_forward_length"), ff)?;
    }
    let heads = require_count(hp, &["num_attention_heads", "n_head", "n_heads"])?;
    w.u32(key("attention.head_count"), heads)?;
    let kv_heads = find_count(hp, &["num_key_value_heads", "n_kv_heads"])?;
    if let Some(kv) = kv_heads {
        w.u32(key("attention.head_count_kv"), kv)?;
    }
    if hp.get("is_causal") == Some(Json::Bool(false))
        || hp.get("use_bidirectional_attention") == Some(Json::Bool(true))
    {
        w.bool(key("attention.causal"), false);
    }
    let rope = hp
        .get("rope_parameters")
        .or_else(|| hp.get("rope_scaling"))
        .filter(|r| r.as_object().is_some_and(|m| !m.is_empty()));
    anyhow::ensure!(
        rope.as_ref()
            .is_none_or(|r| r.get("rope_type").is_none_or(Json::is_null)),
        "Nemotron-H with RoPE scaling is not converted"
    );
    for unsupported in [
        "no_rope_layers",
        "local_rope_theta",
        "attn_rotary_emb",
        "score_function",
        "scoring_func",
    ] {
        anyhow::ensure!(
            hp.get(unsupported).is_none_or(|v| v.is_null()),
            "Nemotron-H with `{unsupported}` is not converted"
        );
    }
    let theta = rope
        .as_ref()
        .and_then(|r| r.get("rope_theta"))
        .and_then(Json::as_f64)
        .or_else(|| {
            find_float(
                hp,
                &[
                    "global_rope_theta",
                    "rope_global_theta",
                    "rope_theta_global",
                    "rope_theta",
                    "rotary_emb_base",
                ],
            )
        });
    if let Some(theta) = theta {
        w.f32(key("rope.freq_base"), theta);
    }
    if let Some(eps) = find_float(hp, &["rms_norm_eps", "norm_eps"]) {
        w.f32(key("attention.layer_norm_rms_epsilon"), eps);
    }
    if let Some(eps) = find_float(
        hp,
        &["layer_norm_eps", "layer_norm_epsilon", "norm_epsilon"],
    ) {
        w.f32(key("attention.layer_norm_epsilon"), eps);
    }
    if let Some(experts) = find_count(
        hp,
        &["num_local_experts", "num_experts", "n_routed_experts"],
    )? {
        w.u32(key("expert_count"), experts)?;
    }
    if let Some(used) = find_count(
        hp,
        &[
            "num_experts_per_tok",
            "num_experts_per_token",
            "top_k_experts",
        ],
    )?
    .filter(|_| layout.puzzle.is_none())
    {
        w.u32(key("expert_used_count"), used)?;
    }
    if let Some(groups) = hp.find_count(&["n_group"])? {
        w.u32(key("expert_group_count"), groups)?;
    }
    if let Some(used) = hp.find_count(&["topk_group"])? {
        w.u32(key("expert_group_used_count"), used)?;
    }
    w.u32("general.file_type", outtype.file_type() as usize)?;
    // LlamaModel; GraniteModel drops `head_dim` first, so the rope width is the hidden size's share
    let hidden = hp.count("hidden_size")?;
    let vocab_size = hp.count("vocab_size")?;
    w.u32(key("vocab_size"), vocab_size)?;
    w.u32(key("rope.dimension_count"), hidden / heads)?;
    // GraniteModel, GraniteMoeModel
    for (name, gguf) in [
        ("attention_multiplier", "attention.scale"),
        ("embedding_multiplier", "embedding_scale"),
        ("residual_multiplier", "residual_scale"),
        ("logits_scaling", "logit_scale"),
    ] {
        if let Some(v) = hp.get(name).and_then(|v| v.as_f64()).filter(|v| *v != 0.0) {
            w.f32(key(gguf), v);
        }
    }
    if let Some(shared) = hp
        .find_count(&["shared_intermediate_size"])?
        .filter(|v| *v > 0)
    {
        w.u32(key("expert_shared_feed_forward_length"), shared)?;
    }
    // GraniteHybridModel
    w.u32(
        key("ssm.conv_kernel"),
        require_count(hp, &["conv_kernel", "d_conv"])?,
    )?;
    w.u32(
        key("ssm.state_size"),
        require_count(
            hp,
            &["state_size", "d_state", "state_dim", "ssm_state_size"],
        )?,
    )?;
    let groups = require_count(hp, &["n_groups", "num_groups"])?;
    w.u32(key("ssm.group_count"), groups)?;
    let inner = ssm_inner(hp)?;
    w.u32(key("ssm.inner_size"), inner)?;
    w.u32(
        key("ssm.time_step_rank"),
        require_count(hp, &["n_heads", "num_heads"])?,
    )?;
    let kv = require_count(hp, &["num_key_value_heads", "n_head_kv"])?;
    w.i32_array(
        key("attention.head_count_kv"),
        &(0..layers)
            .map(|l| if layout.attention(l) { kv } else { 0 })
            .collect::<Vec<_>>(),
    )?;
    let bamba = hp
        .get("architectures")
        .and_then(|a| a.as_array().cloned())
        .is_some_and(|a| a.iter().any(|c| c.as_str() == Some("BambaForCausalLM")));
    let ssm_layers = layout.blocks.contains(&Block::Mamba);
    w.bool(key("rope.scaling.finetuned"), bamba || !ssm_layers);
    // NemotronHModel
    let head_dim = hp
        .find_count(&["head_dim", "attention_head_dim"])?
        .context("Nemotron-H config with no head_dim")?;
    w.u32(key("attention.key_length"), head_dim)?;
    w.u32(key("attention.value_length"), head_dim)?;
    if !is_moe {
        let width = require_count(hp, &["intermediate_size", "n_inner", "hidden_dim"])?;
        w.i32_array(
            key("feed_forward_length"),
            &(0..layers)
                .map(|l| if layout.mlp(l) { width } else { 0 })
                .collect::<Vec<_>>(),
        )?;
    } else if let Some(puzzle) = &layout.puzzle {
        let widths = puzzle.iter().map(|block| block.width).collect::<Vec<_>>();
        let used = puzzle.iter().map(|block| block.used).collect::<Vec<_>>();
        w.i32_array(key("feed_forward_length"), &widths)?;
        w.i32_array(key("expert_feed_forward_length"), &widths)?;
        w.i32_array(key("expert_used_count"), &used)?;
        write_shared_moe(hp, arch, &mut w)?;
    } else {
        let width = hp.count("moe_intermediate_size")?;
        w.i32_array(
            key("feed_forward_length"),
            &(0..layers)
                .map(|l| if layout.moe(l) { width } else { 0 })
                .collect::<Vec<_>>(),
        )?;
        let used = hp.count("num_experts_per_tok")?;
        w.u32(key("expert_used_count"), used)?;
        w.u32(key("expert_feed_forward_length"), width)?;
        write_shared_moe(hp, arch, &mut w)?;
    }
    if layout.mtp.is_some() {
        w.u32(key("nextn_predict_layers"), 1)?;
    }
    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;
    vocab::write_bpe_vocab(
        &checkpoint.dir,
        vocab_size,
        VOCAB_PAD,
        options.tokenizer_pre.as_deref(),
        &mut w,
    )?;
    if layout.family == NemotronFamily::Transcribe {
        w.edit_vocabulary(|id, token, token_type| {
            if token == NEMO_AUDIO_TOKEN && id >= vocab_size {
                // it stands for the audio and has no embedding
                *token = format!("[PAD{id}]");
                *token_type = vocab::TOKEN_UNUSED;
            } else if is_printed_tag(token) {
                *token_type = vocab::TOKEN_USER_DEFINED;
            }
        });
    }
    Ok(w.into_entries())
}

fn write_shared_moe(hp: &Hparams, arch: &str, w: &mut MetadataWriter) -> Result<()> {
    let key = |name: &str| format!("{arch}.{name}");
    w.u32(
        key("expert_shared_feed_forward_length"),
        hp.count("moe_shared_expert_intermediate_size")?,
    )?;
    w.u32(key("expert_count"), hp.count("n_routed_experts")?)?;
    w.u32(key("expert_shared_count"), hp.count("n_shared_experts")?)?;
    w.bool(
        key("expert_weights_norm"),
        hp.get("norm_topk_prob")
            .and_then(|v| v.as_bool())
            .context("`norm_topk_prob` is not a flag")?,
    );
    w.f32(
        key("expert_weights_scale"),
        hp.float(&["routed_scaling_factor"])
            .context("`routed_scaling_factor` is not a number")?,
    );
    w.u32(key("expert_group_count"), hp.count("n_group")?)?;
    if let Some(latent) = hp.find_count(&["moe_latent_size"])? {
        w.u32(key("moe_latent_size"), latent)?;
    }
    Ok(())
}

// NemotronHModel's `d_inner`: the Mamba heads times their width (GraniteHybridModel's `d_model`)
fn ssm_inner(hp: &Hparams) -> Result<usize> {
    let heads = require_count(hp, &["num_heads"])?;
    let width = require_count(hp, &["mamba_head_dim", "hidden_size", "d_model"])?;
    Ok(heads * width)
}

// the first all-digit component of a checkpoint name, as llama.cpp takes a block id
fn first_number(name: &str) -> Option<usize> {
    name.split('.')
        .find(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|p| p.parse().ok())
}

#[allow(clippy::too_many_lines)]
fn tensors(checkpoint: &Checkpoint, hp: &Hparams, layout: &Layout) -> Result<Vec<Emitted>> {
    let heads = require_count(hp, &["num_attention_heads", "n_head", "n_heads"])?;
    let kv_heads = require_count(hp, &["num_key_value_heads", "n_kv_heads"])?;
    let groups = require_count(hp, &["n_groups", "num_groups"])?;
    let experts = hp.find_count(&["n_routed_experts"])?.unwrap_or(0);
    let mut out = Vec::new();
    // each block's expert tensors read so far, stacked once all of them are
    let mut pending: HashMap<usize, Vec<String>> = HashMap::new();
    for source in &checkpoint.order {
        let renamed = match layout.family {
            NemotronFamily::Transcribe => match nemo_name(source)? {
                Some(name) => name,
                None => continue,
            },
            _ if is_multimodal_tensor(source) => continue,
            _ => source.clone(),
        };
        if layout.puzzle.is_some() && renamed.starts_with("mtp.") {
            continue;
        }
        let mut name = renamed
            .strip_prefix("language_model.")
            .unwrap_or(&renamed)
            .to_string();
        if name.starts_with("model.layers.") && name.contains(".mixer.") {
            name = name.replacen("model.layers.", "backbone.layers.", 1);
        }
        if layout.puzzle.is_some()
            && let Some(rest) = name.strip_prefix("model.")
        {
            name = format!("backbone.{rest}");
        }
        // the block id llama.cpp's type rule checks roles against: the source name's, even for the MTP head
        let source_bid = first_number(&name);
        let (bid, local) = if let Some(rest) = name.strip_prefix("mtp.layers.") {
            let Some(mtp) = layout.mtp else {
                continue;
            };
            let renamed = MTP_RENAMES
                .iter()
                .find(|(from, _)| *from == name)
                .map(|(_, to)| (*to).to_string());
            let suffix = rest
                .split_once('.')
                .map(|(_, s)| s.to_string())
                .context("an MTP tensor with no block")?;
            (Some(mtp), Some(renamed.ok_or(suffix)))
        } else if let Some(rest) = name.strip_prefix("backbone.layers.") {
            let (layer, suffix) = rest
                .split_once('.')
                .context("a block tensor with no name")?;
            (Some(layer.parse::<usize>()?), Some(Err(suffix.to_string())))
        } else {
            (None, None)
        };
        let (Some(bid), Some(local)) = (bid, local) else {
            let gguf = ROOT_TENSORS
                .iter()
                .find(|(from, _)| *from == name)
                .map(|(_, to)| *to)
                .with_context(|| format!("can not map tensor `{source}`"))?;
            out.push(emit(
                checkpoint,
                source,
                gguf.to_string(),
                PartOp::None,
                ValueOp::None,
                None,
                false,
            )?);
            continue;
        };
        let suffix = match local {
            Ok(renamed) => {
                out.push(emit(
                    checkpoint,
                    source,
                    format!("blk.{bid}.{renamed}"),
                    PartOp::None,
                    ValueOp::None,
                    None,
                    false,
                )?);
                continue;
            }
            Err(suffix) => suffix,
        };
        if let Some((_, gguf)) = GROUPED_EXPERTS.iter().find(|(from, _)| *from == suffix) {
            let &[experts, inputs, outputs] = checkpoint.shape(source)? else {
                anyhow::bail!("`{source}` is no stack of experts");
            };
            out.push(emit(
                checkpoint,
                source,
                format!("blk.{bid}.{gguf}"),
                PartOp::TransposeLast2,
                ValueOp::None,
                Some(vec![experts, outputs, inputs]),
                false,
            )?);
            continue;
        }
        if let Some(expert) = suffix.strip_prefix("mixer.experts.") {
            anyhow::ensure!(
                EXPERT_PROJECTIONS
                    .iter()
                    .any(|(proj, _)| expert.ends_with(&format!(".{proj}.weight"))),
                "can not map tensor `{source}`"
            );
            let held = pending.entry(bid).or_default();
            held.push(source.clone());
            if held.len() < experts * 2 {
                continue;
            }
            let held = pending.remove(&bid).unwrap_or_default();
            for (proj, gguf) in EXPERT_PROJECTIONS {
                let parts = (0..experts)
                    .map(|e| {
                        let wanted = format!(".mixer.experts.{e}.{proj}.weight");
                        held.iter()
                            .find(|n| n.ends_with(&wanted))
                            .cloned()
                            .with_context(|| format!("block {bid} has no expert {e} {proj}"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let one = checkpoint.shape(&parts[0])?.to_vec();
                let mut shape = vec![experts];
                shape.extend(one);
                out.push(Emitted {
                    name: format!("blk.{bid}.{gguf}.weight"),
                    parts: parts.into_iter().map(Part::plain).collect(),
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape,
                    role_f32: false,
                });
            }
            continue;
        }
        let gguf = BLOCK_TENSORS
            .iter()
            .find(|(from, _)| *from == suffix)
            .map(|(_, to)| *to)
            .with_context(|| format!("can not map tensor `{source}`"))?;
        let name = format!("blk.{bid}.{gguf}");
        let numel = checkpoint.shape(source)?.iter().product::<usize>();
        let (part_op, op, shape) = match suffix.as_str() {
            "mixer.conv1d.weight" => {
                let squeezed = checkpoint
                    .shape(source)?
                    .iter()
                    .copied()
                    .filter(|d| *d != 1)
                    .collect::<Vec<_>>();
                (PartOp::None, ValueOp::None, Some(squeezed))
            }
            "mixer.A_log" => (PartOp::None, ValueOp::NegExp, Some(vec![numel, 1])),
            "mixer.D" => (PartOp::None, ValueOp::None, Some(vec![numel, 1])),
            "mixer.norm.weight" => (
                PartOp::None,
                ValueOp::None,
                Some(vec![groups, numel / groups]),
            ),
            // GraniteHybridModel sends attention blocks through LlamaModel, which permutes Q and K for rotary
            // embedding; NoPE attention scores the same either way, as both get it
            "mixer.q_proj.weight" if layout.attention(bid) => {
                (PartOp::RotaryPermute { heads }, ValueOp::None, None)
            }
            "mixer.k_proj.weight" if layout.attention(bid) => (
                PartOp::RotaryPermute { heads: kv_heads },
                ValueOp::None,
                None,
            ),
            _ => (PartOp::None, ValueOp::None, None),
        };
        let role = gguf.split('.').next().unwrap_or_default();
        let role_f32 =
            F32_ROLES.contains(&role) && gguf.ends_with(".weight") && source_bid == Some(bid);
        out.push(emit(
            checkpoint, source, name, part_op, op, shape, role_f32,
        )?);
    }
    if let Some((bid, held)) = pending.into_iter().next() {
        anyhow::bail!(
            "block {bid} holds {} expert tensors of {}",
            held.len(),
            experts * 2
        );
    }
    Ok(out)
}

fn emit(
    checkpoint: &Checkpoint,
    source: &str,
    name: String,
    part_op: PartOp,
    op: ValueOp,
    shape: Option<Vec<usize>>,
    role_f32: bool,
) -> Result<Emitted> {
    let shape = match shape {
        Some(shape) => shape,
        None => checkpoint.shape(source)?.to_vec(),
    };
    Ok(Emitted {
        name,
        parts: vec![Part::with_op(source, part_op)],
        concat_axis1: false,
        op,
        shape,
        role_f32,
    })
}
