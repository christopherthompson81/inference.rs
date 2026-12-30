//! Clef's joint decision head and its settings on the GGUF of its trunk, as llama.cpp's `conversion/clef.py` writes them.

use anyhow::{Context, Result, ensure};
use inference_nn::decision::{CLEF, CLEF_OMNI, CLEF_OMNI_TEMPLATE, CLEF_TEMPLATE};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::Value as Json;

use super::metadata::{MetadataWriter, count};
use super::{Checkpoint, Converted, Emitted, Part, PartOp, ValueOp};

pub(crate) const HEAD_CONFIG: &str = "joint_head_config.json";
pub(super) const HEAD_WEIGHTS: &str = "joint_head.safetensors";
/// What the head's tensors are called among the trunk's.
pub(super) const HEAD_PREFIX: &str = "joint_head.";
const MTP_PREFIXES: [&str; 2] = ["mtp.", "model.mtp."];
const MTP_LAYERS: &str = "mtp_num_hidden_layers";
// torch.nn.LayerNorm's default, which the head's norms keep
const NORM_EPS: f64 = 1e-5;
const MAX_LOGIT_SCALE: f32 = 100.0;
const ARCHITECTURE: &str = "general.architecture";
/// Each trunk's GGUF architecture with its Clef's, the decision type and the prompt.
const TRUNKS: [(&str, &str, &str, &str); 3] = [
    ("qwen35", "clef", CLEF, CLEF_TEMPLATE),
    ("qwen4exp", "clef2", CLEF, CLEF_TEMPLATE),
    ("qwen3vlmoe", "clef-omni", CLEF_OMNI, CLEF_OMNI_TEMPLATE),
];
const TYPE_EMBEDDING: &str = "token_types";
const HEAD_MODULES: [(&str, &str); 13] = [
    ("hidden_norm", "decision.hidden_norm"),
    ("memory_projection", "decision.proj_memory"),
    ("question_projection", "decision.proj_question"),
    (
        "option_question_projection",
        "decision.proj_option_question",
    ),
    ("global_projection", "decision.proj_global"),
    ("option_context_projection", "decision.proj_option_context"),
    ("option_lexical_projection", "decision.proj_option_lexical"),
    ("option_summary_norm", "decision.option_summary_norm"),
    ("field_norm", "decision.field_norm"),
    ("option_norm", "decision.option_norm"),
    ("residual_scorer.0", "decision.scorer"),
    ("residual_scorer.3", "decision.scorer_out"),
    ("type_embedding", TYPE_EMBEDDING),
];
const ROUTING_MODULES: [(&str, &str); 6] = [
    ("query_norm", "cross_attn_norm"),
    ("memory_norm", "cross_attn_norm_kv"),
    ("attention.out_proj", "cross_attn_o"),
    ("feedforward_norm", "ffn_norm"),
    ("feedforward.0", "ffn_up"),
    ("feedforward.3", "ffn_down"),
];
const JOINT_MODULES: [(&str, &str); 7] = [
    ("norm1", "attn_norm"),
    ("self_attn.out_proj", "attn_o"),
    ("norm2", "cross_attn_norm"),
    ("multihead_attn.out_proj", "cross_attn_o"),
    ("norm3", "ffn_norm"),
    ("linear1", "ffn_up"),
    ("linear2", "ffn_down"),
];
// torch.nn.MultiheadAttention's one projection of the queries, keys and values
const FUSED_ATTENTION: [(&str, &str); 3] = [
    ("attention", "cross_attn"),
    ("self_attn", "attn"),
    ("multihead_attn", "cross_attn"),
];
// in the order of `decision.scales`
const SCALES: [&str; 3] = ["prior_logit_scale", "joint_logit_scale", "residual_gate"];

/// Leaves the trunk's MTP block out of what converts: the head has no use for it.
pub(super) fn drop_mtp(checkpoint: &mut Checkpoint) {
    let is_mtp = |name: &str| MTP_PREFIXES.iter().any(|prefix| name.starts_with(prefix));
    checkpoint.order.retain(|name| !is_mtp(name));
    checkpoint.tensors.retain(|name, _| !is_mtp(name));
    let text = checkpoint.config.get_mut("text_config");
    if let Some(text) = text.and_then(Json::as_object_mut) {
        text.remove(MTP_LAYERS);
    }
}

fn mapped(modules: &[(&str, &str)], module: &str) -> Option<String> {
    let found = modules.iter().find(|(from, _)| *from == module);
    found.map(|(_, to)| (*to).to_string())
}

fn emitted(name: String, part: Part, shape: Vec<usize>) -> Emitted {
    Emitted {
        role_f32: name.starts_with(TYPE_EMBEDDING),
        name,
        parts: vec![part],
        concat_axis1: false,
        op: ValueOp::None,
        shape,
    }
}

fn head_tensors(checkpoint: &Checkpoint, routing: usize) -> Result<Vec<Emitted>> {
    let mut out = Vec::new();
    for source in &checkpoint.order {
        let Some(name) = source.strip_prefix(HEAD_PREFIX) else {
            continue;
        };
        if SCALES.contains(&name) {
            continue;
        }
        let shape = checkpoint.shape(source)?.to_vec();
        let unknown = || format!("a joint decision head has no `{name}`");
        let (path, kind) = name.rsplit_once('.').with_context(unknown)?;
        // the routing blocks come first
        let block = [("evidence_layers.", 0), ("layers.", routing)]
            .into_iter()
            .find_map(|(prefix, first)| {
                let (at, module) = path.strip_prefix(prefix)?.split_once('.')?;
                Some((first + at.parse::<usize>().ok()?, first == 0, module))
            });
        let Some((at, is_routing, module)) = block else {
            let module = mapped(&HEAD_MODULES, path).with_context(unknown)?;
            out.push(emitted(
                format!("{module}.{kind}"),
                Part::plain(source),
                shape,
            ));
            continue;
        };
        if let Some(kind) = kind.strip_prefix("in_proj_") {
            let module = mapped(&FUSED_ATTENTION, module).with_context(unknown)?;
            let rows = shape[0] / 3;
            for (i, input) in ["q", "k", "v"].into_iter().enumerate() {
                let slice = PartOp::SliceAxis0 {
                    start: i * rows,
                    len: rows,
                };
                let mut shape = shape.clone();
                shape[0] = rows;
                out.push(emitted(
                    format!("dec.blk.{at}.{module}_{input}.{kind}"),
                    Part::with_op(source, slice),
                    shape,
                ));
            }
            continue;
        }
        let modules: &[_] = if is_routing {
            &ROUTING_MODULES
        } else {
            &JOINT_MODULES
        };
        let module = mapped(modules, module).with_context(unknown)?;
        out.push(emitted(
            format!("dec.blk.{at}.{module}.{kind}"),
            Part::plain(source),
            shape,
        ));
    }
    Ok(out)
}

/// The learned scalars as the values used at inference.
fn scales(checkpoint: &Checkpoint) -> Result<Emitted> {
    let mut values = Vec::with_capacity(SCALES.len());
    for (i, name) in SCALES.into_iter().enumerate() {
        let read = checkpoint.read_f32(&format!("{HEAD_PREFIX}{name}"))?;
        let value = f64::from(*read.first().with_context(|| format!("`{name}` is empty"))?);
        #[allow(clippy::cast_possible_truncation)]
        values.push(match i {
            2 => 1.0 / (1.0 + (-value).exp()),
            _ => value.min(f64::from(MAX_LOGIT_SCALE).ln()).exp(),
        } as f32);
    }
    Ok(Emitted {
        name: "decision.scales".to_string(),
        parts: Vec::new(),
        concat_axis1: false,
        shape: vec![values.len()],
        op: ValueOp::Generated(values),
        role_f32: true,
    })
}

/// The converted trunk filed under its Clef's architecture, with the head whose sizes `head` gives.
pub(super) fn with_head(
    trunk: Converted,
    checkpoint: &Checkpoint,
    head: &Json,
) -> Result<Converted> {
    let Converted {
        metadata,
        mut tensors,
    } = trunk;
    let named = metadata.iter().find_map(|(key, value)| match value {
        Value::String(name) if key == ARCHITECTURE => Some(name.clone()),
        _ => None,
    });
    let named = named.context("the converted trunk names no architecture")?;
    let (trunk, arch, kind, template) = TRUNKS
        .into_iter()
        .find(|(trunk, ..)| *trunk == named)
        .with_context(|| format!("a joint decision head over `{named}` does not convert"))?;
    let mut w = MetadataWriter::default();
    for (key, value) in metadata {
        let key = match key.strip_prefix(trunk).filter(|rest| rest.starts_with('.')) {
            Some(rest) => format!("{arch}{rest}"),
            None => key,
        };
        w.set(key, value);
    }
    w.string(ARCHITECTURE, arch);
    let size =
        |name: &str| count(&head[name]).with_context(|| format!("`{HEAD_CONFIG}` has no `{name}`"));
    let routing = size("routing_layers")?;
    let key = |name: &str| format!("{arch}.{name}");
    w.string(key("decision.type"), kind);
    w.u32(key("decision.routing_block_count"), routing)?;
    w.u32(key("decision.block_count"), size("layers")?)?;
    w.u32(key("decision.head_count"), size("heads")?)?;
    w.f32(key("attention.layer_norm_epsilon"), NORM_EPS);
    w.string("tokenizer.chat_template.systemone", template);
    w.string_array("tokenizer.chat_templates", &["systemone".to_string()]);
    let blocks = tensors.len();
    tensors.extend(head_tensors(checkpoint, routing)?);
    ensure!(
        tensors.len() > blocks,
        "`{HEAD_WEIGHTS}` holds no decision head"
    );
    tensors.push(scales(checkpoint)?);
    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}
