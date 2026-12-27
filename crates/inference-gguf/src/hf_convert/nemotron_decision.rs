//! Nemotron 3.5 Decision's settings, in the keys `NemotronForDecision` of llama.cpp's `conversion/mistral3.py` writes.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use inference_nn::decision::{NEMOTRON_DECISION, NEMOTRON_MAX_QUESTIONS};
use serde_json::Value as Json;

use super::metadata::{MetadataWriter, count};
use super::vocab::TOKEN_CONTROL;

pub(super) const CLASS: &str = "NemotronForDecision";
const SETTINGS: &str = "decision.json";
const TEMPLATE: &str = "decision_template.jinja";
const NOUL_LABELS: usize = 2;
const KINDS: [&str; 3] = ["choice", "score", "noul"];

fn read(dir: &Path, name: &str) -> Result<String> {
    std::fs::read_to_string(dir.join(name)).with_context(|| format!("`{CLASS}` needs its `{name}`"))
}

fn strings(value: &Json) -> Vec<String> {
    let items = value.as_array().into_iter().flatten();
    items
        .filter_map(|item| item.as_str().map(String::from))
        .collect()
}

/// Adds the decision profile to the metadata and vocabulary of the Ministral 3 it is on.
pub(super) fn write(
    arch: &str,
    dir: &Path,
    positions: Option<usize>,
    w: &mut MetadataWriter,
) -> Result<()> {
    let key = |name: &str| format!("{arch}.{name}");
    let settings: Json = serde_json::from_str(&read(dir, SETTINGS)?)?;
    let labels = strings(&settings["labels"]["choice"]);
    ensure!(
        strings(&settings["labels"]["score"]) == labels
            && Some(&*strings(&settings["labels"]["noul"])) == labels.get(..NOUL_LABELS)
            && strings(&settings["noul_options"]) == ["false", "true"],
        "`{SETTINGS}`: a GGUF holds one list of labels, with noul options false then true"
    );
    ensure!(
        count(&settings["max_questions"]) == Some(NEMOTRON_MAX_QUESTIONS),
        "`{SETTINGS}`: a GGUF has no place for a question limit other than {NEMOTRON_MAX_QUESTIONS}"
    );
    let most = count(&settings["max_input_tokens"])
        .with_context(|| format!("`{SETTINGS}` has no `max_input_tokens`"))?;
    w.u32(
        key("context_length"),
        positions.map_or(most, |n| n.min(most)),
    )?;
    w.bool(key("attention.causal"), false);
    w.string(key("decision.type"), NEMOTRON_DECISION);
    if let Some(state_end) = count(&settings["state_end_token_id"]) {
        w.u32(key("decision.state_end_token_id"), state_end)?;
    }
    if let Some(mask) = count(&settings["readout_token_id"]) {
        w.u32("tokenizer.ggml.mask_token_id", mask)?;
    }
    w.string_array(key("decision.labels"), &labels);
    for kind in KINDS {
        if let Some(temperature) = settings["temperature"][kind].as_f64() {
            w.f32(key(&format!("decision.temperature.{kind}")), temperature);
        }
    }
    // spellings a request's text may not turn into tokens, which the tokenizer has as ordinary added tokens
    let config: Json = serde_json::from_str(&read(dir, "tokenizer_config.json")?)?;
    let control = strings(&config["chat_control_tokens"]);
    w.edit_vocabulary(|_, token, token_type| {
        if control.contains(token) {
            *token_type = TOKEN_CONTROL;
        }
    });
    w.string("tokenizer.chat_template.systemone", read(dir, TEMPLATE)?);
    w.string_array("tokenizer.chat_templates", &["systemone".to_string()]);
    Ok(())
}
