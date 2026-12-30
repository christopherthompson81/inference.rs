//! Nemotron 3.5 Decision's safetensors: a Ministral 3 whose `decision.json` and `decision_template.jinja`, beside its
//! config, say how it reads a question.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use inference_nn::decision::{LabelDecision, LabelFamily, NEMOTRON_MAX_QUESTIONS};
use serde_json::{Value, json};

const CLASS: &str = "NemotronForDecision";
const SETTINGS: &str = "decision.json";
const TEMPLATE: &str = "decision_template.jinja";
/// What a repository or a UQFF of the model holds beside its config.
pub(super) const SIDECARS: [&str; 2] = [SETTINGS, TEMPLATE];
const POSITIONS_KEY: &str = "max_position_embeddings";
const OPTION_KINDS: [&str; 2] = ["choice", "score"];
const NOUL_LABELS: usize = 2;

#[derive(inference_json::FromJson)]
struct Settings {
    labels: HashMap<String, Vec<String>>,
    #[serde(default)]
    temperature: HashMap<String, f32>,
    noul_options: Vec<String>,
    max_questions: usize,
    max_input_tokens: usize,
    readout_token_id: u32,
    state_end_token_id: Option<u32>,
}

impl Settings {
    fn read(dir: &Path) -> Result<Self> {
        let path = dir.join(SETTINGS);
        let settings = std::fs::read_to_string(&path)
            .with_context(|| format!("`{CLASS}` needs its `{SETTINGS}` at `{}`", path.display()))?;
        let settings: Self = serde_json::from_str(&settings)?;
        let choices = settings.option_labels()?;
        // what llama.cpp's converter requires too, since a GGUF has one list for the three
        ensure!(
            OPTION_KINDS
                .iter()
                .all(|kind| settings.labels.get(*kind) == Some(choices))
                && settings.labels.get("noul").map(Vec::as_slice) == choices.get(..NOUL_LABELS)
                && settings.noul_options == ["false", "true"],
            "`{SETTINGS}`: the question types must share their labels, with noul options false then true"
        );
        ensure!(
            settings.max_questions == NEMOTRON_MAX_QUESTIONS,
            "`{SETTINGS}`: a limit of {} questions is not supported, only {NEMOTRON_MAX_QUESTIONS}",
            settings.max_questions
        );
        ensure!(
            settings.temperature.values().all(|t| *t > 0.0),
            "`{SETTINGS}`: temperatures must be positive"
        );
        Ok(settings)
    }

    fn option_labels(&self) -> Result<&Vec<String>> {
        self.labels
            .get(OPTION_KINDS[0])
            .with_context(|| format!("`{SETTINGS}` has no labels"))
    }
}

fn is_decision(config: &Value) -> bool {
    config["architectures"][0] == CLASS
}

pub(super) fn is_decision_config(config: &str) -> bool {
    serde_json::from_str(config).is_ok_and(|config| is_decision(&config))
}

fn directory(config_path: &Path) -> Result<&Path> {
    config_path
        .parent()
        .context("a decision config has no directory")
}

/// The config of a [`CLASS`] checkpoint as its own code runs it: bidirectional, over as many tokens as it takes.
pub(super) fn checkpoint_config(config: String, config_path: &Path) -> Result<String> {
    let mut value: Value = serde_json::from_str(&config)?;
    if !is_decision(&value) {
        return Ok(config);
    }
    let most = Settings::read(directory(config_path)?)?.max_input_tokens;
    let positions = value[POSITIONS_KEY].as_u64().unwrap_or(u64::MAX);
    value[POSITIONS_KEY] = json!(positions.min(most as u64));
    value["is_causal"] = json!(false);
    Ok(value.to_string())
}

/// The decision profile beside `config_path`, as the model's GGUF carries it; `None` for any other model.
pub(super) fn profile(
    config: &str,
    config_path: &Path,
    tokenizer: &tokenizers::Tokenizer,
) -> Result<Option<LabelDecision>> {
    if !is_decision(&serde_json::from_str(config)?) {
        return Ok(None);
    }
    let dir = directory(config_path)?;
    let settings = Settings::read(dir)?;
    let template = std::fs::read_to_string(dir.join(TEMPLATE))
        .with_context(|| format!("`{CLASS}` needs its `{TEMPLATE}`"))?;
    let labels = settings.option_labels()?.clone();
    let encode = |text: &str| {
        tokenizer
            .encode_fast(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
    };
    let mut decision = LabelDecision::new(
        LabelFamily::NemotronDecision,
        template,
        settings.temperature,
        HashMap::new(),
        encode,
    )
    .map_err(anyhow::Error::msg)?;
    decision
        .set_labels(labels, encode)
        .map_err(anyhow::Error::msg)?;
    decision.control_spellings = inference_nn::prompt_text::control_spellings(tokenizer);
    decision.marker = Some(settings.readout_token_id);
    decision.state_end = settings.state_end_token_id;
    Ok(Some(decision))
}

/// The files a UQFF of the model takes along, as `(path, name)`; none for any other model.
pub(super) fn sidecars(config: &str, config_path: &Path) -> Result<Vec<(PathBuf, PathBuf)>> {
    if !is_decision(&serde_json::from_str(config)?) {
        return Ok(Vec::new());
    }
    let dir = directory(config_path)?;
    let files = SIDECARS.iter().map(|name| (dir.join(name), name.into()));
    Ok(files.filter(|(path, _)| path.is_file()).collect())
}
