//! MiniCPM-OCR-Jev's safetensors: a Qwen3.5 vision model whose class head takes the LM head's place. Its config keeps
//! the base model's class and names no head, so the weights tell it.

use std::{
    collections::HashMap,
    convert::Infallible,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use inference_nn::decision::{
    CLASS_HEAD, LabelDecision, LabelFamily, MINICPM_OCR_JEV_CLASSES, MINICPM_OCR_JEV_TEMPLATE,
};
use inference_quant::safetensors::MmapedSafetensors;
use serde_json::Value;

const MODEL_TYPE: &str = "qwen3_5";
const CLASSIFIER_CLASS: &str = "Qwen3_5ForSequenceClassification";
const CLASSIFICATION: &str = "single_label_classification";
const HEAD_SIZE_KEY: &str = "decision_head_size";
const FULL_PRECISION_KEY: &str = "full_precision";

fn is_classifier(config: &Value) -> bool {
    config["model_type"] == MODEL_TYPE
        && (config["problem_type"] == CLASSIFICATION
            || config["architectures"][0] == CLASSIFIER_CLASS)
}

/// The config with the size of the class head among `weights`, when they hold one.
pub(super) fn with_class_head(config: String, weights: &[PathBuf]) -> Result<String> {
    let mut value: Value = serde_json::from_str(&config)?;
    // a UQFF's config has the size its checkpoint gave
    if !is_classifier(&value)
        || !value["text_config"][HEAD_SIZE_KEY].is_null()
        || weights
            .iter()
            .any(|path| path.extension().is_none_or(|ext| ext != "safetensors"))
    {
        return Ok(config);
    }
    let tensors =
        unsafe { MmapedSafetensors::multi_unique(weights).context("looking for a class head")? };
    let Ok(head) = tensors.get(&format!("{CLASS_HEAD}.weight")) else {
        return Ok(config);
    };
    let classes = head.shape().first().copied().unwrap_or_default();
    anyhow::ensure!(
        classes == MINICPM_OCR_JEV_CLASSES,
        "a Qwen3.5 sequence classifier with {classes} classes is not supported, only MiniCPM-OCR-Jev's {MINICPM_OCR_JEV_CLASSES}"
    );
    set_class_head(&mut value);
    Ok(value.to_string())
}

/// Whether the checkpoint in `dir` is a classifier [`with_class_head`] finds a head in.
pub(super) fn is_decision_checkpoint(config: String, dir: &Path) -> bool {
    let has_head = |config: &str| {
        serde_json::from_str::<Value>(config).is_ok_and(|config| {
            is_classifier(&config) && !config["text_config"][HEAD_SIZE_KEY].is_null()
        })
    };
    // the weights are opened for a classifier alone
    if !serde_json::from_str(&config).is_ok_and(|config| is_classifier(&config)) {
        return false;
    }
    let Ok(files) = std::fs::read_dir(dir) else {
        return false;
    };
    let weights = files
        .filter_map(|file| Some(file.ok()?.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
        .collect::<Vec<_>>();
    has_head(&config)
        || (!weights.is_empty()
            && with_class_head(config, &weights).is_ok_and(|config| has_head(&config)))
}

/// Notes the head in the config, and has the vision tower compute in full: the score is all the model answers.
fn set_class_head(config: &mut Value) {
    if let Some(vision) = config["vision_config"].as_object_mut() {
        vision.insert(FULL_PRECISION_KEY.to_string(), true.into());
    }
    let text = match config.get_mut("text_config") {
        Some(text) => text,
        None => config,
    };
    text[HEAD_SIZE_KEY] = MINICPM_OCR_JEV_CLASSES.into();
}

/// The config of a GGUF with the class head, whose original repository's config names none.
pub(super) fn with_head_size(config: &str) -> Result<String> {
    let mut value: Value = serde_json::from_str(config)?;
    set_class_head(&mut value);
    Ok(value.to_string())
}

/// The decision profile of a checkpoint [`with_class_head`] found a head in, as its GGUF carries it.
pub(super) fn class_decision(
    config: &str,
    tokenizer: &tokenizers::Tokenizer,
) -> Result<Option<LabelDecision>> {
    let config: Value = serde_json::from_str(config)?;
    if !is_classifier(&config) || config["text_config"][HEAD_SIZE_KEY].is_null() {
        return Ok(None);
    }
    let mut decision = LabelDecision::new(
        LabelFamily::MiniCpmOcrJev,
        MINICPM_OCR_JEV_TEMPLATE.to_string(),
        HashMap::new(),
        HashMap::new(),
        |_| Ok::<_, Infallible>(Vec::new()),
    )
    .map_err(anyhow::Error::msg)?;
    decision.control_spellings = inference_nn::prompt_text::control_spellings(tokenizer);
    Ok(Some(decision))
}
