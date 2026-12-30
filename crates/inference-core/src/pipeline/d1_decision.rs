//! LiquidAI's d1 in safetensors: an LFM3-VL or LFM3-Omni whose config names one class for either, with the calibration of
//! its answers beside it.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use inference_nn::decision::{D1_LFM3_TEMPLATE, LabelDecision, LabelFamily, QuestionKind};
use serde_json::{Value, json};

const CLASS: &str = "D1Model";
/// What a repository or a UQFF of the model holds beside its config.
pub(super) const CALIBRATION: &str = "calibration.json";
/// The base class each `model_type` stands for.
const BASES: [(&str, &str); 2] = [
    ("lfm3_vl", "Lfm3VlForConditionalGeneration"),
    ("lfm3_omni", "Lfm3OmniForConditionalGeneration"),
];
// left in a config translated to its base class, so it still names a d1
const CODES_KEY: &str = "d1_codes";
const INPUT_PIXELS_KEY: &str = "d1_vision_max_pixels";
const KINDS: [QuestionKind; 3] = [
    QuestionKind::Noul,
    QuestionKind::Choice,
    QuestionKind::Score,
];

#[derive(inference_json::FromJson)]
struct Calibration {
    default: f64,
    #[serde(default)]
    temperatures: HashMap<String, Value>,
    #[serde(default)]
    tables: HashMap<String, Vec<(f64, f64)>>,
}

impl Calibration {
    fn read(path: &Path) -> Result<Self> {
        let calibration = std::fs::read_to_string(path)
            .with_context(|| format!("d1 needs its `{CALIBRATION}` at `{}`", path.display()))?;
        let calibration: Self = serde_json::from_str(&calibration)
            .with_context(|| format!("cannot read `{}`", path.display()))?;
        ensure!(
            calibration.default > 0.0,
            "`{CALIBRATION}`: the temperature must be positive"
        );
        ensure!(
            calibration.temperatures.is_empty(),
            "`{CALIBRATION}`: a temperature per kind of question is not supported"
        );
        for (name, knots) in &calibration.tables {
            ensure!(
                knots.is_sorted_by(|a, b| a.0 < b.0 && a.1 <= b.1),
                "`{CALIBRATION}`: the values of `{name}` must increase"
            );
        }
        Ok(calibration)
    }
}

fn is_d1(config: &Value) -> bool {
    config["architectures"][0] == CLASS || !config[CODES_KEY].is_null()
}

/// The class `config` stands for if it is a d1 that can be served, an error for any other d1, `None` for other models.
fn base_class(config: &Value) -> Result<Option<&'static str>> {
    if !is_d1(config) {
        return Ok(None);
    }
    let model_type = config["model_type"].as_str().unwrap_or_default();
    let Some((_, base)) = BASES.iter().find(|(name, _)| *name == model_type) else {
        bail!(
            "a d1 decision model over `{model_type}` does not load from safetensors, only one over {}; load its GGUF",
            BASES.map(|(name, _)| format!("`{name}`")).join(" or ")
        );
    };
    // what llama.cpp's converter requires too; the last two may go unsaid
    for (key, served, required) in [
        (CODES_KEY, json!(2), true),
        ("d1_attention", json!("set"), true),
        ("d1_numbers", json!(true), true),
        ("d1_set_size", json!(16), true),
        ("d1_box_edges", json!("median"), false),
        ("d1_prompt", json!(1), false),
    ] {
        let found = config.get(key);
        ensure!(
            found.map_or(!required, |found| *found == served),
            "unsupported d1 checkpoint: `{key}` is {}, not {served}",
            found.unwrap_or(&Value::Null)
        );
    }
    Ok(Some(base))
}

/// Fails for a d1 checkpoint whose settings are not served.
pub(super) fn check(config: &str) -> Result<()> {
    base_class(&serde_json::from_str(config)?).map(|_| ())
}

pub(super) fn is_decision_config(config: &str) -> bool {
    serde_json::from_str(config)
        .is_ok_and(|config| base_class(&config).is_ok_and(|base| base.is_some()))
}

/// A d1's config as its base model's, reading prompts both ways and bounding its pictures.
pub(super) fn checkpoint_config(config: String) -> Result<String> {
    let mut value: Value = serde_json::from_str(&config)?;
    let Some(base) = base_class(&value)? else {
        return Ok(config);
    };
    value["architectures"] = json!([base]);
    if let Some(pixels) = value.get(INPUT_PIXELS_KEY).cloned() {
        value["input_max_pixels"] = pixels;
    }
    super::gguf::bidirectional_config(&value.to_string())
}

/// The decision profile of the d1 at `config_path`, as its GGUF carries it; `None` for any other model.
#[allow(clippy::cast_possible_truncation)]
pub(super) fn profile(
    config: &str,
    config_path: &Path,
    tokenizer: &tokenizers::Tokenizer,
) -> Result<Option<LabelDecision>> {
    if !is_d1(&serde_json::from_str(config)?) {
        return Ok(None);
    }
    let calibration = Calibration::read(&config_path.with_file_name(CALIBRATION))?;
    // a GGUF holds the values as f32
    let temperature = calibration.default as f32;
    let rounded = |value: f64| f64::from(value as f32);
    let mut decision = LabelDecision::new(
        LabelFamily::Lfm3D1,
        D1_LFM3_TEMPLATE.to_string(),
        KINDS
            .map(|kind| (kind.name().to_string(), temperature))
            .into(),
        HashMap::new(),
        |text| {
            tokenizer
                .encode_fast(text, false)
                .map(|encoding| encoding.get_ids().to_vec())
        },
    )
    .map_err(anyhow::Error::msg)?;
    decision.calibration = calibration
        .tables
        .into_iter()
        .map(|(name, knots)| {
            let knots = knots
                .into_iter()
                .map(|(raw, calibrated)| (rounded(raw), rounded(calibrated)));
            (name, knots.collect())
        })
        .collect();
    super::gguf::read_label_tokens(&mut decision, tokenizer);
    Ok(Some(decision))
}

/// The file a UQFF of the d1 at `config_path` takes along, as `(path, name)`.
pub(super) fn sidecar(config_path: &Path) -> (PathBuf, PathBuf) {
    (config_path.with_file_name(CALIBRATION), CALIBRATION.into())
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::*;

    fn config() -> Value {
        json!({
            "architectures": [CLASS], "model_type": "lfm3_vl", "text_config": {"model_type": "lfm3"},
            "d1_codes": 2, "d1_attention": "set", "d1_numbers": true, "d1_set_size": 16,
            "d1_vision_max_pixels": 1_638_400,
        })
    }

    // the digest of `tokenizer.chat_template.systemone` in LiquidAI's d1-2B GGUFs
    #[test]
    fn the_template_is_the_one_its_ggufs_carry() {
        assert_eq!(
            format!("{:x}", Sha256::digest(D1_LFM3_TEMPLATE)),
            "ee5fc62461a9bbbcb8389c57f4cd2cd694ccb0dec19521576bd1419049490d8b"
        );
    }

    #[test]
    fn a_config_reads_as_its_base_models() -> Result<()> {
        for (model_type, base) in BASES {
            let mut config = config();
            config["model_type"] = json!(model_type);
            let read = checkpoint_config(config.to_string())?;
            // a UQFF keeps the translated config
            assert_eq!(checkpoint_config(read.clone())?, read);
            assert!(is_decision_config(&read));
            let read: Value = serde_json::from_str(&read)?;
            assert_eq!(read["architectures"], json!([base]));
            assert_eq!(read["text_config"]["is_causal"], json!(false));
            assert_eq!(read["input_max_pixels"], json!(1_638_400));
        }
        let plain = r#"{"architectures":["Lfm3VlForConditionalGeneration"]}"#.to_string();
        assert_eq!(checkpoint_config(plain.clone())?, plain);
        assert!(!is_decision_config(&plain));
        Ok(())
    }

    #[test]
    fn a_checkpoint_served_otherwise_is_refused() {
        for (key, value) in [
            ("model_type", json!("lfm2_vl")),
            ("d1_codes", json!(1)),
            ("d1_attention", Value::Null),
            ("d1_numbers", json!(false)),
            ("d1_set_size", json!(8)),
            ("d1_box_edges", json!("mean")),
            ("d1_prompt", json!(2)),
        ] {
            let mut config = config();
            config[key] = value;
            let error = check(&config.to_string()).unwrap_err().to_string();
            let named = if key == "model_type" { "lfm2_vl" } else { key };
            assert!(error.contains(named), "{error}");
            assert!(!is_decision_config(&config.to_string()));
        }
    }

    #[test]
    fn a_calibration_served_otherwise_is_refused() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(CALIBRATION);
        let error = |calibration: Value| {
            std::fs::write(&path, calibration.to_string()).unwrap();
            Calibration::read(&path)
                .err()
                .map(|error| error.to_string())
        };
        assert!(Calibration::read(&path).is_err(), "none is there");
        let rising = json!({"box": [[0.0, 0.1], [0.5, 0.1], [1.0, 0.9]]});
        assert_eq!(
            error(json!({"default": 1.5, "temperatures": {}, "tables": rising})),
            None
        );
        assert!(error(json!({"default": 0.0})).is_some());
        assert!(error(json!({"default": 1.0, "temperatures": {"choice:2": 1.0}})).is_some());
        for knots in [[[0.5, 0.1], [0.5, 0.2]], [[0.0, 0.3], [1.0, 0.2]]] {
            assert!(error(json!({"default": 1.0, "tables": {"box": knots}})).is_some());
        }
        Ok(())
    }
}
