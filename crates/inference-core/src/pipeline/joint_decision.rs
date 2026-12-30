//! Cloudflare's Clef in safetensors: a Qwen3.5, Qwen4 MoE or Qwen3-Omni checkpoint whose config names its trunk alone,
//! with a joint decision head and the head's sizes in files of their own.

use std::{collections::HashMap, convert::Infallible, path::Path};

use anyhow::{Context, Result, ensure};
use inference_nn::decision::{CLEF_OMNI_TEMPLATE, CLEF_TEMPLATE, LabelDecision, LabelFamily};
use serde_json::{Value, json};

/// The head's sizes, whose file tells a Clef from its trunk's own checkpoints.
pub(super) const HEAD_CONFIG: &str = "joint_head_config.json";
/// The head, which the index of the trunk's shards leaves out.
pub(super) const HEAD_WEIGHTS: &str = "joint_head.safetensors";
const HEAD_KEY: &str = "joint_head";
const TRUNKS: [&str; 3] = [
    "Qwen3_5ForConditionalGeneration",
    "Qwen4MoeForConditionalGeneration",
    "Qwen3OmniMoeForConditionalGeneration",
];
// torch.nn.LayerNorm's default, which the head's norms keep
const HEAD_NORM_EPS: f64 = 1e-5;

/// The text model's part of a config, the root when it has none.
pub(super) fn text_config(config: &mut Value) -> &mut Value {
    let at = ["/thinker_config/text_config", "/text_config"]
        .into_iter()
        .find(|at| config.pointer(at).is_some())
        .unwrap_or_default();
    config.pointer_mut(at).expect("found above, or the root")
}

fn has_head(config: &Value) -> bool {
    config
        .pointer("/thinker_config/text_config")
        .or_else(|| config.get("text_config"))
        .unwrap_or(config)
        .get(HEAD_KEY)
        .is_some_and(|head| !head.is_null())
}

/// The config at `config_path` with the joint head beside it, if there is one.
pub(super) fn checkpoint_config(config: String, config_path: &Path) -> Result<String> {
    let path = config_path.with_file_name(HEAD_CONFIG);
    if !path.is_file() {
        return Ok(config);
    }
    let head: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)
        .with_context(|| format!("cannot read `{}`", path.display()))?;
    let mut value: Value = serde_json::from_str(&config)?;
    let class = value["architectures"][0].as_str().unwrap_or_default();
    ensure!(
        TRUNKS.contains(&class),
        "a joint decision head over `{class}` is not supported, only one over {}",
        TRUNKS.map(|trunk| format!("`{trunk}`")).join(", ")
    );
    let text = text_config(&mut value);
    ensure!(
        head["hidden_size"] == text["hidden_size"],
        "`{HEAD_CONFIG}`: the head reads {} wide hidden states, the model's are {}",
        head["hidden_size"],
        text["hidden_size"]
    );
    text[HEAD_KEY] = json!({
        "width": head["width"],
        "feedforward": head["feedforward"],
        "heads": head["heads"],
        "routing_layers": head["routing_layers"],
        "layers": head["layers"],
        "norm_eps": HEAD_NORM_EPS,
    });
    Ok(value.to_string())
}

/// Whether the config at `config_path`, a checkpoint's or a UQFF's, is a Clef's.
pub(super) fn is_decision_config(config: &str, config_path: &Path) -> bool {
    checkpoint_config(config.to_string(), config_path)
        .is_ok_and(|config| serde_json::from_str(&config).is_ok_and(|config| has_head(&config)))
}

/// The decision profile of a checkpoint [`checkpoint_config`] found a head beside, as its GGUF carries it.
pub(super) fn profile(
    config: &str,
    tokenizer: &tokenizers::Tokenizer,
) -> Result<Option<LabelDecision>> {
    let config: Value = serde_json::from_str(config)?;
    if !has_head(&config) {
        return Ok(None);
    }
    let template = match config.get("thinker_config") {
        Some(_) => CLEF_OMNI_TEMPLATE,
        None => CLEF_TEMPLATE,
    };
    let mut decision = LabelDecision::new(
        LabelFamily::Clef,
        template.to_string(),
        HashMap::new(),
        HashMap::new(),
        |_| Ok::<_, Infallible>(Vec::new()),
    )
    .map_err(anyhow::Error::msg)?;
    super::gguf::read_label_tokens(&mut decision, tokenizer);
    Ok(Some(decision))
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::*;

    const HIDDEN: usize = 8;

    fn written(config: &Value) -> Result<(tempfile::TempDir, std::path::PathBuf)> {
        let dir = tempfile::tempdir()?;
        let head = json!({
            "hidden_size": HIDDEN, "width": 4, "routing_layers": 1, "layers": 2, "heads": 2, "feedforward": 16,
            "dropout": 0.1,
        });
        std::fs::write(dir.path().join(HEAD_CONFIG), head.to_string())?;
        let path = dir.path().join("config.json");
        std::fs::write(&path, config.to_string())?;
        Ok((dir, path))
    }

    // the digests of `tokenizer.chat_template.systemone` as llama.cpp's converter writes it
    #[test]
    fn the_templates_are_the_ones_the_ggufs_carry() {
        for (template, digest) in [
            (
                CLEF_TEMPLATE,
                "083fcf6056ae4489f179e34ea299f180887c611c72d3357f895ffb94214d0480",
            ),
            (
                CLEF_OMNI_TEMPLATE,
                "a430ec5ab99126f23d97d8fc9d546a7f540cd7436b47899fe9b5ad0b9a83ec67",
            ),
        ] {
            assert_eq!(format!("{:x}", Sha256::digest(template)), digest);
        }
    }

    #[test]
    fn a_head_beside_the_config_joins_its_text_model() -> Result<()> {
        let text = json!({"hidden_size": HIDDEN});
        for (config, at) in [
            (
                json!({"architectures": [TRUNKS[0]], "text_config": text}),
                "/text_config",
            ),
            (
                json!({"architectures": [TRUNKS[1]], "text_config": text}),
                "/text_config",
            ),
            (
                json!({"architectures": [TRUNKS[2]], "thinker_config": {"text_config": text}}),
                "/thinker_config/text_config",
            ),
        ] {
            let (_dir, path) = written(&config)?;
            let read = checkpoint_config(config.to_string(), &path)?;
            assert!(is_decision_config(&config.to_string(), &path));
            let value: Value = serde_json::from_str(&read)?;
            let head = &value.pointer(at).unwrap()[HEAD_KEY];
            assert_eq!(head["routing_layers"], 1);
            assert_eq!(head["norm_eps"], HEAD_NORM_EPS);
            // a UQFF keeps the merged config, with no file beside it
            let alone = Path::new("/nonexistent/config.json");
            assert!(is_decision_config(&read, alone));
            assert!(!is_decision_config(&config.to_string(), alone));
        }
        Ok(())
    }

    #[test]
    fn a_head_over_another_model_is_refused() -> Result<()> {
        for (config, named) in [
            (
                json!({"architectures": ["LlamaForCausalLM"], "hidden_size": HIDDEN}),
                "LlamaForCausalLM",
            ),
            (
                json!({"architectures": [TRUNKS[0]], "text_config": {"hidden_size": 2 * HIDDEN}}),
                "8 wide",
            ),
        ] {
            let (_dir, path) = written(&config)?;
            let error = checkpoint_config(config.to_string(), &path).unwrap_err();
            assert!(error.to_string().contains(named), "{error}");
        }
        Ok(())
    }
}
