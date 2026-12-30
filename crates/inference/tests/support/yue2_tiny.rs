//! The tiny YuE2 of `scripts/yue2_reference.py`, written as it is published.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use inference_models_speech::yue2::{CONFIG, TOKENIZER, VAE_DIR, WEIGHTS};
use inference_tensor::{Device, Tensor, safetensors};

use crate::speech_drawn::{Weight, drawn};

// from any crate beside this one
pub const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../inference/tests/fixtures/yue2_tiny"
);

#[derive(serde::Deserialize)]
pub struct Checkpoint {
    pub config: serde_json::Value,
    vae_config: serde_json::Value,
    weights: Vec<Weight>,
    vae_weights: Vec<Weight>,
    /// Rows of the head, each that of another token times a factor.
    louder: Vec<(usize, usize, f64)>,
}

impl Checkpoint {
    pub fn read() -> anyhow::Result<Self> {
        let json = std::fs::read_to_string(Path::new(FIXTURES).join("golden.json"))?;
        Ok(serde_json::from_str(&json)?)
    }

    /// The model's directory and its audio decoder's, in `dir`.
    pub fn write_parts(&self, dir: &Path) -> anyhow::Result<[PathBuf; 2]> {
        let dirs = [dir.join("model"), dir.join("vae")];
        let mut weights = drawn(&self.weights)?;
        let mut head = weights["lm_head.weight"].to_vec2::<f32>()?;
        for &(to, from, by) in &self.louder {
            head[to] = head[from]
                .iter()
                .map(|x| (f64::from(*x) * by) as f32)
                .collect();
        }
        let (rows, width) = (head.len(), head[0].len());
        let head = Tensor::from_vec(head.concat(), (rows, width), &Device::Cpu)?;
        weights.insert("lm_head.weight".to_string(), head);
        let parts = [
            (&self.config, weights),
            (&self.vae_config, drawn(&self.vae_weights)?),
        ];
        for (dir, (config, weights)) in dirs.iter().zip(parts) {
            std::fs::create_dir(dir)?;
            std::fs::write(dir.join(CONFIG), config.to_string())?;
            safetensors::save(&weights, dir.join(WEIGHTS))?;
        }
        std::fs::copy(Path::new(FIXTURES).join(TOKENIZER), dirs[0].join(TOKENIZER))?;
        Ok(dirs)
    }

    /// In one directory, as a release beside its audio decoder.
    pub fn write(&self, dir: &Path) -> anyhow::Result<String> {
        let [model, vae] = self.write_parts(dir)?;
        std::fs::rename(vae, model.join(VAE_DIR))?;
        Ok(model.to_string_lossy().into_owned())
    }
}
