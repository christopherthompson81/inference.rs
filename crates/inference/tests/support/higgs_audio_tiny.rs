//! Builds a tiny random-weight Higgs Audio v3 STT checkpoint at test time.
#![allow(dead_code)]

use inference_models_qwen::higgs_audio::{Config, HiggsAudioModel};
use inference_nn::paged_attention::AttentionImplementation;

#[path = "recording.rs"]
mod recording;

pub const TINY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../inference/tests/fixtures/higgs_audio_tiny"
);
const FILES: [&str; 4] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
];

/// The committed tiny config and tokenizer, and random weights.
pub fn tiny_checkpoint() -> anyhow::Result<tempfile::TempDir> {
    let config = std::fs::read_to_string(format!("{TINY}/config.json"))?;
    let cfg = Config::parse(&config)?;
    let files = FILES.map(|name| std::path::Path::new(TINY).join(name));
    let files = files.iter().map(|path| path.as_path()).collect::<Vec<_>>();
    recording::record_checkpoint_seeded_by_name(
        &files,
        cfg.text_config.num_hidden_layers,
        &[],
        |vb, metadata| {
            HiggsAudioModel::new(&cfg, vb, true, metadata, AttentionImplementation::Eager)
                .map(|_| ())
        },
    )
}
