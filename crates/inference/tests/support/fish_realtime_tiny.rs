//! Builds a tiny random-weight Fish Audio Realtime checkpoint at test time.
#![allow(dead_code)]

use inference_models_qwen::fish_realtime::{FishRealtimeConfig, FishRealtimeModel};
use inference_nn::paged_attention::AttentionImplementation;

#[path = "recording.rs"]
mod recording;

pub const TINY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../inference/tests/fixtures/fish_realtime_tiny"
);
// the name that tells an mlx export of the text model apart
const MLX_PROBE: &str = "language_model.model.embed_tokens.weight";
const FILES: [&str; 4] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
];

/// The committed tiny config and tokenizer, and random weights.
pub fn tiny_checkpoint() -> anyhow::Result<tempfile::TempDir> {
    let config = std::fs::read_to_string(format!("{TINY}/config.json"))?;
    let cfg = FishRealtimeConfig::parse(&config)?;
    let files = FILES.map(|name| std::path::Path::new(TINY).join(name));
    let files = files.iter().map(|path| path.as_path()).collect::<Vec<_>>();
    let text = &cfg.text_config;
    // the layout of the stacked experts is read from their shapes before any tensor
    let shapes = (0..text.num_hidden_layers)
        .flat_map(|layer| {
            let experts = format!("model.language_model.layers.{layer}.mlp.experts");
            let (count, inner, hidden) = (
                text.num_experts,
                text.moe_intermediate_size,
                text.hidden_size,
            );
            [
                (
                    format!("{experts}.gate_up_proj"),
                    vec![count, 2 * inner, hidden],
                ),
                (format!("{experts}.down_proj"), vec![count, hidden, inner]),
            ]
        })
        .collect();
    recording::record_checkpoint_seeded_with_shapes(
        &files,
        text.num_hidden_layers,
        &[MLX_PROBE],
        shapes,
        |vb, metadata| {
            FishRealtimeModel::new(&cfg, vb, metadata, AttentionImplementation::Eager).map(|_| ())
        },
    )
}
