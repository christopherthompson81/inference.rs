//! The committed tiny Cohere Transcribe 2 checkpoint, whose transcripts are transformers' (see
//! scripts/cohere_asr_v2_tiny_reference.py), and the clips it was trained on.
#![allow(dead_code)]

use std::f64::consts::PI;
use std::path::PathBuf;

pub const RATE: u32 = 16_000;
const TREMOLO_HZ: f64 = 7.0;
const SHORT_SECONDS: f64 = 2.3;
const SHORT_TONES: &[(f64, f64, f64)] = &[(0.2, 0.9, 300.0), (1.2, 2.0, 900.0)];
const LONG_SECONDS: f64 = 8.6;
const LONG_TONES: &[(f64, f64, f64)] = &[
    (0.3, 1.4, 500.0),
    (1.8, 3.3, 1500.0),
    (3.6, 5.0, 700.0),
    (5.2, 7.0, 2500.0),
    (7.4, 8.3, 400.0),
];

// through the crates directory, so the server crate's tests resolve it too
pub fn fixture() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../inference/tests/fixtures/cohere_asr_v2_tiny"
    ))
}

/// The script's `short` or `long` clip.
pub fn clip_wav(name: &str) -> Vec<u8> {
    let (seconds, tones) = match name {
        "short" => (SHORT_SECONDS, SHORT_TONES),
        _ => (LONG_SECONDS, LONG_TONES),
    };
    let pcm: Vec<f32> = (0..(seconds * f64::from(RATE)).round() as usize)
        .map(|i| {
            let t = i as f64 / f64::from(RATE);
            let tone = tones.iter().find(|(start, end, _)| t >= *start && t < *end);
            tone.map_or(0.0, |(_, _, hz)| {
                let tremolo = 1.0 + 0.5 * (2.0 * PI * TREMOLO_HZ * t).sin();
                (0.4 * (2.0 * PI * hz * t).sin() * tremolo) as f32
            })
        })
        .collect();
    let mut wav = Vec::new();
    inference_models_speech::utils::write_pcm_as_wav(&mut wav, &pcm, RATE, 1).unwrap();
    wav
}

/// The reference's transcripts: `clip`, `language` (null for the model's own guess), `mode`, `text` and `words`.
pub fn transcripts() -> Vec<serde_json::Value> {
    let text = std::fs::read_to_string(fixture().join("goldens.json")).unwrap();
    let goldens: serde_json::Value = serde_json::from_str(&text).unwrap();
    goldens["transcripts"].as_array().unwrap().clone()
}
