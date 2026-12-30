//! The tiny checkpoint against transformers (scripts/cohere_asr_v2_tiny_reference.py regenerates the fixture): its
//! tensors, its greedy transcripts and its word times, from safetensors and from both GGUF layouts.

use std::f64::consts::PI;

use inference_tensor::safetensors;
use serde_json::Value;

use super::*;
use crate::gguf_layout;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../inference/tests/fixtures/cohere_asr_v2_tiny"
);
const RATE: u32 = 16_000;
const FEATURE_TOLERANCE: f32 = 3e-4;
const TOLERANCE: f32 = 1e-5;
// the CPU's f16 key-value cache and CUDA's f16 attention operands
const HALF_TOLERANCE: f32 = 1e-3;
const TREMOLO_HZ: f64 = 7.;

// the script's `CLIPS`
fn clip(name: &str) -> Vec<f32> {
    let (seconds, tones): (f64, &[(f64, f64, f64)]) = match name {
        "short" => (2.3, &[(0.2, 0.9, 300.), (1.2, 2.0, 900.)]),
        _ => (
            8.6,
            &[
                (0.3, 1.4, 500.),
                (1.8, 3.3, 1500.),
                (3.6, 5.0, 700.),
                (5.2, 7.0, 2500.),
                (7.4, 8.3, 400.),
            ],
        ),
    };
    (0..(seconds * f64::from(RATE)).round() as usize)
        .map(|i| {
            let t = i as f64 / f64::from(RATE);
            tones
                .iter()
                .find(|(start, end, _)| t >= *start && t < *end)
                .map_or(0., |(_, _, hz)| {
                    let tremolo = 1. + 0.5 * (2. * PI * TREMOLO_HZ * t).sin();
                    (0.4 * (2. * PI * hz * t).sin() * tremolo) as f32
                })
        })
        .collect()
}

fn fixture(name: &str) -> PathBuf {
    Path::new(FIXTURE).join(name)
}

fn model(device: &Device, dtype: DType) -> Result<CohereAsrV2> {
    CohereAsrV2::load(&files_in(Path::new(FIXTURE)), device, dtype)
}

fn cases(kind: &str) -> Vec<Value> {
    let text = std::fs::read_to_string(fixture("goldens.json")).unwrap();
    let goldens: Value = serde_json::from_str(&text).unwrap();
    goldens[kind].as_array().unwrap().clone()
}

fn string(value: &Value) -> Option<String> {
    value.as_str().map(str::to_string)
}

// our words carry the punctuation the reference leaves out
fn assert_times(ours: &[TimedText], reference: &Value) {
    let reference = reference.as_array().unwrap();
    assert_eq!(ours.len(), reference.len(), "{ours:?} {reference:?}");
    for (word, reference) in ours.iter().zip(reference) {
        assert!(
            word.text.contains(reference[0].as_str().unwrap().trim()),
            "{word:?} {reference}"
        );
        let times = [&reference[1], &reference[2]].map(|t| t.as_f64().unwrap());
        assert!(
            (word.start - times[0]).abs() < 1e-6 && (word.end - times[1]).abs() < 1e-6,
            "{word:?} {reference}"
        );
    }
}

fn assert_transcribes(model: &CohereAsrV2, only: Option<&str>) -> Result<()> {
    for case in cases("transcripts") {
        let name = case["clip"].as_str().unwrap();
        if only.is_some_and(|only| only != name) {
            continue;
        }
        let options = TranscriptionOptions {
            language: string(&case["language"]),
            transcript_mode: string(&case["mode"]),
            ..Default::default()
        };
        let ours = model.transcribe(&clip(name), RATE, &options)?;
        assert_eq!(Some(ours.text.as_str()), case["text"].as_str());
        if model.times_words() {
            assert_times(&ours.words, &case["words"]);
        } else {
            assert!(ours.words.is_empty());
        }
    }
    Ok(())
}

// against the reference's largest value
fn largest_difference(ours: &Tensor, reference: &Tensor) -> Result<f32> {
    assert_eq!(ours.dims(), reference.dims());
    let ours = ours.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
    let largest = |xs: &Tensor| xs.abs()?.max_all()?.to_scalar::<f32>();
    Ok(largest(&(ours - reference)?)? / largest(reference)?)
}

fn assert_tensors(model: &CohereAsrV2) -> Result<()> {
    let goldens = safetensors::load(fixture("goldens.safetensors"), &Device::Cpu)?;
    let features = goldens["features"].to_device(&model.device)?;
    let chunk = model.encode(&clip("short"))?;
    let difference = largest_difference(&chunk.features.squeeze(0)?, &goldens["features"])?;
    assert!(difference < FEATURE_TOLERANCE, "features: {difference}");

    // the model alone, on the reference's features
    let timing = model.timing.as_ref().unwrap();
    let encoded = model
        .encoder
        .forward(&features.unsqueeze(0)?, timing.heads.layers())?;
    let mut cache = model
        .decoder
        .cache(&model.bridge.forward(&encoded.output)?)?;
    let tokens = goldens["tokens"].to_dtype(DType::U32)?.to_vec1::<u32>()?;
    // the prompt at once, then a token at a time
    let (prompt, rest) = tokens.split_at(model.prompt_start.len() + 2);
    let mut logits = vec![model.decoder.forward(prompt, &mut cache)?];
    for &token in rest {
        logits.push(model.decoder.forward(&[token], &mut cache)?);
    }
    let (ctc, boundaries) = timing
        .heads
        .logits(&encoded.blocks, &features.unsqueeze(0)?)?;
    for (name, ours) in [
        ("encoder", encoded.output.squeeze(0)?),
        ("logits", Tensor::cat(&logits, 0)?),
        ("ctc", ctc),
        ("boundaries", boundaries),
    ] {
        let halves = model.device.is_cuda() || name == "logits";
        let tolerance = if halves { HALF_TOLERANCE } else { TOLERANCE };
        let difference = largest_difference(&ours, &goldens[name])?;
        assert!(difference < tolerance, "{name}: {difference}");
    }
    Ok(())
}

fn assert_aligns(model: &CohereAsrV2) -> Result<()> {
    for case in cases("aligned") {
        let pcm = clip(case["clip"].as_str().unwrap());
        let text = case["text"].as_str().unwrap();
        let words = model.align(&pcm, RATE, text, case["language"].as_str())?;
        assert_times(&words.unwrap(), &case["words"]);
    }
    Ok(())
}

#[test]
fn matches_transformers() -> Result<()> {
    let model = model(&Device::Cpu, DType::F32)?;
    assert_tensors(&model)?;
    assert_transcribes(&model, None)?;
    assert_aligns(&model)
}

#[test]
fn matches_transformers_on_cuda() -> Result<()> {
    let Ok(device) = Device::new_cuda(0) else {
        return Ok(());
    };
    let model = model(&device, DType::F32)?;
    assert_tensors(&model)?;
    assert_transcribes(&model, None)?;
    assert_aligns(&model)
}

#[test]
fn both_gguf_layouts_transcribe_as_the_checkpoint() -> anyhow::Result<()> {
    let load = |file: &str| {
        let path = fixture(file);
        assert!(is_cohere_asr_v2_gguf(&path), "{file}");
        let found = gguf_layout::find(&path)?.expect("a layout it knows");
        CohereAsrV2::load_gguf(&found, &Device::Cpu, DType::F32)
    };
    let single = load("single-file-f16.gguf")?;
    assert_transcribes(&single, None)?;
    assert_aligns(&single)?;

    // llama.cpp's files keep neither the timing heads nor the fixture's short chunks
    let pair = load("llama-cpp-f16.gguf")?;
    assert!(!pair.times_words());
    assert_transcribes(&pair, Some("short"))?;
    assert!(pair.align(&clip("short"), RATE, "bom", None)?.is_none());

    let dir = tempfile::tempdir()?;
    let alone = dir.path().join("llama-cpp-f16.gguf");
    std::fs::copy(fixture("llama-cpp-f16.gguf"), &alone)?;
    let missing = gguf_layout::find(&alone).err().unwrap().to_string();
    assert!(missing.contains("mmproj"), "{missing}");
    assert!(!is_cohere_asr_v2_gguf(&fixture(
        "mmproj-llama-cpp-f16.gguf"
    )));
    Ok(())
}

#[test]
fn a_request_it_cannot_take_says_what_it_takes() -> Result<()> {
    let model = model(&Device::Cpu, DType::F32)?;
    let pcm = clip("short");
    let refused = |options: TranscriptionOptions| {
        let refusal = model.transcribe(&pcm, RATE, &options).err().unwrap();
        refusal.to_string()
    };
    let mode = Some("literal".to_string());
    let options = TranscriptionOptions::default;
    assert!(
        refused(TranscriptionOptions {
            transcript_mode: mode,
            ..options()
        })
        .contains("verbatim, clean")
    );
    let french = TranscriptionOptions {
        language: Some("fr-CA".to_string()),
        ..options()
    };
    assert!(refused(french.clone()).contains("de, en, ja"));
    assert!(
        refused(TranscriptionOptions {
            translate: true,
            ..options()
        })
        .contains("translate")
    );
    // a language identifier's guess outside them leaves the language to the model
    let identified = TranscriptionOptions {
        language_identified: true,
        ..french
    };
    let own = model.transcribe(&pcm, RATE, &options())?;
    assert_eq!(model.transcribe(&pcm, RATE, &identified)?.text, own.text);
    Ok(())
}
