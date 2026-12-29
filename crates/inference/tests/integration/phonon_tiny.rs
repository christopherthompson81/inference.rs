//! A tiny Phonon checkpoint in the published layout with the weights the script drew, against Transformers: the text as its
//! tokenizer cleans it up, and utterances with the same noise (scripts/phonon_reference.py regenerates the fixture).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use inference::{
    AudioResponseFormat, SpeechGenerationRequest, SpeechLoaderType, SpeechModelBuilder,
    SpeechOptionUse,
};
use inference_models_speech::pocket_tts::{
    PHONON_CONFIG, PHONON_TOKENIZER, PHONON_VOICE_FILE, PHONON_VOICE_LIST, PHONON_VOICES_DIR,
    PocketTts, PocketTtsSampling, WEIGHTS, cleaned, ids,
};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::{Device, safetensors};

use crate::{
    lfm2_bidirectional_tiny::devices,
    pocket_tts_tiny::{KEPT_LATENTS, signed},
    speech_drawn::{Weight, drawn, samples_off_by},
    speech_report::keeps_its_word,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/phonon_tiny");
// of the largest value
const CPU_TOL: f32 = 1e-3;
// a GPU keeps its K/V in f16, which moves the CPU by up to 7e-2 on the same text
const GPU_TOL: f32 = 1.2e-2;
// a GPU's attention rounds to f16, which feeding each frame back multiplies: it is held to the first 4 frames of 8 values
const OPENING: usize = 4 * 8;
// a mistake the script tried must move a value by this part of the largest
const VISIBLE: f32 = 4.0 * GPU_TOL;

#[derive(serde::Deserialize)]
pub struct Said {
    text: String,
    ids: Vec<u32>,
    seed: u64,
    frames: usize,
    stride: usize,
    latents: Vec<f32>,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Golden {
    config: serde_json::Value,
    weights: Vec<Weight>,
    voice: Vec<Weight>,
    said: Vec<Said>,
    cleaned: Vec<(String, String)>,
    wrong: BTreeMap<String, f32>,
}

fn golden() -> anyhow::Result<Golden> {
    let json = std::fs::read_to_string(Path::new(FIXTURES).join("golden.json"))?;
    Ok(serde_json::from_str(&json)?)
}

// the checkpoint under `dir`, with its own voice and a listed one
fn written(dir: &Path, golden: &Golden) -> anyhow::Result<Vec<PathBuf>> {
    std::fs::write(dir.join(PHONON_CONFIG), golden.config.to_string())?;
    std::fs::copy(
        Path::new(FIXTURES).join(PHONON_TOKENIZER),
        dir.join(PHONON_TOKENIZER),
    )?;
    safetensors::save(&drawn(&golden.weights)?, dir.join(WEIGHTS))?;
    let own = dir.join(PHONON_VOICE_FILE);
    safetensors::save(&drawn(&golden.voice)?, &own)?;
    let listed = format!("{PHONON_VOICES_DIR}/Ab-1.safetensors");
    std::fs::create_dir_all(dir.join(PHONON_VOICES_DIR))?;
    std::fs::copy(&own, dir.join(&listed))?;
    let line = serde_json::json!({
        "filename": listed, "name": "The Snow Queen", "voice_id": "Ab-1", "language": "en",
    });
    std::fs::write(dir.join(PHONON_VOICE_LIST), format!("{line}\n"))?;
    Ok(vec![own, dir.join(listed)])
}

/// What of `said` is off by more than its tolerance on `device`.
pub fn failures(
    model: &PocketTts,
    said: &Said,
    device: &Device,
    cpu_tol: f32,
    gpu_tol: f32,
) -> anyhow::Result<Vec<String>> {
    let text = format!("{device:?} {:.20}", said.text);
    assert_eq!(ids(model.tokenizer(), &said.text)?, said.ids, "{text}");
    let chunks = model.chunks(&said.text)?;
    let [(chunk, after)] = chunks.as_slice() else {
        anyhow::bail!("{text} is {} chunks", chunks.len())
    };
    let mut cache = model.voice(None)?;
    let sampling = PocketTtsSampling::default();
    let latents = model.latents(chunk, *after, &mut cache, &sampling, &mut signed(said.seed))?;
    let frames = latents.dim(0)?;
    let ours = latents.flatten_all()?.to_vec1::<f32>()?;
    let mut failures = Vec::new();
    let mut check = |what: &str, off: f32, tol: f32| {
        eprintln!("{text}: {what} off by {off}");
        if off > tol {
            failures.push(format!("{text}: {what} off by {off}"));
        }
    };
    if !device.is_cpu() {
        let opening = &ours[..OPENING.min(ours.len())];
        let kept = &said.latents[..opening.len().div_ceil(KEPT_LATENTS)];
        check(
            "opening",
            samples_off_by(opening, KEPT_LATENTS, kept)?,
            gpu_tol,
        );
        return Ok(failures);
    }
    assert_eq!(frames, said.frames, "{text}");
    check(
        "latents",
        samples_off_by(&ours, KEPT_LATENTS, &said.latents)?,
        cpu_tol,
    );
    let samples = model.samples(&latents)?;
    check(
        "speech",
        samples_off_by(&samples, said.stride, &said.samples)?,
        cpu_tol,
    );
    Ok(failures)
}

#[test]
fn it_reads_and_speaks_as_the_reference() -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden()?;
    for (mistake, by) in &golden.wrong {
        anyhow::ensure!(*by > VISIBLE, "the fixture hides {mistake}: {by}");
    }
    let root = tempfile::tempdir()?;
    let voices = written(root.path(), &golden)?;
    let mut off = Vec::new();
    for device in devices() {
        let model = PocketTts::load(root.path(), &voices, &device)?;
        for (text, expected) in &golden.cleaned {
            assert_eq!(&cleaned(model.tokenizer(), text)?.0, expected, "{text}");
        }
        for said in &golden.said {
            off.extend(failures(&model, said, &device, CPU_TOL, GPU_TOL)?);
        }
    }
    anyhow::ensure!(off.is_empty(), "{}", off.join("\n"));
    Ok(())
}

#[tokio::test]
async fn it_is_detected_and_speaks_through_the_engine() -> anyhow::Result<()> {
    let golden = golden()?;
    let root = tempfile::tempdir()?;
    written(root.path(), &golden)?;
    let config = golden.config.to_string();
    let detected = SpeechLoaderType::auto_detect_from_config(&config);
    assert_eq!(detected, Some(SpeechLoaderType::PocketTts));
    let model = SpeechModelBuilder::new(root.path().to_string_lossy(), SpeechLoaderType::PocketTts)
        .with_force_cpu()
        .build()
        .await?;
    let request = |voice: Option<&str>, language: Option<&str>| SpeechGenerationRequest {
        voice: voice.map(str::to_string),
        language: language.map(str::to_string),
        seed: Some(1),
        ..SpeechGenerationRequest::new("The tide turns.", AudioResponseFormat::Pcm)
    };
    let said = model.generate_speech(request(None, Some("en"))).await?;
    assert!(!said.bytes.is_empty());
    for voice in ["the snow queen", "Ab-1"] {
        let again = model.generate_speech(request(Some(voice), None)).await?;
        assert_eq!(said.bytes, again.bytes, "{voice}");
    }
    let takes = keeps_its_word(&model, request(None, None)).await?;
    assert_eq!(takes.reference_audio, SpeechOptionUse::Unused);
    for (request, message) in [
        (request(Some("nobody"), None), "unknown Phonon voice"),
        (request(None, Some("fr")), "speaks en, not `fr`"),
    ] {
        let refused = model.generate_speech(request).await;
        let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
        assert!(refused.contains(message), "{refused}");
    }
    Ok(())
}
