//! A tiny ZONOS3-Mini and ZAC-1 in the published layout with the weights the script drew, against Hugging Face Transformers:
//! each part alone and whole utterances of the likeliest codes (scripts/zonos3_reference.py regenerates the fixture).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::{Engine as _, prelude::BASE64_STANDARD};
use inference::{
    AudioInput, AudioResponseFormat, SpeechGenerationRequest, SpeechLoaderType, SpeechModelBuilder,
};
use inference_models_speech::SpeechReference;
use inference_models_speech::zonos3::{
    CODEC_DIR, CONFIG, PROCESSOR, Prompt, TOKENIZER, VOICES_DIR, Voice, WEIGHTS, Zonos3,
    Zonos3Sampling,
};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::{DType, Device, Tensor, safetensors};
use rand::SeedableRng;
use rand_isaac::Isaac64Rng;

use crate::{
    audio_clips::wav,
    lfm2_bidirectional_tiny::devices,
    speech_drawn::{Weight, clip, drawn, samples_off_by},
    speech_report::keeps_its_word,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/zonos3_tiny");
// of the largest value
const TOL: f32 = 1e-3;
// a mistake the script tried must move a value by this part of the largest
const VISIBLE: f32 = 40.0 * TOL;
// what others are divided by, which the script keeps from 0
const DIVISORS: [&str; 2] = ["running_var", "alpha"];
const LEAST_DIVISOR: f64 = 0.5;

#[derive(serde::Deserialize)]
struct Configs {
    model: serde_json::Value,
    codec: serde_json::Value,
    processor: serde_json::Value,
}

#[derive(serde::Deserialize)]
struct Clip {
    rate: u32,
    seed: u64,
    segments: Vec<(usize, f32)>,
    #[serde(flatten)]
    heard: Heard,
}

/// What a clip is heard as.
#[derive(serde::Deserialize)]
pub struct Heard {
    /// Every so many of the latents and of the semantic latents are kept.
    strides: [usize; 2],
    embedding: Vec<f32>,
    latents: Vec<f32>,
    semantic: Vec<f32>,
    codes: Vec<Vec<u32>>,
}

#[derive(serde::Deserialize)]
struct Decoded {
    frames: Vec<Vec<u32>>,
    stride: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
pub struct Said {
    text: String,
    voice: Option<String>,
    guidance: Option<f32>,
    #[serde(default)]
    conditions: BTreeMap<String, f32>,
    ids: Vec<u32>,
    rows: Vec<Vec<u32>>,
    /// Every so many of the logits and of the samples are kept.
    strides: [usize; 2],
    logits: Vec<f32>,
    len: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Golden {
    configs: Configs,
    weights: Vec<Weight>,
    codec_weights: Vec<Weight>,
    ids: Vec<(String, Vec<u32>)>,
    most: usize,
    clip: Clip,
    decoded: Decoded,
    said: Vec<Said>,
    wrong: BTreeMap<String, f32>,
}

fn golden() -> anyhow::Result<Golden> {
    let json = std::fs::read_to_string(Path::new(FIXTURES).join("golden.json"))?;
    Ok(serde_json::from_str(&json)?)
}

fn save(weights: &[Weight], path: &Path) -> anyhow::Result<()> {
    let mut tensors = drawn(weights)?;
    for (name, tensor) in &mut tensors {
        if DIVISORS.iter().any(|end| name.ends_with(end)) {
            *tensor = (tensor.abs()? + LEAST_DIVISOR)?;
        }
    }
    Ok(safetensors::save(&tensors, path)?)
}

/// Writes the checkpoint, its codec and a voice, named `Tide`.
fn write(dir: &Path, golden: &Golden) -> anyhow::Result<Vec<PathBuf>> {
    let (codec, voices) = (dir.join(CODEC_DIR), dir.join(VOICES_DIR));
    std::fs::create_dir(&codec)?;
    std::fs::create_dir(&voices)?;
    std::fs::write(dir.join(CONFIG), golden.configs.model.to_string())?;
    std::fs::write(dir.join(PROCESSOR), golden.configs.processor.to_string())?;
    std::fs::copy(Path::new(FIXTURES).join(TOKENIZER), dir.join(TOKENIZER))?;
    save(&golden.weights, &dir.join(WEIGHTS))?;
    std::fs::write(codec.join(CONFIG), golden.configs.codec.to_string())?;
    save(&golden.codec_weights, &codec.join(WEIGHTS))?;
    let (embedding, codes) = (&golden.clip.heard.embedding, &golden.clip.heard.codes);
    let shape = (codes.len(), codes[0].len());
    let codes = Tensor::from_vec(codes.concat(), shape, &Device::Cpu)?;
    let voice = HashMap::from([
        (
            "embedding",
            Tensor::new(embedding.as_slice(), &Device::Cpu)?,
        ),
        ("codes", codes.to_dtype(DType::I32)?),
    ]);
    let path = voices.join("Tide.safetensors");
    safetensors::save(&voice, &path)?;
    Ok(vec![path])
}

fn heard(golden: &Clip) -> Arc<SpeechReference> {
    Arc::new(SpeechReference {
        pcm: clip(&golden.segments, golden.seed),
        sample_rate: golden.rate,
        text: None,
    })
}

fn values(xs: &Tensor) -> anyhow::Result<Vec<f32>> {
    Ok(xs.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
}

struct Checks {
    what: String,
    tol: f32,
    failures: Vec<String>,
}

impl Checks {
    fn check(&mut self, part: &str, off: f32) {
        eprintln!("{}: {part} off by {off}", self.what);
        if off.is_nan() || off > self.tol {
            let failure = format!("{}: {part} off by {off}", self.what);
            self.failures.push(failure);
        }
    }
}

/// What of a clip is heard unlike the reference.
pub fn heard_unlike(
    model: &Zonos3,
    clip: &Arc<SpeechReference>,
    golden: &Heard,
    tol: f32,
) -> anyhow::Result<Vec<String>> {
    let what = format!("{:?} clip", model.device());
    let failures = Vec::new();
    let mut checks = Checks {
        what,
        tol,
        failures,
    };
    let embedding = values(&model.embedded(clip)?)?;
    checks.check(
        "embedding",
        samples_off_by(&embedding, 1, &golden.embedding)?,
    );
    let encoder = model.encoder()?;
    let chunks = encoder.latents(&clip.pcm)?;
    let (latents, semantic) = &chunks[0];
    let [of_latents, of_semantic] = golden.strides;
    let off = samples_off_by(&values(latents)?, of_latents, &golden.latents)?;
    checks.check("latents", off);
    let off = samples_off_by(&values(semantic)?, of_semantic, &golden.semantic)?;
    checks.check("semantic latents", off);

    let codes = encoder.encode(&clip.pcm, &model.codec().quantizer)?;
    assert_eq!(codes, golden.codes, "{}", checks.what);
    Ok(checks.failures)
}

/// What of `said` differs from the reference by more than the tolerance.
pub fn failures(
    model: &Zonos3,
    said: &Said,
    clip: &Heard,
    most: usize,
    tol: f32,
) -> anyhow::Result<Vec<String>> {
    let what = format!("{:?} {:.20} {:?}", model.device(), said.text, said.voice);
    let failures = Vec::new();
    let mut checks = Checks {
        what: what.clone(),
        tol,
        failures,
    };
    let asked = |name: &str| said.conditions.get(name).copied();
    let sampling = Zonos3Sampling {
        temperature: 0.0,
        guidance_scale: said.guidance.unwrap_or(1.0),
        loudness: asked("loudness"),
        fmax: asked("fmax"),
        speaking_rate: asked("speaking_rate"),
        ..Default::default()
    };
    let ids = model.text_ids(&said.text, &sampling)?;
    assert_eq!(ids, said.ids, "{what}");
    let device = model.device();
    let voice = match said.voice.as_deref() {
        Some("codes") => Some(Voice::Codes(clip.codes.clone())),
        Some(_) => {
            let shape = (1, clip.embedding.len());
            let embedding = Tensor::from_slice(&clip.embedding, shape, device)?;
            Some(Voice::Embedding(embedding))
        }
        None => None,
    };
    let prompt = Prompt { voice, ids };

    // a guided frame's logits are kept with the voice, then without it
    let unguided = said.guidance.map(|_| model.unconditional(&prompt));
    let prompts = std::iter::once(prompt.clone())
        .chain(unguided.transpose()?)
        .collect::<Vec<_>>();
    // each after the reference's own frames
    let mut logits = vec![Vec::new(); said.rows.len()];
    for prompt in &prompts {
        let (mut next, mut cache) = model.read(prompt)?;
        for (i, kept) in logits.iter_mut().enumerate() {
            kept.extend(values(&next)?);
            if i + 1 < said.rows.len() {
                next = model.step(&said.rows[i], &mut cache)?;
            }
        }
    }
    let [of_logits, of_samples] = said.strides;
    let logits = logits.concat();
    let off = samples_off_by(&logits, of_logits, &said.logits)?;
    checks.check("logits", off);

    let samples = model.samples(&said.rows)?;
    assert_eq!(samples.len(), said.len, "{what}");
    if !samples.is_empty() {
        checks.check(
            "samples",
            samples_off_by(&samples, of_samples, &said.samples)?,
        );
    }
    let mut rng = Isaac64Rng::seed_from_u64(0);
    let rows = model.spoken(&prompt, most, &sampling, &mut rng)?;
    assert_eq!(rows, said.rows, "{what}");
    Ok(checks.failures)
}

#[test]
fn each_part_and_the_whole_match_transformers() -> anyhow::Result<()> {
    // the default f16 cache rounds by more than TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden()?;
    for (mistake, &by) in &golden.wrong {
        anyhow::ensure!(by > VISIBLE, "the fixture hides {mistake}: {by}");
    }
    let dir = tempfile::tempdir()?;
    let voices = write(dir.path(), &golden)?;
    let clip = heard(&golden.clip);
    let mut off = Vec::new();
    for device in devices() {
        let codec = dir.path().join(CODEC_DIR);
        let model = Zonos3::load(dir.path(), &codec, &voices, DType::F32, &device)?;
        for (text, ids) in &golden.ids {
            let ours = model.text_ids(text, &Zonos3Sampling::default())?;
            assert_eq!(&ours, ids, "{text}");
        }
        off.extend(heard_unlike(&model, &clip, &golden.clip.heard, TOL)?);
        let decoded = model.codec().decode(&golden.decoded.frames)?;
        let speech = samples_off_by(&decoded, golden.decoded.stride, &golden.decoded.samples)?;
        eprintln!("{device:?}: decoded off by {speech}");
        if speech > TOL {
            off.push(format!("{device:?}: decoded off by {speech}"));
        }
        for said in &golden.said {
            off.extend(failures(
                &model,
                said,
                &golden.clip.heard,
                golden.most,
                TOL,
            )?);
        }
    }
    anyhow::ensure!(off.is_empty(), "{}", off.join("\n"));
    Ok(())
}

#[tokio::test]
async fn it_is_detected_and_speaks_through_the_engine() -> anyhow::Result<()> {
    let golden = golden()?;
    let dir = tempfile::tempdir()?;
    write(dir.path(), &golden)?;
    let detected = SpeechLoaderType::auto_detect_from_config(&golden.configs.model.to_string());
    assert_eq!(detected, Some(SpeechLoaderType::Zonos3));
    let model = SpeechModelBuilder::new(dir.path().to_string_lossy(), SpeechLoaderType::Zonos3)
        .with_force_cpu()
        .build()
        .await?;
    let request = || SpeechGenerationRequest {
        seed: Some(5),
        ..SpeechGenerationRequest::new("The tide turns at noon.", AudioResponseFormat::Pcm)
    };
    let plain = model.generate_speech(request()).await?;
    assert!(!plain.bytes.is_empty());
    assert_eq!(plain.bytes, model.generate_speech(request()).await?.bytes);
    let takes = keeps_its_word(&model, request()).await?;
    assert_eq!(takes.voices, ["tide"]);
    let clip = heard(&golden.clip);
    let clip = AudioInput {
        samples: clip.pcm.clone(),
        sample_rate: clip.sample_rate,
        channels: 1,
    };
    let audio = Some(BASE64_STANDARD.encode(wav(&clip)));
    for request in [
        SpeechGenerationRequest {
            voice: Some("tide".into()),
            ..request()
        },
        SpeechGenerationRequest {
            reference_audio: audio,
            ..request()
        },
        SpeechGenerationRequest {
            speed: Some(0.5),
            ..request()
        },
    ] {
        assert_ne!(plain.bytes, model.generate_speech(request).await?.bytes);
    }
    for (request, message) in [
        (
            SpeechGenerationRequest {
                voice: Some("nobody".into()),
                ..request()
            },
            "this checkpoint has tide",
        ),
        (
            SpeechGenerationRequest {
                language: Some("en".into()),
                ..request()
            },
            "`language`",
        ),
        (
            SpeechGenerationRequest {
                speed: Some(3.0),
                ..request()
            },
            "`speed`",
        ),
        (
            SpeechGenerationRequest {
                instructions: Some("slowly".into()),
                ..request()
            },
            "`instructions`",
        ),
    ] {
        let refused = model.generate_speech(request).await;
        let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
        assert!(refused.contains(message), "{refused}");
    }
    Ok(())
}
