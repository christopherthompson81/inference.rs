//! A tiny VoxCPM2 in the published layout with the weights the script drew, against the authors' package: each part alone
//! and whole utterances with the same noise (scripts/voxcpm2_reference.py regenerates the fixture).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use base64::{Engine as _, prelude::BASE64_STANDARD};
use inference::{
    AudioInput, AudioResponseFormat, SpeechGenerationRequest, SpeechLoaderType, SpeechModelBuilder,
};
use inference_models_speech::voxcpm2::{
    CODEC, CONFIG, Part, States, TOKENIZER, VoxCpm2, VoxCpm2Sampling, WEIGHTS, prepared,
};
use inference_models_speech::{SpeechOptions, SpeechReference};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::{DType, Tensor, pickle, safetensors};

use crate::{
    audio_clips::wav,
    lfm2_bidirectional_tiny::devices,
    speech_drawn::{Weight, clip, drawn, noise, samples_off_by},
    speech_report::keeps_its_word,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/voxcpm2_tiny");
// of the largest value
const CPU_TOL: f32 = 1e-3;
const GPU_TOL: f32 = 1e-2;
// a mistake the script tried must move a value by this part of the largest
const VISIBLE: f32 = 4.0 * GPU_TOL;

#[derive(serde::Deserialize)]
struct Clip {
    rate: u32,
    seed: u64,
    text: String,
    segments: Vec<(usize, f32)>,
    latents: Vec<f32>,
    rows: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Drawn {
    states_seed: u64,
    seed: u64,
    guidance: f32,
    patch: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Decoded {
    steps: usize,
    seed: u64,
    stride: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
pub struct Said {
    text: String,
    instructions: Option<String>,
    steps: Option<usize>,
    guidance: Option<f32>,
    #[serde(default)]
    clip: bool,
    #[serde(default)]
    continued: bool,
    seed: u64,
    ids: Vec<u32>,
    patches: usize,
    /// More than `patches` when the reference drew the speech again.
    drawn: usize,
    stops: Vec<f32>,
    /// Every so many of the states and of the samples are kept.
    strides: [usize; 2],
    len: usize,
    states: Vec<f32>,
    latents: Vec<f32>,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Golden {
    config: serde_json::Value,
    weights: Vec<Weight>,
    codec_weights: Vec<Weight>,
    ids: Vec<(String, Vec<u32>)>,
    most: usize,
    clip: Clip,
    drawn: Drawn,
    decoded: Decoded,
    said: Vec<Said>,
    wrong: BTreeMap<String, f32>,
}

fn golden() -> anyhow::Result<Golden> {
    let json = std::fs::read_to_string(Path::new(FIXTURES).join("golden.json"))?;
    Ok(serde_json::from_str(&json)?)
}

fn write(dir: &Path, golden: &Golden) -> anyhow::Result<()> {
    std::fs::write(dir.join(CONFIG), golden.config.to_string())?;
    std::fs::copy(Path::new(FIXTURES).join(TOKENIZER), dir.join(TOKENIZER))?;
    safetensors::save(&drawn(&golden.weights)?, dir.join(WEIGHTS))?;
    let codec = drawn(&golden.codec_weights)?;
    let codec = codec
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect::<Vec<(&str, &Tensor)>>();
    let file = std::fs::File::create(dir.join(CODEC))?;
    pickle::write_pth(file, Some("state_dict"), &codec)?;
    Ok(())
}

fn heard(golden: &Clip) -> SpeechReference {
    SpeechReference {
        pcm: clip(&golden.segments, golden.seed),
        sample_rate: golden.rate,
        text: Some(golden.text.clone()),
    }
}

/// The script's `randn`: the n-th call draws from seed `first + n`, of unit variance.
fn normal(first: u64) -> impl FnMut(&mut [f32]) {
    let mut seed = first;
    move |draws| {
        seed += 1;
        draws.copy_from_slice(&noise(seed - 1, draws.len(), 3f32.sqrt()));
    }
}

fn values(xs: &Tensor) -> anyhow::Result<Vec<f32>> {
    Ok(xs.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
}

/// How the reference is asked to speak.
pub struct Setting<'a> {
    pub clip: &'a SpeechReference,
    pub most: Option<usize>,
    /// The patches compared, each after the package's own ones.
    pub patches: usize,
    /// Whether it also speaks on its own: an error fed back can cross a rounding edge, which changes the rest.
    pub alone: bool,
    pub tol: f32,
}

/// What of `said` differs from the package by more than the tolerance.
pub fn failures(model: &VoxCpm2, said: &Said, setting: &Setting) -> anyhow::Result<Vec<String>> {
    let what = format!("{:?} {:.20} {}", model.device(), said.text, said.continued);
    let default = VoxCpm2Sampling::default();
    let sampling = VoxCpm2Sampling {
        steps: said.steps.unwrap_or(default.steps),
        guidance_scale: said.guidance.unwrap_or(default.guidance_scale),
        max_patches: setting.most.unwrap_or(default.max_patches),
        ..default
    };
    let mut reference = setting.clip.clone();
    if !said.continued {
        reference.text = None;
    }
    let options = SpeechOptions {
        instructions: said.instructions.clone(),
        reference: said.clip.then(|| Arc::new(reference)),
        ..Default::default()
    };
    let text = prepared(&said.text, said.instructions.as_deref())?;
    assert_eq!(model.reader().ids(&text)?, said.ids, "{what}");

    let mut failures = Vec::new();
    let mut check = |part: &str, off: f32| {
        eprintln!("{what}: {part} off by {off}");
        if off > setting.tol {
            failures.push(format!("{what}: {part} off by {off}"));
        }
    };
    let [of_states, of_samples] = said.strides;
    let parts = model.prompt(&text, options.reference.as_deref())?;
    let mut caches = model.caches();
    let mut states = model.read(&parts, &mut caches)?;
    let both = values(&Tensor::cat(&[&states.base, &states.residual], 1)?)?;
    check("states", samples_off_by(&both, of_states, &said.states)?);

    let config = model.config();
    let (patch, latent) = (config.patch_size, config.feat_dim);
    let device = model.device();
    let golden = Tensor::from_slice(&said.latents, (1, said.patches, patch, latent), device)?;
    let mut previous = match parts.last() {
        Some(Part::Speech(heard)) => heard.narrow(1, heard.dim(1)? - 1, 1)?.squeeze(1)?,
        _ => golden.narrow(1, 0, 1)?.squeeze(1)?.zeros_like()?,
    };
    let times = model.times(sampling.steps)?;
    let mut noises = normal(said.seed + (said.drawn - said.patches) as u64);
    let (mut patches_off, mut stops_off) = (0f32, 0f32);
    for (i, stop) in said.stops.iter().enumerate().take(setting.patches) {
        let mut draws = vec![0f32; patch * latent];
        noises(&mut draws);
        let draws = Tensor::from_vec(draws, (1, latent, patch), device)?;
        let drawn = values(&model.draw(&states, &previous, &draws, &times, &sampling)?)?;
        let kept = &said.latents[i * drawn.len()..][..drawn.len()];
        patches_off = patches_off.max(samples_off_by(&drawn, 1, kept)?);
        stops_off = stops_off.max((model.stops(&states)? - stop).abs() / stop.abs().max(1.0));
        let kept = golden.narrow(1, i, 1)?;
        previous = kept.squeeze(1)?;
        states = model.read(&[Part::Speech(kept)], &mut caches)?;
    }
    check("patches", patches_off);
    check("stops", stops_off);
    if !setting.alone {
        return Ok(failures);
    }

    let (mut noises, mut drawn) = (normal(said.seed), 0);
    let speech = model.speak(&said.text, &options, &sampling, &mut |draws| {
        drawn += 1;
        noises(draws);
    })?;
    assert_eq!((speech.len(), drawn), (said.len, said.drawn), "{what}");
    check(
        "speech",
        samples_off_by(&speech, of_samples, &said.samples)?,
    );
    Ok(failures)
}

fn parts_off(model: &VoxCpm2, golden: &Golden, tol: f32) -> anyhow::Result<Vec<String>> {
    let device = model.device();
    let mut failures = Vec::new();
    let mut check = |part: &str, ours: &[f32], stride: usize, kept: &[f32]| -> anyhow::Result<()> {
        let off = samples_off_by(ours, stride, kept)?;
        eprintln!("{device:?}: {part} off by {off}");
        if off > tol {
            failures.push(format!("{device:?}: {part} off by {off}"));
        }
        Ok(())
    };
    let latents = model.heard(&heard(&golden.clip).pcm, true)?;
    check("clip", &values(&latents)?, 1, &golden.clip.latents)?;
    let rows = values(&model.read_patches(&latents)?)?;
    check("patches as read", &rows, 1, &golden.clip.rows)?;

    let (patches, patch, latent) = (latents.dim(1)?, latents.dim(2)?, latents.dim(3)?);
    let width = model.config().lm_config.hidden_size;
    let given =
        |values: Vec<f32>, shape: (usize, usize, usize)| Tensor::from_vec(values, shape, device);
    let states = given(
        noise(golden.drawn.states_seed, 2 * width, 1.0),
        (1, 2, width),
    )?;
    let states = States {
        base: states.narrow(1, 0, 1)?,
        residual: states.narrow(1, 1, 1)?,
    };
    let sampling = VoxCpm2Sampling {
        guidance_scale: golden.drawn.guidance,
        ..Default::default()
    };
    let mut draws = vec![0f32; patch * latent];
    normal(golden.drawn.seed)(&mut draws);
    let drawn = model.draw(
        &states,
        &latents.narrow(1, patches - 1, 1)?.squeeze(1)?,
        &given(draws, (1, latent, patch))?,
        &model.times(sampling.steps)?,
        &sampling,
    )?;
    check("patch", &values(&drawn)?, 1, &golden.drawn.patch)?;

    let Decoded {
        steps,
        seed,
        stride,
        samples,
    } = &golden.decoded;
    let latents = given(noise(*seed, steps * latent, 1.0), (1, latent, *steps))?;
    check(
        "speech of latents",
        &model.codec().decode(&latents)?,
        *stride,
        samples,
    )?;
    Ok(failures)
}

#[test]
fn each_part_and_the_whole_match_the_package() -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden()?;
    for (mistake, &by) in &golden.wrong {
        anyhow::ensure!(by > VISIBLE, "the fixture hides {mistake}: {by}");
    }
    let dir = tempfile::tempdir()?;
    write(dir.path(), &golden)?;
    let clip = heard(&golden.clip);
    let mut off = Vec::new();
    for device in devices() {
        let model = VoxCpm2::load(dir.path(), DType::F32, &device)?;
        for (text, ids) in &golden.ids {
            assert_eq!(&model.reader().ids(text)?, ids, "{text}");
        }
        let tol = if device.is_cpu() { CPU_TOL } else { GPU_TOL };
        off.extend(parts_off(&model, &golden, tol)?);
        let setting = Setting {
            clip: &clip,
            most: Some(golden.most),
            // f16 attention puts a state across a rounding edge now and then, which moves what follows by 3e-2
            patches: if device.is_cpu() { usize::MAX } else { 1 },
            alone: device.is_cpu(),
            tol,
        };
        for said in &golden.said {
            off.extend(failures(&model, said, &setting)?);
        }
    }
    anyhow::ensure!(off.is_empty(), "{}", off.join("\n"));
    Ok(())
}

fn encoded(clip: &SpeechReference) -> String {
    let clip = AudioInput {
        samples: clip.pcm.clone(),
        sample_rate: clip.sample_rate,
        channels: 1,
    };
    BASE64_STANDARD.encode(wav(&clip))
}

#[tokio::test]
async fn it_is_detected_and_speaks_through_the_engine() -> anyhow::Result<()> {
    let golden = golden()?;
    let dir = tempfile::tempdir()?;
    write(dir.path(), &golden)?;
    let detected = SpeechLoaderType::auto_detect_from_config(&golden.config.to_string());
    assert_eq!(detected, Some(SpeechLoaderType::VoxCpm2));
    let model = SpeechModelBuilder::new(dir.path().to_string_lossy(), SpeechLoaderType::VoxCpm2)
        .with_force_cpu()
        .build()
        .await?;
    let request = || SpeechGenerationRequest {
        seed: Some(1),
        ..SpeechGenerationRequest::new("The tide turns.", AudioResponseFormat::Pcm)
    };
    let plain = model.generate_speech(request()).await?;
    assert_eq!(plain.bytes, model.generate_speech(request()).await?.bytes);
    keeps_its_word(&model, request()).await?;
    let clip = heard(&golden.clip);
    let (audio, text) = (Some(encoded(&clip)), Some(golden.clip.text.clone()));
    let heard = [
        SpeechGenerationRequest {
            instructions: Some("slowly".into()),
            ..request()
        },
        SpeechGenerationRequest {
            reference_audio: audio.clone(),
            ..request()
        },
        SpeechGenerationRequest {
            reference_audio: audio.clone(),
            reference_text: text.clone(),
            ..request()
        },
    ];
    for request in heard {
        assert_ne!(plain.bytes, model.generate_speech(request).await?.bytes);
    }
    for (request, message) in [
        (
            SpeechGenerationRequest {
                language: Some("en".into()),
                ..request()
            },
            "`language`",
        ),
        (
            SpeechGenerationRequest {
                speed: Some(2.0),
                ..request()
            },
            "`speed`",
        ),
        (
            SpeechGenerationRequest {
                instructions: Some("slowly".into()),
                reference_audio: audio,
                reference_text: text,
                ..request()
            },
            "takes no `instructions`",
        ),
    ] {
        let refused = model.generate_speech(request).await;
        let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
        assert!(refused.contains(message), "{refused}");
    }
    Ok(())
}
