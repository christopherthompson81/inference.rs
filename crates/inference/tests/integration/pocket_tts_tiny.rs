//! Tiny Pocket TTS checkpoints in the published layout with the weights the script drew, against Kyutai's package: each part
//! alone and whole utterances with the same noise (scripts/pocket_tts_tiny_reference.py regenerates the fixture).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use inference::{
    AudioResponseFormat, SpeechGenerationRequest, SpeechLoaderType, SpeechModelBuilder,
};
use inference_models_speech::SpeechReference;
use inference_models_speech::pocket_tts::{
    CHUNK_TOKENS, PocketTts, PocketTtsSampling, Release, Splitter, VOICES_DIR, prepare,
};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::{DType, Tensor, safetensors};
use tokenizers::Tokenizer;

use crate::{
    lfm2_bidirectional_tiny::devices,
    speech_drawn::{Weight, clip, drawn, noise, samples_off_by},
    speech_report::keeps_its_word,
};

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/pocket_tts_tiny"
);
const TOKENIZER: &str = "tokenizer.json";
const CLONING: &str = "german";
// of the largest value
const CPU_TOL: f32 = 1e-3;
// one ulp of the cloned clip moves the speech after it by up to 1.5e-3 from the reference
const CPU_CLONED_SPEECH_TOL: f32 = 3e-3;
const CUDA_TOL: f32 = 5e-3;
// CUDA's attention rounds to f16, which feeding each frame back multiplies: it is held to the first 4 frames of 8 values
const OPENING: usize = 4 * 8;
// a mistake the script tried must move a value by this part of the largest
const VISIBLE: f32 = 10.0 * CUDA_TOL;
// the package adds these to the frames its text rules ask for after the end
const MORE_FRAMES: usize = 2;
// every so many of the latents are kept
pub const KEPT_LATENTS: usize = 7;

/// `Draws.signed` of the script: the n-th call draws from seed `first + n`.
pub fn signed(first: u64) -> impl FnMut(&mut [f32]) {
    let mut seed = first;
    move |draws| {
        seed += 1;
        draws.copy_from_slice(&noise(seed - 1, draws.len(), 1.0));
    }
}

#[derive(serde::Deserialize)]
struct Rules {
    prepared: Vec<(String, String, usize)>,
    chunks: Vec<(String, Vec<String>)>,
}

#[derive(serde::Deserialize)]
struct Clip {
    rate: u32,
    seed: u64,
    segments: Vec<(usize, f32)>,
}

#[derive(serde::Deserialize)]
struct Decoded {
    seed: u64,
    frames: usize,
    stride: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Heard {
    frames: usize,
    stride: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Said {
    text: String,
    #[serde(default)]
    clip: bool,
    steps: Option<usize>,
    seed: u64,
    frames: Vec<usize>,
    latents: Vec<Vec<f32>>,
    stride: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Checkpoint {
    weights: Vec<Weight>,
    voice: Vec<Weight>,
    voice_name: String,
    said: Vec<Said>,
    decoded: Decoded,
    clip: Heard,
}

#[derive(serde::Deserialize)]
struct Golden {
    text: BTreeMap<String, Rules>,
    clip: Clip,
    checkpoints: BTreeMap<String, Checkpoint>,
    wrong: BTreeMap<String, f32>,
}

fn golden() -> anyhow::Result<Golden> {
    let json = std::fs::read_to_string(Path::new(FIXTURES).join("golden.json"))?;
    Ok(serde_json::from_str(&json)?)
}

// one language's folder under `root`, and its voice
fn written(root: &Path, name: &str, checkpoint: &Checkpoint) -> anyhow::Result<(PathBuf, PathBuf)> {
    let dir = root.join(name);
    std::fs::create_dir_all(dir.join(VOICES_DIR))?;
    std::fs::copy(Path::new(FIXTURES).join(TOKENIZER), dir.join(TOKENIZER))?;
    safetensors::save(&drawn(&checkpoint.weights)?, dir.join("model.safetensors"))?;
    let voice = dir
        .join(VOICES_DIR)
        .join(format!("{}.safetensors", checkpoint.voice_name));
    safetensors::save(&drawn(&checkpoint.voice)?, &voice)?;
    Ok((dir, voice))
}

#[test]
fn text_is_cut_and_cleaned_by_each_languages_rules() -> anyhow::Result<()> {
    let tokenizer = Path::new(FIXTURES).join(TOKENIZER);
    let tokenizer = Tokenizer::from_file(tokenizer).map_err(anyhow::Error::msg)?;
    for (name, rules) in golden()?.text {
        let release = Release::named(&name);
        for (text, prepared, frames_after) in rules.prepared {
            let ours = prepare(&text, &release)?;
            assert_eq!(
                ours,
                (prepared, frames_after + MORE_FRAMES),
                "{name}: {text}"
            );
        }
        for (text, chunks) in rules.chunks {
            let (prepared, _) = prepare(&text, &release)?;
            let ours = Splitter::new(&tokenizer, CHUNK_TOKENS).split(&prepared)?;
            assert_eq!(ours, chunks, "{name}: {text}");
        }
    }
    Ok(())
}

#[test]
fn each_part_and_the_whole_match_the_published_code() -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden()?;
    for (mistake, by) in &golden.wrong {
        anyhow::ensure!(*by > VISIBLE, "the fixture hides {mistake}: {by}");
    }
    let root = tempfile::tempdir()?;
    let reference = SpeechReference {
        pcm: clip(&golden.clip.segments, golden.clip.seed),
        sample_rate: golden.clip.rate,
        text: None,
    };
    let mut failures = Vec::new();
    for (name, checkpoint) in &golden.checkpoints {
        let (dir, voice) = written(root.path(), name, checkpoint)?;
        for device in devices() {
            let tol = if device.is_cpu() { CPU_TOL } else { CUDA_TOL };
            let mut check =
                |what: String, ours: &[f32], stride: usize, expected: &[f32], tol: f32| {
                    let off = samples_off_by(ours, stride, expected)?;
                    eprintln!("{device:?} {name}: {what} off by {off}");
                    if off > tol {
                        failures.push(format!("{device:?} {name}: {what} off by {off}"));
                    }
                    anyhow::Ok(())
                };
            let model = PocketTts::load(&dir, std::slice::from_ref(&voice), &device)?;

            let decoded = &checkpoint.decoded;
            let latents = noise(decoded.seed, decoded.frames * 8, 1.0);
            let latents = Tensor::from_vec(latents, (decoded.frames, 8), &device)?;
            let samples = model.codec().decode(&latents)?;
            check(
                "decoded".into(),
                &samples,
                decoded.stride,
                &decoded.samples,
                tol,
            )?;

            let heard = &checkpoint.clip;
            let cache = model.clip(&reference)?;
            assert_eq!(cache.0[1].current_seq_len(), heard.frames);
            let mut state = Vec::new();
            for half in [cache.0[1].k()?, cache.0[1].v()?] {
                let half = half.expect("the clip was read");
                state.extend(half.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?);
            }
            check("the clip".into(), &state, heard.stride, &heard.samples, tol)?;

            for said in &checkpoint.said {
                let sampling = PocketTtsSampling {
                    steps: said.steps.unwrap_or(1),
                    ..PocketTtsSampling::default()
                };
                let start = |clipped| match clipped {
                    true => model.clip(&reference),
                    false => model.voice(None),
                };
                let mut noise = signed(said.seed);
                let chunks = model.chunks(&said.text)?;
                assert_eq!(chunks.len(), said.frames.len(), "{}", said.text);
                for (i, (chunk, after)) in chunks.iter().enumerate() {
                    let mut cache = start(said.clip)?;
                    let latents =
                        model.latents(chunk, *after, &mut cache, &sampling, &mut noise)?;
                    assert_eq!(latents.dim(0)?, said.frames[i], "{chunk}");
                    let latents = latents.flatten_all()?.to_vec1::<f32>()?;
                    let what = format!("latents of {chunk:.20}");
                    let compared = if device.is_cpu() {
                        latents.len()
                    } else {
                        OPENING
                    };
                    let kept = &said.latents[i][..compared.div_ceil(KEPT_LATENTS)];
                    check(what, &latents[..compared], KEPT_LATENTS, kept, tol)?;
                }
                if !device.is_cpu() {
                    continue;
                }
                let mut noise = signed(said.seed);
                let samples = model.speak(&said.text, start(said.clip)?, &sampling, &mut noise)?;
                let what = format!("speech of {:.20}", said.text);
                let tol = if said.clip {
                    CPU_CLONED_SPEECH_TOL
                } else {
                    tol
                };
                check(what, &samples, said.stride, &said.samples, tol)?;
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[tokio::test]
async fn it_is_detected_and_speaks_through_the_engine() -> anyhow::Result<()> {
    let golden = golden()?;
    let root = tempfile::tempdir()?;
    let (dir, _) = written(root.path(), CLONING, &golden.checkpoints[CLONING])?;
    let model = SpeechModelBuilder::new(dir.to_string_lossy(), SpeechLoaderType::PocketTts)
        .with_force_cpu()
        .build()
        .await?;
    let request = |voice: Option<&str>| SpeechGenerationRequest {
        voice: voice.map(str::to_string),
        seed: Some(1),
        ..SpeechGenerationRequest::new("The tide turns.", AudioResponseFormat::Pcm)
    };
    let said = model.generate_speech(request(None)).await?;
    assert!(
        said.content_type.contains("rate=24000"),
        "{}",
        said.content_type
    );
    assert!(!said.bytes.is_empty());
    let again = model.generate_speech(request(None)).await?;
    assert_eq!(said.bytes, again.bytes);
    keeps_its_word(&model, request(None)).await?;
    let refused = model.generate_speech(request(Some("nobody"))).await;
    let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
    assert!(refused.contains("unknown Pocket TTS voice"), "{refused}");
    Ok(())
}
