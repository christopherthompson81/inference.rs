//! Tiny Chatterbox checkpoints in the published layout with the weights the script drew, against Resemble AI's package: each
//! part alone and whole utterances with the same noise (scripts/chatterbox_tiny_reference.py regenerates the fixture).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use inference::{
    AudioResponseFormat, SpeechGenerationRequest, SpeechGenerationSpec, SpeechLoaderType,
    SpeechModelBuilder,
};
use inference_models_speech::SpeechReference;
use inference_models_speech::chatterbox::{
    BUILT_IN_VOICE, Chatterbox, ChatterboxFiles, ChatterboxSampling, Draw, ENGLISH_T3,
    ENGLISH_TOKENIZER, Edition, MULTILINGUAL_T3, MULTILINGUAL_TOKENIZER, TURBO_T3,
};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::{DType, Tensor, safetensors};

use crate::{
    lfm2_bidirectional_tiny::devices,
    pocket_tts_tiny::signed,
    speech_drawn::{Weight, clip, drawn, samples_off_by},
};

// drawn weights seldom end a text themselves
const SPOKEN: usize = 20;
const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/chatterbox_tiny"
);
const TURBO_FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/chatterbox_turbo_tiny"
);
const WATERMARK: &str = "perth_net_250000.pth.tar";
const SAMPLE_RATE: u32 = 24_000;
// of the largest value
const CPU_TOL: f32 = 2e-3;
const CUDA_TOL: f32 = 5e-3;
// the harmonics' phase sums the pitch's rounding, which the reference's own thread count moves by 1e-3
const SAMPLES_TOL: f32 = 5e-3;
// a mistake the script tried must move a value by this part of the largest
const VISIBLE: f32 = 10.0 * CUDA_TOL;
// every so many of the logits are kept
const KEPT_LOGITS: usize = 211;
// the ends of the weights' names that are drawn as sizes, not signed
const POSITIVE: [&str; 2] = ["running_var", "original0"];

/// The draws of the script: a seed for each call, whatever it draws.
pub fn draws(first: u64) -> impl FnMut(Draw, &mut [f32]) {
    let mut signed = signed(first);
    move |draw, draws| {
        signed(draws);
        if draw == Draw::Uniform {
            draws.iter_mut().for_each(|x| *x = f32::midpoint(*x, 1.0));
        }
    }
}

#[derive(serde::Deserialize)]
pub struct Heard {
    pub stride: usize,
    pub speaker: Vec<f32>,
    pub prompt: Vec<u32>,
    pub tokens: Vec<u32>,
    pub mel: Vec<f32>,
    pub xvector: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Clip {
    rate: u32,
    seed: u64,
    segments: Vec<(usize, f32)>,
    #[serde(flatten)]
    heard: Heard,
}

#[derive(serde::Deserialize)]
pub struct Said {
    pub text: String,
    pub language: Option<String>,
    #[serde(default)]
    pub clip: bool,
    exaggeration: Option<f32>,
    cfg_weight: Option<f32>,
    pub seed: u64,
    pub tokens: Vec<u32>,
    pub stride: usize,
    pub logits: Vec<Vec<f32>>,
    pub mels: Vec<f32>,
    pub samples: Vec<f32>,
    pub marked: Vec<f32>,
}

impl Said {
    /// The likeliest tokens, as few as the script asked for.
    pub fn sampling(&self) -> ChatterboxSampling {
        let default = ChatterboxSampling::default();
        ChatterboxSampling {
            temperature: 0.0,
            exaggeration: self.exaggeration.unwrap_or(default.exaggeration),
            cfg_weight: self.cfg_weight.unwrap_or(default.cfg_weight),
            max_new_tokens: self.tokens.len(),
            ..default
        }
    }
}

// a text, its language and its ids
type Read = (String, Option<String>, Vec<u32>);

#[derive(serde::Deserialize)]
struct Golden {
    weights: BTreeMap<String, Vec<Weight>>,
    text: BTreeMap<String, Vec<Read>>,
    clip: Clip,
    said: Vec<Said>,
    wrong: BTreeMap<String, f32>,
}

fn golden(fixtures: &str) -> anyhow::Result<Golden> {
    let json = std::fs::read_to_string(Path::new(fixtures).join("golden.json"))?;
    Ok(serde_json::from_str(&json)?)
}

// the checkpoint of the first two T3s
fn first(dir: &Path) -> anyhow::Result<Golden> {
    let golden = golden(FIXTURES)?;
    written(
        dir,
        &golden,
        FIXTURES,
        &[ENGLISH_TOKENIZER, MULTILINGUAL_TOKENIZER],
    )?;
    Ok(golden)
}

// Turbo's, which has the first one's voice encoder and most of its S3Gen
fn turbo(dir: &Path) -> anyhow::Result<Golden> {
    let mut golden = golden(TURBO_FIXTURES)?;
    let mut first = self::golden(FIXTURES)?.weights;
    let mut shared = |name: &str| first.remove(name).expect("a part of the first one");
    let s3gen = golden.weights.get_mut("s3gen_meanflow");
    s3gen
        .expect("Turbo's own part of it")
        .extend(shared("s3gen"));
    golden.weights.insert("ve".into(), shared("ve"));
    let tokenizer = Edition::Turbo.tokenizer();
    written(dir, &golden, TURBO_FIXTURES, tokenizer)?;
    Ok(golden)
}

fn written(dir: &Path, golden: &Golden, from: &str, tokenizer: &[&str]) -> anyhow::Result<()> {
    for file in [WATERMARK, BUILT_IN_VOICE] {
        std::fs::copy(Path::new(FIXTURES).join(file), dir.join(file))?;
    }
    for file in tokenizer {
        std::fs::copy(Path::new(from).join(file), dir.join(file))?;
    }
    for (name, weights) in &golden.weights {
        let mut tensors: HashMap<String, Tensor> = drawn(weights)?;
        for weight in weights {
            if POSITIVE.iter().any(|end| weight.name.ends_with(end))
                && let Some(tensor) = tensors.get_mut(&weight.name)
            {
                *tensor = (tensor.abs()? + f64::from(weight.scale) / 2.0)?;
            }
        }
        safetensors::save(&tensors, dir.join(format!("{name}.safetensors")))?;
    }
    Ok(())
}

pub fn files(dir: &Path, t3: &str, watermark: PathBuf) -> ChatterboxFiles {
    ChatterboxFiles {
        dir: dir.to_path_buf(),
        t3: dir.join(t3),
        watermark,
    }
}

/// The part of `expected`'s tokens that `ours` has others for.
#[allow(clippy::cast_precision_loss)]
pub fn tokens_off_by(ours: &[u32], expected: &[u32]) -> f32 {
    let other = ours.iter().zip(expected).filter(|(a, b)| a != b).count();
    (other + ours.len().abs_diff(expected.len())) as f32 / expected.len() as f32
}

pub fn values(tensor: &Tensor) -> anyhow::Result<Vec<f32>> {
    Ok(tensor.flatten_all()?.to_dtype(DType::F32)?.to_vec1()?)
}

#[test]
fn each_part_and_the_whole_match_the_published_code() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let golden = first(root.path())?;
    let t3s = [("english", ENGLISH_T3), ("multilingual", MULTILINGUAL_T3)];
    matches(root.path(), &golden, &t3s)
}

#[test]
fn turbo_matches_the_published_code() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let golden = turbo(root.path())?;
    matches(root.path(), &golden, &[("turbo", TURBO_T3)])
}

fn matches(root: &Path, golden: &Golden, t3s: &[(&str, &str)]) -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    for (mistake, by) in &golden.wrong {
        anyhow::ensure!(*by > VISIBLE, "the fixture hides {mistake}: {by}");
    }
    let reference = SpeechReference {
        pcm: clip(&golden.clip.segments, golden.clip.seed),
        sample_rate: golden.clip.rate,
        text: None,
    };
    let mut failures = Vec::new();
    let mut on_cpu = HashMap::<u64, Tensor>::new();
    for device in devices() {
        let tol = if device.is_cpu() { CPU_TOL } else { CUDA_TOL };
        let mut check = |what: String, ours: &[f32], stride: usize, expected: &[f32]| {
            let off = samples_off_by(ours, stride, expected)?;
            eprintln!("{device:?}: {what} off by {off}");
            let sampled = ["samples", "the mark"]
                .iter()
                .any(|part| what.starts_with(part));
            if off > if sampled { SAMPLES_TOL } else { tol } {
                failures.push(format!("{device:?}: {what} off by {off}"));
            }
            anyhow::Ok(())
        };
        for &(name, t3) in t3s {
            let files = files(root, t3, root.join(WATERMARK));
            let model = Chatterbox::load(&files, DType::F32, &device)?;
            for (text, language, ids) in &golden.text[name] {
                let ours = model.text_ids(text, language.as_deref())?;
                assert_eq!(&ours, ids, "{name}: {text}");
            }

            let heard = &golden.clip.heard;
            let mut voice = model.voice(Some(&reference))?;
            check(
                "speaker".into(),
                &values(&voice.speaker)?,
                1,
                &heard.speaker,
            )?;
            check(
                "x-vector".into(),
                &values(&voice.xvector)?,
                1,
                &heard.xvector,
            )?;
            let mel = values(&voice.mel)?;
            check("the clip's mels".into(), &mel, heard.stride, &heard.mel)?;
            // a digit of a token rounds to the next on a small difference, and these weights leave many digits near one
            if device.is_cpu() {
                assert_eq!(voice.prompt, heard.prompt);
                assert_eq!(voice.tokens, heard.tokens);
            }
            let other = tokens_off_by(&voice.tokens, &heard.tokens);
            eprintln!("{device:?}: {other} of the clip's tokens differ");
            voice.prompt.clone_from(&heard.prompt);
            voice.tokens.clone_from(&heard.tokens);

            let multilingual = model.edition() == Edition::Multilingual;
            let said = golden.said.iter();
            for said in said.filter(|said| said.language.is_some() == multilingual) {
                let of = |what: &str| format!("{what} of {:.20}", said.text);
                let sampling = said.sampling();
                let voice = if said.clip {
                    voice.clone()
                } else {
                    model.voice(None)?
                };
                let ids = model.text_ids(&said.text, said.language.as_deref())?;
                let prompt = model.t3().prompt(&ids, &voice, &sampling)?;
                let (_, before) = said.tokens.split_last().expect("some tokens");
                let logits = model.t3().read(&prompt, before, sampling.cfg_weight)?;
                for (i, (ours, expected)) in logits.iter().zip(&said.logits).enumerate() {
                    check(of(&format!("logits {i}")), ours, KEPT_LOGITS, expected)?;
                }
                if device.is_cpu() {
                    let (tokens, ended) = model.t3().say(prompt, &sampling, 0)?;
                    assert_eq!((tokens, ended), (said.tokens.clone(), false));
                }
                let mut tokens = said.tokens.clone();
                model.end(&mut tokens);
                let mut noise = draws(said.seed);
                let mels =
                    model
                        .flow()
                        .mels(&tokens, &voice, model.steps(&sampling), &mut noise)?;
                check(of("mels"), &values(&mels)?, said.stride, &said.mels)?;
                // the phase of the harmonics sums the pitch, and with it any difference of the mels
                let mels = match on_cpu.get(&said.seed) {
                    Some(mels) => mels.to_device(&device)?,
                    None => mels,
                };
                let samples = model.samples(&mels, &mut noise)?;
                check(of("samples"), &samples, said.stride, &said.samples)?;
                on_cpu.insert(said.seed, mels);
                let marked = model.watermark().apply(&samples, SAMPLE_RATE)?;
                check(of("the mark"), &marked, said.stride, &said.marked)?;
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[tokio::test]
async fn it_is_detected_and_speaks_through_the_engine() -> anyhow::Result<()> {
    let (root, turbos) = (tempfile::tempdir()?, tempfile::tempdir()?);
    first(root.path())?;
    turbo(turbos.path())?;
    let dir = root.path().to_string_lossy();
    let request = |language: Option<&str>| SpeechGenerationRequest {
        language: language.map(str::to_string),
        seed: Some(1),
        ..SpeechGenerationRequest::new("The tide turns.", AudioResponseFormat::Pcm)
    };
    // the first directory names its English T3, and a file in it another
    for (id, spoken, refused) in [
        (dir.to_string(), "English", "fr"),
        (format!("{dir}/{MULTILINGUAL_T3}"), "fr", "Klingon"),
        (turbos.path().to_string_lossy().into(), "en", "fr"),
    ] {
        let model = SpeechModelBuilder::new(id, SpeechLoaderType::Chatterbox)
            .with_force_cpu()
            .with_generation(SpeechGenerationSpec {
                max_tokens: Some(SPOKEN),
                ..Default::default()
            })
            .build()
            .await?;
        let said = model.generate_speech(request(Some(spoken))).await?;
        assert!(
            said.content_type.contains("rate=24000"),
            "{}",
            said.content_type
        );
        assert!(!said.bytes.is_empty());
        let again = model.generate_speech(request(Some(spoken))).await?;
        assert_eq!(said.bytes, again.bytes);
        assert!(model.generate_speech(request(Some(refused))).await.is_err());
    }
    Ok(())
}
