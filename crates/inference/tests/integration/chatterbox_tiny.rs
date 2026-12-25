//! Tiny Chatterbox checkpoints in the published layout with the weights the script drew, against Resemble AI's package: each
//! part alone and whole utterances with the same noise (scripts/chatterbox_tiny_reference.py regenerates the fixture).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use inference::{
    AudioResponseFormat, SpeechGenerationRequest, SpeechGenerationSpec, SpeechLoaderType,
    SpeechModelBuilder,
};
use inference_models_speech::chatterbox::{
    BUILT_IN_VOICE, CANGJIE_TABLE, Chatterbox, ChatterboxFiles, ChatterboxSampling, Draw,
    ENGLISH_T3, ENGLISH_TOKENIZER, Edition, FLASH_T3, MULTILINGUAL_T3, MULTILINGUAL_TOKENIZER, T3,
    TURBO_T3, spelled,
};
use inference_models_speech::{SpeechOptions, SpeechReference};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::{DType, Device, Tensor, safetensors};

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
const FLASH_FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/chatterbox_flash_tiny"
);
const SPEECH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/assets/sample_speech.wav"
);
const CHINESE_TEXT: &str = "今天天气很好，我们一起去公园散步吧。";
const JAPANESE_TEXT: &str = "学校へ花を持って行く。";
const UNREAD: &str = "\u{2a6a5}";
const WATERMARK: &str = "perth_net_250000.pth.tar";
const SAMPLE_RATE: u32 = 24_000;
// of the largest value
const CPU_TOL: f32 = 2e-3;
const CUDA_TOL: f32 = 5e-3;
// the harmonics' phase sums the pitch's rounding, which the reference's own thread count moves by 1e-3
// for each token said
const SAMPLES_TOL: f32 = 5e-4;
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

/// A block of tokens Flash said, and as what it read it on the way.
#[derive(serde::Deserialize)]
pub struct Block {
    pub seen: Vec<Vec<u32>>,
    pub said: Vec<u32>,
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
    #[serde(default)]
    reads: Vec<Block>,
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
            temperature: Some(0.0),
            exaggeration: self.exaggeration.unwrap_or(default.exaggeration),
            cfg_weight: self.cfg_weight,
            max_new_tokens: self.tokens.len(),
            ..default
        }
    }

    /// T3's logits as it reads the tokens said.
    pub fn read(&self, t3: &T3, prompt: &Tensor) -> anyhow::Result<Vec<Vec<f32>>> {
        let guidance = t3.guidance(&self.sampling());
        if t3.mask().is_some() {
            let blocks = self.reads.iter();
            let blocks = blocks.map(|block| (block.seen.clone(), block.said.clone()));
            return Ok(t3.read_blocks(prompt, &blocks.collect::<Vec<_>>(), guidance)?);
        }
        let (_, before) = self.tokens.split_last().expect("some tokens");
        Ok(t3.read(prompt, before, guidance)?)
    }

    /// How far below the likeliest, as a part of the largest logit, `read` puts a token that a block's steps unmask.
    pub fn choices_off_by(&self, read: &[Vec<f32>], mask: u32) -> f32 {
        let mut rows = read.iter();
        let mut off = 0f32;
        for block in &self.reads {
            for (step, seen) in block.seen.iter().enumerate() {
                let next = block.seen.get(step + 1);
                for (place, (&token, row)) in seen.iter().zip(&mut rows).enumerate() {
                    let Some(&chosen) = next.map(|next| &next[place]) else {
                        continue;
                    };
                    if token == mask && chosen != mask {
                        let likeliest = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let largest = row.iter().fold(0f32, |most, l| most.max(l.abs()));
                        off = off.max((likeliest - row[chosen as usize]) / largest);
                    }
                }
            }
        }
        off
    }
}

// a text, its language and its ids
type Read = (String, Option<String>, Vec<u32>);

#[derive(serde::Deserialize)]
struct Golden {
    weights: BTreeMap<String, Vec<Weight>>,
    text: BTreeMap<String, Vec<Read>>,
    /// Flash hears the first one's.
    clip: Option<Clip>,
    #[serde(default)]
    spelled: Vec<(String, String)>,
    /// How likely each token is in Flash's first block of no text.
    prior: Option<Vec<f32>>,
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
        &[ENGLISH_TOKENIZER, MULTILINGUAL_TOKENIZER, CANGJIE_TABLE],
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

// Flash's, which has the first one's text tokenizer and voice encoder and all of Turbo's S3Gen
fn flash(dir: &Path) -> anyhow::Result<Golden> {
    let mut golden = golden(FLASH_FIXTURES)?;
    let mut first = self::golden(FIXTURES)?;
    let mut shared = |name: &str| first.weights.remove(name).expect("a part of the first one");
    let mut s3gen = shared("s3gen");
    golden.weights.insert("ve".into(), shared("ve"));
    let mut turbo = self::golden(TURBO_FIXTURES)?.weights;
    s3gen.extend(
        turbo
            .remove("s3gen_meanflow")
            .expect("Turbo's own part of it"),
    );
    golden.weights.insert("s3gen".into(), s3gen);
    golden.clip = first.clip;
    written(dir, &golden, FIXTURES, Edition::Flash.tokenizer())?;
    // it comes with no voice of its own
    std::fs::remove_file(dir.join(BUILT_IN_VOICE))?;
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

#[test]
fn flash_matches_the_published_code() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let golden = flash(root.path())?;
    for (text, expected) in &golden.spelled {
        assert_eq!(&spelled(text), expected, "{text}");
    }
    matches(root.path(), &golden, &[("flash", FLASH_T3)])
}

fn matches(root: &Path, golden: &Golden, t3s: &[(&str, &str)]) -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    for (mistake, by) in &golden.wrong {
        anyhow::ensure!(*by > VISIBLE, "the fixture hides {mistake}: {by}");
    }
    let heard = golden.clip.as_ref().expect("a clip to hear");
    let reference = SpeechReference {
        pcm: clip(&heard.segments, heard.seed),
        sample_rate: heard.rate,
        text: None,
    };
    let mut failures = Vec::new();
    let mut on_cpu = HashMap::<u64, Tensor>::new();
    for device in devices() {
        let tol = if device.is_cpu() { CPU_TOL } else { CUDA_TOL };
        let mut check = |tol, what: String, ours: &[f32], stride: usize, expected: &[f32]| {
            let off = samples_off_by(ours, stride, expected)?;
            eprintln!("{device:?}: {what} off by {off}");
            if off > tol {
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
            // what ends the text or names a language is said as text; a sound is still a sound
            let plain = model.text_ids("One, two.", None)?;
            for spelled in ["[STOP]", "[START]", "[de]", "<|endoftext|>"] {
                let ids = model.text_ids(&format!("One, {spelled}two."), None)?;
                let whole = ids.len() > plain.len() + 1;
                assert!(whole, "{name}: {spelled} is a token: {ids:?}");
            }

            if let (Some(mask), Some(expected)) = (model.t3().mask(), &golden.prior) {
                let prior = model.t3().unprompted(mask)?;
                check(tol, "the prior".into(), &prior, KEPT_LOGITS, expected)?;
            }

            let heard = &heard.heard;
            let mut voice = model.voice(Some(&reference))?;
            check(
                tol,
                "speaker".into(),
                &values(&voice.speaker)?,
                1,
                &heard.speaker,
            )?;
            check(
                tol,
                "x-vector".into(),
                &values(&voice.xvector)?,
                1,
                &heard.xvector,
            )?;
            let mel = values(&voice.mel)?;
            check(
                tol,
                "the clip's mels".into(),
                &mel,
                heard.stride,
                &heard.mel,
            )?;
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
                let logits = said.read(model.t3(), &prompt)?;
                assert_eq!(logits.len(), said.logits.len());
                for (i, (ours, expected)) in logits.iter().zip(&said.logits).enumerate() {
                    check(tol, of(&format!("logits {i}")), ours, KEPT_LOGITS, expected)?;
                }
                if let Some(mask) = model.t3().mask() {
                    let off = said.choices_off_by(&logits, mask);
                    assert!(off <= tol, "{device:?}: Flash's choices off by {off}");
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
                check(tol, of("mels"), &values(&mels)?, said.stride, &said.mels)?;
                // the phase of the harmonics sums the pitch, and with it any difference of the mels
                let mels = match on_cpu.get(&said.seed) {
                    Some(mels) => mels.to_device(&device)?,
                    None => mels,
                };
                let samples = model.samples(&mels, &mut noise)?;
                #[allow(clippy::cast_precision_loss)]
                let sampled = SAMPLES_TOL * tokens.len() as f32;
                check(sampled, of("samples"), &samples, said.stride, &said.samples)?;
                on_cpu.insert(said.seed, mels);
                let marked = model.watermark().apply(&samples, SAMPLE_RATE)?;
                check(sampled, of("the mark"), &marked, said.stride, &said.marked)?;
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[test]
fn chinese_needs_its_table_and_no_unread_character_is_said() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    first(root.path())?;
    let table = root.path().join(CANGJIE_TABLE);
    let load = || {
        let files = files(root.path(), MULTILINGUAL_T3, root.path().join(WATERMARK));
        Chatterbox::load(&files, DType::F32, &Device::Cpu)
    };
    let refused = |model: &Chatterbox, text: &str, language: &str| {
        let ids = model.text_ids(text, Some(language));
        ids.expect_err("no reading").to_string()
    };
    let model = load()?;
    assert!(model.text_ids(CHINESE_TEXT, Some("zh")).is_ok());
    // in neither the fixture's part of the table nor any dictionary of Japanese
    for language in ["zh", "ja"] {
        let why = refused(&model, UNREAD, language);
        assert!(why.contains(UNREAD) && why.contains(language), "{why}");
    }

    std::fs::remove_file(&table)?;
    let model = load()?;
    let options = |language: &str| SpeechOptions {
        language: Some(language.into()),
        ..Default::default()
    };
    assert!(model.validate(&options("French")).is_ok());
    assert!(model.text_ids("La marée", Some("fr")).is_ok());
    let why = model.validate(&options("Chinese")).expect_err("no table");
    assert!(why.to_string().contains(CANGJIE_TABLE), "{why}");
    assert!(refused(&model, CHINESE_TEXT, "zh").contains(CANGJIE_TABLE));
    Ok(())
}

#[tokio::test]
async fn it_is_detected_and_speaks_through_the_engine() -> anyhow::Result<()> {
    use base64::Engine as _;
    let (root, turbos) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let flashes = tempfile::tempdir()?;
    first(root.path())?;
    turbo(turbos.path())?;
    flash(flashes.path())?;
    let speech = base64::engine::general_purpose::STANDARD.encode(std::fs::read(SPEECH)?);
    let dir = root.path().to_string_lossy();
    let request = |language: Option<&str>| SpeechGenerationRequest {
        language: language.map(str::to_string),
        seed: Some(1),
        ..SpeechGenerationRequest::new("The tide turns.", AudioResponseFormat::Pcm)
    };
    // the first directory names its English T3, and a file in it another; Flash has no voice of its own
    for (id, spoken, refused, own_voice) in [
        (dir.to_string(), "English", "fr", true),
        (format!("{dir}/{MULTILINGUAL_T3}"), "fr", "Klingon", true),
        (turbos.path().to_string_lossy().into(), "en", "fr", true),
        (flashes.path().to_string_lossy().into(), "en", "fr", false),
    ] {
        let heard = |language: &str| SpeechGenerationRequest {
            reference_audio: (!own_voice).then(|| speech.clone()),
            ..request(Some(language))
        };
        let model = SpeechModelBuilder::new(id, SpeechLoaderType::Chatterbox)
            .with_force_cpu()
            .with_generation(SpeechGenerationSpec {
                max_tokens: Some(SPOKEN),
                ..Default::default()
            })
            .build()
            .await?;
        let said = model.generate_speech(heard(spoken)).await?;
        assert!(
            said.content_type.contains("rate=24000"),
            "{}",
            said.content_type
        );
        assert!(!said.bytes.is_empty());
        let again = model.generate_speech(heard(spoken)).await?;
        assert_eq!(said.bytes, again.bytes);
        assert!(model.generate_speech(heard(refused)).await.is_err());
        let voiceless = model.generate_speech(request(Some(spoken))).await;
        assert_eq!(voiceless.is_ok(), own_voice);
        for (language, text) in [("Chinese", CHINESE_TEXT), ("Japanese", JAPANESE_TEXT)] {
            let asked = SpeechGenerationRequest {
                input: text.into(),
                ..heard(language)
            };
            let said = model.generate_speech(asked).await;
            assert_eq!(said.is_ok(), spoken == "fr", "{language}");
            assert!(said.is_err() || !said?.bytes.is_empty());
        }
    }
    Ok(())
}
