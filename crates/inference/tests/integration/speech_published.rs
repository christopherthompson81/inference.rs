//! Published speech models against their authors' code, each when its variable names a checkpoint its reference script wrote
//! goldens in with `--published`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference_models_speech::chatterbox::{
    self, Chatterbox, ENGLISH_T3, Edition, FLASH_T3, MULTILINGUAL_T3, NANO_T3, STOP_SPEECH,
    TURBO_T3,
};
use inference_models_speech::fish_s2::{FishS2, gguf as fish_s2_gguf};
use inference_models_speech::gguf_layout;
use inference_models_speech::minimax_music3::{MiniMaxMusic3, Solve};
use inference_models_speech::omnivoice::{
    Codes, OmniVoice, OmniVoiceSampling, Utterance, language, voice_design,
};
use inference_models_speech::outetts::OuteTts;
use inference_models_speech::pocket_tts::{
    LANGUAGES_DIR, PHONON_VOICE_FILE, PocketTts, PocketTtsSampling, VOICES_DIR,
};
use inference_models_speech::voxcpm2::VoxCpm2;
use inference_models_speech::wavtokenizer::WavTokenizer;
use inference_models_speech::yue2::{VAE_DIR, Written, Yue2, Yue2Sampling};
use inference_models_speech::zonos3::{CODEC_DIR, Zonos3};
use inference_models_speech::{SpeechReference, Watch};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::{DType, Device, Tensor};
use serde::de::DeserializeOwned;

use crate::{
    chatterbox_tiny::{Heard, Said, clip_parts, draws, files, tokens_off_by, values},
    fish_s2_tiny,
    lfm2_bidirectional_tiny::devices,
    minimax_music3_tiny::{self, FrameLogits},
    omnivoice_tiny::differing,
    outetts_tiny::{self, greedy, in_voice},
    phonon_tiny,
    pocket_tts_tiny::{KEPT_LATENTS, signed},
    speech_drawn::{self, Checks, noise, samples_off_by, uniform},
    voxcpm2_tiny, yue2_tiny, zonos3_tiny,
};

const POCKET_TTS_ENV: &str = "INFERENCE_TEST_POCKET_TTS";
// `gradium/phonon-31m-en`
const PHONON_ENV: &str = "INFERENCE_TEST_PHONON";
const OMNIVOICE_ENV: &str = "INFERENCE_TEST_OMNIVOICE";
const CHATTERBOX_ENV: &str = "INFERENCE_TEST_CHATTERBOX";
// the repo of Turbo or of Nano
const CHATTERBOX_TURBO_ENV: &str = "INFERENCE_TEST_CHATTERBOX_TURBO";
const CHATTERBOX_FLASH_ENV: &str = "INFERENCE_TEST_CHATTERBOX_FLASH";
// folders of llama.cpp's pairs, `multilingual` and `turbo`, each with the files of the published tokenizer
const CHATTERBOX_GGUFS_ENV: &str = "INFERENCE_TEST_CHATTERBOX_GGUFS";
// Perth's published `perth_net_250000.pth.tar`
const PERTH_ENV: &str = "INFERENCE_TEST_PERTH";
// a folder of both published sizes of 500M and `interface`, the codec's repo
const OUTETTS_ENV: &str = "INFERENCE_TEST_OUTETTS";
const VOXCPM2_ENV: &str = "INFERENCE_TEST_VOXCPM2";
// `Zyphra/ZONOS3-Mini` with `Zyphra/ZAC-1` in it as `ZAC-1`
const ZONOS3_ENV: &str = "INFERENCE_TEST_ZONOS3";
// `fishaudio/s2-pro`, and llama.cpp's F32 pair in it as `gguf` when kept; 40 GB of memory at the peak
const FISH_S2_ENV: &str = "INFERENCE_TEST_FISH_S2";
const FISH_S2_GGUF: &str = "gguf";
const FISH_S2_TOL: f32 = 1e-4;
// `m-a-p/YuE2-3B` with `m-a-p/YuE2-Vae` in it as `YuE2-Vae`
const YUE2_ENV: &str = "INFERENCE_TEST_YUE2";
// `MiniMaxAI/MiniMax-Music3`, 74 GB of memory at the peak in f32
const MINIMAX_MUSIC3_ENV: &str = "INFERENCE_TEST_MINIMAX_MUSIC3";
const GOLDENS: &str = "speech.json";
// of the largest sample
const SAMPLES_TOL: f32 = 1e-2;
// a pass commits the codes it is surest of, so one near tie changes others after it
const CODES_TOL: f32 = 0.05;
// CUDA attends in f16, and with f16 attention the authors' code differs from itself by as many codes (a fifth of a short
// text's, four fifths of a long one's), so there each pass is held to the CPU's instead: of the largest log-probability
const PASS_TOL: f32 = 1e-2;
// the log-probabilities compared: every so many
const KEPT: usize = 997;
// the values of the first 16 frames: CUDA's attention rounds to f16, which feeding each frame back then multiplies, in
// the authors' code as here
const OPENING: usize = 16 * 32;
const ZONOS3_TOL: f32 = 1e-3;
// the reference makes the features of the semantic latents in f64
const ZONOS3_HEARD_TOL: f32 = 5e-3;
const YUE2_CPU_TOL: f32 = 1e-4;
// on CUDA the weights are bf16 to fit 16 GB, against goldens in f32
const YUE2_GPU_TOL: f32 = 5e-2;
const MINIMAX_MUSIC3_TOL: f32 = 1e-4;
const VOXCPM2_CPU_TOL: f32 = 1e-3;
const VOXCPM2_GPU_TOL: f32 = 1e-2;
// the tokens of each part whose logits are compared one by one; the greedy choice is compared to the end
const OUTETTS_OPENING: usize = 40;
// twice what CUDA's rounding moves a logit, as a part of the largest
const NEAR_TIE: f32 = 5e-3;
const OUTETTS_KEPT_LOGITS: usize = 9973;
const OMNIVOICE_MASK: u32 = 1024;

fn goldens<T: DeserializeOwned>(env: &str) -> anyhow::Result<Option<(PathBuf, T)>> {
    let Ok(root) = std::env::var(env) else {
        eprintln!("skipping: {env} is not set");
        return Ok(None);
    };
    let json = std::fs::read_to_string(Path::new(&root).join(GOLDENS))?;
    Ok(Some((root.into(), serde_json::from_str(&json)?)))
}

#[derive(serde::Deserialize)]
struct OmniVoiceClip {
    samples: Vec<f32>,
    rate: u32,
    text: String,
    codes: Codes,
}

#[derive(serde::Deserialize)]
struct OmniVoiceSaid {
    text: String,
    language: Option<String>,
    instruct: Option<String>,
    #[serde(default)]
    clip: bool,
    ids: Vec<u32>,
    seed: u64,
    codes: Vec<Codes>,
    stride: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct OmniVoiceGolden {
    clip: OmniVoiceClip,
    said: Vec<OmniVoiceSaid>,
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn omnivoice_speaks_as_its_code() -> anyhow::Result<()> {
    let Some((root, golden)) = goldens::<OmniVoiceGolden>(OMNIVOICE_ENV)? else {
        return Ok(());
    };
    let part = |ours: &Codes, expected: &Codes| {
        differing(ours, expected) as f32 / (expected.len() * expected[0].len()) as f32
    };
    let mut failures = Vec::new();
    let mut passes: Vec<Vec<f32>> = Vec::new();
    for device in devices() {
        let model = OmniVoice::load(&root, DType::F32, &device)?;
        let voice = model.clip(&SpeechReference {
            pcm: golden.clip.samples.clone(),
            sample_rate: golden.clip.rate,
            text: Some(golden.clip.text.clone()),
        })?;
        let off = part(&voice.codes, &golden.clip.codes);
        eprintln!("{device:?}: {off} of the clip's codes differ");
        if off > CODES_TOL {
            failures.push(format!("{device:?}: {off} of the clip's codes differ"));
        }
        let mut on_cpu = passes.clone().into_iter();
        for said in &golden.said {
            // a long text takes the CPU many minutes
            if device.is_cpu() && said.codes.len() > 1 {
                continue;
            }
            let design = said.instruct.as_deref();
            let design = design.map(|v| voice_design(v, &said.text)).transpose()?;
            let design = design.flatten();
            let whole = Utterance {
                text: &said.text,
                language: said
                    .language
                    .as_deref()
                    .map(language)
                    .transpose()?
                    .flatten(),
                voice: design.as_deref(),
                clip: said
                    .clip
                    .then_some((&golden.clip.codes, voice.text.as_str())),
                speed: 1.0,
            };
            assert_eq!(model.text_ids(&whole)?, said.ids, "{}", said.text);
            if let [codes] = said.codes.as_slice() {
                let mut half = codes.clone();
                for (book, codes) in half.iter_mut().enumerate() {
                    for code in codes.iter_mut().skip(book % 2).step_by(2) {
                        *code = OMNIVOICE_MASK;
                    }
                }
                let pass = model.log_probs(Some(&model.prompt(&whole)?), &half)?;
                let pass = pass.flatten_all()?.to_vec1::<f32>()?;
                if device.is_cpu() {
                    passes.push(pass.into_iter().step_by(KEPT).collect());
                } else if let Some(expected) = on_cpu.next() {
                    let off = samples_off_by(&pass, KEPT, &expected)?;
                    eprintln!("{device:?} {:.20}: a pass off by {off}", said.text);
                    if off > PASS_TOL {
                        failures.push(format!("{device:?} {:.20}: a pass off by {off}", said.text));
                    }
                }
            }
            let sampling = OmniVoiceSampling::default();
            let codes = model.spoken(&whole, &sampling, &mut uniform(said.seed))?;
            let codes_off = codes
                .iter()
                .zip(&said.codes)
                .map(|(ours, expected)| part(ours, expected))
                .collect::<Vec<_>>();
            let level = said.clip.then_some(voice.level);
            let samples = model.samples(&said.codes, level)?;
            let off = samples_off_by(&samples, said.stride, &said.samples)?;
            let line = format!(
                "{device:?} {:.20}: {codes_off:?} of the codes differ, samples off by {off}",
                said.text
            );
            eprintln!("{line}");
            if off > SAMPLES_TOL
                || (device.is_cpu() && codes_off.iter().any(|off| *off > CODES_TOL))
            {
                failures.push(line);
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[derive(serde::Deserialize)]
struct PocketSaid {
    text: String,
    voice: Option<String>,
    #[serde(default)]
    clip: bool,
    seed: u64,
    frames: Vec<usize>,
    stride: usize,
    latents: Vec<Vec<f32>>,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Kept {
    stride: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct PocketLanguage {
    heard: Kept,
    state: Kept,
    said: Vec<PocketSaid>,
}

#[derive(serde::Deserialize)]
struct PocketClip {
    samples: Vec<f32>,
    rate: u32,
}

#[derive(serde::Deserialize)]
struct PocketGolden {
    clip: PocketClip,
    languages: std::collections::BTreeMap<String, PocketLanguage>,
}

#[derive(serde::Deserialize)]
struct PhononGolden {
    said: Vec<phonon_tiny::Said>,
}

#[test]
fn phonon_speaks_as_its_code() -> anyhow::Result<()> {
    // the default f16 cache rounds, and each frame is fed back
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let Some((root, golden)) = goldens::<PhononGolden>(PHONON_ENV)? else {
        return Ok(());
    };
    let mut failures = Vec::new();
    for device in devices() {
        let model = PocketTts::load(&root, &[root.join(PHONON_VOICE_FILE)], &device)?;
        for said in &golden.said {
            failures.extend(phonon_tiny::failures(
                &model,
                said,
                &device,
                SAMPLES_TOL,
                SAMPLES_TOL,
            )?);
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[test]
fn pocket_tts_speaks_as_its_code() -> anyhow::Result<()> {
    // the default f16 cache rounds, and each frame is fed back
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let Some((root, golden)) = goldens::<PocketGolden>(POCKET_TTS_ENV)? else {
        return Ok(());
    };
    let reference = SpeechReference {
        pcm: golden.clip.samples,
        sample_rate: golden.clip.rate,
        text: None,
    };
    let sampling = PocketTtsSampling::default();
    let mut failures = Vec::new();
    for device in devices() {
        for (language, golden) in &golden.languages {
            let dir = root.join(LANGUAGES_DIR).join(language);
            let voices = std::fs::read_dir(dir.join(VOICES_DIR))?
                .map(|entry| Ok(entry?.path()))
                .collect::<std::io::Result<Vec<_>>>()?;
            let model = PocketTts::load(&dir, &voices, &device)?;
            let cloned = model.clip(&reference)?.0;
            let last = cloned.last().expect("a layer");
            let mut state = Vec::new();
            for half in [last.k()?, last.v()?] {
                let half = half.expect("the clip was read");
                state.extend(half.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?);
            }
            let heard = model.heard(&reference)?.flatten_all()?.to_vec1::<f32>()?;
            let parts = [
                ("clip", heard, &golden.heard),
                ("state", state, &golden.state),
            ];
            for (what, ours, kept) in parts {
                let off = samples_off_by(&ours, kept.stride, &kept.samples)?;
                let line = format!("{device:?} {language}: the {what} off by {off}");
                eprintln!("{line}");
                if off > SAMPLES_TOL {
                    failures.push(line);
                }
            }
            for said in &golden.said {
                let start = || match said.clip {
                    true => model.clip(&reference),
                    false => model.voice(said.voice.as_deref()),
                };
                let line = format!("{device:?} {language}: {:.20}", said.text);
                let mut noise = signed(said.seed);
                let mut frames = Vec::new();
                let (mut opening_off, mut latents_off) = (0f32, 0f32);
                for ((chunk, after), expected) in
                    model.chunks(&said.text)?.iter().zip(&said.latents)
                {
                    // a chunk of another length takes other draws than its own from there on
                    if !said.frames.starts_with(&frames) {
                        break;
                    }
                    let mut cache = start()?;
                    let latents =
                        model.latents(chunk, *after, &mut cache, &sampling, &mut noise)?;
                    frames.push(latents.dim(0)?);
                    let latents = latents.flatten_all()?.to_vec1::<f32>()?;
                    let opening = &latents[..OPENING.min(latents.len())];
                    let kept = &expected[..opening.len().div_ceil(KEPT_LATENTS)];
                    opening_off = opening_off.max(samples_off_by(opening, KEPT_LATENTS, kept)?);
                    if said.frames.starts_with(&frames) {
                        let off = samples_off_by(&latents, KEPT_LATENTS, expected)?;
                        latents_off = latents_off.max(off);
                    }
                }
                let line =
                    format!("{line}: opening off by {opening_off}, latents by {latents_off}");
                if !device.is_cpu() {
                    eprintln!("{line}, {frames:?} frames for {:?}", said.frames);
                    if opening_off > SAMPLES_TOL {
                        failures.push(line);
                    }
                    continue;
                }
                if frames != said.frames {
                    failures.push(format!("{line}: {frames:?} frames, not {:?}", said.frames));
                    continue;
                }
                let mut noise = signed(said.seed);
                let samples = model.speak(&said.text, start()?, &sampling, &mut noise)?;
                let off = samples_off_by(&samples, said.stride, &said.samples)?;
                let line = format!("{line}, samples by {off}");
                eprintln!("{line}");
                if latents_off > SAMPLES_TOL || off > SAMPLES_TOL {
                    failures.push(line);
                }
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[derive(serde::Deserialize)]
struct ChatterboxClip {
    samples: Vec<f32>,
    rate: u32,
    #[serde(flatten)]
    heard: Heard,
}

#[derive(serde::Deserialize)]
struct ChatterboxGolden {
    clip: ChatterboxClip,
    said: Vec<Said>,
}

/// How far apart two tokens score where a repetition penalty holds for those `seen`, as a part of the largest logit.
fn apart(
    logits: &[f32],
    [ours, expected]: [u32; 2],
    seen: impl Fn(u32) -> bool,
    penalty: f32,
) -> f32 {
    let score = |token: u32| {
        let logit = logits[token as usize];
        match seen(token) {
            true if logit < 0.0 => logit * penalty,
            true => logit / penalty,
            false => logit,
        }
    };
    let largest = logits.iter().fold(0f32, |most, l| most.max(l.abs()));
    (score(ours) - score(expected)).abs() / largest
}

// every so many logits are kept, and the logits teacher forcing gives may differ by this part of the largest
const KEPT_LOGITS: usize = 997;
const LOGITS_TOL: f32 = 2e-2;

#[test]
fn chatterbox_speaks_as_its_code() -> anyhow::Result<()> {
    chatterbox_speaks(CHATTERBOX_ENV, &[ENGLISH_T3, MULTILINGUAL_T3])
}

#[test]
fn chatterbox_turbo_speaks_as_its_code() -> anyhow::Result<()> {
    chatterbox_speaks(CHATTERBOX_TURBO_ENV, &[TURBO_T3, NANO_T3])
}

#[test]
fn chatterbox_flash_speaks_as_its_code() -> anyhow::Result<()> {
    chatterbox_speaks(CHATTERBOX_FLASH_ENV, &[FLASH_T3])
}

#[test]
fn chatterboxs_ggufs_read_text_as_the_published_tokenizers() -> anyhow::Result<()> {
    const TEXTS: [(&str, &str); 12] = [
        (
            "en",
            "The Tide TURNS at 9:30; it's [laughter] \u{20ac}5, \u{20b9}7 or $3 \u{2014} \"so\" they say...",
        ),
        (
            "fr",
            "D\u{e9}j\u{e0} vu \u{e0} No\u{eb}l, [fr] o\u{f9} \u{e7}a?",
        ),
        ("de", "Gr\u{fc}\u{df}e aus K\u{f6}ln und \u{c4}pfel"),
        (
            "pl",
            "Za\u{17c}\u{f3}\u{142}\u{107} g\u{119}\u{15b}l\u{105} ja\u{17a}\u{144}",
        ),
        ("tr", "I\u{11f}d\u{131}r'da \u{15f}i\u{15f}e, \u{130}zmir"),
        (
            "ru",
            "\u{401}\u{436}\u{438}\u{43a} \u{438} \u{439}\u{43e}\u{433}\u{443}\u{440}\u{442}",
        ),
        (
            "el",
            "\u{39a}\u{3b1}\u{3bb}\u{3b7}\u{3bc}\u{3ad}\u{3c1}\u{3b1} \u{3ba}\u{3cc}\u{3c3}\u{3bc}\u{3b5}",
        ),
        (
            "ar",
            "\u{645}\u{631}\u{62d}\u{628}\u{627} \u{623}\u{647}\u{644}\u{627}",
        ),
        (
            "he",
            "\u{5e9}\u{5dc}\u{5d5}\u{5dd} \u{5e2}\u{5d5}\u{5dc}\u{5dd}",
        ),
        (
            "hi",
            "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{926}\u{941}\u{928}\u{93f}\u{92f}\u{93e}",
        ),
        (
            "ko",
            "\u{c548}\u{b155}\u{d558}\u{c138}\u{c694} \u{c138}\u{acc4}",
        ),
        ("zh", "[cj_a][cj_b][cj_.] \u{266d} \u{4eca}"),
    ];
    let Some(root) = std::env::var_os(CHATTERBOX_GGUFS_ENV) else {
        return Ok(());
    };
    for dir in ["multilingual", "turbo"] {
        let dir = Path::new(&root).join(dir);
        let found = gguf_layout::find(&dir)?.expect("llama.cpp's pair");
        let archive = inference_quant::GgufArchive::open([&found.paths[0]])?;
        let (edition, ours) = chatterbox::llama_cpp::tokenizer(found.layout, &archive)?;
        let theirs = edition.read_tokenizer(&dir)?;
        for (language, text) in TEXTS {
            // Chinese is read through a table before this
            let tagged = (language != chatterbox::CHINESE).then_some(language);
            let text = chatterbox::tidied(text, edition);
            let read = |tokenizer| chatterbox::ids(tokenizer, &text, edition, tagged, None);
            assert_eq!(read(&ours)?, read(&theirs)?, "{edition:?}: {text}");
        }
    }
    Ok(())
}

fn chatterbox_speaks(env: &str, t3s: &[&str]) -> anyhow::Result<()> {
    // the default f16 cache rounds, and each token is fed back
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let Some((root, golden)) = goldens::<ChatterboxGolden>(env)? else {
        return Ok(());
    };
    let perth = PathBuf::from(std::env::var(PERTH_ENV)?);
    let reference = SpeechReference {
        pcm: golden.clip.samples.clone(),
        sample_rate: golden.clip.rate,
        text: None,
    };
    let mut failures = Vec::new();
    let mut on_cpu = std::collections::HashMap::<u64, inference_tensor::Tensor>::new();
    for device in devices() {
        let mut check = |what: String, off: f32, tol: f32| {
            eprintln!("{device:?}: {what} off by {off}");
            if off > tol {
                failures.push(format!("{device:?}: {what} off by {off}"));
            }
        };
        for t3 in t3s.iter().filter(|t3| root.join(t3).exists()) {
            let model = Chatterbox::load(&files(&root, t3, perth.clone()), DType::F32, &device)?;
            let heard = &golden.clip.heard;
            let clip = model.voice(Some(&reference))?;
            let (speaker, prompt) = clip_parts(&clip);
            let prompt = tokens_off_by(prompt, &heard.prompt);
            check("the clip's prompt".into(), prompt, CODES_TOL);
            let tokens = tokens_off_by(&clip.tokens, &heard.tokens);
            check("the clip's tokens".into(), tokens, CODES_TOL);
            for (what, ours, stride, expected) in [
                ("speaker", speaker, 1, &heard.speaker),
                ("x-vector", &clip.xvector, 1, &heard.xvector),
                ("mels", &clip.mel, heard.stride, &heard.mel),
            ] {
                let off = samples_off_by(&values(ours)?, stride, expected)?;
                check(format!("the clip's {what}"), off, SAMPLES_TOL);
            }
            let multilingual = model.edition() == Edition::Multilingual;
            let said = golden.said.iter();
            for said in said.filter(|said| said.language.is_some() == multilingual) {
                let of = |what: &str| format!("{what} of {:.20}", said.text);
                let sampling = said.sampling();
                let voice = model.voice(said.clip.then_some(&reference))?;
                let ids = model.text_ids(&said.text, said.language.as_deref())?;
                let prompt = model.t3().prompt(&ids, &voice, &sampling)?;
                let read = said.read(model.t3(), &prompt)?;
                let mut off = 0f32;
                for (ours, expected) in read.iter().zip(&said.logits) {
                    off = off.max(samples_off_by(ours, KEPT_LOGITS, expected)?);
                }
                check(of("logits"), off, LOGITS_TOL);
                let (mut tokens, ended) = model.t3().say(prompt, &sampling, 0)?;
                let mut expected = said.tokens.clone();
                // one near tie on another device changes all after it
                let tie = match model.t3().mask() {
                    // the first tokens of each block, as Flash also ranks its places by near ties
                    Some(mask) => said.choices_off_by(&read, mask),
                    None => {
                        let same = tokens.iter().zip(&expected);
                        let same = same.take_while(|(ours, expected)| ours == expected);
                        let same = same.count();
                        let end = ended.then_some(STOP_SPEECH);
                        let seen = |token| expected[..same].contains(&token);
                        let penalty = sampling.repetition_penalty;
                        match (tokens.get(same).copied().or(end), expected.get(same)) {
                            (Some(ours), Some(&expected)) => {
                                apart(&read[same], [ours, expected], seen, penalty)
                            }
                            (None, None) => 0.0,
                            _ => f32::INFINITY,
                        }
                    }
                };
                check(of("the first other token, by its score,"), tie, NEAR_TIE);
                for tokens in [&mut tokens, &mut expected] {
                    model.end(tokens);
                }
                let off = tokens_off_by(&tokens, &expected);
                let tol = if device.is_cpu() { 0.0 } else { f32::INFINITY };
                check(of("tokens"), off, tol);
                let mut noise = draws(said.seed);
                let mels =
                    model
                        .flow()
                        .mels(&expected, &voice, model.steps(&sampling), &mut noise)?;
                let off = samples_off_by(&values(&mels)?, said.stride, &said.mels)?;
                check(of("mels"), off, SAMPLES_TOL);
                // the phase of the harmonics sums the pitch, and with it any difference of the mels
                let mels = match on_cpu.get(&said.seed) {
                    Some(mels) => mels.to_device(&device)?,
                    None => mels,
                };
                let samples = model.samples(&mels, &mut noise)?;
                on_cpu.insert(said.seed, mels);
                let off = samples_off_by(&samples, said.stride, &said.samples)?;
                check(of("samples"), off, SAMPLES_TOL);
                let mut marked = model.watermark().apply(&samples, 24_000)?;
                // the authors' code loses what its last frame does not fill
                marked.truncate((said.marked.len() - 1) * said.stride + 1);
                let off = samples_off_by(&marked, said.stride, &said.marked)?;
                check(of("the mark"), off, SAMPLES_TOL);
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

// ggml-org's GGUFs of WavTokenizer, in a folder beside the codec's repo, and how far their rounding may move a sample
const GGUF_CODECS: [(&str, f32); 2] = [
    ("WavTokenizer-GGUF/WavTokenizer-Large-75-F16.gguf", 1e-2),
    ("WavTokenizer-GGUF/WavTokenizer-Large-75-Q5_1.gguf", 0.3),
];

#[test]
fn wavtokenizer_ggufs_say_what_its_checkpoint_does() -> anyhow::Result<()> {
    let Ok(root) = std::env::var(OUTETTS_ENV) else {
        eprintln!("skipping: {OUTETTS_ENV} is not set");
        return Ok(());
    };
    let root = Path::new(&root);
    let dir = root.join("OuteTTS-0.3-500M");
    let golden: OuteTtsGolden = serde_json::from_str(&std::fs::read_to_string(dir.join(GOLDENS))?)?;
    let codec = root.join("interface/decoder/decoder_model.pt");
    let model = OuteTts::load(&dir, &codec, DType::F32, &Device::Cpu)?;
    let mut failures = Vec::new();
    for device in devices() {
        for (file, tol) in GGUF_CODECS {
            let codec = WavTokenizer::load(&root.join(file), &device)?;
            for said in &golden.said {
                let parts = said.parts.iter();
                let codes = parts.flat_map(|part| model.codes(&part.tokens));
                let samples = codec.decode(&codes.collect::<Vec<_>>())?;
                let off = samples_off_by(&samples, said.stride, &said.samples)?;
                let what = format!("{device:?}, {file}: {:.20} off by {off}", said.text);
                eprintln!("{what}");
                if off > tol {
                    failures.push(what);
                }
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[derive(serde::Deserialize)]
struct OuteTtsGolden {
    said: Vec<outetts_tiny::Said>,
}

#[test]
fn outetts_speaks_as_its_code() -> anyhow::Result<()> {
    // the default f16 cache rounds, and each token is fed back
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let Ok(root) = std::env::var(OUTETTS_ENV) else {
        eprintln!("skipping: {OUTETTS_ENV} is not set");
        return Ok(());
    };
    let root = Path::new(&root);
    let codec = root.join("interface/decoder/decoder_model.pt");
    let mut failures = Vec::new();
    for name in ["OuteTTS-0.2-500M", "OuteTTS-0.3-500M"] {
        let dir = root.join(name);
        let golden: OuteTtsGolden =
            serde_json::from_str(&std::fs::read_to_string(dir.join(GOLDENS))?)?;
        for device in devices() {
            let model = OuteTts::load(&dir, &codec, DType::F32, &device)?;
            let mut check = |what: String, off: f32, tol: f32| {
                eprintln!("{name}, {device:?}: {what} off by {off}");
                if off > tol {
                    failures.push(format!("{name}, {device:?}: {what} off by {off}"));
                }
            };
            for said in &golden.said {
                let options = in_voice(&said.voice);
                let voice = model.voice(&options)?;
                let mut codes = Vec::new();
                for part in &said.parts {
                    let prompt = model.prompt(&part.text, voice)?;
                    assert_eq!(prompt, part.prompt, "{name}: {}", part.text);
                    let opening = &part.tokens[..part.tokens.len().min(OUTETTS_OPENING)];
                    let logits = model.read(&prompt, opening)?;
                    let mut off = 0f32;
                    for (ours, expected) in logits.iter().zip(&part.logits) {
                        off = off.max(samples_off_by(ours, OUTETTS_KEPT_LOGITS, expected)?);
                    }
                    check(format!("logits of {:.20}", part.text), off, LOGITS_TOL);
                    let sampling = greedy(part.tokens.len() + 1);
                    let (tokens, _) = model.say(&prompt, &sampling, 0)?;
                    let same = tokens.iter().zip(&part.tokens);
                    let same = same.take_while(|(ours, expected)| ours == expected).count();
                    if same < part.tokens.len() || same < tokens.len() {
                        let (Some(&ours), Some(&expected)) =
                            (tokens.get(same), part.tokens.get(same))
                        else {
                            anyhow::bail!("{name}: {:.20} ended after {same} tokens", part.text);
                        };
                        let before = &part.tokens[..same];
                        let logits = model.read(&prompt, before)?.pop().expect("logits");
                        let seen = |token| prompt.contains(&token) || before.contains(&token);
                        let penalty = sampling.repetition_penalty;
                        let tie = apart(&logits, [ours, expected], seen, penalty);
                        // one near tie on another device changes all after it
                        let tol = if device.is_cpu() { 0.0 } else { NEAR_TIE };
                        let what = format!("token {same} of {:.20}, by its score,", part.text);
                        check(what, tie, tol);
                    }
                    codes.extend(model.codes(&part.tokens));
                }
                let samples = model.codec().decode(&codes)?;
                let off = samples_off_by(&samples, said.stride, &said.samples)?;
                check(format!("samples of {:.20}", said.text), off, SAMPLES_TOL);
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[derive(serde::Deserialize)]
struct VoxCpm2Golden {
    clip: VoxCpm2Clip,
    said: Vec<voxcpm2_tiny::Said>,
}

#[derive(serde::Deserialize)]
struct VoxCpm2Clip {
    samples: Vec<f32>,
    rate: u32,
    text: String,
    stride: usize,
    latents: Vec<f32>,
}

#[test]
fn voxcpm2_speaks_as_its_code() -> anyhow::Result<()> {
    // the default f16 cache rounds, and each patch is fed back
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let Some((root, golden)) = goldens::<VoxCpm2Golden>(VOXCPM2_ENV)? else {
        return Ok(());
    };
    let clip = SpeechReference {
        pcm: golden.clip.samples,
        sample_rate: golden.clip.rate,
        text: Some(golden.clip.text),
    };
    let mut failures = Vec::new();
    for device in devices() {
        let model = VoxCpm2::load(&root, DType::F32, &device)?;
        // as in the tiny one, f16 attention can move a later patch by half its size, and so can as much noise the package
        let (tol, patches) = if device.is_cpu() {
            (VOXCPM2_CPU_TOL, usize::MAX)
        } else {
            (VOXCPM2_GPU_TOL, 1)
        };
        let heard = model
            .heard(&clip.pcm, true)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let off = samples_off_by(&heard, golden.clip.stride, &golden.clip.latents)?;
        eprintln!("{device:?}: the clip off by {off}");
        if off > tol {
            failures.push(format!("{device:?}: the clip off by {off}"));
        }
        let setting = voxcpm2_tiny::Setting {
            clip: &clip,
            most: None,
            patches,
            alone: false,
            tol,
        };
        for said in &golden.said {
            failures.extend(voxcpm2_tiny::failures(&model, said, &setting)?);
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[derive(serde::Deserialize)]
struct Zonos3Golden {
    clip: Zonos3Clip,
    said: Vec<zonos3_tiny::Said>,
    most: usize,
}

#[derive(serde::Deserialize)]
struct Zonos3Clip {
    samples: Vec<f32>,
    rate: u32,
    #[serde(flatten)]
    heard: zonos3_tiny::Heard,
}

#[test]
fn zonos3_speaks_as_transformers_does() -> anyhow::Result<()> {
    // the default f16 cache rounds
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let Some((root, golden)) = goldens::<Zonos3Golden>(ZONOS3_ENV)? else {
        return Ok(());
    };
    let Zonos3Clip {
        samples,
        rate,
        heard,
    } = golden.clip;
    let clip = Arc::new(SpeechReference {
        pcm: samples,
        sample_rate: rate,
        text: None,
    });
    let mut failures = Vec::new();
    for device in devices() {
        let model = Zonos3::load(&root, &root.join(CODEC_DIR), &[], DType::F32, &device)?;
        let unlike = zonos3_tiny::heard_unlike(&model, &clip, &heard, ZONOS3_HEARD_TOL)?;
        failures.extend(unlike);
        for said in &golden.said {
            let unlike = zonos3_tiny::failures(&model, said, &heard, golden.most, ZONOS3_TOL)?;
            failures.extend(unlike);
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[derive(serde::Deserialize)]
struct FishS2Golden {
    clip: FishS2Clip,
    strides: fish_s2_tiny::Strides,
    said: Vec<fish_s2_tiny::Said>,
}

#[derive(serde::Deserialize)]
struct FishS2Clip {
    samples: Vec<f32>,
    rate: u32,
    text: String,
    codes: Vec<u32>,
}

/// On the CPU alone: in f32 the model takes 20 GB, and a draw from slightly other logits says something else.
#[test]
fn fish_s2_speaks_as_llama_cpp_does() -> anyhow::Result<()> {
    // the default f16 cache rounds
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let Some((root, golden)) = goldens::<FishS2Golden>(FISH_S2_ENV)? else {
        return Ok(());
    };
    let setting = fish_s2_tiny::Setting {
        clip: Arc::new(SpeechReference {
            pcm: golden.clip.samples,
            sample_rate: golden.clip.rate,
            text: Some(golden.clip.text),
        }),
        codes: &golden.clip.codes,
        strides: &golden.strides,
    };
    let mut failures = Vec::new();
    let pair = fish_s2_gguf::files(&root.join(FISH_S2_GGUF));
    for pair in std::iter::once(None).chain(pair.as_ref().map(Some)) {
        let form = if pair.is_some() { "GGUF" } else { "published" };
        let model = if let Some((text, mmproj)) = pair {
            FishS2::load_gguf(text, mmproj, DType::F32, &Device::Cpu)?
        } else {
            let shards = [1, 2].map(|i| root.join(format!("model-0000{i}-of-00002.safetensors")));
            FishS2::load(&root, &shards, DType::F32, &Device::Cpu)?
        };
        let mut checks = Checks {
            device: form.to_string(),
            tol: FISH_S2_TOL,
            failures: Vec::new(),
        };
        for said in &golden.said {
            fish_s2_tiny::say(&model, said, &setting, None, &mut checks)?;
        }
        failures.extend(checks.failures);
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[derive(serde::Deserialize)]
struct Yue2Part {
    prompt: Vec<u32>,
    tokens: Vec<u32>,
    logits: Vec<f32>,
    chances: Vec<(u32, f32)>,
}

#[derive(serde::Deserialize)]
struct Yue2Strides {
    logits: usize,
    samples: usize,
    latents: usize,
}

#[derive(serde::Deserialize)]
struct Yue2Golden {
    ids: Vec<(String, Vec<u32>)>,
    abc: Yue2Part,
    semantic: Yue2Part,
    seed: u64,
    times: Vec<f64>,
    velocities: Vec<Vec<f32>>,
    latents: Vec<f32>,
    samples: Vec<f32>,
    strides: Yue2Strides,
}

#[test]
fn yue2_sings_as_its_package() -> anyhow::Result<()> {
    // the default f16 cache rounds
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let Some((root, golden)) = goldens::<Yue2Golden>(YUE2_ENV)? else {
        return Ok(());
    };
    let mut failures = Vec::new();
    for device in devices() {
        let (dtype, tol) = if device.is_cpu() {
            (DType::F32, YUE2_CPU_TOL)
        } else {
            (DType::BF16, YUE2_GPU_TOL)
        };
        let model = Yue2::load(&root, &root.join(VAE_DIR), dtype, &device)?;
        let mut checks = speech_drawn::Checks {
            device: format!("{device:?}"),
            tol,
            failures: Vec::new(),
        };
        for (text, ids) in &golden.ids {
            assert_eq!(&model.reader().ids(text)?, ids, "{text}");
        }
        let mut sampling = Yue2Sampling::default();
        (sampling.score.min_tokens, sampling.codes.min_tokens) = (0, 0);
        for (kind, part, draw) in [
            (Written::Score, &golden.abc, sampling.score),
            (Written::Codes, &golden.semantic, sampling.codes),
        ] {
            let logits = yue2_tiny::written(&model, kind, &part.prompt, &part.tokens)?;
            let name = format!("{kind:?}' logits");
            checks.values(&name, &logits, golden.strides.logits, &part.logits)?;
            let chances = kind.chances(logits, &part.tokens, &draw);
            checks.chances(&format!("{kind:?}' chances"), &chances, &part.chances);
        }
        let (prompt, codes) = (&golden.semantic.prompt, &golden.semantic.tokens);
        let shape = (1, codes.len(), yue2_tiny::LATENT);
        let xs = noise(golden.seed, codes.len() * yue2_tiny::LATENT, 3f32.sqrt());
        let xs = Tensor::from_vec(xs, shape, &device)?;
        for (&time, kept) in golden.times.iter().zip(&golden.velocities) {
            let velocity = speech_drawn::values(&model.velocity(prompt, codes, &xs, time)?)?;
            checks.values(
                &format!("velocity at {time}"),
                &velocity,
                golden.strides.latents,
                kept,
            )?;
        }
        let latents = model.latents(
            prompt,
            codes,
            &xs,
            sampling.steps,
            &Watch::stopping(&|| false),
        )?;
        checks.values(
            "latents",
            &speech_drawn::values(&latents)?,
            1,
            &golden.latents,
        )?;
        let latents = Tensor::from_vec(golden.latents.clone(), shape, &device)?;
        let samples = model.vae().decode(&latents, &Watch::stopping(&|| false))?;
        checks.values("samples", &samples, golden.strides.samples, &golden.samples)?;
        failures.extend(checks.failures);
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[derive(serde::Deserialize)]
struct MiniMaxMusic3Golden {
    asked: Vec<(String, String)>,
    prompts: Vec<Vec<u32>>,
    frames: Vec<Vec<u32>>,
    logits: Vec<FrameLogits>,
    states: Vec<f32>,
    condition: Vec<f32>,
    seed: u64,
    steps: usize,
    times: Vec<f64>,
    velocities: Vec<Vec<f32>>,
    latents: Vec<f32>,
    samples: Vec<f32>,
    strides: Yue2Strides,
}

// on the CPU alone: f32 fits no GPU this runs on
#[test]
fn minimax_music3_sings_as_in_diffusers() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let Some((root, golden)) = goldens::<MiniMaxMusic3Golden>(MINIMAX_MUSIC3_ENV)? else {
        return Ok(());
    };
    let device = Device::Cpu;
    let model = MiniMaxMusic3::load(&root, DType::F32, &device)?;
    let mut checks = speech_drawn::Checks {
        device: format!("{device:?}"),
        tol: MINIMAX_MUSIC3_TOL,
        failures: Vec::new(),
    };
    for ((caption, lyrics), ids) in golden.asked.iter().zip(&golden.prompts) {
        assert_eq!(&model.reader().asked(caption, lyrics)?, ids, "{caption}");
    }
    let states = minimax_music3_tiny::written(
        &model,
        &golden.prompts[0],
        &golden.frames,
        &golden.logits,
        golden.strides.logits,
        &mut checks,
    )?;
    let stride = golden.strides.latents;
    checks.values(
        "states",
        &speech_drawn::values(&states)?,
        stride,
        &golden.states,
    )?;
    let [mixed, condition] = minimax_music3_tiny::condition(&model, &states)?;
    checks.values(
        "condition",
        &speech_drawn::values(&condition)?,
        stride,
        &golden.condition,
    )?;
    let latents = condition.dim(1)?;
    let xs = minimax_music3_tiny::channels_first(golden.seed, latents, 3f32.sqrt(), &device)?;
    let conditions = Tensor::cat(&[&condition, &condition.zeros_like()?], 0)?;
    for (&time, kept) in golden.times.iter().zip(&golden.velocities) {
        let there = model.flow().velocities(&xs, &conditions, time)?;
        let there = speech_drawn::values(&there)?;
        checks.values(&format!("velocities at {time}"), &there, stride, kept)?;
    }
    let how = Solve {
        steps: golden.steps,
        guidance: 1.7,
        watch: &Watch::stopping(&|| false),
    };
    let noise = &mut minimax_music3_tiny::normal(golden.seed);
    let windows = model.latents(&mixed, noise, &how)?;
    let drawn = speech_drawn::values(&windows[0])?;
    checks.values("latents", &drawn, 1, &golden.latents)?;
    let given = Tensor::from_vec(golden.latents.clone(), windows[0].shape(), &device)?;
    let samples = model.play(&[given], &Watch::stopping(&|| false))?;
    checks.values("samples", &samples, golden.strides.samples, &golden.samples)?;
    anyhow::ensure!(checks.failures.is_empty(), "{}", checks.failures.join("\n"));
    Ok(())
}
