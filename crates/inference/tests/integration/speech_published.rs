//! Published speech models against their authors' code, each when its variable names a checkpoint its reference script wrote
//! goldens in with `--published`.

use std::path::{Path, PathBuf};

use inference_models_speech::SpeechReference;
use inference_models_speech::omnivoice::{
    Codes, OmniVoice, OmniVoiceSampling, Utterance, language, voice_design,
};
use inference_tensor::DType;
use serde::de::DeserializeOwned;

use crate::{
    lfm2_bidirectional_tiny::devices,
    omnivoice_tiny::differing,
    speech_drawn::{samples_off_by, uniform},
};

const OMNIVOICE_ENV: &str = "INFERENCE_TEST_OMNIVOICE";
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
