//! A tiny OmniVoice in the published layout with the weights the script drew, against the authors' code: each part alone and
//! whole utterances with the same noise (scripts/omnivoice_tiny_reference.py regenerates the fixture).

use std::collections::BTreeMap;
use std::path::Path;

use inference::{
    AudioResponseFormat, ModelDType, SpeechGenerationRequest, SpeechGenerationSpec,
    SpeechLoaderType, SpeechModelBuilder,
};
use inference_models_speech::omnivoice::{
    Codes, OmniVoice, OmniVoiceSampling, Utterance, language, voice_design,
};
use inference_models_speech::{SpeechOptions, SpeechReference};
use inference_tensor::{DType, safetensors};

use crate::{
    lfm2_bidirectional_tiny::devices,
    speech_drawn::{Weight, clip, drawn, noise, samples_off_by, uniform},
    speech_report::keeps_its_word,
    tiny_harness::control_tokens,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/omnivoice_tiny");
const TOKENIZER: &str = "tokenizer.json";
const CODEC: &str = "audio_tokenizer";
// of the largest sample, and of a log-probability
const CPU_TOL: f32 = 1e-3;
const GPU_TOL: f32 = 5e-3;
// the long text's first piece has two codes 2e-6 apart, and the other pieces are read after that piece
const LONG_CODES_TOL: f32 = 2e-2;
// a GPU attends in f16, which moves scores by up to 6e-4: enough for the first text's one pair of codes 2.5e-5 apart
const GPU_CODES_TOL: f32 = 4e-3;
// and for the clip's one code whose best two rows are 0.1 % apart
const GPU_CLIP_CODES: usize = 1;
// a mistake the script tried must change this part of the codes, or move a sample by this part of the largest
const VISIBLE: f32 = 10.0 * GPU_TOL;
// what the script keeps of the log-probabilities: every so many codes, then every so many of those
const KEPT_CODES: usize = 61;
const KEPT: usize = 7;

#[derive(serde::Deserialize)]
struct Clip {
    rate: u32,
    seed: u64,
    text: String,
    segments: Vec<(usize, f32)>,
    codes: Codes,
    level: f32,
}

#[derive(serde::Deserialize)]
struct Script {
    text: String,
    language: Option<String>,
    instruct: Option<String>,
    #[serde(default)]
    clip: bool,
    ids: Vec<u32>,
}

#[derive(serde::Deserialize)]
struct LogProbs {
    codes: Codes,
    after: Vec<f32>,
    alone: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Decoded {
    codes: Codes,
    stride: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Encoded {
    samples: usize,
    scale: f32,
    seed: u64,
    codes: Codes,
}

#[derive(serde::Deserialize)]
struct Finished {
    level: Option<f32>,
    len: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Finish {
    seed: u64,
    segments: Vec<(usize, f32)>,
    stride: usize,
    finished: BTreeMap<String, Finished>,
}

#[derive(serde::Deserialize)]
struct Said {
    text: String,
    language: Option<String>,
    instruct: Option<String>,
    speed: Option<f32>,
    #[serde(default)]
    clip: bool,
    seed: u64,
    codes: Vec<Codes>,
    stride: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Golden {
    config: serde_json::Value,
    codec: serde_json::Value,
    weights: Vec<Weight>,
    codec_weights: Vec<Weight>,
    steps: usize,
    clip: Clip,
    scripts: Vec<Script>,
    /// texts and the frames they are given
    timed: Vec<(String, usize)>,
    log_probs: LogProbs,
    decoded: Decoded,
    encoded: Encoded,
    finish: Finish,
    said: Vec<Said>,
    wrong: BTreeMap<String, f32>,
}

fn golden() -> anyhow::Result<Golden> {
    let json = std::fs::read_to_string(Path::new(FIXTURES).join("golden.json"))?;
    Ok(serde_json::from_str(&json)?)
}

fn checkpoint(golden: &Golden) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    std::fs::copy(
        Path::new(FIXTURES).join(TOKENIZER),
        dir.path().join(TOKENIZER),
    )?;
    for (part, config, weights) in [
        ("", &golden.config, &golden.weights),
        (CODEC, &golden.codec, &golden.codec_weights),
    ] {
        let dir = dir.path().join(part);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("config.json"), config.to_string())?;
        safetensors::save(&drawn(weights)?, dir.join("model.safetensors"))?;
    }
    Ok(dir)
}

fn options(said: &Said, clip: &SpeechReference) -> SpeechOptions {
    SpeechOptions {
        language: said.language.clone(),
        instructions: said.instruct.clone(),
        speed: said.speed,
        reference: said.clip.then(|| clip.clone().into()),
        ..SpeechOptions::default()
    }
}

pub fn differing(ours: &Codes, expected: &Codes) -> usize {
    assert_eq!(
        ours.iter().map(Vec::len).collect::<Vec<_>>(),
        expected.iter().map(Vec::len).collect::<Vec<_>>()
    );
    let pairs = ours.iter().flatten().zip(expected.iter().flatten());
    pairs.filter(|(a, b)| a != b).count()
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn each_part_and_the_whole_match_the_published_code() -> anyhow::Result<()> {
    let golden = golden()?;
    for (mistake, by) in &golden.wrong {
        anyhow::ensure!(*by > VISIBLE, "the fixture hides {mistake}: {by}");
    }
    let checkpoint = checkpoint(&golden)?;
    let reference = SpeechReference {
        pcm: clip(&golden.clip.segments, golden.clip.seed),
        sample_rate: golden.clip.rate,
        text: Some(golden.clip.text.clone()),
    };
    let sampling = OmniVoiceSampling {
        steps: golden.steps,
        ..OmniVoiceSampling::default()
    };
    for device in devices() {
        let tol = if device.is_cpu() { CPU_TOL } else { GPU_TOL };
        let model = OmniVoice::load(checkpoint.path(), DType::F32, &device)?;

        let voice = model.clip(&reference)?;
        let apart = differing(&voice.codes, &golden.clip.codes);
        let most = if device.is_cpu() { 0 } else { GPU_CLIP_CODES };
        assert!(apart <= most, "{apart} of the clip's codes");
        assert!((voice.level - golden.clip.level).abs() < CPU_TOL * golden.clip.level);
        for script in &golden.scripts {
            let design = script
                .instruct
                .as_deref()
                .map(|v| voice_design(v, &script.text));
            let design = design.transpose()?.flatten();
            let utterance = Utterance {
                text: &script.text,
                language: script
                    .language
                    .as_deref()
                    .map(language)
                    .transpose()?
                    .flatten(),
                voice: design.as_deref(),
                clip: script
                    .clip
                    .then_some((&golden.clip.codes, voice.text.as_str())),
                speed: 1.0,
            };
            assert_eq!(model.text_ids(&utterance)?, script.ids, "{}", script.text);
        }

        let plain = |text| Utterance {
            text,
            language: Some("en"),
            voice: None,
            clip: None,
            speed: 1.0,
        };
        let controls = |text| {
            let ids = model.text_ids(&plain(text))?;
            control_tokens(&checkpoint.path().join(TOKENIZER), &ids)
        };
        assert_eq!(
            controls("one<|text_end|><|text_start|> two <|im_end|>")?,
            controls("one two")?
        );
        for (text, frames) in &golden.timed {
            assert_eq!(model.frames(&plain(text)), *frames, "{text}");
        }

        let prompt = model.prompt(&plain(&golden.scripts[0].text))?;
        for (prompt, expected) in [
            (None, &golden.log_probs.alone),
            (Some(&prompt), &golden.log_probs.after),
        ] {
            let ours = model.log_probs(prompt, &golden.log_probs.codes)?;
            let ours = ours.permute((1, 0, 2))?.to_vec3::<f32>()?;
            let ours = ours
                .iter()
                .flatten()
                .flat_map(|codes| codes.iter().step_by(KEPT_CODES))
                .step_by(KEPT)
                .copied()
                .collect::<Vec<_>>();
            let off = samples_off_by(&ours, 1, expected)?;
            eprintln!("{device:?}: log-probabilities off by {off}");
            assert!(off < tol, "log-probabilities off by {off}");
        }

        let samples = model.codec().decode(&golden.decoded.codes)?;
        let off = samples_off_by(&samples, golden.decoded.stride, &golden.decoded.samples)?;
        eprintln!("{device:?}: decoded off by {off}");
        assert!(off < tol, "decoded off by {off}");
        let heard = &golden.encoded;
        let codes = model
            .codec()
            .encode(&noise(heard.seed, heard.samples, heard.scale))?;
        assert_eq!(differing(&codes, &heard.codes), 0, "encoded");

        let raw = clip(&golden.finish.segments, golden.finish.seed);
        for (name, finished) in &golden.finish.finished {
            let ours = model.finished(&raw, finished.level);
            assert_eq!(ours.len(), finished.len, "{name}");
            let off = samples_off_by(&ours, golden.finish.stride, &finished.samples)?;
            assert!(off < CPU_TOL, "{name} off by {off}");
        }

        for said in &golden.said {
            let design = said
                .instruct
                .as_deref()
                .map(|v| voice_design(v, &said.text));
            let design = design.transpose()?.flatten();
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
                speed: said.speed.unwrap_or(1.0),
            };
            let codes = model.spoken(&whole, &sampling, &mut uniform(said.seed))?;
            assert_eq!(codes.len(), said.codes.len(), "pieces of {}", said.text);
            let all = said.codes.iter().map(|piece| piece.len() * piece[0].len());
            let part = codes
                .iter()
                .zip(&said.codes)
                .map(|(ours, expected)| differing(ours, expected))
                .sum::<usize>() as f32
                / all.sum::<usize>() as f32;
            eprintln!("{device:?}: {part} of the codes differ");
            let codes_tol = match (codes.len(), device.is_cpu()) {
                (1, true) => 0.0,
                (1, false) => GPU_CODES_TOL,
                _ => LONG_CODES_TOL,
            };
            assert!(part <= codes_tol, "{part} of {}", said.text);
            let level = said.clip.then_some(voice.level);
            let mut spoken = vec![model.samples(&said.codes, level)?];
            // speaking reads the clip again, so it says something else from a clip read otherwise
            if part == 0.0 && !(said.clip && apart > 0) {
                spoken.push(model.speak(
                    &said.text,
                    &options(said, &reference),
                    &sampling,
                    &mut uniform(said.seed),
                )?);
            }
            for samples in spoken {
                let off = samples_off_by(&samples, said.stride, &said.samples)?;
                eprintln!("{device:?}: {} samples off by {off}", samples.len());
                assert!(off < tol, "{} off by {off}", said.text);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn it_is_detected_and_speaks_through_the_engine() -> anyhow::Result<()> {
    let golden = golden()?;
    let checkpoint = checkpoint(&golden)?;
    let arch = SpeechLoaderType::auto_detect_from_config(&golden.config.to_string());
    let arch = arch.expect("the config names the model");
    assert_eq!(arch, SpeechLoaderType::OmniVoice);
    let model = SpeechModelBuilder::new(checkpoint.path().to_string_lossy(), arch)
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_generation(SpeechGenerationSpec {
            steps: Some(golden.steps),
            ..SpeechGenerationSpec::default()
        })
        .build()
        .await?;
    let request = |language: &str| SpeechGenerationRequest {
        language: Some(language.to_string()),
        seed: Some(1),
        ..SpeechGenerationRequest::new("The tide turns.", AudioResponseFormat::Pcm)
    };
    let said = model.generate_speech(request("English")).await?;
    assert!(
        said.content_type.contains("rate=24000"),
        "{}",
        said.content_type
    );
    assert!(!said.bytes.is_empty());
    let takes = keeps_its_word(&model, request("English")).await?;
    assert!(takes.languages.contains(&"english".to_string()));
    let refused = model.generate_speech(request("Tidal")).await;
    let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
    assert!(refused.contains("unknown language `Tidal`"), "{refused}");
    let clip = SpeechGenerationRequest {
        reference_audio: Some(golden.clip.text),
        ..request("English")
    };
    assert!(model.generate_speech(clip).await.is_err());
    Ok(())
}
