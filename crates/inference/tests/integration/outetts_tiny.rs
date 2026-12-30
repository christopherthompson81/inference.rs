//! Tiny OuteTTS 0.2 and 0.3 checkpoints in the published layout with the weights the script drew, against OuteAI's package
//! and transformers (scripts/outetts_tiny_reference.py regenerates the fixture).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use inference::{
    AudioResponseFormat, SpeechGenerationRequest, SpeechGenerationSpec, SpeechLoaderType,
    SpeechModelBuilder,
};
use inference_models_speech::SpeechOptions;
use inference_models_speech::outetts::{
    ADDED_TOKENS, CONFIG, OuteTts, OuteTtsSampling, TOKENIZER, WEIGHTS, chunks,
};
use inference_models_speech::wavtokenizer::WavTokenizer;
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::quantized::{
    GgmlDType, QTensor,
    gguf_file::{self, Value as GgufValue},
};
use inference_tensor::{DType, Tensor, pickle, safetensors};
use serde_json::{Value, json};

use crate::{
    lfm2_bidirectional_tiny::devices,
    speech_drawn::{Weight, drawn, samples_off_by},
    speech_report::keeps_its_word,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/outetts_tiny");
// drawn weights seldom end a text themselves
const SPOKEN: usize = 20;
const CODEC: &str = "decoder_model.pt";
const GGUF_CODEC: &str = "WavTokenizer-Tiny-75-F16.gguf";
// its matrices and kernels are F16
const GGUF_TOL: f32 = 1e-2;
// what llama.cpp's converter calls the codec's modules, in the order it tries them
const GGUF_NAMES: [(&str, &str); 18] = [
    ("codebook_weights", "token_embd.weight"),
    (".scale.weight", ".weight"),
    (".shift.weight", ".bias"),
    ("backbone.embed.", "conv1d."),
    ("backbone.norm.", "token_embd_norm."),
    ("backbone.final_layer_norm.", "output_norm."),
    ("head.out.", "output."),
    ("backbone.convnext.", "convnext."),
    (".gamma", ".gamma.weight"),
    (".dwconv.", ".dw."),
    (".pwconv", ".pw"),
    ("backbone.pos_net.5.", "posnet.5.attn_norm."),
    ("backbone.pos_net.2.norm.", "posnet.2.attn_norm."),
    ("backbone.pos_net.2.proj_out.", "posnet.2.attn_output."),
    ("backbone.pos_net.2.q.", "posnet.2.attn_q."),
    ("backbone.pos_net.2.k.", "posnet.2.attn_k."),
    ("backbone.pos_net.2.v.", "posnet.2.attn_v."),
    ("backbone.pos_net.", "posnet."),
];
// of the largest value
const CPU_TOL: f32 = 1e-4;
const CUDA_TOL: f32 = 5e-3;
// a mistake the script tried must move a value by this part of the largest, but for one that only the CPU can show
const VISIBLE: f32 = 10.0 * CUDA_TOL;
const SUBTLY_VISIBLE: f32 = 3.0 * CPU_TOL;
const SUBTLE: &str = "the approximate GELU";
// every so many of the logits are kept
const KEPT_LOGITS: usize = 211;
const CODES: usize = 4100;
const TIMES: usize = 1001;
const MARKS: [&str; 9] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|text_start|>",
    "<|text_end|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|code_start|>",
    "<|code_end|>",
    "<|text_sep|>",
];
const MARKS_3: [&str; 6] = [
    "<|space|>",
    "<|period|>",
    "<|exclamation_mark|>",
    "<|question_mark|>",
    "<|comma|>",
    "<|double_quote|>",
];

/// What the authors' code said of one part of a text.
#[derive(serde::Deserialize)]
pub struct Part {
    pub text: String,
    pub prompt: Vec<u32>,
    pub tokens: Vec<u32>,
    pub ended: bool,
    pub logits: Vec<Vec<f32>>,
}

#[derive(serde::Deserialize)]
pub struct Said {
    pub text: String,
    pub voice: String,
    pub parts: Vec<Part>,
    pub stride: usize,
    pub samples: Vec<f32>,
}

/// The likeliest tokens, `most` of them.
pub fn greedy(most: usize) -> OuteTtsSampling {
    OuteTtsSampling {
        temperature: 0.0,
        max_tokens: Some(most),
        ..Default::default()
    }
}

pub fn in_voice(voice: &str) -> SpeechOptions {
    SpeechOptions {
        voice: Some(voice.to_string()),
        ..Default::default()
    }
}

#[derive(serde::Deserialize)]
struct Tiny {
    config: Value,
    weights: Vec<Weight>,
    words: Vec<(String, Vec<(String, String)>)>,
    said: Vec<Said>,
}

#[derive(serde::Deserialize)]
struct Golden {
    codec: Vec<Weight>,
    chunks: Vec<(String, Vec<String>)>,
    models: BTreeMap<String, Tiny>,
    wrong: BTreeMap<String, f32>,
}

fn golden() -> anyhow::Result<Golden> {
    let json = std::fs::read_to_string(Path::new(FIXTURES).join("golden.json"))?;
    Ok(serde_json::from_str(&json)?)
}

// the codec as the published GGUF has it: vectors beside a convolution as columns, and one row of each norm for bandwidths
fn write_gguf_codec(path: &Path, golden: &Golden) -> anyhow::Result<()> {
    let mut tensors = Vec::new();
    for (name, tensor) in drawn(&golden.codec)? {
        let stored = GGUF_NAMES
            .iter()
            .fold(name.clone(), |name, (from, to)| name.replace(from, to));
        let rows = name.ends_with(".scale.weight") || name.ends_with(".shift.weight");
        let column = ["conv1d", "posnet", ".dw."]
            .iter()
            .any(|part| stored.contains(part));
        let dtype = if tensor.rank() > 1 && !rows {
            GgmlDType::F16
        } else {
            GgmlDType::F32
        };
        let tensor = match tensor.rank() {
            2 if rows => tensor.get(0)?,
            1 if column => tensor.unsqueeze(1)?,
            _ => tensor,
        };
        tensors.push((stored, QTensor::quantize(&tensor, dtype)?));
    }
    let architecture = GgufValue::String("wavtokenizer-dec".to_string());
    let tensors = tensors.iter().map(|(name, tensor)| (name.as_str(), tensor));
    gguf_file::write(
        &mut std::fs::File::create(path)?,
        &[("general.architecture", &architecture)],
        &tensors.collect::<Vec<_>>(),
    )?;
    Ok(())
}

fn written(dir: &Path, version: &str, golden: &Golden) -> anyhow::Result<()> {
    let tiny = &golden.models[version];
    std::fs::write(dir.join(CONFIG), tiny.config.to_string())?;
    safetensors::save(&drawn(&tiny.weights)?, dir.join(WEIGHTS))?;

    let mut tokenizer: Value = serde_json::from_str(&std::fs::read_to_string(
        Path::new(FIXTURES).join(TOKENIZER),
    )?)?;
    let first = tokenizer["model"]["vocab"]
        .as_object()
        .map_or(0, |v| v.len());
    let marks_3 = if version == "3" { &MARKS_3[..] } else { &[] };
    let added = MARKS
        .iter()
        .map(ToString::to_string)
        .chain((0..CODES).map(|code| format!("<|{code}|>")))
        .chain((0..TIMES).map(|time| format!("<|t_{}.{:02}|>", time / 100, time % 100)))
        .chain(marks_3.iter().map(ToString::to_string))
        .zip(first..)
        .collect::<Vec<_>>();
    tokenizer["added_tokens"] = added
        .iter()
        .map(|(token, id)| {
            json!({"id": id, "content": token, "single_word": false, "lstrip": false, "rstrip": false,
                   "normalized": false, "special": true})
        })
        .collect();
    std::fs::write(dir.join(TOKENIZER), tokenizer.to_string())?;
    std::fs::write(
        dir.join(ADDED_TOKENS),
        serde_json::to_string(&added.into_iter().collect::<HashMap<_, _>>())?,
    )?;

    let codec = drawn(&golden.codec)?;
    let codec = codec
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect::<Vec<(&str, &Tensor)>>();
    let file = std::fs::File::create(dir.join(CODEC))?;
    pickle::write_pth(file, Some("model_state_dict"), &codec)?;
    Ok(())
}

#[test]
fn each_part_and_the_whole_match_the_published_code() -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden()?;
    for (mistake, &by) in &golden.wrong {
        let floor = if mistake.starts_with(SUBTLE) {
            SUBTLY_VISIBLE
        } else {
            VISIBLE
        };
        anyhow::ensure!(by > floor, "the fixture hides {mistake}: {by}");
    }
    for (text, expected) in &golden.chunks {
        assert_eq!(&chunks(text), expected);
    }
    let mut failures = Vec::new();
    for (version, tiny) in &golden.models {
        let root = tempfile::tempdir()?;
        written(root.path(), version, &golden)?;
        let gguf = root.path().join(GGUF_CODEC);
        write_gguf_codec(&gguf, &golden)?;
        for device in devices() {
            let tol = if device.is_cpu() { CPU_TOL } else { CUDA_TOL };
            let mut check = |what: String, off: f32, tol: f32| {
                eprintln!("0.{version}, {device:?}: {what} off by {off}");
                if off > tol {
                    failures.push(format!("0.{version}, {device:?}: {what} off by {off}"));
                }
            };
            let gguf = WavTokenizer::load(&gguf, &device)?;
            let model = OuteTts::load(root.path(), &root.path().join(CODEC), DType::F32, &device)?;
            for (text, expected) in &tiny.words {
                let words = model.version().words(text);
                let words = words.into_iter().map(|word| (word.word, word.after));
                assert_eq!(&words.collect::<Vec<_>>(), expected, "0.{version}: {text}");
            }
            for said in &tiny.said {
                let options = in_voice(&said.voice);
                let voice = model.voice(&options)?;
                let mut codes = Vec::new();
                for part in &said.parts {
                    let prompt = model.prompt(&part.text, voice)?;
                    assert_eq!(prompt, part.prompt, "0.{version}: {}", part.text);
                    let (_, before) = part.tokens.split_last().expect("some tokens");
                    let logits = model.read(&prompt, before)?;
                    for (i, (ours, expected)) in logits.iter().zip(&part.logits).enumerate() {
                        let off = samples_off_by(ours, KEPT_LOGITS, expected)?;
                        check(format!("logits {i}"), off, tol);
                    }
                    let (tokens, ended) = model.say(&prompt, &greedy(part.tokens.len()), 0)?;
                    assert_eq!((&tokens, ended), (&part.tokens, part.ended), "{device:?}");
                    codes.extend(model.codes(&tokens));
                }
                let samples = model.codec().decode(&codes)?;
                let off = samples_off_by(&samples, said.stride, &said.samples)?;
                check("samples".to_string(), off, tol);
                let off = samples_off_by(&gguf.decode(&codes)?, said.stride, &said.samples)?;
                check("the GGUF codec's samples".to_string(), off, GGUF_TOL);
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[tokio::test]
async fn it_is_detected_and_speaks_through_the_engine() -> anyhow::Result<()> {
    let golden = golden()?;
    for (version, spoken, refused) in [("2", "English", "fr"), ("3", "German", "Klingon")] {
        let root = tempfile::tempdir()?;
        written(root.path(), version, &golden)?;
        if version == "3" {
            std::fs::remove_file(root.path().join(CODEC))?;
            write_gguf_codec(&root.path().join(GGUF_CODEC), &golden)?;
        }
        let dir = root.path().to_string_lossy().to_string();
        let model = SpeechModelBuilder::new(dir, SpeechLoaderType::OuteTts)
            .with_force_cpu()
            .with_generation(SpeechGenerationSpec {
                max_tokens: Some(SPOKEN),
                ..Default::default()
            })
            .build()
            .await?;
        let request = |text: &str, language: &str| SpeechGenerationRequest {
            language: Some(language.to_string()),
            seed: Some(1),
            ..SpeechGenerationRequest::new(text, AudioResponseFormat::Pcm)
        };
        let said = model.generate_speech(request("Boats.", spoken)).await?;
        assert!(said.content_type.contains("rate=24000"));
        assert!(!said.bytes.is_empty());
        let again = model.generate_speech(request("Boats.", spoken)).await?;
        assert_eq!(said.bytes, again.bytes);
        let takes = keeps_its_word(&model, request("Boats.", spoken)).await?;
        assert_eq!(takes.default_voice.as_deref(), Some("en_male_1"));
        assert!(
            model
                .generate_speech(request("Boats.", refused))
                .await
                .is_err()
        );
        let cyrillic = "\u{43b}\u{43e}\u{434}\u{43a}\u{438}";
        assert!(
            model
                .generate_speech(request(cyrillic, spoken))
                .await
                .is_err()
        );
    }
    Ok(())
}
