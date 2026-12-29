//! A tiny Nemotron 3.5 Decision, a Ministral 3 whose prompt is bidirectional and ends in the mask it fills in, against
//! NVIDIA's own code (scripts/nemotron_decision_tiny_reference.py regenerates the fixture).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use inference::{
    DecisionAnswer, DecisionRequest, GgufModelBuilder, IsqType, LogitsOutput, Model, ModelDType,
    PagedAttentionMetaBuilder, PromptInput, PromptLogitsRequest, TextModelBuilder,
};
use inference_models_llama::mistral;
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::Device;
use inference_tensor::quantized::gguf_file::Content;
use serde_json::{Value, json};

use crate::small_vlm_tiny::copied;
use crate::tiny_harness::convert_hf_to_gguf_tempdir;

#[path = "../support/traces.rs"]
mod traces;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/nemotron_decision_tiny"
);
const GOLDEN: &str = "golden.json";
const GGUF: &str = "model.gguf";
const CONVERTED: &str = "converted.gguf";
const UQFF: &str = "model.uqff";
const SETTINGS: &str = "decision.json";
const CPU_TOL: f64 = 2e-3;
const GPU_TOL: f64 = 3e-2;
// what the matrix cores' f16 products leave: 6.3e-2 on a Radeon 780M, 1.2e-3 without them
const VULKAN_TOL: f64 = 0.1;
const UQFF_TOL: f64 = 1e-3;
// the least a mistake moves an option's logit against the first option's
const VISIBLE: f64 = 1.0;
// far under every prompt of the fixture
const SMALL_CHUNK: usize = 64;
const ORDINARY_CLASS: &str = "Ministral3ForCausalLM";
const COMPLETION: &[u8] = br#"{"model": "default", "prompt": "Hello", "max_tokens": 4}"#;
// 256 levels in the fixture's byte tokens
const MOST_LEVELS_CONTEXT: usize = 16384;
const PROMPT: [u32; 6] = [120, 121, 122, 123, 124, 125];
const OTHER_LAST: u32 = 126;

#[derive(serde::Deserialize)]
struct Golden {
    cases: Vec<Case>,
    wrong: BTreeMap<String, f64>,
}

#[derive(serde::Deserialize)]
struct Case {
    request: Value,
    questions: HashMap<String, Expected>,
}

#[derive(serde::Deserialize)]
struct Expected {
    ids: Vec<u32>,
    logits: Vec<f64>,
    answer: Value,
}

fn golden() -> anyhow::Result<Golden> {
    let golden = std::fs::read_to_string(Path::new(FIXTURE).join(GOLDEN))?;
    Ok(serde_json::from_str(&golden)?)
}

fn devices() -> Vec<&'static str> {
    let mut devices = vec!["cpu"];
    if cfg!(feature = "cuda") && Device::new_cuda(0).is_ok() {
        devices.push("cuda:0");
    }
    #[cfg(feature = "vulkan")]
    if Device::new_vulkan(0).is_ok() {
        devices.push("vulkan:0");
    }
    devices
}

fn request(value: Value) -> anyhow::Result<DecisionRequest> {
    Ok(serde_json::from_value(value)?)
}

/// Each option's logit against the first one's, as the answer's probabilities give it.
fn margins(answer: &DecisionAnswer) -> Vec<f64> {
    let probabilities = match answer {
        DecisionAnswer::Noul { noul } => vec![1.0 - noul, *noul],
        DecisionAnswer::Choice { probabilities, .. }
        | DecisionAnswer::Choices { probabilities, .. }
        | DecisionAnswer::Score { probabilities, .. } => probabilities.values().copied().collect(),
        other => panic!("no options in {other:?}"),
    };
    let first = probabilities[0].ln();
    probabilities.iter().map(|p| p.ln() - first).collect()
}

/// The furthest a number of `answer` is from the same one of `expected`, whose other values must be equal.
fn apart(answer: &Value, expected: &Value) -> anyhow::Result<f64> {
    Ok(match (answer, expected) {
        (Value::Number(a), Value::Number(b)) if b.is_f64() => {
            (a.as_f64().unwrap_or(f64::NAN) - b.as_f64().unwrap_or(f64::NAN)).abs()
        }
        (Value::Object(a), Value::Object(b)) => {
            anyhow::ensure!(a.len() == b.len(), "{answer} vs {expected}");
            let mut most = 0.0;
            for (key, value) in a {
                let other = b.get(key).unwrap_or(&Value::Null);
                most = f64::max(most, apart(value, other)?);
            }
            most
        }
        _ => {
            anyhow::ensure!(answer == expected, "{answer} vs {expected}");
            0.0
        }
    })
}

/// The furthest a margin or an answer of the golden cases is off, over every question.
async fn off(model: &Model, golden: &Golden) -> anyhow::Result<f64> {
    let mut most = 0.0f64;
    for case in &golden.cases {
        let decided = model.decide(request(case.request.clone())?).await?;
        let read = case.questions.values().map(|q| q.ids.len()).sum::<usize>();
        anyhow::ensure!(
            decided.usage.input_tokens as usize == read,
            "{:?}",
            decided.usage
        );
        let asked = case.request["questions"].as_object();
        anyhow::ensure!(asked.is_some_and(|asked| decided.answers.keys().eq(asked.keys())));
        for (name, expected) in &case.questions {
            let answer = &decided.answers[name];
            let theirs = expected.logits.iter().map(|x| x - expected.logits[0]);
            for (ours, theirs) in margins(answer).into_iter().zip(theirs) {
                most = most.max((ours - theirs).abs());
            }
            most = most.max(apart(&serde_json::to_value(answer)?, &expected.answer)?);
        }
    }
    Ok(most)
}

/// The fixture, taking prompts of up to `most` tokens.
fn with_limit(most: usize) -> anyhow::Result<tempfile::TempDir> {
    let checkpoint = copied(Path::new(FIXTURE), false)?;
    for (file, key, value) in [
        (SETTINGS, "max_input_tokens", most),
        ("config.json", "max_position_embeddings", 2 * most),
    ] {
        let path = checkpoint.path().join(file);
        let mut settings: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
        settings[key] = json!(value);
        std::fs::write(&path, settings.to_string())?;
    }
    Ok(checkpoint)
}

enum Files<'a> {
    Safetensors(&'a Path),
    Gguf(&'a Path, &'a str),
}

async fn load(files: Files<'_>, device: &str, chunk: Option<usize>) -> anyhow::Result<Model> {
    macro_rules! built {
        ($builder:expr) => {{
            let mut builder = $builder.with_dtype(ModelDType::F32).with_device(device);
            if let Some(chunk) = chunk {
                builder = builder
                    .with_max_prefill_chunk_tokens(chunk)
                    // a lone prompt's chunk is bounded by the step alone
                    .with_max_num_batched_tokens(chunk)
                    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
            }
            builder.build().await?
        }};
    }
    Ok(match files {
        Files::Safetensors(dir) => built!(TextModelBuilder::new(dir.to_string_lossy())),
        Files::Gguf(dir, name) => {
            built!(GgufModelBuilder::new(dir.to_string_lossy(), vec![name]))
        }
    })
}

#[tokio::test]
async fn questions_are_answered_as_published() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden()?;
    for (mistake, by) in &golden.wrong {
        anyhow::ensure!(*by > VISIBLE, "the fixture hides {mistake}: {by}");
    }
    let fixture = Path::new(FIXTURE);
    let mut failures = Vec::new();
    for gguf in [false, true] {
        for device in devices() {
            let tol = match device {
                "cpu" => CPU_TOL,
                "vulkan:0" => VULKAN_TOL,
                _ => GPU_TOL,
            };
            // a prompt may not be cut into chunks, whatever the scheduler is told
            for chunk in [None, Some(SMALL_CHUNK)] {
                let files = match gguf {
                    true => Files::Gguf(fixture, GGUF),
                    false => Files::Safetensors(fixture),
                };
                let model = load(files, device, chunk).await?;
                let off = off(&model, &golden).await?;
                eprintln!("gguf={gguf} {device} chunk={chunk:?}: off by {off}");
                if off.is_nan() || off > tol {
                    failures.push(format!("gguf={gguf} {device} chunk={chunk:?}: {off}"));
                }
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[tokio::test]
async fn a_request_the_authors_refuse_is_refused() -> anyhow::Result<()> {
    let checkpoint = with_limit(MOST_LEVELS_CONTEXT)?;
    let model = load(Files::Safetensors(checkpoint.path()), "cpu", None).await?;
    let noul = || json!({"type": "noul", "instructions": "Is it?"});
    let choice =
        |criteria: Value| json!({"type": "choice", "instructions": "Which?", "criteria": criteria});
    let score = |levels: usize| json!({"type": "score", "instructions": "How?", "criteria": vec!["level"; levels]});
    let asked = |question: Value| json!({"state": "x", "questions": {"q": question}});
    let many = |n: usize| {
        (0..n)
            .map(|i| (format!("q{i}"), noul()))
            .collect::<HashMap<_, _>>()
    };
    let refused = [
        ("at least 2 options", asked(choice(json!({"only": null})))),
        (
            "at least 2 options",
            asked(choice(json!({"a": null, "": null}))),
        ),
        ("levels", asked(score(1))),
        ("levels", asked(score(257))),
        (
            "only describe",
            asked(json!({"type": "noul", "instructions": "", "criteria": {"maybe": "x"}})),
        ),
        (
            "`instructions` must be given",
            asked(json!({"type": "noul"})),
        ),
        (
            "needs a name",
            json!({"state": "x", "questions": {"": noul()}}),
        ),
        ("at most 512", json!({"state": "x", "questions": many(513)})),
        (
            "`assets`",
            json!({"state": "x", "questions": {"q": noul()}, "assets": {"a": "b"}}),
        ),
        (
            "no place for images",
            json!({"state": "x", "questions": {"q": noul()}, "images": ["data:,x"]}),
        ),
    ];
    for (why, body) in refused {
        let error = model.decide(request(body)?).await.err();
        let error = error.map(|e| format!("{e:?}")).unwrap_or_default();
        anyhow::ensure!(error.contains(why), "`{why}` is not in `{error}`");
    }
    let error = model.completion_json(COMPLETION).await.err();
    anyhow::ensure!(
        format!("{error:?}").contains("answers decisions"),
        "a decision model generates no text: {error:?}"
    );
    // and still answers, up to its most levels and with an empty `assets`
    model.decide(request(asked(score(256)))?).await?;
    let empty = json!({"state": "x", "questions": {"q": noul()}, "assets": {}});
    model.decide(request(empty)?).await?;
    Ok(())
}

#[tokio::test]
async fn a_prompt_may_be_as_long_as_the_limit_and_no_longer() -> anyhow::Result<()> {
    let golden = golden()?;
    let case = &golden.cases[0];
    let name = "refund";
    let length = case.questions[name].ids.len();
    let body = json!({
        "state": case.request["state"],
        "questions": {name: case.request["questions"][name]},
    });
    for (most, fits) in [(length, true), (length - 1, false)] {
        let checkpoint = with_limit(most)?;
        let model = load(Files::Safetensors(checkpoint.path()), "cpu", None).await?;
        let decided = model.decide(request(body.clone())?).await;
        anyhow::ensure!(
            decided.is_ok() == fits,
            "{length} tokens under a limit of {most}: {decided:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_decision_model_reloads_from_its_uqff() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden()?;
    let written = tempfile::tempdir()?;
    let builder = |dir: &Path| {
        TextModelBuilder::new(dir.to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
    };
    let quantized = builder(Path::new(FIXTURE))
        .with_isq(IsqType::Q8_0)
        .write_uqff(written.path().join(UQFF))
        .build()
        .await?;
    let files = traces::published_uqff(Path::new(FIXTURE), written.path())?;
    let reloaded = builder(written.path()).from_uqff(files).build().await?;
    for case in &golden.cases {
        let before = quantized.decide(request(case.request.clone())?).await?;
        let after = reloaded.decide(request(case.request.clone())?).await?;
        for (name, answer) in &before.answers {
            let pairs = margins(answer)
                .into_iter()
                .zip(margins(&after.answers[name]));
            for (a, b) in pairs {
                anyhow::ensure!((a - b).abs() < UQFF_TOL, "{name}: {a} vs {b}");
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn our_converter_writes_what_llama_cpp_does() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let written = convert_hf_to_gguf_tempdir(Path::new(FIXTURE), CONVERTED, "pixtral")?;
    let model = load(Files::Gguf(written.path(), CONVERTED), "cpu", None).await?;
    let off = off(&model, &golden()?).await?;
    anyhow::ensure!(off < CPU_TOL, "off by {off}");

    let read = |path: &Path| -> anyhow::Result<Content> {
        Ok(Content::read(&mut std::fs::File::open(path)?)?)
    };
    let theirs = read(&Path::new(FIXTURE).join(GGUF))?;
    let ours = read(&written.path().join(CONVERTED))?;
    for (key, value) in &theirs.metadata {
        let model_card = key.starts_with("general.");
        anyhow::ensure!(
            model_card || format!("{:?}", ours.metadata.get(key)) == format!("{:?}", Some(value)),
            "{key}: {:?}",
            ours.metadata.get(key)
        );
    }
    Ok(())
}

/// The fixture as an ordinary Ministral 3, with what `is_causal` its config has.
fn ordinary(is_causal: Option<bool>) -> anyhow::Result<tempfile::TempDir> {
    let checkpoint = copied(Path::new(FIXTURE), false)?;
    let path = checkpoint.path().join("config.json");
    let mut config: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    config["architectures"] = json!([ORDINARY_CLASS]);
    match is_causal {
        Some(is_causal) => config["is_causal"] = json!(is_causal),
        None => {
            config
                .as_object_mut()
                .expect("a config is an object")
                .remove("is_causal");
        }
    }
    std::fs::write(&path, config.to_string())?;
    for name in [SETTINGS, "decision_template.jinja"] {
        std::fs::remove_file(checkpoint.path().join(name))?;
    }
    Ok(checkpoint)
}

/// How far the logits of the prompt's first token move when its last token changes.
async fn first_row_shift(model: &Model) -> anyhow::Result<f32> {
    let mut rows = Vec::new();
    for last in [PROMPT[PROMPT.len() - 1], OTHER_LAST] {
        let mut prompt = PROMPT.to_vec();
        prompt[PROMPT.len() - 1] = last;
        let scored = model
            .prompt_logits(PromptLogitsRequest {
                reference: None,
                record_from: None,
                decode_from: None,
                model: None,
                prompt: PromptInput::Tokens(prompt),
                output: LogitsOutput::Logits,
                audio: Vec::new(),
            })
            .await?;
        let logits = scored.logits.expect("the request asked for logits");
        rows.push(logits[..scored.vocab_size].to_vec());
    }
    let moved = rows[0].iter().zip(&rows[1]).map(|(a, b)| (a - b).abs());
    Ok(moved.fold(0.0, f32::max))
}

#[tokio::test]
async fn an_ordinary_ministral_3_stays_causal() -> anyhow::Result<()> {
    let decision = load(Files::Safetensors(Path::new(FIXTURE)), "cpu", None).await?;
    let shift = first_row_shift(&decision).await?;
    anyhow::ensure!(f64::from(shift) > VISIBLE, "the decision prompt is causal");
    for is_causal in [None, Some(true)] {
        let checkpoint = ordinary(is_causal)?;
        let gguf = convert_hf_to_gguf_tempdir(checkpoint.path(), CONVERTED, "pixtral")?;
        for device in devices() {
            for chunk in [None, Some(SMALL_CHUNK)] {
                for files in [
                    Files::Safetensors(checkpoint.path()),
                    Files::Gguf(gguf.path(), CONVERTED),
                ] {
                    let model = load(files, device, chunk).await?;
                    let shift = first_row_shift(&model).await?;
                    anyhow::ensure!(shift == 0.0, "{device}: a first row moved {shift}");
                    model.completion_json(COMPLETION).await?;
                }
            }
        }
    }
    // the configs other models build the decoder from
    anyhow::ensure!(mistral::Config::default().is_causal.is_none());
    Ok(())
}
