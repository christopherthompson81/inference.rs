//! Tiny LLaDA, LLaDA-MoE, Dream and RND1 checkpoints with the published config fields and tensor names, against their
//! authors' models and denoising loops. scripts/masked_diffusion_reference.py regenerates the fixtures.

use std::path::Path;
use std::sync::{Arc, Mutex};

use inference::{GgufModelBuilder, Model, ModelDType, TextModelBuilder};
use inference_nn::masked_diffusion::MaskedDiffusionLm;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};
use serde_json::{Value, json};

use crate::tiny_harness::loading_meta;

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/masked_diffusion_tiny"
);
const TOKENIZER_FILES: [&str; 2] = ["tokenizer.json", "tokenizer_config.json"];
const GGUF: &str = "model.gguf";
const LOGIT_TOL: f32 = 2e-4;
// flash attention takes f32 states as f16
const CUDA_LOGIT_TOL: f32 = 1e-2;
// a wrong config must move the logits by this much for the fixture to count as able to see it
const VISIBLE: f32 = 0.05;
// requests enough for some of one length to share a batch
const COPIES: usize = 6;
const LEFT_OUT: &str = "does not apply a request's";

#[derive(serde::Deserialize)]
struct Case {
    generation: Value,
    prompt: Vec<u32>,
    max_tokens: usize,
    /// The bytes each token writes
    tokens: Vec<Vec<u8>>,
}

#[derive(serde::Deserialize)]
struct Golden {
    text: Vec<u32>,
    logits: Vec<Vec<f32>>,
    cases: Vec<Case>,
}

#[derive(Clone, Copy)]
enum Family {
    Llada,
    LladaMoe,
    Dream,
    Rnd1,
}

impl Family {
    fn name(self) -> &'static str {
        match self {
            Self::Llada => "llada",
            Self::LladaMoe => "llada_moe",
            Self::Dream => "dream",
            Self::Rnd1 => "rnd1",
        }
    }

    fn fixture(self, file: &str) -> std::path::PathBuf {
        Path::new(FIXTURES).join(self.name()).join(file)
    }

    fn golden(self) -> anyhow::Result<Golden> {
        Ok(serde_json::from_str(&std::fs::read_to_string(
            self.fixture("golden.json"),
        )?)?)
    }

    /// The checkpoint's model with `edit` merged into its config.
    fn decoder(self, edit: &Value, device: &Device) -> anyhow::Result<MaskedDiffusionLm> {
        let mut config: Value =
            serde_json::from_str(&std::fs::read_to_string(self.fixture("config.json"))?)?;
        for (key, value) in edit.as_object().into_iter().flatten() {
            config[key] = value.clone();
        }
        let config = config.to_string();
        let weights =
            inference_tensor::safetensors::load(self.fixture("model.safetensors"), &Device::Cpu)?;
        let vb = ShardedSafeTensors::wrap(weights, DType::F32, device.clone());
        let meta = loading_meta(device);
        let eager = AttentionImplementation::Eager;
        Ok(match self {
            Self::Llada => {
                use inference_models_llama::llada::{LladaConfig, load};
                load(&LladaConfig::from_json(&config)?, vb, true, meta, eager)?
            }
            Self::LladaMoe => {
                use inference_models_qwen::llada_moe::{LladaMoeConfig, load};
                load(&LladaMoeConfig::from_json(&config)?, vb, true, meta, eager)?
            }
            Self::Dream => {
                use inference_models_qwen::dream::{DreamConfig, load};
                load(&DreamConfig::from_json(&config)?, vb, true, meta, eager)?
            }
            Self::Rnd1 => {
                use inference_models_qwen::rnd1::{Rnd1Config, load};
                load(&Rnd1Config::from_json(&config)?, vb, true, meta, eager)?
            }
        })
    }
}

fn devices() -> Vec<Option<&'static str>> {
    let mut devices = vec![None];
    if cfg!(feature = "cuda") && Device::new_cuda(0).is_ok() {
        devices.push(Some("cuda:0"));
    }
    devices
}

fn copy_tokenizer(to: &Path) -> anyhow::Result<()> {
    for file in TOKENIZER_FILES {
        std::fs::copy(Path::new(FIXTURES).join(file), to.join(file))?;
    }
    Ok(())
}

async fn load(family: Family, generation: &Value, device: Option<&str>) -> anyhow::Result<Model> {
    let dir = tempfile::tempdir()?;
    copy_tokenizer(dir.path())?;
    for file in ["config.json", "model.safetensors"] {
        std::fs::copy(family.fixture(file), dir.path().join(file))?;
    }
    std::fs::write(
        dir.path().join("generation_config.json"),
        generation.to_string(),
    )?;
    let builder = TextModelBuilder::new(dir.path().to_string_lossy()).with_dtype(ModelDType::F32);
    let builder = match device {
        Some(device) => builder.with_device(device),
        None => builder.with_force_cpu(),
    };
    Ok(builder.build().await?)
}

async fn load_gguf(family: Family, device: Option<&str>) -> anyhow::Result<Model> {
    let dir = tempfile::tempdir()?;
    copy_tokenizer(dir.path())?;
    std::fs::copy(family.fixture(GGUF), dir.path().join(GGUF))?;
    let place = dir.path().to_string_lossy();
    let builder = GgufModelBuilder::new(&place, vec![GGUF.to_string()])
        .with_tok_model_id(&place)
        .with_dtype(ModelDType::F32);
    let builder = match device {
        Some(device) => builder.with_device(device),
        None => builder.with_force_cpu(),
    };
    Ok(builder.build().await?)
}

/// The bytes of each token `request` generates.
async fn generate(model: &Model, request: &Value) -> anyhow::Result<Vec<Vec<u8>>> {
    let reply: Value = serde_json::from_str(
        &model
            .completion_json(request.to_string().as_bytes())
            .await?,
    )?;
    let content = reply["choices"][0]["logprobs"]["content"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("no tokens in {reply}"))?;
    content
        .iter()
        .map(|token| Ok(serde_json::from_value(token["bytes"].clone())?))
        .collect()
}

fn greedy_request(case: &Case) -> Value {
    json!({
        "model": "default", "prompt": case.prompt, "max_tokens": case.max_tokens, "temperature": 0.0, "logprobs": 1,
        "ignore_eos": true,
    })
}

async fn check_case(label: &str, model: &Model, case: &Case) -> anyhow::Result<()> {
    let tokens = generate(model, &greedy_request(case)).await?;
    let expected = &case.tokens;
    let wrong = tokens
        .iter()
        .zip(expected)
        .filter(|(ours, theirs)| ours != theirs)
        .count();
    anyhow::ensure!(
        tokens.len() == expected.len() && wrong == 0,
        "{label} {}: {wrong} tokens of {} differ\n{tokens:?}\n{expected:?}",
        case.generation,
        expected.len()
    );
    Ok(())
}

/// Each case alone, then all of them at once.
async fn check_cases(label: &str, model: &Model, cases: &[&Case]) -> anyhow::Result<()> {
    for case in cases {
        check_case(&format!("{label} alone"), model, case).await?;
    }
    let label = format!("{label} together");
    let requests = cases.iter().cycle().take(COPIES * cases.len());
    futures::future::try_join_all(requests.map(|case| check_case(&label, model, case))).await?;
    Ok(())
}

fn logit_difference(model: &MaskedDiffusionLm, golden: &Golden) -> anyhow::Result<f32> {
    let device = inference_nn::model::NormalModel::device(model);
    let count = golden.text.len();
    let ids = Tensor::from_vec(golden.text.clone(), (1, count), device)?;
    let places = Tensor::arange(0u32, u32::try_from(count)?, device)?;
    let logits = model.logits(&ids, &places)?.squeeze(0)?.to_vec2::<f32>()?;
    Ok(logits
        .iter()
        .flatten()
        .zip(golden.logits.iter().flatten())
        .map(|(ours, theirs)| (ours - theirs).abs())
        .fold(0f32, f32::max))
}

fn check_logits(family: Family, wrong: &[Value]) -> anyhow::Result<()> {
    let name = family.name();
    let golden = family.golden()?;
    for place in devices() {
        let (device, tolerance) = match place {
            Some(_) => (Device::new_cuda(0)?, CUDA_LOGIT_TOL),
            None => (Device::Cpu, LOGIT_TOL),
        };
        let off = logit_difference(&family.decoder(&json!({}), &device)?, &golden)?;
        eprintln!("{name} on {device:?}: off by {off:.2e}");
        anyhow::ensure!(off < tolerance, "{name} on {device:?}: off by {off}");
    }
    for edit in wrong {
        let off = logit_difference(&family.decoder(edit, &Device::Cpu)?, &golden)?;
        eprintln!("{name} with {edit}: off by {off:.2e}");
        anyhow::ensure!(
            off > VISIBLE,
            "{name}: {edit} moves the logits by only {off}"
        );
    }
    Ok(())
}

async fn check_family(family: Family) -> anyhow::Result<()> {
    let name = family.name();
    let golden = family.golden()?;
    let mut settings: Vec<&Value> = golden.cases.iter().map(|case| &case.generation).collect();
    settings.dedup();
    for device in devices() {
        let place = device.unwrap_or("cpu");
        for generation in &settings {
            let cases: Vec<&Case> = golden
                .cases
                .iter()
                .filter(|case| case.generation == **generation)
                .collect();
            let model = load(family, generation, device).await?;
            check_cases(&format!("{name} on {place}"), &model, &cases).await?;
            // a GGUF carries no generation config
            if **generation == json!({}) {
                let model = load_gguf(family, device).await?;
                check_cases(&format!("{name} GGUF on {place}"), &model, &cases).await?;
            }
        }
    }
    Ok(())
}

#[test]
fn llada_logits_match_the_reference() -> anyhow::Result<()> {
    check_logits(Family::Llada, &[json!({"rope_theta": 10000.0})])
}

#[test]
fn llada_moe_logits_match_the_reference() -> anyhow::Result<()> {
    check_logits(
        Family::LladaMoe,
        &[
            json!({"rope_theta": 1000000.0}),
            json!({"num_experts_per_tok": 2}),
        ],
    )
}

#[test]
fn dream_logits_match_the_reference() -> anyhow::Result<()> {
    check_logits(Family::Dream, &[json!({"rope_theta": 10000.0})])
}

#[test]
fn rnd1_logits_match_the_reference() -> anyhow::Result<()> {
    check_logits(
        Family::Rnd1,
        &[
            json!({"rope_theta": 10000.0}),
            json!({"norm_topk_prob": false}),
        ],
    )
}

#[tokio::test]
async fn llada_denoises_as_the_reference() -> anyhow::Result<()> {
    check_family(Family::Llada).await
}

#[tokio::test]
async fn llada_moe_denoises_as_the_reference() -> anyhow::Result<()> {
    check_family(Family::LladaMoe).await
}

#[tokio::test]
async fn dream_denoises_as_the_reference() -> anyhow::Result<()> {
    check_family(Family::Dream).await
}

#[tokio::test]
async fn rnd1_denoises_as_the_reference() -> anyhow::Result<()> {
    check_family(Family::Rnd1).await
}

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Log {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The log names what a request asked for and the loop leaves out, and nothing it applies.
#[tokio::test]
async fn options_the_loop_leaves_out_are_logged() -> anyhow::Result<()> {
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt().with_ansi(false);
    let subscriber = subscriber.with_writer(move || writer.clone());
    subscriber.try_init().map_err(anyhow::Error::from_boxed)?;
    for gguf in [false, true] {
        let model = match gguf {
            true => load_gguf(Family::Llada, None).await?,
            false => load(Family::Llada, &json!({}), None).await?,
        };
        let mut request = json!({
            "model": "default", "prompt": [1, 2, 3], "max_tokens": 4, "temperature": 0.7, "top_p": 0.9, "seed": 7,
            "logprobs": 1,
        });
        let logged = || String::from_utf8_lossy(&log.0.lock().unwrap()).into_owned();
        generate(&model, &request).await?;
        anyhow::ensure!(!logged().contains(LEFT_OUT), "{}", logged());
        request["presence_penalty"] = json!(0.5);
        request["logit_bias"] = json!({"5": 2.0});
        generate(&model, &request).await?;
        let expected = format!("{LEFT_OUT} presence_penalty, logit_bias;");
        anyhow::ensure!(logged().contains(&expected), "{}", logged());
        log.0.lock().unwrap().clear();
    }
    Ok(())
}

/// The request's own temperature, filters and seed reach the loop.
#[tokio::test]
async fn sampling_settings_reach_the_loop() -> anyhow::Result<()> {
    for (family, generation) in [
        (Family::Llada, json!({})),
        (Family::Dream, json!({"alg": "entropy", "steps": 12})),
        (Family::Rnd1, json!({})),
    ] {
        let name = family.name();
        let model = load(family, &generation, None).await?;
        let golden = family.golden()?;
        let case = &golden.cases[0];
        let with = |settings: Value| {
            let mut request = greedy_request(case);
            for (key, value) in settings.as_object().into_iter().flatten() {
                request[key] = value.clone();
            }
            request
        };
        let greedy = generate(&model, &with(json!({}))).await?;
        let hot = generate(&model, &with(json!({"temperature": 1.5, "seed": 7}))).await?;
        let again = generate(&model, &with(json!({"temperature": 1.5, "seed": 7}))).await?;
        let other = generate(&model, &with(json!({"temperature": 1.5, "seed": 8}))).await?;
        assert_ne!(greedy, hot, "{name}: the temperature");
        assert_eq!(hot, again, "{name}: the seed");
        assert_ne!(hot, other, "{name}: the seed");
        for filter in [json!({"top_k": 1}), json!({"top_p": 1e-6})] {
            let mut settings = filter.clone();
            settings["temperature"] = json!(1.0);
            settings["seed"] = json!(7);
            let filtered = generate(&model, &with(settings)).await?;
            // the others rank positions by the filtered entropies, which one token leaves at zero
            if matches!(family, Family::Llada) {
                assert_eq!(filtered, greedy, "{name}: {filter}");
            }
            assert_ne!(filtered, hot, "{name}: {filter}");
        }
    }
    Ok(())
}
