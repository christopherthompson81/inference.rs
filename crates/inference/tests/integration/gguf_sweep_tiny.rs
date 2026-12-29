//! Every tiny generative checkpoint as a GGUF scores as its safetensors: the file llama.cpp's converter wrote where the
//! fixture has one, else our own converter's. The GGUF is loaded alone, so what its metadata says has to do.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use inference::{
    GgufModelBuilder, LogitsOutput, Model, ModelDType, PromptInput, PromptLogitsRequest,
};
use inference_gguf::{
    mmproj_writer::write_mmproj, nemotron_transcribe_bindings::write_nemotron_transcribe_audio_gguf,
};
use inference_nn::{kv_cache::CPU_KV_F32_ENV, loaders::encode_non_finite_floats};
use serde_json::Value;

use crate::hf_convert_tiny::{write_spm, write_synthetic_rwkv_vocab};
use crate::local_attention_tiny::{tiny_gemma4, tiny_llama4};
use crate::tiny_harness::convert_hf_to_gguf;
use crate::tiny_models::{
    Fault, Load, Medium, Steps, TinyModel, apart, assert_no_new_faults, media_answer, one_device,
    prompt,
};
use crate::{published_tiny, small_vlm_tiny};

const AT_ONCE: usize = 8;
const TOLERANCE: f32 = 1e-4;
const PROMPT_TOKENS: usize = 40;
const MEDIA_STEPS: usize = 2;
const TEXT_GGUF: &str = "model.gguf";
const MMPROJ_GGUF: &str = "mmproj.gguf";
const PRE_TOKENIZER: &str = "gpt-2";
const TOKENIZER: &str = "tokenizer.json";
const HF_HUB_OFFLINE_ENV: &str = "HF_HUB_OFFLINE";
// its audio GGUF is not the projector llama.cpp writes
const TRANSCRIBE: &str = "nemotron_transcribe";
const RWKV_VOCAB: [&str; 2] = ["rwkv6", "rwkv7"];
const SENTENCEPIECE: [&str; 3] = ["ernie4_5_moe", "meralion2", "paddleocr_vl"];
// where to leave each model's checkpoint, GGUF, prompt and logits, for scripts/gguf_sweep_parity.py
const KEEP_ENV: &str = "INFERENCE_GGUF_SWEEP_KEEP";
// that script's GGUFs, `<model>/<file>`, to read in place of ours
const FILES_ENV: &str = "INFERENCE_GGUF_SWEEP_FILES";

// what these GGUFs leave out, the reader takes from the checkpoint's config
const WITH_CONFIG: &[&str] = &[
    "exaone4_5",
    "gemma3",
    "gemma4",
    "granite4_vision",
    "granite_speech",
    "llama4",
    "muse_glimmer",
    "paddleocr_vl",
    "plamo2",
    "qwen2_5_vl",
    "qwen3_5_moe",
    "qwen2_vl",
    "qwen3_asr",
    "qwen3_vl",
    "qwen3_vl_moe",
    "small_vlm/lighton_ocr3",
];

// Whisper-shaped encoders, whose convolutions a projector holds in F16 as llama.cpp's does
const F16_CONVOLUTIONS: &[&str] = &[
    "fish_realtime",
    "glm_asr",
    "higgs_audio",
    "meralion2",
    "qwen2_audio",
    "qwen3_asr",
    "voxtral_chat",
];
const F16_TOLERANCE: f32 = 5e-3;

// one ulp of the weights moves these models' text logits by up to 6e-4, past what other models' two loads differ by
const SENSITIVE: &[&str] = &["small_vlm/minicpmv4_7_moe"];
const SENSITIVE_TOLERANCE: f32 = 6e-4;

const LLAVA: &str = "only llama.cpp's legacy LLaVA scripts write the class, and our reader does not read their layout";
const TINY_CONFIG: &str = "the tiny config or checkpoint leaves out what the published one states";
const TINY_NAMES: &str = "the tiny tensors are named otherwise than the published ones";

const GAPS: &[(&str, &str)] = &[
    (
        "audio_flamingo3 read",
        "the tiny tokenizer and config give `<sound>` different ids",
    ),
    ("deepseek_ocr write", TINY_CONFIG),
    (
        "falcon_rw write",
        "llama.cpp's Falcon layout has no place for ALiBi or for sequential blocks",
    ),
    ("flash_next write", TINY_CONFIG),
    ("flash_next_vl write", TINY_CONFIG),
    ("gpt_oss write", TINY_NAMES),
    ("inkling2 write", TINY_NAMES),
    ("inkling2_text write", TINY_NAMES),
    ("llava15 write", LLAVA),
    ("llava_next write", LLAVA),
    ("mistral4 write", TINY_NAMES),
    ("muse_glimmer write", TINY_CONFIG),
    (
        "sarvam_mla write",
        "llama.cpp has no layout for Sarvam's MLA model, and nobody publishes one",
    ),
    (
        "small_vlm/cogvlm2 write",
        "llama.cpp's CogVLM layout has as many keys as queries, which CogVLM2's fused projection has not",
    ),
    (
        "small_vlm/sarashina2_vision answer",
        "llama.cpp's converter leaves out the norm after the merger",
    ),
    (
        "ultravox write",
        "llama.cpp converts Ultravox's projector alone, and takes the text model's own GGUF beside it",
    ),
];

async fn scored(model: &Model, medium: Medium) -> anyhow::Result<(Vec<f32>, Steps)> {
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(prompt(0, PROMPT_TOKENS)),
            output: LogitsOutput::Logits,
            audio: Vec::new(),
        })
        .await?;
    let logits = scored.logits.expect("the request asked for logits");
    let media = match medium.is_read() {
        true => media_answer(model, medium, MEDIA_STEPS).await?,
        false => vec![vec![(0, 0.0)]],
    };
    Ok((logits, media))
}

/// The files llama.cpp's converter wrote from the model, copied to `out` if there are any.
fn copy_published(name: &str, out: &Path) -> anyhow::Result<bool> {
    let given = std::env::var_os(FILES_ENV).map(|files| Path::new(&files).join(directory(name)));
    let given = given.filter(|files| files.join(TEXT_GGUF).exists());
    let fixture = given.unwrap_or_else(|| match name.strip_prefix("small_vlm/") {
        Some(name) => Path::new(small_vlm_tiny::FIXTURES).join(name),
        None => Path::new(published_tiny::FIXTURES).join(name),
    });
    for file in [TEXT_GGUF, MMPROJ_GGUF] {
        if fixture.join(file).exists() {
            std::fs::copy(fixture.join(file), out.join(file))?;
        }
    }
    Ok(out.join(TEXT_GGUF).exists())
}

/// The vocabulary file our converter reads for these classes and their tiny checkpoints lack, and no token past the
/// embeddings.
fn complete_tokenizer(name: &str, checkpoint: &Path) -> anyhow::Result<()> {
    let config = std::fs::read_to_string(checkpoint.join("config.json"))
        .or_else(|_| std::fs::read_to_string(checkpoint.join("params.json")))?;
    let config: Value = serde_json::from_str(&encode_non_finite_floats(&config))?;
    let text = &config["text_config"];
    let vocab = text["vocab_size"]
        .as_u64()
        .or(config["vocab_size"].as_u64());
    let vocab = vocab.unwrap_or(u64::MAX);
    if RWKV_VOCAB.contains(&name) {
        return write_synthetic_rwkv_vocab(checkpoint, vocab as usize);
    }
    let path = checkpoint.join(TOKENIZER);
    let mut tokenizer: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    let pieces = tokenizer["model"]["vocab"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    let ids: HashSet<_> = pieces.values().filter_map(Value::as_u64).collect();
    if let Some(added) = tokenizer["added_tokens"].as_array_mut() {
        // two tokens of one id make the tokenizer give the second another
        added.retain(|token| {
            let known = token["content"]
                .as_str()
                .is_some_and(|piece| pieces.contains_key(piece));
            let id = token["id"].as_u64().unwrap_or(u64::MAX);
            id < vocab && (known || !ids.contains(&id))
        });
    }
    std::fs::write(&path, tokenizer.to_string())?;
    if SENTENCEPIECE.contains(&name) {
        let pieces = tokenizer["model"]["vocab"]
            .as_object()
            .into_iter()
            .flatten();
        let pieces = pieces.map(|(piece, id)| (id.as_u64(), piece.clone()));
        let added = tokenizer["added_tokens"].as_array().into_iter().flatten();
        let added = added.map(|token| (token["id"].as_u64(), token["content"].as_str()));
        let added = added.filter_map(|(id, piece)| Some((id, piece?.to_string())));
        let pieces = pieces.chain(added).collect::<BTreeMap<_, _>>();
        write_spm(checkpoint, pieces.into_values())?;
    }
    Ok(())
}

fn write(model: &TinyModel, checkpoint: &Path, out: &Path) -> anyhow::Result<()> {
    let has_vocabulary = checkpoint.join("tokenizer.model").exists();
    if checkpoint.join(TOKENIZER).exists() {
        complete_tokenizer(&model.name, checkpoint)?;
    }
    if copy_published(&model.name, out)? {
        if std::env::var_os(FILES_ENV).is_none() {
            return Ok(());
        }
    } else {
        convert_hf_to_gguf(checkpoint, &out.join(TEXT_GGUF), PRE_TOKENIZER)?;
        if model.name == TRANSCRIBE {
            write_nemotron_transcribe_audio_gguf(checkpoint, &out.join(MMPROJ_GGUF))?;
        } else if model.medium.is_read() {
            write_mmproj(checkpoint, &out.join(MMPROJ_GGUF), Some("f32"))?;
        }
    }
    // a tiny vocabulary has no merges, which a GGUF's tokenizer has to have
    let has_vocabulary = has_vocabulary || RWKV_VOCAB.contains(&model.name.as_str());
    if checkpoint.join(TOKENIZER).exists() && !has_vocabulary {
        std::fs::copy(checkpoint.join(TOKENIZER), out.join(TOKENIZER))?;
    }
    Ok(())
}

/// The model's name as one directory's.
fn directory(name: &str) -> String {
    name.replace('/', "__")
}

fn leave(keep: &Path, checkpoint: &Path, gguf: &Path, logits: &[f32]) -> anyhow::Result<()> {
    std::fs::create_dir_all(keep)?;
    for (from, to) in [(checkpoint, "hf"), (gguf, "gguf")] {
        let copied = std::process::Command::new("cp")
            .arg("-r")
            .args([from, &keep.join(to)])
            .status()?;
        anyhow::ensure!(copied.success(), "copying {}", from.display());
    }
    let bytes = logits.iter().flat_map(|logit| logit.to_le_bytes());
    std::fs::write(keep.join("logits.f32"), bytes.collect::<Vec<_>>())?;
    let prompt = serde_json::to_string(&prompt(0, PROMPT_TOKENS))?;
    Ok(std::fs::write(keep.join("prompt.json"), prompt)?)
}

async fn load(dir: &Path, config: Option<&Path>) -> anyhow::Result<Model> {
    let mut builder = GgufModelBuilder::new(dir.to_string_lossy(), vec![TEXT_GGUF])
        .with_dtype(ModelDType::F32)
        .with_load_recipes(false)
        .with_force_cpu()
        .with_device_layers(one_device());
    if dir.join(MMPROJ_GGUF).exists() {
        builder = builder.with_mmproj_files(vec![MMPROJ_GGUF]);
    }
    let tokenizer = dir.join(TOKENIZER);
    if tokenizer.exists() {
        builder = builder.with_tokenizer_json(tokenizer.to_string_lossy());
    }
    if let Some(config) = config {
        builder = builder.with_tok_model_id(config.to_string_lossy());
    }
    Ok(builder.build().await?)
}

async fn compare(model: &TinyModel) -> Result<(), (&'static str, anyhow::Error)> {
    let checkpoint = (model.build)().map_err(|e| ("build", e))?;
    let source = async {
        let source = model.load(&checkpoint, Load::default()).await?;
        scored(&source, model.medium).await
    };
    let (logits, media) = source.await.map_err(|e| ("safetensors", e))?;
    let written = tempfile::tempdir().map_err(|e| ("build", e.into()))?;
    let wrote = write(model, checkpoint.path(), written.path());
    if let Some(keep) = std::env::var_os(KEEP_ENV) {
        let keep = Path::new(&keep).join(directory(&model.name));
        leave(&keep, checkpoint.path(), written.path(), &logits).map_err(|e| ("keep", e))?;
    }
    wrote.map_err(|e| ("write", e))?;
    let config = WITH_CONFIG.contains(&model.name.as_str());
    let config = config.then(|| checkpoint.path());
    let read = async { scored(&load(written.path(), config).await?, model.medium).await };
    let (read_logits, read_media) = read.await.map_err(|e| ("read", e))?;
    let pairs = logits.iter().zip(&read_logits);
    let worst = pairs.map(|(a, b)| (a - b).abs()).max_by(f32::total_cmp);
    let (text, media) = (worst.unwrap_or(f32::NAN), apart(&media, &read_media));
    let media_tolerance = match F16_CONVOLUTIONS.contains(&model.name.as_str()) {
        true => F16_TOLERANCE,
        false => TOLERANCE,
    };
    let text_tolerance = match SENSITIVE.contains(&model.name.as_str()) {
        true => SENSITIVE_TOLERANCE,
        false => TOLERANCE,
    };
    if logits.len() == read_logits.len() && text < text_tolerance && media < media_tolerance {
        return Ok(());
    }
    let (rows, read_rows) = (logits.len(), read_logits.len());
    let what = format!("text off by {text:.1e}, media by {media:.1e}, {read_rows} of {rows}");
    Err(("answer", anyhow::anyhow!(what)))
}

async fn faults(model: TinyModel) -> Vec<Fault> {
    match compare(&model).await {
        Ok(()) => Vec::new(),
        Err((at, e)) => vec![(format!("{} {at}", model.name), format!("{e:#}"))],
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_gguf_answers_as_its_checkpoint() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    assert_no_new_faults(AT_ONCE, GAPS, faults).await
}

/// Gemma 3's text GGUF and one with its projector load through different paths, and both refuse F16.
#[tokio::test(flavor = "multi_thread")]
async fn a_gemma3_gguf_refuses_f16() -> anyhow::Result<()> {
    let checkpoint = crate::gemma3_tiny::tiny_gemma3()?;
    let written = tempfile::tempdir()?;
    complete_tokenizer("gemma3", checkpoint.path())?;
    convert_hf_to_gguf(
        checkpoint.path(),
        &written.path().join(TEXT_GGUF),
        PRE_TOKENIZER,
    )?;
    write_mmproj(
        checkpoint.path(),
        &written.path().join(MMPROJ_GGUF),
        Some("f32"),
    )?;
    let tokenizer = checkpoint.path().join(TOKENIZER);
    for projectors in [vec![], vec![MMPROJ_GGUF]] {
        for (dtype, loads) in [(ModelDType::F16, false), (ModelDType::Auto, true)] {
            let mut builder =
                GgufModelBuilder::new(written.path().to_string_lossy(), vec![TEXT_GGUF])
                    .with_dtype(dtype)
                    .with_load_recipes(false)
                    .with_force_cpu()
                    .with_tokenizer_json(tokenizer.to_string_lossy())
                    .with_tok_model_id(checkpoint.path().to_string_lossy());
            if !projectors.is_empty() {
                builder = builder.with_mmproj_files(projectors.clone());
            }
            let error = builder.build().await.err().map(|e| format!("{e:#}"));
            let refused = error
                .as_ref()
                .is_some_and(|e| e.contains(crate::gemma3_tiny::REFUSES_F16));
            anyhow::ensure!(
                refused != loads && error.is_none() == loads,
                "{projectors:?} in {dtype}: {error:?}"
            );
        }
    }
    Ok(())
}

async fn load_text_half(
    checkpoint: tempfile::TempDir,
    name: &str,
    hub: &Path,
) -> anyhow::Result<()> {
    let repository = hub.join(format!("models--acme--tiny-{name}"));
    let snapshot = repository.join("snapshots/abc123");
    std::fs::create_dir_all(&snapshot)?;
    std::fs::create_dir_all(repository.join("refs"))?;
    std::fs::write(repository.join("refs/main"), "abc123")?;
    complete_tokenizer(name, checkpoint.path())?;
    convert_hf_to_gguf(checkpoint.path(), &snapshot.join(TEXT_GGUF), PRE_TOKENIZER)?;
    let mut answers = Vec::new();
    for source in [&*snapshot.to_string_lossy(), &format!("acme/tiny-{name}")] {
        let tokenizer = checkpoint.path().join(TOKENIZER);
        let model = GgufModelBuilder::new(source, vec![TEXT_GGUF])
            .from_hf_cache_path(hub.to_path_buf())
            .with_dtype(ModelDType::F32)
            .with_load_recipes(false)
            .with_force_cpu()
            .with_tokenizer_json(tokenizer.to_string_lossy())
            .with_tok_model_id(checkpoint.path().to_string_lossy())
            .build()
            .await
            .map_err(|e| anyhow::anyhow!("{source}: {e}"))?;
        answers.push(scored(&model, Medium::Nothing).await?.0);
    }
    let whole = crate::tiny_models::load(checkpoint.path(), Medium::Left, Load::default()).await?;
    let (whole, _) = scored(&whole, Medium::Nothing).await?;
    for answer in answers {
        let pairs = whole.iter().zip(&answer);
        let worst = pairs.map(|(a, b)| (a - b).abs()).max_by(f32::total_cmp);
        assert!(worst.unwrap_or(f32::NAN) < TOLERANCE, "{name}: {worst:?}");
    }
    Ok(())
}

/// Gemma 4's and Llama 4's text halves load without their projectors, from a directory and from a cached repository.
#[tokio::test(flavor = "multi_thread")]
async fn a_text_gguf_loads_without_its_projector() -> anyhow::Result<()> {
    unsafe { std::env::set_var(HF_HUB_OFFLINE_ENV, "1") };
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    // the first load sets the process's cache
    let hub = tempfile::tempdir()?;
    load_text_half(tiny_gemma4()?, "gemma4", hub.path()).await?;
    load_text_half(tiny_llama4()?, "llama4", hub.path()).await
}
