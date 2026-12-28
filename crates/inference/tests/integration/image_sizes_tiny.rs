//! Pictures of extreme shapes through every model that reads images and has a tiny checkpoint: each is answered, or
//! refused as a bad request that names its size, and the engine answers on.

use std::path::Path;
use std::time::Duration;

use image::DynamicImage;
use inference::error::Error;
use inference::{
    ApiErrorKind, AudioInput, EmbeddingModelBuilder, EmbeddingPart, MemoryGpuConfig, Model,
    ModelDType, MultimodalMessages, MultimodalModelBuilder, PagedAttentionMetaBuilder,
    RequestBuilder, TextMessageRole, TextModelBuilder, VideoInput,
};
use tokio::task::JoinSet;

use crate::kept_prefix_tiny::{self, Keeps, PROMPT_LEN, TOLERANCE};
use crate::small_vlm_tiny::{FIXTURES, HEARS_ONLY, copied, picture};
use crate::tiny_harness::{image_request, video_request};

#[path = "../support/deepseek_ocr_tiny.rs"]
mod deepseek_ocr;
#[path = "../support/gemma3_tiny.rs"]
mod gemma3;
#[path = "../support/granite4_vision_tiny.rs"]
mod granite4_vision;
#[path = "../support/llama_tiny.rs"]
mod llama;
#[path = "../support/llava_tiny.rs"]
mod llava;
#[path = "../support/muse_glimmer_tiny.rs"]
mod muse_glimmer;
#[path = "../support/paddleocr_vl_tiny.rs"]
mod paddleocr_vl;
#[path = "../support/qwen_vl_tiny.rs"]
mod qwen_vl;
#[path = "../support/traces.rs"]
mod traces;

type Size = (u32, u32);
pub(crate) type Build = fn() -> anyhow::Result<tempfile::TempDir>;

const PLAIN: Size = (56, 56);
const THIN: [Size; 3] = [(1, 4000), (4000, 1), (2, 3000)];
const TALL: [Size; 2] = [(1, 4000), (2, 3000)];
const SMALL: [Size; 4] = [(1, 1), (3, 7), (1, 200), (200, 1)];
// these turn a longer picture into thousands of tokens
const MANY_TOKENS: [&str; 2] = ["step3p7", "step3_vl"];
const SHORTER: [Size; 2] = [(1, 1000), (1000, 1)];
const FRAMES: usize = 2;
const FPS: f64 = 2.0;
const SAMPLE_RATE: u32 = 16_000;
const PATIENCE: Duration = Duration::from_secs(120);
// what the thin pictures' tokens fit in
const CONTEXT: usize = 4096;
const AT_ONCE: usize = 4;
// past any tiny model's, so placement plans no memory for full-size pictures, gigabytes a busy machine may lack
const ALL_LAYERS: usize = 64;
const KEPT_PREFIXES: usize = 16;
// the others' windows or recurrent state keep these short prompts out of the cache in one of the two modes
const KEEPING: [&str; 8] = [
    "minimax_m3_vl",
    "llava15",
    "llava_next",
    "glm4v",
    "kimi_vl",
    "qwen2_vl",
    "internvl",
    "step3_vl",
];
// what LLaVA's tiny tokenizer spells `<image>` in, more than its picture takes
const SPELLED_PLACEHOLDER: usize = 8;
// a prompt that got one token back is kept up to its end, which recurrent state and full windows need to be reused
const LONGEST_REPLY: usize = 3;
const REPLIES: [usize; 2] = [1, LONGEST_REPLY];
// longer than the blocks a prefix is kept in
const LONG_PROMPT: &str =
    "Describe what the picture shows from left to right, then from top to bottom.";
const KEPT_TOLERANCE: f32 = if cfg!(feature = "cuda") { 5e-2 } else { 1e-3 };
// shorter than the prompts, whose pictures it splits or not
const CHUNK: usize = 32;

const VIDEO_MODELS: [&str; 24] = [
    "qwen2_vl",
    "qwen2_5_vl",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen3_5_moe",
    "exaone4_5",
    "muse_glimmer",
    "nemotron_omni",
    "kimi_k25",
    "glm4v",
    "glm_ocr",
    "glm5v_built",
    "glm5_next_vl",
    "minimax_m3_vl",
    "muse_spark",
    "qwen3_omni",
    "qwen2_5_omni",
    "minicpmv4_7_moe",
    "mimo_v2_mm",
    "ling3_vl",
    "lfm3_vl",
    "lfm3_omni",
    "mage_vl",
    "mage_vl_cowork",
];

// the model reads video, but this checkpoint's chat template gives it no place
const UNPLACED_VIDEO: [&str; 3] = ["glm5v", "lighton_ocr3", "minicpmv4_7"];

// what a model's published processor refuses; every other size has an answer
fn refused(name: &str, video: bool) -> Vec<Size> {
    match name {
        "qwen2_vl" | "qwen2_5_vl" | "qwen3_vl" | "qwen3_vl_moe" | "qwen3_5_moe" | "exaone4_5"
        | "paddleocr_vl" | "glm4v" | "glm_ocr" | "minimax_m3_vl" | "sensenova_u1"
        | "qwen3_omni" | "qwen2_5_omni" | "mimo_v2_mm" | "ling3_vl" | "lfm3_vl" | "lfm3_omni"
        | "hunyuan_vl" | "hy4_flash_vl" | "lighton_ocr3" | "dots_ocr" | "dots3_note"
        | "sarashina2_vision" | "mage_vl" | "mage_vl_cowork" => THIN.to_vec(),
        "nemotron_omni" if !video => THIN.to_vec(),
        "deepseek_ocr" | "deepseek_v4_vl" => TALL.to_vec(),
        "lighton_ocr" => [&THIN[..], &SMALL[..]].concat(),
        _ => Vec::new(),
    }
}

pub(crate) fn built() -> Vec<(&'static str, Build)> {
    vec![
        ("gemma3", gemma3::tiny_gemma3),
        ("qwen2_vl", qwen_vl::tiny_qwen2_vl),
        ("qwen2_5_vl", qwen_vl::tiny_qwen2_5_vl),
        ("qwen3_vl", qwen_vl::tiny_qwen3_vl),
        ("qwen3_vl_moe", qwen_vl::tiny_qwen3_vl_moe),
        ("qwen3_5_moe", qwen_vl::tiny_qwen3_5_moe),
        ("exaone4_5", qwen_vl::tiny_exaone4_5),
        ("paddleocr_vl", paddleocr_vl::tiny_checkpoint),
        ("deepseek_ocr", deepseek_ocr::tiny_checkpoint),
        ("granite4_vision", granite4_vision::tiny_checkpoint),
        ("llava15", llava::tiny_llava15),
        ("llava_next", llava::tiny_llava_next),
        ("muse_glimmer", muse_glimmer::tiny_muse_glimmer),
        ("nemotron_omni", crate::nemotron_omni_tiny::checkpoint),
        ("inkling2", crate::inkling2_tiny::vision_checkpoint),
        ("kimi_vl", crate::kimi_vl_tiny::build_tiny_kimi_vl),
        ("kimi_k25", || {
            crate::kimi_vl_tiny::build_tiny_k25_int4(true)
        }),
        ("kimi_k3", || {
            crate::kimi_k3_vl_tiny::build_tiny_kimi_k3_vl(1)
        }),
        ("glm4v", || {
            Ok(crate::glm4v_tiny::build_tiny_glm4v(false, 1)?.0)
        }),
        ("glm_ocr", || {
            Ok(crate::glm4v_tiny::build_tiny_glm4v(true, 1)?.0)
        }),
        ("glm5v_built", || {
            Ok(crate::glm5v_tiny::build_tiny_glm5v(false)?.0)
        }),
        ("glm5_next_vl", || {
            Ok(crate::glm5_next_vl_tiny::build_tiny_glm5_next_vl(false)?.0)
        }),
        ("nemochonk_vl", crate::nemochonk_tiny::vision_checkpoint),
        ("minimax_m3_vl", || {
            Ok(crate::minimax_m3_vl_tiny::build_tiny_minimax_m3_vl(1)?.0)
        }),
        ("deepseek_v4_vl", || {
            Ok(crate::deepseek_v4_vl_tiny::build_tiny_dsv4_vl(1, 0.0)?.0)
        }),
    ]
}

fn set_context(config: &mut serde_json::Value, context: usize) {
    for (key, value) in config.as_object_mut().into_iter().flatten() {
        if ["max_position_embeddings", "model_max_length"].contains(&key.as_str()) {
            *value = context.into();
        }
        set_context(value, context);
    }
}

/// How a model reads its prompts.
#[derive(Clone, Copy, Default)]
struct Reading {
    gpu: bool,
    paged: bool,
    kept_prefixes: Option<usize>,
    chunk: Option<usize>,
}

async fn load(dir: &Path) -> anyhow::Result<Model> {
    load_reading(dir, CONTEXT, Reading::default()).await
}

async fn load_reading(dir: &Path, context: usize, reading: Reading) -> anyhow::Result<Model> {
    let mut path = dir.join("config.json");
    if !path.exists() {
        path = dir.join("params.json");
    }
    let mut config = serde_json::from_slice(&std::fs::read(&path)?)?;
    set_context(&mut config, context);
    std::fs::write(path, config.to_string())?;
    let builder = MultimodalModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device_layers(vec![format!("0:{ALL_LAYERS}")])
        .with_prefix_cache_n(reading.kept_prefixes);
    let builder = if reading.gpu {
        builder
    } else {
        builder.with_force_cpu()
    };
    let builder = if reading.paged {
        let context = MemoryGpuConfig::ContextSize(context);
        let config = PagedAttentionMetaBuilder::default().with_gpu_memory(context);
        builder.with_paged_attn(config.build()?)
    } else {
        builder
    };
    let builder = match reading.chunk {
        // a lone prompt's chunk is bounded by the step alone
        Some(tokens) => builder
            .with_max_prefill_chunk_tokens(tokens)
            .with_max_num_batched_tokens(tokens),
        None => builder,
    };
    Ok(builder.build().await?)
}

fn clip_request() -> RequestBuilder {
    let sound = AudioInput {
        samples: vec![0.1; SAMPLE_RATE as usize],
        sample_rate: SAMPLE_RATE,
        channels: 1,
    };
    let heard =
        MultimodalMessages::new().add_audio_message(TextMessageRole::User, "Hear.", vec![sound]);
    RequestBuilder::from(heard).set_sampler_max_len(1)
}

async fn ask(model: &Model, size: Size, video: bool) -> Result<(), Error> {
    let request = if video {
        let clip = VideoInput::from_frames(vec![picture(size); FRAMES], FPS, None);
        video_request("Watch.", vec![clip], 1)
    } else {
        image_request("Describe.", vec![picture(size)], 1)
    };
    model.send_chat_request(request).await.map(|_| ())
}

// what is wrong with the answer, if anything
async fn fault(model: &Model, size: Size, video: bool, refused: bool) -> Option<String> {
    let answer = tokio::time::timeout(PATIENCE, ask(model, size, video)).await;
    let named = format!("{}x{}", size.0, size.1);
    match answer {
        Err(_) => Some("no answer".to_string()),
        Ok(Ok(())) => refused.then(|| "answered".to_string()),
        Ok(Err(Error::Api(e))) if e.kind == ApiErrorKind::InvalidRequest => {
            (!refused || !e.message.contains(&named)).then(|| format!("refused: {}", e.message))
        }
        Ok(Err(e)) => Some(e.to_string()),
    }
}

async fn faults(name: String, dir: tempfile::TempDir) -> anyhow::Result<Vec<String>> {
    let mut faults = Vec::new();
    // a prefix kept from one picture's prompt would change how the next is prepared
    let model = load(dir.path()).await?;
    let long = if MANY_TOKENS.contains(&name.as_str()) {
        &SHORTER[..]
    } else {
        &THIN[..]
    };
    for video in [false, true] {
        if video && !VIDEO_MODELS.contains(&name.as_str()) {
            continue;
        }
        let refused = refused(&name, video);
        for size in [long, &SMALL[..], &[PLAIN]].concat() {
            if let Some(fault) = fault(&model, size, video, refused.contains(&size)).await {
                let kind = if video { "video" } else { "image" };
                faults.push(format!("{name} {kind} {}x{}: {fault}", size.0, size.1));
            }
        }
    }
    Ok(faults)
}

fn asking(turns: &[Vec<&DynamicImage>]) -> RequestBuilder {
    let mut messages = MultimodalMessages::new();
    for (turn, pictures) in turns.iter().enumerate() {
        if turn > 0 {
            messages = messages.add_message(TextMessageRole::Assistant, "A picture.");
        }
        let pictures = pictures.iter().copied().cloned().collect();
        messages = messages.add_image_message(TextMessageRole::User, LONG_PROMPT, pictures);
    }
    RequestBuilder::from(messages)
}

// Prompts that share a prefix ahead of new pictures, behind the first of them, and all through: with prefixes kept, and
// in chunks, they are answered as whole.
async fn prefix_faults(name: String, dir: tempfile::TempDir) -> anyhow::Result<Vec<String>> {
    let first = picture(PLAIN);
    let (second, third) = (first.rotate180(), first.fliph());
    let asked = [
        ("one", vec![vec![&first]]),
        ("another", vec![vec![&second]]),
        ("a second turn", vec![vec![&first], vec![&second]]),
        ("a second turn of text", vec![vec![&first], Vec::new()]),
        ("two", vec![vec![&first, &second]]),
        ("one kept, one new", vec![vec![&first, &third]]),
        ("both kept", vec![vec![&first, &third]]),
    ];
    let gpu = cfg!(feature = "cuda");
    let kept_prefixes = Some(KEPT_PREFIXES);
    let mut faults = Vec::new();
    for (paged, readings) in [
        (false, &[(kept_prefixes, None)][..]),
        (true, &[(kept_prefixes, None), (None, Some(CHUNK))]),
    ] {
        let reading = Reading {
            gpu,
            paged,
            ..Reading::default()
        };
        let whole = load_reading(dir.path(), CONTEXT, reading).await?;
        let mut expected = Vec::new();
        for (what, turns) in &asked {
            // some templates take one picture, or one turn with pictures
            if let Ok((trace, _)) = traces::greedy(&whole, asking(turns), LONGEST_REPLY).await {
                expected.push((what, turns, trace));
            }
        }
        for &(kept_prefixes, chunk) in readings {
            let reading = Reading {
                kept_prefixes,
                chunk,
                ..reading
            };
            let mut read = load_reading(dir.path(), CONTEXT, reading).await?;
            let mode = format!("paged {paged}, chunks {chunk:?}");
            let keeps = if kept_prefixes.is_some() && !paged {
                Keeps::Ends
            } else {
                Keeps::Unchecked
            };
            let scored = kept_prefix_tiny::faults(&whole, &read, keeps, PROMPT_LEN, TOLERANCE);
            faults.extend(
                scored
                    .await?
                    .iter()
                    .map(|fault| format!("{name} {fault}, {mode}")),
            );
            // what a reply leaves behind differs by its length only where prefixes are kept
            let replies = match kept_prefixes {
                Some(_) => &REPLIES[..],
                None => &[LONGEST_REPLY],
            };
            for &reply in replies {
                if kept_prefixes.is_some() {
                    read = load_reading(dir.path(), CONTEXT, reading).await?;
                }
                let mut kept = 0;
                for (what, turns, expected) in &expected {
                    let expected = &expected[..expected.len().min(reply)];
                    let place = format!("{name} {what}, {reply} tokens, {mode}");
                    match traces::greedy(&read, asking(turns), reply).await {
                        Ok((trace, cached)) => {
                            kept += cached;
                            if !traces::close(&trace, expected, KEPT_TOLERANCE) {
                                faults.push(format!(
                                    "{place}, {cached} kept: {trace:?}, without: {expected:?}"
                                ));
                            }
                        }
                        Err(e) => faults.push(format!("{place}: {e:#}")),
                    }
                }
                if kept == 0 && kept_prefixes.is_some() && KEEPING.contains(&name.as_str()) {
                    faults.push(format!("{name}, {mode}: no prefix kept"));
                }
            }
        }
    }
    Ok(faults)
}

// A prompt that its picture or clip takes one token past the context is refused, one that fits is not.
async fn context_faults(name: String, dir: tempfile::TempDir) -> anyhow::Result<Vec<String>> {
    let request = || match HEARS_ONLY.contains(&name.as_str()) {
        true => clip_request(),
        false => image_request("Describe.", vec![picture(PLAIN)], 1),
    };
    let model = load(dir.path()).await?;
    let tokens = model
        .send_chat_request(request())
        .await?
        .usage
        .prompt_tokens;
    let mut faults = Vec::new();
    for context in [tokens + SPELLED_PLACEHOLDER, tokens - 1] {
        let model = load_reading(dir.path(), context, Reading::default()).await?;
        let answer = model.send_chat_request(request()).await;
        let right = match &answer {
            Ok(_) => context > tokens,
            Err(Error::Api(e)) => {
                let named = format!("tokens exceed the {context}-token context");
                context < tokens
                    && e.kind == ApiErrorKind::InvalidRequest
                    && e.message.contains(&named)
            }
            Err(_) => false,
        };
        if !right {
            let answer = answer.map(|_| "answered");
            faults.push(format!("{name}, {tokens} tokens in {context}: {answer:?}"));
        }
    }
    Ok(faults)
}

// A medium the model's card does not list is refused by name, and the card lists video where the model reads it.
async fn media_faults(name: String, dir: tempfile::TempDir) -> anyhow::Result<Vec<String>> {
    let model = load(dir.path()).await?;
    let card = serde_json::to_value(model.models()?)?;
    let read = card["data"][0]["modalities"]["input"].clone();
    let reads = |medium: &str| read.as_array().unwrap().iter().any(|m| m == medium);
    let clip = VideoInput::from_frames(vec![picture(PLAIN); FRAMES], FPS, None);
    let mut faults = Vec::new();
    let unplaced = UNPLACED_VIDEO.contains(&name.as_str());
    if reads("video") != (unplaced || VIDEO_MODELS.contains(&name.as_str())) {
        faults.push(format!("{name} lists {read}"));
    }
    for (medium, listed, request) in [
        (
            "image",
            "vision",
            image_request("Describe.", vec![picture(PLAIN)], 1),
        ),
        ("video", "video", video_request("Watch.", vec![clip], 1)),
        ("audio", "audio", clip_request()),
    ] {
        let answer = model.send_chat_request(request).await;
        let right = match &answer {
            Ok(_) => reads(listed) && !(medium == "video" && unplaced),
            Err(Error::Api(e)) => {
                let named = e.message.contains(&format!("takes no {medium} input"));
                e.kind == ApiErrorKind::InvalidRequest
                    && named != reads(listed)
                    && (named || (medium == "video" && unplaced))
            }
            Err(_) => false,
        };
        if !right {
            let answer = answer.map(|_| "answered");
            faults.push(format!("{name} {medium}: {answer:?}"));
        }
    }
    Ok(faults)
}

async fn assert_faultless<F>(
    checkpoints: Vec<(String, anyhow::Result<tempfile::TempDir>)>,
    faults: fn(String, tempfile::TempDir) -> F,
) -> anyhow::Result<()>
where
    F: Future<Output = anyhow::Result<Vec<String>>> + Send + 'static,
{
    let mut found = Vec::new();
    let mut running = JoinSet::new();
    for (name, dir) in checkpoints {
        if running.len() == AT_ONCE {
            found.extend(running.join_next().await.expect("one runs")??);
        }
        running.spawn(faults(name, dir?));
    }
    while let Some(done) = running.join_next().await {
        found.extend(done??);
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
    Ok(())
}

fn built_checkpoints() -> Vec<(String, anyhow::Result<tempfile::TempDir>)> {
    let checkpoints = built().into_iter();
    checkpoints
        .map(|(name, build)| (name.to_string(), build()))
        .collect()
}

fn fixture_checkpoints() -> anyhow::Result<Vec<(String, anyhow::Result<tempfile::TempDir>)>> {
    let mut entries = std::fs::read_dir(FIXTURES)?.collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    let mut checkpoints = Vec::new();
    for entry in entries {
        let name = entry.file_name().to_string_lossy().to_string();
        checkpoints.push((name, copied(&entry.path(), false)));
    }
    Ok(checkpoints)
}

fn shard<T>(items: Vec<T>, shard: usize, shards: usize) -> Vec<T> {
    items
        .into_iter()
        .enumerate()
        .filter_map(|(idx, item)| (idx % shards == shard).then_some(item))
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn built_models_answer_or_refuse_every_picture() -> anyhow::Result<()> {
    assert_faultless(built_checkpoints(), faults).await
}

#[tokio::test(flavor = "multi_thread")]
async fn fixture_models_answer_or_refuse_every_picture() -> anyhow::Result<()> {
    let mut checkpoints = fixture_checkpoints()?;
    checkpoints.retain(|(name, _)| !HEARS_ONLY.contains(&name.as_str()));
    assert_faultless(checkpoints, faults).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_kept_prefix_changes_no_built_models_answer_0() -> anyhow::Result<()> {
    assert_faultless(shard(built_checkpoints(), 0, 2), prefix_faults).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_kept_prefix_changes_no_built_models_answer_1() -> anyhow::Result<()> {
    assert_faultless(shard(built_checkpoints(), 1, 2), prefix_faults).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_kept_prefix_changes_no_fixture_models_answer_0() -> anyhow::Result<()> {
    assert_faultless(shard(fixture_checkpoints()?, 0, 2), prefix_faults).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_kept_prefix_changes_no_fixture_models_answer_1() -> anyhow::Result<()> {
    assert_faultless(shard(fixture_checkpoints()?, 1, 2), prefix_faults).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_picture_past_the_context_is_refused() -> anyhow::Result<()> {
    let mut checkpoints = built_checkpoints();
    checkpoints.extend(fixture_checkpoints()?);
    assert_faultless(checkpoints, context_faults).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_medium_the_model_does_not_read_is_refused() -> anyhow::Result<()> {
    let mut checkpoints = built_checkpoints();
    checkpoints.extend(fixture_checkpoints()?);
    assert_faultless(checkpoints, media_faults).await?;

    let dir = llama::tiny_llama_checkpoint()?;
    let model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_force_cpu()
        .build()
        .await?;
    let answer = model.send_chat_request(image_request("Describe.", vec![picture(PLAIN)], 1));
    match answer.await {
        Err(Error::Api(e)) if e.kind == ApiErrorKind::InvalidRequest => {
            assert!(e.message.contains("takes no image input"), "{}", e.message)
        }
        answer => panic!(
            "a text model and a picture: {:?}",
            answer.map(|_| "answered")
        ),
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn an_embedding_model_reads_every_picture() -> anyhow::Result<()> {
    let dir = crate::embedding_gemma2_tiny::checkpoint(&serde_json::json!({}))?;
    let builder =
        EmbeddingModelBuilder::new(dir.path().to_string_lossy()).with_dtype(ModelDType::F32);
    let model = builder.with_force_cpu().build().await?;
    for size in [&THIN[..], &SMALL[..], &[PLAIN]].concat() {
        let embedded = model
            .embed_parts(vec![EmbeddingPart::Image(picture(size))])
            .await;
        embedded.map_err(|e| anyhow::anyhow!("{}x{}: {e}", size.0, size.1))?;
    }
    Ok(())
}
