//! Tiny vision-language models in their published layouts, as safetensors and as llama.cpp's converted pairs, answering
//! chats with and without images as the published implementations do (scripts/small_vlm_tiny_reference.py regenerates the
//! fixtures).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::Context;
use image::{DynamicImage, Rgb, RgbImage};
use inference::{
    AudioInput, GgufModelBuilder, IsqType, MessageMedia, MessagePart, Model, ModelDType,
    MultimodalLoaderType, MultimodalMessages, MultimodalModelBuilder, PagedAttentionMetaBuilder,
    RequestBuilder, TextMessageRole,
};
use inference_models_deepseek::{
    bailing_moe_v3_vl::{BailingMoeV3VlConfig, inputs_processor::LingImagePrompt},
    hy4_flash_vl::{Hy4FlashVlConfig, inputs_processor::Hy4FlashImagePrompt},
    mistral4::MistralSmall4Config,
    youtu_vl::{YoutuVlConfig, inputs_processor::YoutuImagePrompt},
};
use inference_models_llama::{
    cogvlm::{CogVlmConfig, inputs_processor::CogVlmImagePrompt},
    janus_pro::{JanusProConfig, inputs_processor::JanusProImagePrompt},
    sarashina2_vision::{Sarashina2VisionConfig, inputs_processor::SarashinaImagePrompt},
};
use inference_models_other::{
    cohere::{inputs_processor::Cohere2ImagePrompt, vision::Cohere2VisionConfig},
    hunyuan_vl::{HunyuanVlConfig, inputs_processor::HunyuanImagePrompt},
    step3p5::{
        inputs_processor::StepImagePrompt,
        vision::{Step3VlConfig, Step3p7Config},
    },
};
use inference_models_phi::phi4_vision::{
    Phi4VisionConfig, inputs_processor::Phi4VisionImagePrompt,
};
use inference_models_qwen::{
    dots::ocr::{DotsOcrConfig, inputs_processor::DotsOcrImagePrompt},
    internvl::{InternVlConfig, inputs_processor::InternVlImagePrompt},
    lighton_ocr::LightOnOcrConfig,
    mage_vl::{
        MageVlConfig, MageVlTower,
        inputs_processor::{FRAMES, MageVlImagePrompt},
    },
    minicpm_v::{MiniCpmVConfig, inputs_processor::MiniCpmVImagePrompt},
    sensenova_u1::{SenseNovaU1Config, inputs_processor::SenseNovaImagePrompt},
};
use inference_models_ssm::lfm3_vl::{MediaConfig, inputs_processor::Lfm3Prompt};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_nn::media_inputs::{
    image_prompt::{ImagePrompt, PromptToken},
    preprocessor_config::PreProcessorConfig,
    video::VideoInput,
};
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};

#[path = "../../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../../support/tiny_drafter.rs"]
mod tiny_drafter;
#[path = "../../support/traces.rs"]
mod traces;

// where a build has paged attention, which drafting needs
const DRAFTING_DEVICE: &str = if cfg!(feature = "cuda") {
    "cuda:0"
} else {
    "cpu"
};
const COUNT_POLL: std::time::Duration = std::time::Duration::from_millis(10);
const COUNT_POLLS: usize = 500;
/// The fixtures without a vision tower.
pub(crate) const HEARS_ONLY: [&str; 1] = ["lfm3_audio"];
pub(crate) const FIXTURES: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/small_vlm_tiny");
const GOLDEN: &str = "golden.json";
const MINICPM_DRAFTS: usize = 3;
const MINICPM_DRAFTED_STEPS: usize = 24;
const MTP_SEED: u64 = 0x6d74_7031;
const MTP_STD: f32 = 0.02;
// a verify step's rows round apart from plain decoding's in half precision
const HALF_DRAFTED_TOL: f32 = 1.5e-1;
const DRAFTER_WINDOW: usize = 32;
const REPEATER: &str = "repeating";
// what a checkpoint without a processor config reads as
const NO_PROCESSOR: &str = "{}";
const GGUF: &str = "model.gguf";
const MMPROJ: &str = "mmproj.gguf";
const GGUF_EXTENSION: &str = "gguf";
// fixtures whose GGUF pair loads with the original config
const WITH_CONFIG: &[&str] = &["lighton_ocr3"];
const DEFAULT_SAMPLE_RATE: u32 = 16_000;
const HISS_PERIOD: u64 = 1009;
const VIDEO_FPS: f64 = 2.0;
// a token the model rules out reads as the least f32 probability
const LEAST_LOGPROB: f32 = -80.0;
const CPU_TOL: f32 = 5e-3;
const CUDA_TOL: f32 = 8e-2;
#[cfg(feature = "vulkan")]
const VULKAN_TOL: f32 = 2e-2;
// its first video chat moves by 0.17 on the CPU when only the K/V cache is f16; the least mistake moves it by 10
const LING3_VL: &str = "ling3_vl";
const LING3_VL_CUDA_TOL: f32 = 2.5e-1;
// a mistake the script tried must move some logit by this much
const VISIBLE: f32 = 0.3;
// one of an image's 256 levels is 40 times this
const PIXEL_TOL: f32 = 2e-4;
// the script records every such value of a tower's features, which reach 6
const TOWER_STRIDE: usize = 7;
const TOWER_TOL: f32 = 5e-4;
// a reload computes as the load that wrote it, so only rounding parts them
const DRAFTS: usize = 2;
const UQFF_TOL: f32 = 1e-3;
// a block of the paged cache, so that images straddle the chunks
const SHORT_CHUNK: usize = 32;

#[derive(serde::Deserialize)]
struct Turn {
    role: String,
    #[serde(default)]
    images: Vec<usize>,
    /// an omni model's: each one's kind and which of its kind, images first, videos last
    #[serde(default)]
    media: Vec<(String, usize)>,
    text: TurnText,
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum TurnText {
    Last(String),
    /// the turn's next medium goes at each `None`
    Around(Vec<Option<String>>),
}

#[derive(serde::Deserialize)]
struct Footage {
    /// width and height
    size: (u32, u32),
    frames: u32,
    /// those of them the published processor takes; else all
    sampled: Option<Vec<usize>>,
    /// the clip that sounds along
    sound: Option<usize>,
}

#[derive(serde::Deserialize)]
struct Chat {
    turns: Vec<Turn>,
    ids: Vec<u32>,
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
}

#[derive(serde::Deserialize)]
struct Pixels {
    shape: Vec<usize>,
    stride: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Golden {
    image_token: Option<u32>,
    /// width and height
    images: Vec<(u32, u32)>,
    pixels: Vec<Pixels>,
    /// samples and pitch
    #[serde(default)]
    clips: Vec<(u32, u32)>,
    #[serde(default = "default_sample_rate")]
    sample_rate: u32,
    #[serde(default)]
    hiss: f64,
    #[serde(default)]
    videos: Vec<Footage>,
    chats: Vec<Chat>,
    /// what the converted pair answers, where its conversion leaves something out
    gguf_chats: Option<Vec<Chat>>,
    /// how far each mistake moves some logit
    wrong: BTreeMap<String, f32>,
}

const fn default_sample_rate() -> u32 {
    DEFAULT_SAMPLE_RATE
}

/// `picture` of the script.
pub(crate) fn picture((width, height): (u32, u32)) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
        let checks = if (x / 5 + y / 7) % 2 == 0 {
            230
        } else {
            x * y % 200
        };
        Rgb([7 * x + 3 * y, checks, x * x + 5 * y].map(|value| (value % 256) as u8))
    }))
}

/// `sound` of the script.
fn sound((samples, pitch): (u32, u32), golden: &Golden) -> AudioInput {
    let sample_rate = golden.sample_rate;
    let sample = |at: u32| {
        let i = f64::from(at);
        let turns = (220.0 + 0.01 * f64::from(pitch + 1) * i) * i / f64::from(sample_rate);
        let noise = (u64::from(at).pow(2) % HISS_PERIOD) as f64 / HISS_PERIOD as f64 - 0.5;
        (0.3 * (2.0 * std::f64::consts::PI * turns).sin() + golden.hiss * noise) as f32
    };
    AudioInput {
        samples: (0..samples).map(sample).collect(),
        sample_rate,
        channels: 1,
    }
}

/// `footage` of the script.
fn footage(golden: &Golden, video: &Footage) -> VideoInput {
    let whole = picture(video.size).into_rgb8();
    let (width, height) = video.size;
    let sampled = match &video.sampled {
        Some(sampled) => sampled.clone(),
        None => (0..video.frames as usize).collect(),
    };
    let frames = sampled.iter().map(|&i| {
        let i = i as u32;
        let moved = |x, y| *whole.get_pixel((x + width - 9 * i % width) % width, y);
        DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, moved))
    });
    VideoInput {
        audio: video.sound.map(|clip| sound(golden.clips[clip], golden)),
        ..VideoInput::from_frames(frames.collect(), VIDEO_FPS, Some(sampled.clone()))
    }
}

pub(crate) fn copied(fixture: &Path, gguf: bool) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for entry in std::fs::read_dir(fixture)? {
        let path = entry?.path();
        if path.is_dir() {
            let inner = dir.path().join(path.file_name().unwrap());
            std::fs::create_dir(&inner)?;
            for file in std::fs::read_dir(&path)? {
                let file = file?.path();
                std::fs::copy(&file, inner.join(file.file_name().unwrap()))?;
            }
        } else if path.extension().is_some_and(|ext| ext == GGUF_EXTENSION) == gguf {
            std::fs::copy(&path, dir.path().join(path.file_name().unwrap()))?;
        }
    }
    Ok(dir)
}

fn request(golden: &Golden, chat: &Chat) -> RequestBuilder {
    chat.turns
        .iter()
        .fold(MultimodalMessages::new(), |messages, turn| {
            let role = match turn.role.as_str() {
                "assistant" => TextMessageRole::Assistant,
                _ => TextMessageRole::User,
            };
            let medium = |(kind, i): (&str, usize)| match kind {
                "audio" => MessagePart::Audio(sound(golden.clips[i], golden)),
                "video" => MessagePart::Video(footage(golden, &golden.videos[i])),
                _ => MessagePart::Image(picture(golden.images[i])),
            };
            let images = turn.images.iter().map(|&i| ("image", i));
            let media = turn.media.iter().map(|(kind, i)| (kind.as_str(), *i));
            let mut media = images.chain(media).map(medium).peekable();
            match &turn.text {
                TurnText::Last(text) if media.peek().is_none() => messages.add_message(role, text),
                TurnText::Last(text) => {
                    let text = MessagePart::Text(text.clone());
                    messages.add_message_parts(role, media.chain([text]))
                }
                TurnText::Around(pieces) => {
                    let parts = pieces.iter().map(|piece| match piece {
                        Some(text) => MessagePart::Text(text.clone()),
                        None => media.next().expect("a medium for each place"),
                    });
                    messages.add_message_parts(role, parts)
                }
            }
        })
        .into()
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum = logits.iter().map(|l| (l - max).exp()).sum::<f32>().ln() + max;
    logits.iter().map(|l| l - sum).collect()
}

/// The largest difference of a greedy answer's log-probabilities from the reference's, every token at every step, and
/// the prompt tokens the prefix cache served.
async fn difference(model: &Model, golden: &Golden, chat: &Chat) -> anyhow::Result<(f32, usize)> {
    let vocab = chat.logits[0].len();
    let response = model
        .send_chat_request(
            request(golden, chat)
                .set_sampler_max_len(chat.tokens.len())
                .set_sampler_topk(1)
                .return_logprobs(true)
                .set_sampler_topn_logprobs(vocab),
        )
        .await?;
    anyhow::ensure!(
        response.usage.prompt_tokens == chat.ids.len(),
        "{} prompt tokens for {}",
        response.usage.prompt_tokens,
        chat.ids.len()
    );
    let steps = response.choices[0]
        .logprobs
        .as_ref()
        .and_then(|logprobs| logprobs.content.as_ref())
        .ok_or_else(|| anyhow::anyhow!("no logprobs"))?;
    anyhow::ensure!(steps.len() == chat.tokens.len(), "{} steps", steps.len());
    let mut worst = 0f32;
    for (step, (token, logits)) in steps.iter().zip(chat.tokens.iter().zip(&chat.logits)) {
        anyhow::ensure!(
            step.top_logprobs.len() == vocab,
            "not every log-probability"
        );
        let expected = log_softmax(logits);
        for entry in &step.top_logprobs {
            let expected = expected[entry.token_id as usize].max(LEAST_LOGPROB);
            worst = worst.max((entry.logprob.max(LEAST_LOGPROB) - expected).abs());
        }
        let ours = step.top_logprobs[0].token_id;
        anyhow::ensure!(ours == *token, "{ours} for {token}, off by {worst}");
    }
    let cached = response
        .usage
        .prompt_tokens_details
        .as_ref()
        .map_or(0, |details| details.cached_tokens);
    Ok((worst, cached))
}

async fn load(
    fixture: &Path,
    dir: &Path,
    gguf: bool,
    cuda: bool,
    paged: bool,
) -> anyhow::Result<Model> {
    load_chunked(fixture, dir, gguf, cuda, paged, None).await
}

async fn load_chunked(
    fixture: &Path,
    dir: &Path,
    gguf: bool,
    cuda: bool,
    paged: bool,
    chunk: Option<usize>,
) -> anyhow::Result<Model> {
    macro_rules! place {
        ($builder:expr) => {{
            let mut builder = $builder.with_dtype(ModelDType::F32);
            builder = match cuda {
                true => builder.with_device("cuda:0"),
                false => builder.with_force_cpu(),
            };
            if paged {
                builder = builder.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
            }
            if let Some(tokens) = chunk {
                builder = builder.with_max_prefill_chunk_tokens(tokens);
            }
            Ok(builder.build().await?)
        }};
    }
    let id = dir.to_string_lossy();
    match gguf {
        true => {
            let mut builder = GgufModelBuilder::new(id, vec![GGUF]).with_mmproj_files(vec![MMPROJ]);
            if WITH_CONFIG.iter().any(|name| fixture.ends_with(name)) {
                builder = builder.with_tok_model_id(fixture.to_string_lossy());
            }
            place!(builder)
        }
        false => place!(MultimodalModelBuilder::new(id)),
    }
}

/// The ids of a fixture's tokens.
fn token_names(fixture: &Path) -> anyhow::Result<HashMap<String, u32>> {
    let read = |file: &str| -> anyhow::Result<serde_json::Value> {
        let text = std::fs::read_to_string(fixture.join(file)).unwrap_or_else(|_| "{}".to_string());
        Ok(serde_json::from_str(&text)?)
    };
    let (tokenizer, config) = (read("tokenizer.json")?, read("tokenizer_config.json")?);
    let listed = tokenizer["added_tokens"].as_array().into_iter().flatten();
    let listed = listed.map(|token| (token["id"].as_u64(), &token["content"]));
    let declared = config["added_tokens_decoder"].as_object();
    let vocabulary = tokenizer["model"]["vocab"].as_object();
    let spelled = vocabulary.into_iter().flatten();
    let spelled = spelled.map(|(name, id)| Some((name.clone(), u32::try_from(id.as_u64()?).ok()?)));
    let declared = declared.into_iter().flatten();
    let declared = declared.map(|(id, token)| (id.parse().ok(), &token["content"]));
    Ok(listed
        .chain(declared)
        .map(|(id, name)| Some((name.as_str()?.to_string(), u32::try_from(id?).ok()?)))
        .chain(spelled)
        .flatten()
        .collect())
}

/// Each image as its tower takes it, and the tokens that stand for it, against the published processor's.
fn check_images(prompt: &dyn ImagePrompt, fixture: &Path, golden: &Golden) -> anyhow::Result<()> {
    let config = ["preprocessor_config.json", "processor_config.json"]
        .iter()
        .find_map(|file| std::fs::read_to_string(fixture.join(file)).ok())
        .unwrap_or_else(|| NO_PROCESSOR.to_string());
    let config = PreProcessorConfig::from_processor_config_json(&config)?;
    let names = token_names(fixture)?;
    let id = |token: &PromptToken| match token {
        PromptToken::Id(id) => *id,
        PromptToken::Text(text) => names[*text],
    };
    assert_eq!(Some(id(&prompt.placeholder())), golden.image_token);
    let mut runs = Vec::new();
    for (&size, expected) in golden.images.iter().zip(&golden.pixels) {
        let prepared = prompt.prepare(&picture(size), &config)?;
        assert_eq!(prepared.pixels.dims(), expected.shape, "{size:?}");
        let ours = prepared.pixels.flatten_all()?.to_vec1::<f32>()?;
        let ours = ours.iter().step_by(expected.stride);
        assert_eq!(ours.len(), expected.samples.len());
        let apart = ours.zip(&expected.samples).map(|(a, b)| (a - b).abs());
        let worst = apart.fold(0f32, f32::max);
        eprintln!("{size:?}: pixels off by {worst}");
        assert!(worst < PIXEL_TOL, "{size:?} is off by {worst}");
        runs.push(prepared.tokens.iter().map(id).collect::<Vec<_>>());
    }
    for chat in &golden.chats {
        // a template may write its placeholder without an image, which then stays a token as any other
        let shown = chat.turns.iter().flat_map(|turn| {
            let media = turn.media.iter().filter(|(kind, _)| kind == "image");
            turn.images.iter().chain(media.map(|(_, image)| image))
        });
        let shown = shown.copied().collect::<Vec<_>>();
        if shown.is_empty() {
            continue;
        }
        let mut ids = chat.ids.as_slice();
        for image in shown {
            let run = &runs[image];
            let at = ids.windows(run.len()).position(|window| window == run);
            let at = at.ok_or_else(|| anyhow::anyhow!("image {image}'s tokens are missing"))?;
            ids = &ids[at + run.len()..];
        }
        assert!(
            !ids.contains(&golden.image_token.expect("a model of images")),
            "image tokens left over"
        );
    }
    Ok(())
}

fn golden(fixture: &Path) -> anyhow::Result<Golden> {
    let golden = std::fs::read_to_string(fixture.join(GOLDEN))?;
    Ok(serde_json::from_str(&golden)?)
}

async fn answers_as_published(name: &str, prompt: &dyn ImagePrompt) -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURES).join(name);
    check_images(prompt, &fixture, &golden(&fixture)?)?;
    chats_as_published(&fixture).await
}

async fn chats_as_published(fixture: &Path) -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    let golden = golden(fixture)?;
    for (mistake, by) in &golden.wrong {
        anyhow::ensure!(*by > VISIBLE, "the fixture hides {mistake}: {by}");
    }

    let golden = &golden;
    let cuda_only = std::env::var_os("INFERENCE_TEST_CUDA_ONLY").is_some();
    let has_cuda = cfg!(feature = "cuda") && Device::new_cuda(0).is_ok();
    let has_gguf = fixture.join(GGUF).exists();
    let mut failures = Vec::new();
    for gguf in [false, true].into_iter().filter(|gguf| !gguf || has_gguf) {
        let checkpoint = copied(fixture, gguf)?;
        let chats = match &golden.gguf_chats {
            Some(chats) if gguf => chats,
            _ => &golden.chats,
        };
        for cuda in [false, true]
            .into_iter()
            .filter(|&cuda| if cuda { has_cuda } else { !cuda_only })
        {
            let tol = match cuda {
                true if fixture.ends_with(LING3_VL) => LING3_VL_CUDA_TOL,
                true => CUDA_TOL,
                false => CPU_TOL,
            };
            for paged in [false, true] {
                let label = format!("gguf={gguf} cuda={cuda} paged={paged}");
                let model = load(fixture, checkpoint.path(), gguf, cuda, paged).await?;
                // each alone, then all at once over the prefixes those left behind
                let mut alone = Vec::new();
                for chat in chats {
                    alone.push(difference(&model, golden, chat).await);
                }
                let together = chats.iter().map(|chat| difference(&model, golden, chat));
                let together = futures::future::join_all(together).await;
                // one twice in a row: what a recurrent model still holds of chats sent at once depends on their order
                let longest = chats.iter().max_by_key(|chat| chat.ids.len());
                let longest = longest.expect("a fixture with chats");
                let mut again = Vec::new();
                for _ in 0..2 {
                    again.push(difference(&model, golden, longest).await);
                }
                if paged && cuda && matches!(again[1], Ok((_, 0))) {
                    failures.push(format!("{label}: the prefix cache served nothing"));
                }
                for (round, results) in [("alone", alone), ("together", together), ("again", again)]
                {
                    for (i, result) in results.into_iter().enumerate() {
                        eprintln!("{label} chat {i} {round}: {result:?}");
                        match result {
                            Ok((worst, _)) if worst < tol => {}
                            other => failures.push(format!("{label} chat {i} {round}: {other:?}")),
                        }
                    }
                }
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));

    if cuda_only {
        return Ok(());
    }
    // the UQFF an ISQ load writes reloads, its residual tensors under the names the model reads, and decodes alike
    let checkpoint = copied(fixture, false)?;
    let builder = |dir: &Path| {
        MultimodalModelBuilder::new(dir.to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
    };
    let chat = &golden.chats[1];
    let request = || request(golden, chat);
    let steps = chat.tokens.len();
    let (written, read) =
        traces::isq_and_uqff_reload_traces(checkpoint.path(), builder, request, steps).await?;
    anyhow::ensure!(
        traces::close(&written, &read, UQFF_TOL),
        "the UQFF reload moved: {read:?} vs {written:?}"
    );
    Ok(())
}

/// The same answers from prompts that go in a few tokens at a time.
async fn chunked_chats_as_published(fixture: &Path) -> anyhow::Result<()> {
    let golden = golden(fixture)?;
    let checkpoint = copied(fixture, false)?;
    let cuda_only = std::env::var_os("INFERENCE_TEST_CUDA_ONLY").is_some();
    let has_cuda = cfg!(feature = "cuda") && Device::new_cuda(0).is_ok();
    for cuda in [false, true]
        .into_iter()
        .filter(|&cuda| if cuda { has_cuda } else { !cuda_only })
    {
        let tol = if cuda { CUDA_TOL } else { CPU_TOL };
        // longest first, or the prefix cache would serve what the chunks should read
        let model = load_chunked(
            fixture,
            checkpoint.path(),
            false,
            cuda,
            true,
            Some(SHORT_CHUNK),
        )
        .await?;
        for (i, chat) in golden.chats.iter().enumerate().rev() {
            let (worst, _) = difference(&model, &golden, chat).await?;
            eprintln!("cuda={cuda} chat {i} in chunks: {worst}");
            anyhow::ensure!(worst < tol, "cuda={cuda} chat {i} in chunks: {worst}");
        }
    }
    Ok(())
}

fn config(name: &str) -> anyhow::Result<String> {
    let path = Path::new(FIXTURES).join(name).join("config.json");
    Ok(std::fs::read_to_string(path)?)
}

async fn refused_drafts_change_nothing(
    golden: &Golden,
    plain: &Model,
    drafting: &Model,
    tol: f32,
) -> anyhow::Result<()> {
    let counts = drafts_change_nothing(golden, plain, drafting, tol).await?;
    for (i, (made, taken)) in counts.into_iter().enumerate() {
        anyhow::ensure!(taken < made, "chat {i}: no draft was refused");
    }
    Ok(())
}

/// Each chat's drafted tokens, made and taken.
async fn drafts_change_nothing(
    golden: &Golden,
    plain: &Model,
    drafting: &Model,
    tol: f32,
) -> anyhow::Result<Vec<(usize, usize)>> {
    let mut chats = Vec::new();
    let counts = || -> anyhow::Result<(usize, usize)> {
        let stats = drafting.speculative_stats()?.data;
        Ok((
            stats.iter().map(|stats| stats.draft_tokens_proposed).sum(),
            stats.iter().map(|stats| stats.draft_tokens_accepted).sum(),
        ))
    };
    for (i, chat) in golden.chats.iter().enumerate() {
        let steps = MINICPM_DRAFTED_STEPS;
        let (made_before, taken_before) = counts()?;
        let (expected, _) = traces::greedy(plain, request(golden, chat), steps).await?;
        let (drafted, _) = traces::greedy(drafting, request(golden, chat), steps).await?;
        // an answer leaves before its last step is counted
        for _ in 0..COUNT_POLLS {
            if counts()?.0 > made_before {
                break;
            }
            tokio::time::sleep(COUNT_POLL).await;
        }
        let (made, taken) = counts()?;
        let (made, taken) = (made - made_before, taken - taken_before);
        eprintln!("chat {i}: {taken} of {made} drafts taken");
        anyhow::ensure!(
            traces::close(&drafted, &expected, tol),
            "chat {i}: {drafted:?} with drafts, {expected:?} without"
        );
        chats.push((made, taken));
    }
    Ok(chats)
}

pub(super) async fn run_cases(cases: Vec<concurrent_cases::Case>) {
    // the default f16 cache rounds by more than CPU_TOL; set once before spawning tasks
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    concurrent_cases::run(cases).await;
}

macro_rules! vlm_concurrent_cases {
    ([$($case:ident: $mib:expr),+ $(,)?]) => {
        #[tokio::test(flavor = "multi_thread")]
        async fn concurrent_cases() {
            super::run_cases(vec![$(super::concurrent_cases::Case {
                name: stringify!($case),
                vram_mib: $mib,
                run: || Box::pin($case()),
            }),+])
            .await
        }
    };
}

mod deepseek;
mod llama_gemma_phi;
mod other;
mod qwen;
mod ssm;
