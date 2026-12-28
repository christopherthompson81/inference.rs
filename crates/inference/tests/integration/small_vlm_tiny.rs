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

#[path = "../support/tiny_drafter.rs"]
mod tiny_drafter;
#[path = "../support/traces.rs"]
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
const VISIBLE: f32 = 5.0 * CUDA_TOL;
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
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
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
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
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

#[tokio::test]
async fn lighton_ocr_answers_as_transformers() -> anyhow::Result<()> {
    let name = "lighton_ocr";
    let config = LightOnOcrConfig::from_json(&config(name)?)?;
    answers_as_published(name, &config.image_prompt()).await
}

#[tokio::test]
async fn lighton_ocr3_answers_as_transformers() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("lighton_ocr3")).await
}

#[tokio::test]
async fn mistral_small4_answers_as_transformers() -> anyhow::Result<()> {
    let name = "mistral_small4";
    let config = MistralSmall4Config::from_json(&config(name)?)?;
    answers_as_published(name, &config.image_prompt()).await
}

#[tokio::test]
async fn command_a_plus_answers_as_transformers() -> anyhow::Result<()> {
    let name = "command_a_plus";
    let config = Cohere2VisionConfig::from_json(&config(name)?)?;
    answers_as_published(name, &Cohere2ImagePrompt::new(&config)).await
}

#[tokio::test]
async fn janus_pro_answers_as_transformers() -> anyhow::Result<()> {
    let name = "janus_pro";
    let prompt = JanusProImagePrompt::new(&JanusProConfig::from_json(&config(name)?)?);
    answers_as_published(name, &prompt).await
}

// told which model it is, the loader has not looked at the config before
#[tokio::test]
async fn janus_pro_in_its_original_layout_names_the_converted_weights() -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURES).join("janus_pro");
    let checkpoint = tempfile::tempdir()?;
    for file in [
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    ] {
        std::fs::copy(fixture.join(file), checkpoint.path().join(file))?;
    }
    let original = r#"{"architectures": ["MultiModalityCausalLM"], "model_type": "multi_modality",
        "language_config": {"model_type": "llama"}, "vision_config": {"cls": "CLIPVisionTower"}}"#;
    std::fs::write(checkpoint.path().join("config.json"), original)?;
    for arch in [None, Some(MultimodalLoaderType::JanusPro)] {
        let mut builder =
            MultimodalModelBuilder::new(checkpoint.path().to_string_lossy()).with_force_cpu();
        if let Some(arch) = arch {
            builder = builder.with_loader_type(arch);
        }
        let error = builder.build().await.err();
        let error = format!("{:#}", error.expect("the layout is not supported"));
        assert!(
            error.contains("original layout") && error.contains("deepseek-community/Janus-Pro-7B"),
            "{error}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn sarashina2_vision_answers_as_published() -> anyhow::Result<()> {
    let name = "sarashina2_vision";
    let config = Sarashina2VisionConfig::from_json(&config(name)?)?;
    answers_as_published(name, &SarashinaImagePrompt::new(&config)).await
}

#[tokio::test]
async fn youtu_vl_answers_as_published() -> anyhow::Result<()> {
    let name = "youtu_vl";
    let config = YoutuVlConfig::from_json(&config(name)?)?;
    answers_as_published(name, &YoutuImagePrompt::new(&config)).await
}

#[tokio::test]
async fn sensenova_u1_answers_as_published() -> anyhow::Result<()> {
    let name = "sensenova_u1";
    let config = SenseNovaU1Config::from_json(&config(name)?)?;
    answers_as_published(name, &SenseNovaImagePrompt::new(&config)).await
}

#[tokio::test]
async fn cogvlm_answers_as_published() -> anyhow::Result<()> {
    let name = "cogvlm";
    let config = CogVlmConfig::from_json(&config(name)?)?;
    answers_as_published(name, &CogVlmImagePrompt::new(&config)).await
}

#[tokio::test]
async fn cogvlm2_answers_as_published() -> anyhow::Result<()> {
    let name = "cogvlm2";
    let config = CogVlmConfig::from_json(&config(name)?)?;
    answers_as_published(name, &CogVlmImagePrompt::new(&config)).await
}

#[tokio::test]
async fn internvl_answers_as_published() -> anyhow::Result<()> {
    let name = "internvl";
    let config = InternVlConfig::from_json(&config(name)?)?;
    answers_as_published(name, &InternVlImagePrompt::new(&config)).await
}

#[tokio::test]
async fn internvl_internlm2_answers_as_published() -> anyhow::Result<()> {
    let name = "internvl_internlm2";
    let config = InternVlConfig::from_json(&config(name)?)?;
    answers_as_published(name, &InternVlImagePrompt::new(&config)).await
}

#[tokio::test]
async fn internvl_hf_answers_as_transformers() -> anyhow::Result<()> {
    let name = "internvl_hf";
    let config = InternVlConfig::from_json(&config(name)?)?;
    answers_as_published(name, &InternVlImagePrompt::new(&config)).await
}

#[tokio::test]
async fn phi4_vision_answers_as_published() -> anyhow::Result<()> {
    let name = "phi4_vision";
    let config = Phi4VisionConfig::from_json(&config(name)?)?;
    answers_as_published(name, &Phi4VisionImagePrompt::new(&config)).await
}

#[tokio::test]
async fn minicpmv4_6_answers_as_transformers() -> anyhow::Result<()> {
    let name = "minicpmv4_6";
    let config = MiniCpmVConfig::from_json(&config(name)?)?;
    answers_as_published(name, &MiniCpmVImagePrompt::new(&config)).await
}

#[tokio::test]
async fn minicpmv4_7_answers_as_transformers() -> anyhow::Result<()> {
    let name = "minicpmv4_7";
    let config = MiniCpmVConfig::from_json(&config(name)?)?;
    answers_as_published(name, &MiniCpmVImagePrompt::new(&config)).await
}

#[tokio::test]
async fn minicpmv4_7_moe_answers_as_transformers() -> anyhow::Result<()> {
    let name = "minicpmv4_7_moe";
    let config = MiniCpmVConfig::from_json(&config(name)?)?;
    answers_as_published(name, &MiniCpmVImagePrompt::new(&config)).await
}

#[tokio::test]
async fn minicpm_ocr_answers_as_transformers() -> anyhow::Result<()> {
    let name = "minicpm_ocr";
    let config = MiniCpmVConfig::from_json(&config(name)?)?;
    answers_as_published(name, &MiniCpmVImagePrompt::new(&config)).await
}

#[tokio::test]
async fn dots_ocr_answers_as_published() -> anyhow::Result<()> {
    let name = "dots_ocr";
    let config = DotsOcrConfig::from_json(&config(name)?)?;
    answers_as_published(name, &DotsOcrImagePrompt::new(&config)).await
}

fn mage_vl_config(name: &str) -> anyhow::Result<MageVlConfig> {
    // the engine lifts it out of `rope_parameters` as it loads
    let mut config: serde_json::Value = serde_json::from_str(&config(name)?)?;
    let text = &mut config["text_config"];
    if let Some(theta) = text["rope_parameters"].get("rope_theta").cloned() {
        text["rope_theta"] = theta;
    }
    Ok(MageVlConfig::from_json(&config.to_string())?)
}

#[tokio::test]
async fn mage_vl_answers_as_published() -> anyhow::Result<()> {
    let name = "mage_vl";
    answers_as_published(name, &MageVlImagePrompt::new(&mage_vl_config(name)?)).await
}

#[tokio::test]
async fn mage_vl_reads_prompts_in_chunks() -> anyhow::Result<()> {
    chunked_chats_as_published(&Path::new(FIXTURES).join("mage_vl")).await
}

/// No `architectures` but in the text section, and the names of Qwen2-VL's first checkpoints.
#[tokio::test]
async fn mage_vl_cowork_answers_as_published() -> anyhow::Result<()> {
    let name = "mage_vl_cowork";
    answers_as_published(name, &MageVlImagePrompt::new(&mage_vl_config(name)?)).await
}

/// Images and videos on Vulkan, from safetensors (in chunks too) and from the GGUF pair, against the published answers.
#[cfg(feature = "vulkan")]
#[tokio::test]
async fn mage_vl_answers_as_published_on_vulkan() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let fixture = Path::new(FIXTURES).join("mage_vl");
    let golden = golden(&fixture)?;
    for (gguf, chunk) in [(false, None), (true, None), (false, Some(SHORT_CHUNK))] {
        let checkpoint = copied(&fixture, gguf)?;
        let id = checkpoint.path().to_string_lossy();
        macro_rules! on_vulkan {
            ($builder:expr) => {{
                let builder = $builder
                    .with_dtype(ModelDType::F32)
                    .with_device("vulkan:0")
                    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
                match chunk {
                    // a lone prompt's chunk is bounded by the step alone
                    Some(tokens) => builder
                        .with_max_prefill_chunk_tokens(tokens)
                        .with_max_num_batched_tokens(tokens),
                    None => builder,
                }
                .build()
                .await?
            }};
        }
        let model = match gguf {
            true => {
                on_vulkan!(GgufModelBuilder::new(id, vec![GGUF]).with_mmproj_files(vec![MMPROJ]))
            }
            false => on_vulkan!(MultimodalModelBuilder::new(id)),
        };
        // longest first, or the prefix cache would serve what the chunks should read
        for (i, chat) in golden.chats.iter().enumerate().rev() {
            let (worst, _) = difference(&model, &golden, chat).await?;
            eprintln!("vulkan gguf={gguf} chunk={chunk:?} chat {i}: {worst}");
            anyhow::ensure!(
                worst < VULKAN_TOL,
                "gguf={gguf} chunk={chunk:?} chat {i}: {worst}"
            );
        }
    }
    Ok(())
}

/// The tower's features of each image and frame apart from the answers, and the frames a video is read as.
#[test]
fn mage_vl_towers_encode_as_published() -> anyhow::Result<()> {
    #[derive(serde::Deserialize)]
    struct Features {
        /// of the images, then of the videos: a sample of each of their images or frames
        tower: Vec<Vec<Vec<f32>>>,
    }
    for (name, prefix) in [("mage_vl", "model.visual"), ("mage_vl_cowork", "visual")] {
        let fixture = Path::new(FIXTURES).join(name);
        let golden = golden(&fixture)?;
        let text = std::fs::read_to_string(fixture.join(GOLDEN))?;
        let expected = serde_json::from_str::<Features>(&text)?.tower;
        let config = mage_vl_config(name)?;
        let prompt = MageVlImagePrompt::new(&config);
        let vb = unsafe {
            inference_quant::ShardedSafeTensors::sharded(
                &[fixture.join("model.safetensors")],
                DType::F32,
                &Device::Cpu,
                None,
                std::sync::Arc::new(|_| true),
            )?
        };
        let tower = MageVlTower::new(&config.vision_config, vb.pp(prefix))?;
        let processor = std::fs::read_to_string(fixture.join("preprocessor_config.json"))?;
        let processor = PreProcessorConfig::from_processor_config_json(&processor)?;

        let mut media = Vec::new();
        for &size in &golden.images {
            media.push(vec![(prompt.prepare(&picture(size), &processor)?, 0)]);
        }
        for video in &golden.videos {
            let indices = FRAMES.frame_indices(video.frames as usize, VIDEO_FPS);
            let whole = (0..video.frames as usize).collect::<Vec<_>>();
            assert_eq!(&indices, video.sampled.as_ref().unwrap_or(&whole));
            let frames = prompt.prepare_video(&footage(&golden, video), &processor)?;
            let frames = frames.into_iter().map(|frame| frame.image);
            media.push(frames.zip(indices).collect());
        }
        assert_eq!(media.len(), expected.len());
        for (i, (images, expected)) in media.iter().zip(&expected).enumerate() {
            assert_eq!(images.len(), expected.len());
            let mut worst = 0f32;
            for ((image, frame), expected) in images.iter().zip(expected) {
                let features = tower.forward(&image.pixels, image.grid.whole, *frame)?;
                let ours = features.flatten_all()?.to_vec1::<f32>()?;
                let ours = ours.iter().step_by(TOWER_STRIDE);
                assert_eq!(ours.len(), expected.len());
                let apart = ours.zip(expected).map(|(a, b)| (a - b).abs());
                worst = apart.fold(worst, f32::max);
            }
            eprintln!("{name} medium {i}: features off by {worst}");
            assert!(worst < TOWER_TOL, "{name} medium {i} is off by {worst}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn step3_vl_answers_as_published() -> anyhow::Result<()> {
    let name = "step3_vl";
    let config = Step3VlConfig::from_json(&config(name)?)?.step_vl()?;
    answers_as_published(name, &StepImagePrompt::new(&config)).await
}

#[tokio::test]
async fn step3p7_answers_as_published() -> anyhow::Result<()> {
    let name = "step3p7";
    let config = Step3p7Config::from_json(&config(name)?)?.step_vl()?;
    answers_as_published(name, &StepImagePrompt::new(&config)).await
}

#[tokio::test]
async fn hunyuan_vl_answers_as_published() -> anyhow::Result<()> {
    let name = "hunyuan_vl";
    // the engine lifts these out of `rope_parameters` as it loads
    let mut config: serde_json::Value = serde_json::from_str(&config(name)?)?;
    let text = &mut config["text_config"];
    text["rope_scaling"] = text["rope_parameters"].take();
    text["rope_theta"] = text["rope_scaling"]["rope_theta"].clone();
    let config = HunyuanVlConfig::read(&config.to_string())?;
    answers_as_published(name, &HunyuanImagePrompt::new(&config)).await
}

#[tokio::test]
async fn kimi_k3_answers_as_published() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("kimi_k3")).await
}

#[tokio::test]
async fn qwen2_5_omni_answers_as_transformers() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("qwen2_5_omni")).await
}

#[tokio::test]
async fn qwen3_omni_answers_as_transformers() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("qwen3_omni")).await
}

#[tokio::test]
async fn mimo_v2_mm_answers_as_published() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("mimo_v2_mm")).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn mimo_v2_mm_answers_as_published_on_metal() -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURES).join("mimo_v2_mm");
    let golden = golden(&fixture)?;
    let checkpoint = copied(&fixture, false)?;
    let mut failures = Vec::new();
    for paged in [false, true] {
        let mut builder = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_device("metal:0");
        if paged {
            builder = builder.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
        }
        let model = builder.build().await?;
        for (i, chat) in golden.chats.iter().enumerate() {
            let result = difference(&model, &golden, chat).await;
            eprintln!("paged={paged} chat {i}: {result:?}");
            if !matches!(result, Ok((worst, _)) if worst < CPU_TOL) {
                failures.push(format!("paged={paged} chat {i}: {result:?}"));
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[tokio::test]
async fn dots3_note_answers_as_transformers() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("dots3_note")).await
}

#[tokio::test]
async fn dots3_note_reads_prompts_in_chunks() -> anyhow::Result<()> {
    chunked_chats_as_published(&Path::new(FIXTURES).join("dots3_note")).await
}

/// A clip goes in whole, and with short chunks and two sequences the sliding-window layers' pool is small: a clip that
/// never fits is refused while the others are answered, one that fits alone waits for them.
#[tokio::test]
async fn dots3_note_refuses_a_clip_past_the_sliding_pool() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let fixture = Path::new(FIXTURES).join("dots3_note");
    let golden = golden(&fixture)?;
    let checkpoint = copied(&fixture, false)?;
    let builder = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_max_prefill_chunk_tokens(SHORT_CHUNK)
        .with_max_num_seqs(2);
    // a CUDA build pages on the GPU only
    let (model, tol) = match cfg!(feature = "cuda") {
        true if Device::new_cuda(0).is_err() => return Ok(()),
        true => (builder.with_device("cuda:0").build().await?, CUDA_TOL),
        false => (builder.with_force_cpu().build().await?, CPU_TOL),
    };

    let samples = golden.clips.iter().map(|&(samples, _)| samples).max();
    let too_long = (samples.expect("the fixture has clips") * 5 / 4, 0);
    let media = MessageMedia {
        audios: vec![sound(too_long, &golden)],
        ..Default::default()
    };
    let messages =
        MultimodalMessages::new().add_multimodal_message(TextMessageRole::User, "What?", media);
    let answers = golden
        .chats
        .iter()
        .map(|chat| difference(&model, &golden, chat));
    let (refused, answers) = futures::join!(
        model.send_chat_request(messages),
        futures::future::join_all(answers)
    );
    let refused = format!("{:#}", refused.expect_err("the clip does not fit"));
    eprintln!("refused: {refused}");
    for part in ["--max-seqs", "--max-prefill-chunk-tokens"] {
        anyhow::ensure!(refused.contains(part), "no {part} in {refused}");
    }
    for (i, answer) in answers.into_iter().enumerate() {
        let (worst, _) = answer?;
        eprintln!("chat {i} beside it: {worst}");
        anyhow::ensure!(worst < tol, "chat {i} beside it: {worst}");
    }
    let (worst, _) = difference(&model, &golden, &golden.chats[0]).await?;
    anyhow::ensure!(worst < tol, "after the refusal: {worst}");
    Ok(())
}

/// Drafts of the untrained draft layer are mostly refused, over images and clips too, and leave the answers alone.
#[tokio::test]
async fn dots3_note_drafts_change_no_answer() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let fixture = Path::new(FIXTURES).join("dots3_note");
    let golden = golden(&fixture)?;
    for gguf in [false, true] {
        let checkpoint = copied(&fixture, gguf)?;
        let id = checkpoint.path().to_string_lossy();
        macro_rules! drafting {
            ($builder:expr) => {
                $builder
                    .with_dtype(ModelDType::F32)
                    .with_device("cuda:0")
                    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
                    .with_builtin_mtp(Some(DRAFTS))
                    .build()
                    .await?
            };
        }
        let model = match gguf {
            true => {
                drafting!(GgufModelBuilder::new(id, vec![GGUF]).with_mmproj_files(vec![MMPROJ]))
            }
            false => drafting!(MultimodalModelBuilder::new(id)),
        };
        for (i, chat) in golden.chats.iter().enumerate() {
            let (worst, _) = difference(&model, &golden, chat).await?;
            eprintln!("gguf={gguf} chat {i} with drafts: {worst}");
            anyhow::ensure!(worst < CUDA_TOL, "gguf={gguf} chat {i}: {worst}");
        }
        let together = golden
            .chats
            .iter()
            .map(|chat| difference(&model, &golden, chat));
        for (worst, _) in futures::future::try_join_all(together).await? {
            anyhow::ensure!(worst < CUDA_TOL, "gguf={gguf} together: {worst}");
        }
        let made: usize = (model.speculative_stats()?.data.iter())
            .map(|stats| stats.draft_tokens_proposed)
            .sum();
        anyhow::ensure!(made > 0, "gguf={gguf}: no drafts were made");
    }
    Ok(())
}

/// Refused drafts leave MiniCPM-V's recurrent layers as plain decoding does, over prompts with and without images, for
/// a drafter that keeps a window of its context and one that keeps all of it in the target's paged cache.
async fn minicpmv_refused_drafts_on(device: &str) -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let cuda = device == "cuda:0";
    if cuda && Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let fixture = Path::new(FIXTURES).join("minicpmv4_7");
    let golden = golden(&fixture)?;
    let checkpoint = copied(&fixture, false)?;
    let config = serde_json::from_str::<serde_json::Value>(&config("minicpmv4_7")?)?;
    let size = |key: &str| config["text_config"][key].as_u64().unwrap() as usize;
    let drafter = |layer: &str| {
        tiny_drafter::tiny_drafter(
            &tiny_drafter::DrafterTarget {
                hidden: size("hidden_size"),
                vocab: size("vocab_size"),
                taps: &[0, 1],
            },
            serde_json::json!({
                "architectures": ["DFlashDraftModel"],
                "block_size": MINICPM_DRAFTS + 1,
                "layer_types": [layer],
                "sliding_window": DRAFTER_WINDOW,
            }),
            None,
        )
    };
    let drafters = [drafter("sliding_attention")?, drafter("full_attention")?];
    let dtypes: &[ModelDType] = match cuda {
        true => &[ModelDType::F32, ModelDType::BF16, ModelDType::F16],
        false => &[ModelDType::F32],
    };
    let mut failures = Vec::new();
    for dtype in dtypes {
        for (drafter, kind) in drafters.iter().zip(["windowed", "full"]) {
            let builder = || -> anyhow::Result<_> {
                let builder = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
                    .with_dtype(*dtype)
                    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
                Ok(builder.with_device(device))
            };
            let plain = builder()?.build().await?;
            let drafting = builder()?
                .with_mtp_model(drafter.path().to_string_lossy(), Some(MINICPM_DRAFTS))
                .build()
                .await?;
            let tol = match (cuda, dtype) {
                (false, _) => CPU_TOL,
                (true, ModelDType::F32) => CUDA_TOL,
                (true, _) => HALF_DRAFTED_TOL,
            };
            if let Err(error) = refused_drafts_change_nothing(&golden, &plain, &drafting, tol).await
            {
                failures.push(format!("{dtype:?}, {kind} drafter: {error:#}"));
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[tokio::test]
async fn minicpmv_answers_the_same_with_refused_drafts() -> anyhow::Result<()> {
    minicpmv_refused_drafts_on(DRAFTING_DEVICE).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn minicpmv_answers_the_same_with_refused_drafts_on_metal() -> anyhow::Result<()> {
    minicpmv_refused_drafts_on("metal:0").await
}

/// Adds an MTP head to the checkpoint in `dir`: one that knows what follows each token of the answers.
fn add_mtp_head(dir: &Path, text: &serde_json::Value, chats: &[Chat]) -> anyhow::Result<()> {
    let size = |key: &str| text[key].as_u64().unwrap() as usize;
    let (hidden, mlp) = (size("hidden_size"), size("intermediate_size"));
    let head = size("head_dim");
    let (queries, keys) = (
        size("num_attention_heads") * head,
        size("num_key_value_heads") * head,
    );
    let mut rng = StdRng::seed_from_u64(MTP_SEED);
    let normal = Normal::new(0.0, MTP_STD)?;
    let mut drawn = |rows: usize, columns: usize| {
        let values: Vec<f32> = (0..rows * columns)
            .map(|_| normal.sample(&mut rng))
            .collect();
        Tensor::from_vec(values, (rows, columns), &Device::Cpu)
    };
    let ones = |len: usize| Tensor::ones(len, DType::F32, &Device::Cpu);
    let path = dir.join("model.safetensors");
    let mut tensors = inference_tensor::safetensors::load(&path, &Device::Cpu)?;
    let embeddings = &tensors["model.language_model.embed_tokens.weight"];
    let head_rows = tensors.get("lm_head.weight").unwrap_or(embeddings);
    let mut learned = Tensor::zeros((hidden, hidden), DType::F32, &Device::Cpu)?;
    let answers = chats.iter().flat_map(|chat| chat.tokens.windows(2));
    for (token, next) in answers
        .map(|pair| (pair[0], pair[1]))
        .collect::<BTreeMap<_, _>>()
    {
        let from = embeddings.get(token as usize)?.to_dtype(DType::F32)?;
        let to = head_rows.get(next as usize)?.to_dtype(DType::F32)?;
        let norm = from.sqr()?.sum_all()?.to_scalar::<f32>()?;
        let pair = to.unsqueeze(1)?.matmul(&from.unsqueeze(0)?)?;
        learned = (learned + pair / f64::from(norm))?;
    }
    // the token's embedding, then the hidden state
    let fc = Tensor::cat(&[learned, drawn(hidden, hidden)?], 1)?;
    let layer = "mtp.layers.0";
    for (name, tensor) in [
        ("mtp.fc.weight".to_string(), fc),
        (
            "mtp.pre_fc_norm_embedding.weight".to_string(),
            ones(hidden)?,
        ),
        ("mtp.pre_fc_norm_hidden.weight".to_string(), ones(hidden)?),
        ("mtp.norm.weight".to_string(), ones(hidden)?),
        (format!("{layer}.input_layernorm.weight"), ones(hidden)?),
        (
            format!("{layer}.post_attention_layernorm.weight"),
            ones(hidden)?,
        ),
        (format!("{layer}.self_attn.q_norm.weight"), ones(head)?),
        (format!("{layer}.self_attn.k_norm.weight"), ones(head)?),
        // the output gate's share too
        (
            format!("{layer}.self_attn.q_proj.weight"),
            drawn(2 * queries, hidden)?,
        ),
        (
            format!("{layer}.self_attn.k_proj.weight"),
            drawn(keys, hidden)?,
        ),
        (
            format!("{layer}.self_attn.v_proj.weight"),
            drawn(keys, hidden)?,
        ),
        (
            format!("{layer}.self_attn.o_proj.weight"),
            drawn(hidden, queries)?,
        ),
        (format!("{layer}.mlp.gate_proj.weight"), drawn(mlp, hidden)?),
        (format!("{layer}.mlp.up_proj.weight"), drawn(mlp, hidden)?),
        (format!("{layer}.mlp.down_proj.weight"), drawn(hidden, mlp)?),
    ] {
        tensors.insert(name, tensor);
    }
    inference_tensor::safetensors::save(&tensors, path)?;
    Ok(())
}

/// An MTP head beside MiniCPM-V's weights, as in checkpoints with Qwen3.5's own put back, changes no answer.
async fn minicpmv_mtp_head_on(device: &str) -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let cuda = device == "cuda:0";
    if cuda && Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let tol = if cuda { CUDA_TOL } else { CPU_TOL };
    for name in ["minicpmv4_6", "minicpmv4_7"] {
        let fixture = Path::new(FIXTURES).join(name);
        let golden = golden(&fixture)?;
        anyhow::ensure!(
            [true, false].iter().all(|&seen| {
                let sees = |chat: &Chat| chat.turns.iter().any(|turn| !turn.images.is_empty());
                golden.chats.iter().any(|chat| sees(chat) == seen)
            }),
            "{name}: the chats are all with images or all without"
        );
        let checkpoint = copied(&fixture, false)?;
        let config = serde_json::from_str::<serde_json::Value>(&config(name)?)?;
        add_mtp_head(checkpoint.path(), &config["text_config"], &golden.chats)?;
        let builder = || -> anyhow::Result<_> {
            let builder = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
            Ok(builder.with_device(device))
        };
        let plain = builder()?.build().await?;
        let drafting = builder()?
            .with_builtin_mtp(Some(MINICPM_DRAFTS))
            .build()
            .await?;
        refused_drafts_change_nothing(&golden, &plain, &drafting, tol)
            .await
            .context(name)?;
        let stats = drafting.speculative_stats()?.data;
        let taken: usize = stats.iter().map(|stats| stats.draft_tokens_accepted).sum();
        anyhow::ensure!(taken > 0, "{name}: no draft was taken");
    }
    Ok(())
}

#[tokio::test]
async fn minicpmv_answers_the_same_with_its_mtp_head() -> anyhow::Result<()> {
    minicpmv_mtp_head_on(DRAFTING_DEVICE).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn minicpmv_answers_the_same_with_its_mtp_head_on_metal() -> anyhow::Result<()> {
    minicpmv_mtp_head_on("metal:0").await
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

/// HunyuanVL answers the same with a DFlash drafter, over its image positions, from the checkpoint and the GGUF pair:
/// one whose drafts are mostly refused, and one that repeats the token two of the answers repeat.
async fn hunyuan_vl_drafter_on(device: &str) -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let cuda = device == "cuda:0";
    if cuda && Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let tol = if cuda { CUDA_TOL } else { CPU_TOL };
    let fixture = Path::new(FIXTURES).join("hunyuan_vl");
    let golden = golden(&fixture)?;
    let config = serde_json::from_str::<serde_json::Value>(&config("hunyuan_vl")?)?;
    let size = |key: &str| config["text_config"][key].as_u64().unwrap() as usize;
    let drafter = |layer: &str, mask: Option<u32>| {
        let mut overrides = serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "block_size": MINICPM_DRAFTS + 1,
            "layer_types": [layer],
            "sliding_window": DRAFTER_WINDOW,
        });
        if let Some(mask) = mask {
            overrides["mask_token_id"] = mask.into();
        }
        tiny_drafter::tiny_drafter(
            &tiny_drafter::DrafterTarget {
                hidden: size("hidden_size"),
                vocab: size("vocab_size"),
                taps: &[0, 1],
            },
            overrides,
            None,
        )
    };
    let (repeated, repeats) = (golden.chats.iter().enumerate())
        .filter(|(_, chat)| chat.tokens.iter().all(|token| *token == chat.tokens[0]))
        .map(|(i, chat)| (chat.tokens[0], i))
        .next_back()
        .context("no answer repeats a token")?;
    // with nothing added to a mask row, it drafts the mask token itself
    let repeater = drafter("full_attention", Some(repeated))?;
    let path = repeater.path().join("model.safetensors");
    let mut tensors = inference_tensor::safetensors::load(&path, &Device::Cpu)?;
    for name in ["self_attn.o_proj", "mlp.down_proj"] {
        let weight = tensors
            .get_mut(&format!("layers.0.{name}.weight"))
            .expect("a layer's output");
        *weight = weight.zeros_like()?;
    }
    inference_tensor::safetensors::save(&tensors, &path)?;
    let drafters = [
        ("windowed", drafter("sliding_attention", None)?),
        ("full", drafter("full_attention", None)?),
        (REPEATER, repeater),
    ];
    for gguf in [false, true] {
        let checkpoint = copied(&fixture, gguf)?;
        let load = |drafter: Option<String>| {
            let id = checkpoint.path().to_string_lossy().into_owned();
            async move {
                macro_rules! load {
                    ($builder:expr) => {{
                        let mut builder = $builder
                            .with_dtype(ModelDType::F32)
                            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
                        builder = builder.with_device(device);
                        if let Some(drafter) = drafter {
                            builder = builder.with_mtp_model(drafter, Some(MINICPM_DRAFTS));
                        }
                        anyhow::Ok(builder.build().await?)
                    }};
                }
                match gguf {
                    true => {
                        load!(GgufModelBuilder::new(id, vec![GGUF]).with_mmproj_files(vec![MMPROJ]))
                    }
                    false => load!(MultimodalModelBuilder::new(id)),
                }
            }
        };
        let plain = load(None).await?;
        for (name, drafter) in &drafters {
            let label = format!("gguf={gguf}, {name} drafter");
            let drafting = load(Some(drafter.path().to_string_lossy().into_owned())).await?;
            let counts = drafts_change_nothing(&golden, &plain, &drafting, tol)
                .await
                .context(label.clone())?;
            let (made, taken) = match *name == REPEATER {
                true => counts[repeats],
                false => counts
                    .iter()
                    .fold((0, 0), |sum, chat| (sum.0 + chat.0, sum.1 + chat.1)),
            };
            anyhow::ensure!(made > 0, "{label}: no draft was made");
            match *name == REPEATER {
                true => anyhow::ensure!(taken > 0, "{label}: no draft was taken"),
                false => anyhow::ensure!(taken < made, "{label}: no draft was refused"),
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn hunyuan_vl_answers_the_same_with_a_drafter() -> anyhow::Result<()> {
    hunyuan_vl_drafter_on(DRAFTING_DEVICE).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn hunyuan_vl_answers_the_same_with_a_drafter_on_metal() -> anyhow::Result<()> {
    hunyuan_vl_drafter_on("metal:0").await
}

/// Ling's MTP layer learned to draft these answers from the published positions, rows and columns for an image's tokens,
/// and to miss by the tokens' indices.
async fn ling3_vl_drafts_after_images_on(device: &str) -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let cuda = device == "cuda:0";
    if cuda && Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let fixture = Path::new(FIXTURES).join(LING3_VL);
    let golden = golden(&fixture)?;
    let tol = if cuda { LING3_VL_CUDA_TOL } else { CPU_TOL };
    for (gguf, chunk) in [(false, None), (false, Some(SHORT_CHUNK)), (true, None)] {
        let label = format!("gguf={gguf} chunk={chunk:?}");
        let checkpoint = copied(&fixture, gguf)?;
        let id = checkpoint.path().to_string_lossy();
        macro_rules! drafting {
            ($builder:expr) => {{
                let mut builder = $builder
                    .with_dtype(ModelDType::F32)
                    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
                    .with_builtin_mtp(Some(1));
                builder = builder.with_device(device);
                if let Some(tokens) = chunk {
                    builder = builder.with_max_prefill_chunk_tokens(tokens);
                }
                builder.build().await?
            }};
        }
        let model = match gguf {
            true => {
                drafting!(GgufModelBuilder::new(id, vec![GGUF]).with_mmproj_files(vec![MMPROJ]))
            }
            false => drafting!(MultimodalModelBuilder::new(id)),
        };
        let counts = || -> anyhow::Result<(usize, usize)> {
            let stats = model.speculative_stats()?.data;
            Ok((
                stats.iter().map(|stats| stats.draft_tokens_proposed).sum(),
                stats.iter().map(|stats| stats.draft_tokens_accepted).sum(),
            ))
        };
        for (i, chat) in golden.chats.iter().enumerate() {
            let (before, _) = counts()?;
            let (worst, _) = difference(&model, &golden, chat).await?;
            // an answer leaves before its last step is counted
            let (mut made, mut taken) = counts()?;
            for _ in 0..COUNT_POLLS {
                if made > before {
                    break;
                }
                tokio::time::sleep(COUNT_POLL).await;
                (made, taken) = counts()?;
            }
            eprintln!("{label} chat {i}: off by {worst}, {taken} of {made} drafts taken so far");
            anyhow::ensure!(worst < tol, "{label} chat {i}: {worst}");
            anyhow::ensure!(
                made > before && taken == made,
                "{label} chat {i}: {taken} of {made} drafts taken"
            );
        }
        let together = golden
            .chats
            .iter()
            .map(|chat| difference(&model, &golden, chat));
        for (worst, _) in futures::future::try_join_all(together).await? {
            anyhow::ensure!(worst < tol, "{label} together: {worst}");
        }
        let (made, taken) = counts()?;
        anyhow::ensure!(taken == made, "{label} together: {taken} of {made}");
    }
    Ok(())
}

#[tokio::test]
async fn ling3_vl_drafts_after_images() -> anyhow::Result<()> {
    ling3_vl_drafts_after_images_on(DRAFTING_DEVICE).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn ling3_vl_drafts_after_images_on_metal() -> anyhow::Result<()> {
    ling3_vl_drafts_after_images_on("metal:0").await
}

#[tokio::test]
async fn dots3_note_refuses_videos_and_answers_on() -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURES).join("dots3_note");
    let golden = golden(&fixture)?;
    let checkpoint = copied(&fixture, false)?;
    let model = load(&fixture, checkpoint.path(), false, false, false).await?;
    let video = VideoInput::from_frames(vec![picture(golden.images[0])], VIDEO_FPS, None);
    let media = MessageMedia {
        videos: vec![video],
        ..Default::default()
    };
    let messages =
        MultimodalMessages::new().add_multimodal_message(TextMessageRole::User, "What?", media);
    let refusal = model.send_chat_request(messages).await.unwrap_err();
    let refusal = refusal.to_string();
    anyhow::ensure!(refusal.contains("takes no video input"), "{refusal}");
    difference(&model, &golden, &golden.chats[1]).await?;
    Ok(())
}

#[tokio::test]
async fn muse_spark_answers_as_transformers() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("muse_spark")).await
}

#[tokio::test]
async fn ling3_vl_answers_as_published() -> anyhow::Result<()> {
    let name = LING3_VL;
    let config = BailingMoeV3VlConfig::from_json(&config(name)?)?;
    answers_as_published(name, &LingImagePrompt::new(&config)).await
}

#[tokio::test]
async fn lfm3_vl_answers_as_published() -> anyhow::Result<()> {
    let name = "lfm3_vl";
    let config = MediaConfig::from_json(&config(name)?)?;
    answers_as_published(name, &Lfm3Prompt::new(&config)).await
}

fn count_stored_prefix_entries(dir: &Path) -> usize {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| {
            let path = entry.path();
            if path.is_dir() {
                count_stored_prefix_entries(&path)
            } else {
                usize::from(path.file_name().is_some_and(|n| n == "key.bin"))
            }
        })
        .sum()
}

// More image chats than the recurrent pool has spare slots: evicted snapshots restore from the host prefix store so
// every second turn still hits the first turn's full blocks and matches an uncached answer.
async fn check_lfm3_vl_restores_evicted_image_prefixes(on_cpu: bool) -> anyhow::Result<()> {
    const CHATS: usize = 6;
    const MAX_SEQS: usize = 4;
    const BLOCK_SIZE: usize = 32;
    const REPLY_LEN: usize = 3;

    if !on_cpu && (!cfg!(feature = "cuda") || Device::new_cuda(0).is_err()) {
        return Ok(());
    }
    let fixture = Path::new(FIXTURES).join("lfm3_vl");
    let checkpoint = copied(&fixture, false)?;
    let store = tempfile::tempdir()?;
    let build = |with_store: bool| {
        let mut builder = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_max_num_seqs(MAX_SEQS)
            .with_paged_attn(
                PagedAttentionMetaBuilder::default()
                    .with_block_size(BLOCK_SIZE)
                    .build()?,
            );
        builder = if on_cpu {
            builder.with_dtype(ModelDType::F32).with_force_cpu()
        } else {
            builder.with_dtype(ModelDType::BF16).with_device("cuda:0")
        };
        if with_store {
            builder = builder.with_prefix_cache_dir(store.path().to_string_lossy(), None);
        } else {
            builder = builder.with_prefix_cache_n(None);
        }
        anyhow::Ok(builder)
    };
    let stored = build(true)?.build().await?;
    let plain = build(false)?.build().await?;

    // Distinct images and prompts so each chat has its own block-hash chain and exceeds one 32-token block.
    let base = picture((96, 64));
    let images: Vec<DynamicImage> = (0..CHATS)
        .map(|i| {
            let mut img = base.to_rgb8();
            for p in img.pixels_mut() {
                p.0[0] = p.0[0].wrapping_add((i * 37) as u8);
            }
            DynamicImage::ImageRgb8(img)
        })
        .collect();

    let first_turn = |i: usize| {
        let messages = MultimodalMessages::new().add_image_message(
            TextMessageRole::User,
            format!("Chat {i}: describe what is in this picture in detail."),
            vec![images[i].clone()],
        );
        RequestBuilder::from(messages)
            .set_sampler_temperature(0.0)
            .set_sampler_max_len(REPLY_LEN)
            .set_sampler_ignore_eos(true)
    };
    let second_turn = |i: usize| {
        let messages = MultimodalMessages::new()
            .add_image_message(
                TextMessageRole::User,
                format!("Chat {i}: describe what is in this picture in detail."),
                vec![images[i].clone()],
            )
            .add_message(TextMessageRole::Assistant, "A clear scene.")
            .add_message(
                TextMessageRole::User,
                format!("Follow-up {i}: what is on the left?"),
            );
        RequestBuilder::from(messages)
            .set_sampler_temperature(0.0)
            .set_sampler_max_len(REPLY_LEN)
            .set_sampler_ignore_eos(true)
    };

    let mut first_prompt_tokens = Vec::with_capacity(CHATS);
    for i in 0..CHATS {
        let response = stored.send_chat_request(first_turn(i)).await?;
        let prompt_tokens = response.usage.prompt_tokens;
        anyhow::ensure!(
            prompt_tokens >= BLOCK_SIZE,
            "chat {i} prompt ({prompt_tokens}) shorter than one block ({BLOCK_SIZE})"
        );
        first_prompt_tokens.push(prompt_tokens);
    }

    // Wait for background write-through threads to flush all 6 entries to the disk store.
    for _ in 0..COUNT_POLLS {
        if count_stored_prefix_entries(store.path()) >= CHATS {
            break;
        }
        tokio::time::sleep(COUNT_POLL).await;
    }
    anyhow::ensure!(
        count_stored_prefix_entries(store.path()) >= CHATS,
        "expected at least {CHATS} stored prefix entries, found {}",
        count_stored_prefix_entries(store.path())
    );

    let tol = if on_cpu { CPU_TOL } else { CUDA_TOL };
    for (i, &first_tokens) in first_prompt_tokens.iter().enumerate() {
        let (cached_trace, cached) = traces::greedy(&stored, second_turn(i), REPLY_LEN).await?;
        let (plain_trace, _) = traces::greedy(&plain, second_turn(i), REPLY_LEN).await?;
        let expected_blocks = (first_tokens.saturating_sub(1) / BLOCK_SIZE) * BLOCK_SIZE;
        anyhow::ensure!(
            cached >= expected_blocks && cached > 0,
            "chat {i} second turn cached {cached} tokens, expected at least {expected_blocks} (first turn {first_tokens})"
        );
        anyhow::ensure!(
            traces::close(&cached_trace, &plain_trace, tol),
            "chat {i} restored prefix diverged from uncached: {cached_trace:?} vs {plain_trace:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn lfm3_vl_restores_evicted_image_prefixes_from_store() -> anyhow::Result<()> {
    check_lfm3_vl_restores_evicted_image_prefixes(false).await
}

#[tokio::test]
async fn lfm3_vl_restores_evicted_image_prefixes_from_store_on_cpu() -> anyhow::Result<()> {
    check_lfm3_vl_restores_evicted_image_prefixes(true).await
}

#[tokio::test]
async fn lfm3_omni_answers_as_published() -> anyhow::Result<()> {
    let name = "lfm3_omni";
    let config = MediaConfig::from_json(&config(name)?)?;
    answers_as_published(name, &Lfm3Prompt::new(&config)).await
}

#[tokio::test]
async fn lfm3_audio_answers_as_published() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("lfm3_audio")).await
}

// not every step's logits have the same type there, and all lose the tokens that open speech
#[tokio::test]
async fn lfm3_audio_answers_from_a_quantized_head() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let fixture = Path::new(FIXTURES).join("lfm3_audio");
    let golden = golden(&fixture)?;
    let checkpoint = copied(&fixture, false)?;
    let model = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_isq(IsqType::Q8_0)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    for chat in &golden.chats {
        let steps = chat.tokens.len();
        let request = request(&golden, chat).set_sampler_max_len(steps);
        let response = model.send_chat_request(request).await?;
        assert_eq!(response.usage.completion_tokens, steps);
    }
    Ok(())
}

#[tokio::test]
async fn glm5v_answers_as_published() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("glm5v")).await
}

#[tokio::test]
async fn hy4_flash_vl_answers_as_published() -> anyhow::Result<()> {
    let name = "hy4_flash_vl";
    let config = Hy4FlashVlConfig::read(&config(name)?)?;
    answers_as_published(name, &Hy4FlashImagePrompt::new(&config)).await
}
