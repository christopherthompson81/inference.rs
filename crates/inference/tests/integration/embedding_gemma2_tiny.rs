//! A tiny EmbeddingGemma 2 checkpoint with the published config fields, tensor names and tokenizer parts, against
//! transformers' embeddings. scripts/embedding_gemma2_reference.py regenerates the fixture. The published towers are
//! checked when `INFERENCE_TEST_EMBEDDING_GEMMA2` is the checkpoint with the script's `published` output as golden.json.

use std::path::Path;

use inference::{EmbeddingModelBuilder, GgufModelBuilder, IsqType, Model, ModelDType};
use inference_models_gemma::embedding_gemma2::{
    EmbeddingGemma2Config, EmbeddingGemma2Media, EmbeddingGemma2Model,
};
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{D, DType, Device, Tensor};
use serde_json::{Value, json};

use crate::tiny_harness::{loading_meta, max_abs_diff};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/embedding_gemma2_tiny"
);
const CHECKPOINT_FILES: [&str; 8] = [
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "1_Pooling/config.json",
    "2_Normalize/config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
];
// what a load from a repository picks up beside the encoder
const UNREAD_PROJECTOR: &str = "mmproj.gguf";
const GGUF: &str = "model.gguf";
const TOL: f32 = 2e-5;
// flash attention takes f32 states as f16
const CUDA_TOL: f32 = 5e-3;
// a wrong config must move some component by this much for the fixture to count as able to see it
const VISIBLE: f32 = 0.02;
const Q8_MIN_COSINE: f32 = 0.99;
const COPIES: usize = 4;
const PUBLISHED_ENV: &str = "INFERENCE_TEST_EMBEDDING_GEMMA2";
const PUBLISHED_TOL: f32 = 2e-4;
const PUBLISHED_CUDA_TOL: f32 = 2e-3;
const MELS: usize = 128;

#[derive(serde::Deserialize)]
struct TextCase {
    text: String,
    embedding: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct ImageCase {
    /// Rows and columns
    patches: [usize; 2],
    ids: Vec<u32>,
    embedding: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct AudioCase {
    /// The last quarter of them padding
    frames: usize,
    ids: Vec<u32>,
    embedding: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Golden {
    texts: Vec<TextCase>,
    image: ImageCase,
    audio: AudioCase,
}

fn golden(dir: &Path) -> anyhow::Result<Golden> {
    let path = dir.join("golden.json");
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

/// The fixture's checkpoint, with `edit` merged into its text config.
fn checkpoint(edit: &Value) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in CHECKPOINT_FILES {
        let to = dir.path().join(file);
        std::fs::create_dir_all(to.parent().expect("a file in the checkpoint"))?;
        std::fs::copy(Path::new(FIXTURE).join(file), to)?;
    }
    let path = dir.path().join("config.json");
    let mut config: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    for (key, value) in edit.as_object().into_iter().flatten() {
        config["text_config"][key] = value.clone();
    }
    std::fs::write(path, config.to_string())?;
    Ok(dir)
}

fn builder(dir: &Path, device: Option<&str>) -> EmbeddingModelBuilder {
    let builder = EmbeddingModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32);
    match device {
        Some(_) => builder,
        None => builder.with_force_cpu(),
    }
}

async fn load_gguf(device: Option<&str>) -> anyhow::Result<Model> {
    let builder = GgufModelBuilder::new(FIXTURE, vec![GGUF.to_string()])
        .with_mmproj_files(vec![UNREAD_PROJECTOR])
        .with_dtype(ModelDType::F32);
    let builder = match device {
        Some(device) => builder.with_device(device),
        None => builder.with_force_cpu(),
    };
    Ok(builder.build().await?)
}

/// The largest difference of `model` over the golden texts, alone and all at once.
async fn text_difference(model: &Model, texts: &[TextCase]) -> anyhow::Result<f32> {
    let mut worst = 0f32;
    for case in texts {
        let ours = model.generate_embedding(&case.text).await?;
        worst = worst.max(max_abs_diff(&ours, &case.embedding));
    }
    let cases: Vec<_> = texts.iter().cycle().take(COPIES * texts.len()).collect();
    let together = cases
        .iter()
        .map(|case| model.generate_embedding(&case.text));
    for (ours, case) in futures::future::try_join_all(together)
        .await?
        .iter()
        .zip(cases)
    {
        worst = worst.max(max_abs_diff(ours, &case.embedding));
    }
    Ok(worst)
}

fn places() -> Vec<(Option<&'static str>, f32)> {
    let mut places = vec![(None, TOL)];
    if cfg!(feature = "cuda") && Device::new_cuda(0).is_ok() {
        places.push((Some("cuda:0"), CUDA_TOL));
    }
    places
}

#[tokio::test]
async fn texts_embed_as_the_reference() -> anyhow::Result<()> {
    let texts = golden(Path::new(FIXTURE))?.texts;
    let dir = checkpoint(&json!({}))?;
    for (device, tolerance) in places() {
        for (format, model) in [
            ("safetensors", builder(dir.path(), device).build().await?),
            ("GGUF", load_gguf(device).await?),
        ] {
            let off = text_difference(&model, &texts).await?;
            eprintln!("{format} on {device:?}: off by {off:.2e}");
            anyhow::ensure!(off < tolerance, "{format} on {device:?}: off by {off}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_wrong_config_shows_in_the_texts() -> anyhow::Result<()> {
    let texts = golden(Path::new(FIXTURE))?.texts;
    let same_rope = json!({"rope_theta": 10000.0});
    for edit in [
        json!({"sliding_window": 3}),
        json!({"layer_types": ["full_attention", "full_attention", "full_attention"]}),
        json!({"rope_parameters": {"full_attention": same_rope, "sliding_attention": same_rope}}),
        json!({"hidden_activation": "silu"}),
    ] {
        let dir = checkpoint(&edit)?;
        let model = builder(dir.path(), None).build().await?;
        let off = text_difference(&model, &texts).await?;
        eprintln!("{edit}: off by {off:.2e}");
        anyhow::ensure!(off > VISIBLE, "{edit} moves the embeddings by only {off}");
    }
    Ok(())
}

#[tokio::test]
async fn a_quantized_encoder_embeds_close_to_the_reference() -> anyhow::Result<()> {
    let texts = golden(Path::new(FIXTURE))?.texts;
    let dir = checkpoint(&json!({}))?;
    let model = builder(dir.path(), None)
        .with_isq(IsqType::Q8_0)
        .build()
        .await?;
    for case in &texts {
        let ours = model.generate_embedding(&case.text).await?;
        let cosine: f32 = ours.iter().zip(&case.embedding).map(|(a, b)| a * b).sum();
        anyhow::ensure!(cosine > Q8_MIN_COSINE, "{}: cosine {cosine}", case.text);
    }
    Ok(())
}

struct Encoder {
    patch: usize,
    text: EmbeddingGemma2Model,
    media: EmbeddingGemma2Media,
    device: Device,
}

impl Encoder {
    fn load(dir: &Path, device: Device) -> anyhow::Result<Self> {
        let config = std::fs::read_to_string(dir.join("config.json"))?;
        let patch = serde_json::from_str::<Value>(&config)?["vision_config"]["patch_size"].as_u64();
        let config = EmbeddingGemma2Config::from_json(&config)?;
        let weights = dir.join("model.safetensors");
        let weights = inference_tensor::safetensors::load(weights, &Device::Cpu)?;
        let vb = ShardedSafeTensors::wrap(weights, DType::F32, device.clone());
        Ok(Self {
            patch: usize::try_from(patch.expect("a patch size"))?,
            media: EmbeddingGemma2Media::new(&config, &vb)?,
            text: EmbeddingGemma2Model::new(
                &config,
                vb,
                true,
                loading_meta(&device),
                AttentionImplementation::Eager,
            )?,
            device,
        })
    }

    /// The pooled unit vector of `ids`, whose `soft.len()` media tokens from `start` hold `soft` instead.
    fn embed(&self, ids: &[u32], start: usize, soft: &Tensor) -> anyhow::Result<Vec<f32>> {
        let text = Tensor::from_slice(ids, (1, ids.len()), &self.device)?;
        let text = self.text.embed(&text)?;
        let after = start + soft.dim(1)?;
        let states = Tensor::cat(
            &[
                &text.narrow(1, 0, start)?,
                soft,
                &text.narrow(1, after, ids.len() - after)?,
            ],
            1,
        )?;
        let pooled = self.text.forward_embeds(states)?.mean(1)?;
        let norm = pooled.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
        Ok(pooled.broadcast_div(&norm)?.squeeze(0)?.to_vec1()?)
    }
}

/// Where the longest run of one id starts, and its length.
fn media_run(ids: &[u32]) -> (usize, usize) {
    let mut start = 0;
    ids.chunk_by(|a, b| a == b)
        .map(|run| {
            start += run.len();
            (start - run.len(), run.len())
        })
        .max_by_key(|(_, len)| *len)
        .expect("a prompt has tokens")
}

fn grid(numbers: impl Iterator<Item = usize>, modulus: usize) -> Vec<f32> {
    numbers
        .map(|n| f32::from(u8::try_from(n % modulus).expect("a small modulus")))
        .collect()
}

fn image(case: &ImageCase, encoder: &Encoder) -> anyhow::Result<Vec<f32>> {
    let [height, width] = case.patches.map(|patches| patches * encoder.patch);
    let pixels = (0..3 * height * width).map(|i| {
        let (channel, y, x) = (i / (height * width), i / width % height, i % width);
        channel * 7 + y * 3 + x * 5
    });
    let pixels =
        (Tensor::from_vec(grid(pixels, 17), (1, 3, height, width), &encoder.device)? / 16.)?;
    let soft = encoder.media.embed_images(&[pixels])?;
    let (start, len) = media_run(&case.ids);
    assert_eq!(soft.dim(1)?, len);
    encoder.embed(&case.ids, start, &soft)
}

fn audio(case: &AudioCase, encoder: &Encoder) -> anyhow::Result<Vec<f32>> {
    let frames = case.frames;
    let heard = frames * 3 / 4;
    let mel = (0..frames * MELS).map(|i| i / MELS * 3 + i % MELS * 5);
    let mel = Tensor::from_vec(grid(mel, 23), (1, frames, MELS), &encoder.device)?;
    let padding: Vec<f32> = (0..frames)
        .map(|t| if t < heard { 0. } else { 1. })
        .collect();
    let padding = Tensor::from_vec(padding, (1, frames), &encoder.device)?;
    let kept = (1. - padding.unsqueeze(2)?)?;
    let mel = ((mel / 11.)? - 1.)?.broadcast_mul(&kept)?;
    let (soft, _) = encoder.media.embed_audio(&mel, &padding)?;
    let (start, len) = media_run(&case.ids);
    encoder.embed(&case.ids, start, &soft.narrow(1, 0, len)?)
}

fn check_media(dir: &Path, tolerances: [f32; 2]) -> anyhow::Result<()> {
    let golden = golden(dir)?;
    for ((place, _), tolerance) in places().into_iter().zip(tolerances) {
        let device = match place {
            Some(_) => Device::new_cuda(0)?,
            None => Device::Cpu,
        };
        let encoder = Encoder::load(dir, device)?;
        for (kind, ours, theirs) in [
            (
                "picture",
                image(&golden.image, &encoder)?,
                &golden.image.embedding,
            ),
            (
                "clip",
                audio(&golden.audio, &encoder)?,
                &golden.audio.embedding,
            ),
        ] {
            let off = max_abs_diff(&ours, theirs);
            eprintln!("{kind} on {place:?}: off by {off:.2e}");
            anyhow::ensure!(off < tolerance, "{kind} on {place:?}: off by {off}");
        }
    }
    Ok(())
}

#[test]
fn pictures_and_clips_embed_as_the_reference() -> anyhow::Result<()> {
    check_media(Path::new(FIXTURE), [TOL, CUDA_TOL])
}

#[test]
fn published_pictures_and_clips_embed_as_the_reference() -> anyhow::Result<()> {
    let Some(dir) = std::env::var_os(PUBLISHED_ENV) else {
        eprintln!("skipped: {PUBLISHED_ENV} is not set");
        return Ok(());
    };
    check_media(Path::new(&dir), [PUBLISHED_TOL, PUBLISHED_CUDA_TOL])
}
