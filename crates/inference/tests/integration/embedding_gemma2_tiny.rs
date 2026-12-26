//! A tiny EmbeddingGemma 2 checkpoint with the published config fields, tensor names and tokenizer parts, against
//! transformers' embeddings of texts, pictures, clips and items that mix them, prepared by the published processor.
//! scripts/embedding_gemma2_reference.py regenerates the fixture. The published weights are checked when
//! `INFERENCE_TEST_EMBEDDING_GEMMA2` is a checkpoint into which the script's `published` wrote its golden.json,
//! and `INFERENCE_TEST_EMBEDDING_GEMMA2_GGUF` the directory of its GGUF pair.

use std::path::{Path, PathBuf};

use base64::{Engine as _, prelude::BASE64_STANDARD};
use inference::{
    AudioInput, EmbeddingModelBuilder, EmbeddingPart, EmbeddingRequestBuilder, EmbeddingUrlPart,
    EmbeddingVector, GgufModelBuilder, IsqType, Model, ModelDType, UqffEmbeddingModelBuilder,
};
use inference_models_gemma::loaders::EmbeddingGemma2Loader;
use inference_nn::loaders::DeviceMappedModelLoader;
use inference_quant::PackFactor;
#[cfg(feature = "metal")]
use inference_tensor::Tensor;
use inference_tensor::{DType, Device};
use serde_json::{Value, json};

#[path = "../support/traces.rs"]
mod traces;

use crate::tiny_harness::max_abs_diff;
use traces::uqff_files;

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
const PROJECTOR: &str = "mmproj.gguf";
const GGUF: &str = "model.gguf";
const TOL: f32 = 2e-5;
// flash attention takes f32 states as f16
const CUDA_TOL: f32 = 5e-3;
// matrix cores multiply f16 operands
#[cfg(feature = "vulkan")]
const VULKAN_TOL: f32 = 5e-3;
// a wrong config must move some component by this much for the fixture to count as able to see it
const VISIBLE: f32 = 0.02;
const ROUNDED_MIN_COSINE: f32 = 0.99;
const COPIES: usize = 4;
const METAL: &str = "metal:0";
// between the items of clips and those of images
const SHORT_CONTEXT: usize = 100;
const PUBLISHED_ENV: &str = "INFERENCE_TEST_EMBEDDING_GEMMA2";
// the directory of llama.cpp's conversion
const PUBLISHED_GGUF_ENV: &str = "INFERENCE_TEST_EMBEDDING_GEMMA2_GGUF";
const PUBLISHED_GGUF: &str = "embeddinggemma-2-BF16.gguf";
const PUBLISHED_PROJECTOR: &str = "mmproj-embeddinggemma-2-BF16.gguf";
const PUBLISHED_TOL: f32 = 2e-4;
const PUBLISHED_CUDA_TOL: f32 = 2e-3;
const NO_IMAGES: &str = "has no image encoder";

/// A text, or the file of a picture or a clip beside the golden.
#[derive(Clone, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum Part {
    Text(String),
    Image(String),
    Audio(String),
}

#[derive(serde::Deserialize)]
struct Case {
    parts: Vec<Part>,
    tokens: usize,
    embedding: Vec<f32>,
}

impl Case {
    /// A text-only item's text.
    fn text(&self) -> Option<&str> {
        match self.parts.as_slice() {
            [Part::Text(text)] => Some(text),
            _ => None,
        }
    }

    fn load(&self, dir: &Path) -> anyhow::Result<Vec<EmbeddingPart>> {
        let load = |part: &Part| {
            anyhow::Ok(match part {
                Part::Text(text) => EmbeddingPart::Text(text.clone()),
                Part::Image(name) => EmbeddingPart::Image(image::open(dir.join(name))?),
                Part::Audio(name) => {
                    let clip = std::fs::read(dir.join(name))?;
                    EmbeddingPart::Audio(AudioInput::from_bytes(&clip)?)
                }
            })
        };
        self.parts.iter().map(load).collect()
    }
}

/// Each golden item of the fixture as a request's parts.
pub(crate) fn fixture_items() -> anyhow::Result<Vec<Vec<EmbeddingPart>>> {
    let fixture = Path::new(FIXTURE);
    let cases = golden(fixture)?;
    cases.iter().map(|case| case.load(fixture)).collect()
}

fn golden(dir: &Path) -> anyhow::Result<Vec<Case>> {
    let path = dir.join("golden.json");
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

fn golden_texts() -> anyhow::Result<Vec<Case>> {
    let mut cases = golden(Path::new(FIXTURE))?;
    cases.retain(|case| case.text().is_some());
    Ok(cases)
}

/// The fixture's checkpoint, with `edit` merged into its text config.
pub(crate) fn checkpoint(edit: &Value) -> anyhow::Result<tempfile::TempDir> {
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

/// The fixture's checkpoint with random attention of the published head widths, which Metal's fused kernels take.
#[cfg(feature = "metal")]
fn published_widths_checkpoint() -> anyhow::Result<tempfile::TempDir> {
    use rand::{SeedableRng, rngs::StdRng};
    use rand_distr::{Distribution, Normal};

    // the fixture's and the published widths
    const SLIDING: [usize; 2] = [8, 256];
    const FULL: [usize; 2] = [16, 512];
    const VISION: [usize; 2] = [16, 64];
    const STD: f32 = 0.15;
    const SEED: u64 = 1688;
    let full = json!({"head_dim": FULL[1], "num_key_value_heads": 1});
    let dir = checkpoint(&json!({
        "head_dim": SLIDING[1],
        "per_layer_config": {"01": full, "02": full},
    }))?;
    let path = dir.path().join("config.json");
    let mut config: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    for key in ["head_dim", "global_head_dim"] {
        config["vision_config"][key] = json!(VISION[1]);
    }
    std::fs::write(path, config.to_string())?;

    let path = dir.path().join("model.safetensors");
    let mut weights = inference_tensor::safetensors::load(&path, &Device::Cpu)?;
    let mut names: Vec<_> = weights.keys().cloned().collect();
    names.sort();
    let mut rng = StdRng::seed_from_u64(SEED);
    for name in names {
        let [fixture, published] = match name.split_once(".self_attn.") {
            Some((layer, _)) if layer.starts_with("vision_tower.") => VISION,
            Some(("language_model.layers.0", _)) => SLIDING,
            Some((layer, _)) if layer.starts_with("language_model.") => FULL,
            _ => continue,
        };
        let widen = published / fixture;
        let weight = &weights[&name];
        let mut dims = weight.dims().to_vec();
        // the output projection reads the heads, the others write them
        let heads = usize::from(name.contains(".o_proj."));
        dims[heads] *= widen;
        // the scores of wider queries and keys stay in the fixture's range, or the softmax magnifies rounding
        let (mean, std) = if name.contains("_norm.") {
            let scale = (widen as f32).sqrt().recip();
            (scale, scale * STD)
        } else {
            (0., STD)
        };
        let normal = Normal::new(mean, std)?;
        let count = dims.iter().product();
        let values: Vec<f32> = (0..count).map(|_| normal.sample(&mut rng)).collect();
        let wide = Tensor::from_vec(values, dims, &Device::Cpu)?.to_dtype(weight.dtype())?;
        weights.insert(name, wide);
    }
    inference_tensor::safetensors::save(&weights, path)?;
    Ok(dir)
}

fn builder(dir: &Path, device: Option<&str>) -> EmbeddingModelBuilder {
    let builder = EmbeddingModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32);
    match device {
        Some(device) => builder.with_device(device),
        None => builder.with_force_cpu(),
    }
}

async fn load_gguf(
    dir: &Path,
    model: &str,
    projector: Option<&str>,
    device: Option<&str>,
) -> anyhow::Result<Model> {
    let mut builder = GgufModelBuilder::new(dir.to_string_lossy(), vec![model.to_string()])
        .with_dtype(ModelDType::F32);
    if let Some(projector) = projector {
        builder = builder.with_mmproj_files(vec![projector]);
    }
    let builder = match device {
        Some(device) => builder.with_device(device),
        None => builder.with_force_cpu(),
    };
    Ok(builder.build().await?)
}

/// The largest difference of `model` over the golden items of `dir`, each alone and then `copies` of all at once.
async fn difference(
    model: &Model,
    dir: &Path,
    cases: &[Case],
    copies: usize,
) -> anyhow::Result<f32> {
    let mut worst = 0f32;
    for case in cases {
        let ours = model.embed_parts(case.load(dir)?).await?;
        let off = max_abs_diff(&ours, &case.embedding);
        eprintln!("  {} tokens: off by {off:.2e}", case.tokens);
        worst = worst.max(off);
    }
    let cases: Vec<_> = cases.iter().cycle().take(copies * cases.len()).collect();
    let items = (cases.iter())
        .map(|case| case.load(dir))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let together = items.into_iter().map(|parts| model.embed_parts(parts));
    let ours = futures::future::try_join_all(together).await?;
    let together = (ours.iter().zip(&cases))
        .map(|(ours, case)| max_abs_diff(ours, &case.embedding))
        .fold(0f32, f32::max);
    eprintln!("  together: off by {together:.2e}");
    Ok(worst.max(together))
}

/// A device to load on in F32, with how far the fixture's and the published weights' embeddings may be off there.
struct Place {
    device: Option<&'static str>,
    tolerance: f32,
    published: f32,
}

fn places() -> Vec<Place> {
    let place = |device, tolerance, published| Place {
        device,
        tolerance,
        published,
    };
    let mut places = vec![place(None, TOL, PUBLISHED_TOL)];
    if cfg!(feature = "cuda") && Device::new_cuda(0).is_ok() {
        places.push(place(Some("cuda:0"), CUDA_TOL, PUBLISHED_CUDA_TOL));
    }
    // its kernels keep f32, so it is held to the CPU's tolerances
    if cfg!(feature = "metal") && Device::new_metal(0).is_ok() {
        places.push(place(Some(METAL), TOL, PUBLISHED_TOL));
    }
    places
}

#[tokio::test]
async fn items_embed_as_the_reference() -> anyhow::Result<()> {
    let places = places().into_iter();
    embed_as_the_reference(places.map(|p| (p.device, p.tolerance)).collect()).await
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn items_embed_as_the_reference_on_vulkan() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        eprintln!("skipping: no Vulkan device");
        return Ok(());
    }
    embed_as_the_reference(vec![(Some("vulkan:0"), VULKAN_TOL)]).await
}

async fn embed_as_the_reference(places: Vec<(Option<&str>, f32)>) -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURE);
    let cases = golden(fixture)?;
    let dir = checkpoint(&json!({}))?;
    for (device, tolerance) in places {
        for (format, model) in [
            ("safetensors", builder(dir.path(), device).build().await?),
            (
                "GGUF",
                load_gguf(fixture, GGUF, Some(PROJECTOR), device).await?,
            ),
        ] {
            eprintln!("{format} on {device:?}");
            let off = difference(&model, fixture, &cases, COPIES).await?;
            anyhow::ensure!(off < tolerance, "{format} on {device:?}: off by {off}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_processor_configs_image_budget_goes_before_the_models() -> anyhow::Result<()> {
    const BUDGET: usize = 70;
    let fixture = Path::new(FIXTURE);
    let mut cases = golden(fixture)?;
    cases.retain(|case| matches!(case.parts[..], [Part::Image(_)]));
    let settings = |tokens: usize| {
        json!({"image_processor": {"max_soft_tokens": tokens}, "video_processor": {"max_soft_tokens": 140}})
            .to_string()
    };

    let asked = checkpoint(&json!({}))?;
    std::fs::write(asked.path().join("processor_config.json"), settings(BUDGET))?;
    // the published repository has one too, of audio settings alone
    let audio = json!({"feature_size": 128, "hop_length": 160}).to_string();
    std::fs::write(asked.path().join("preprocessor_config.json"), audio)?;
    let own = checkpoint(&json!({}))?;
    let path = own.path().join("config.json");
    let mut config: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    config["vision_config"]["default_output_length"] = json!(BUDGET);
    std::fs::write(path, config.to_string())?;

    let uqff = tempfile::tempdir()?;
    let written = builder(asked.path(), None)
        .with_isq(IsqType::Q8_0)
        .write_uqff(uqff.path().join("model.uqff"))
        .build()
        .await?;
    drop(written);
    assert_eq!(
        std::fs::read_to_string(uqff.path().join("processor_config.json"))?,
        settings(BUDGET)
    );

    let asked_model = builder(asked.path(), None).build().await?;
    let own_model = builder(own.path(), None).build().await?;
    for case in &cases {
        let ours = asked_model.embed_parts(case.load(fixture)?).await?;
        assert_eq!(ours, own_model.embed_parts(case.load(fixture)?).await?);
        let off = max_abs_diff(&ours, &case.embedding);
        anyhow::ensure!(
            off > TOL,
            "{} tokens: only {off} from the config's budget",
            case.tokens
        );
    }

    std::fs::write(asked.path().join("processor_config.json"), settings(300))?;
    let refused = builder(asked.path(), None).build().await;
    let error = format!(
        "{:#}",
        refused
            .err()
            .expect("a budget the published processor refuses")
    );
    anyhow::ensure!(error.contains("got 300"), "{error}");
    Ok(())
}

#[tokio::test]
async fn a_request_mixes_texts_and_items_of_parts() -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURE);
    let cases = golden(fixture)?;
    let url = |mime: &str, name: &str| {
        let data = BASE64_STANDARD.encode(std::fs::read(fixture.join(name))?);
        anyhow::Ok(format!("data:{mime};base64,{data}"))
    };
    let cases: Vec<_> = cases.iter().cycle().take(COPIES * cases.len()).collect();
    let mut request = EmbeddingRequestBuilder::new();
    for case in &cases {
        if let Some(text) = case.text() {
            request = request.add_prompt(text);
            continue;
        }
        let parts = case.parts.iter().map(|part| {
            anyhow::Ok(match part {
                Part::Text(text) => EmbeddingUrlPart::Text(text.clone()),
                Part::Image(name) => EmbeddingUrlPart::Image(url("image/png", name)?),
                Part::Audio(name) => EmbeddingUrlPart::Audio(url("audio/wav", name)?),
            })
        });
        request = request.add_parts(parts.collect::<anyhow::Result<Vec<_>>>()?);
    }
    let request = request.build()?;
    for Place {
        device, tolerance, ..
    } in places()
    {
        let model = load_gguf(fixture, GGUF, Some(PROJECTOR), device).await?;
        let response = model.generate_embeddings(request.clone()).await?;
        assert_eq!(response.data.len(), cases.len());
        for (ours, case) in response.data.iter().zip(&cases) {
            let EmbeddingVector::Float(ours) = &ours.embedding else {
                anyhow::bail!("not floats");
            };
            let off = max_abs_diff(ours, &case.embedding);
            anyhow::ensure!(
                off < tolerance,
                "{} tokens on {device:?}: off by {off}",
                case.tokens
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn an_item_too_long_for_the_context_is_refused() -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURE);
    let dir = checkpoint(&json!({}))?;
    let limit = json!({ "max_seq_length": SHORT_CONTEXT }).to_string();
    std::fs::write(dir.path().join("sentence_bert_config.json"), limit)?;
    let model = builder(dir.path(), None).build().await?;
    for case in golden(fixture)? {
        let embedded = model.embed_parts(case.load(fixture)?).await;
        if case.tokens <= SHORT_CONTEXT {
            embedded?;
            continue;
        }
        let error = embedded.unwrap_err().to_string();
        let expected = format!("{} tokens exceed the {SHORT_CONTEXT}-token", case.tokens);
        anyhow::ensure!(error.contains(&expected), "{error}");
    }
    Ok(())
}

#[tokio::test]
async fn a_gguf_without_its_projector_embeds_text_only() -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURE);
    let model = load_gguf(fixture, GGUF, None, None).await?;
    let off = difference(&model, fixture, &golden_texts()?, COPIES).await?;
    anyhow::ensure!(off < TOL, "off by {off}");
    let cases = golden(fixture)?;
    let picture = (cases.iter()).find(|case| matches!(case.parts[..], [Part::Image(_)]));
    let picture = picture.expect("a picture alone").load(fixture)?;
    let error = model.embed_parts(picture).await.unwrap_err().to_string();
    anyhow::ensure!(error.contains(NO_IMAGES), "{error}");
    Ok(())
}

#[tokio::test]
async fn a_wrong_config_shows_in_the_texts() -> anyhow::Result<()> {
    let texts = golden_texts()?;
    let same_rope = json!({"rope_theta": 10000.0});
    for edit in [
        json!({"sliding_window": 3}),
        json!({"layer_types": ["full_attention", "full_attention", "full_attention"]}),
        json!({"rope_parameters": {"full_attention": same_rope, "sliding_attention": same_rope}}),
        json!({"hidden_activation": "silu"}),
    ] {
        let dir = checkpoint(&edit)?;
        let model = builder(dir.path(), None).build().await?;
        let off = difference(&model, Path::new(FIXTURE), &texts, COPIES).await?;
        eprintln!("{edit}: off by {off:.2e}");
        anyhow::ensure!(off > VISIBLE, "{edit} moves the embeddings by only {off}");
    }
    Ok(())
}

/// Pictures of one size, and clips of one length, whose items differ in nothing but the media.
#[tokio::test]
async fn other_media_of_the_same_size_embed_apart() -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURE);
    let picture = |name: &str| anyhow::Ok(EmbeddingPart::Image(image::open(fixture.join(name))?));
    let clip = |name: &str| AudioInput::from_bytes(&std::fs::read(fixture.join(name))?);
    let short = clip("short.wav")?;
    let mut long = clip("long.wav")?;
    long.samples.truncate(short.samples.len());
    let pairs = [
        [picture("wide.png")?, picture("clear.png")?],
        [short, long].map(EmbeddingPart::Audio),
    ];
    let dir = checkpoint(&json!({}))?;
    for Place { device, .. } in places() {
        let model = builder(dir.path(), device).build().await?;
        for [one, other] in pairs.clone() {
            let one = model.embed_parts(vec![one]).await?;
            let apart = max_abs_diff(&one, &model.embed_parts(vec![other]).await?);
            eprintln!("{device:?}: apart by {apart:.2e}");
            anyhow::ensure!(apart > VISIBLE, "{device:?}: apart by only {apart}");
        }
    }
    Ok(())
}

/// Every size takes other attention shapes, up to a full image budget and the 30 seconds kept of a clip. In F32, and
/// in the dtype an unset one picks.
#[cfg(feature = "metal")]
#[tokio::test]
async fn inputs_of_any_size_embed_on_metal_as_on_the_cpu() -> anyhow::Result<()> {
    const PICTURES: [(u32, u32); 5] = [(1, 1), (17, 13), (8, 2000), (2000, 8), (1900, 1100)];
    const RATE: u32 = 16000;
    const CLIP_LENGTHS: [usize; 4] = [400, 5000, 80000, 600_000];
    if Device::new_metal(0).is_err() {
        eprintln!("skipping: no Metal device");
        return Ok(());
    }
    let word = EmbeddingPart::Text("hello".to_string());
    let mut media = vec![("a word".to_string(), word)];
    for (width, height) in PICTURES {
        let picture = image::RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([x * 7 + y, y * 5, x ^ y].map(|level| level.to_le_bytes()[0]))
        });
        let name = format!("{width}x{height}");
        media.push((name, EmbeddingPart::Image(picture.into())));
    }
    for length in CLIP_LENGTHS {
        let sweep = |i: usize| 0.3 * (i as f32 * 0.05 * (1. + i as f32 / 5e4)).sin();
        let clip = AudioInput {
            samples: (0..length).map(sweep).collect(),
            sample_rate: RATE,
            channels: 1,
        };
        media.push((format!("{length} samples"), EmbeddingPart::Audio(clip)));
    }
    for dir in [checkpoint(&json!({}))?, published_widths_checkpoint()?] {
        let cpu = builder(dir.path(), None).build().await?;
        let load = || builder(dir.path(), Some(METAL));
        let metal = load().build().await?;
        let rounded = load().with_dtype(ModelDType::Auto).build().await?;
        for (name, part) in media.clone() {
            let expected = cpu.embed_parts(vec![part.clone()]).await?;
            let off = max_abs_diff(&metal.embed_parts(vec![part.clone()]).await?, &expected);
            let cosine = cosine(&rounded.embed_parts(vec![part]).await?, &expected);
            eprintln!("{name}: off by {off:.2e}, cosine {cosine} rounded");
            anyhow::ensure!(off < TOL, "{name}: off by {off}");
            anyhow::ensure!(cosine > ROUNDED_MIN_COSINE, "{name}: cosine {cosine}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_quantized_encoder_embeds_close_to_the_reference() -> anyhow::Result<()> {
    let dir = checkpoint(&json!({}))?;
    let model = builder(dir.path(), None).with_isq(IsqType::Q8_0);
    embeds_close_to_the_reference(&model.build().await?).await
}

/// In the dtype an unset one picks there, bf16, and quantized.
#[cfg(feature = "metal")]
#[tokio::test]
async fn a_rounded_encoder_embeds_close_to_the_reference_on_metal() -> anyhow::Result<()> {
    if Device::new_metal(0).is_err() {
        eprintln!("skipping: no Metal device");
        return Ok(());
    }
    let dir = checkpoint(&json!({}))?;
    let load = || builder(dir.path(), Some(METAL));
    for rounded in [
        load().with_dtype(ModelDType::Auto),
        load().with_isq(IsqType::Q8_0),
    ] {
        embeds_close_to_the_reference(&rounded.build().await?).await?;
    }
    Ok(())
}

/// The cosine of two embeddings, which are unit vectors.
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

async fn embeds_close_to_the_reference(model: &Model) -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURE);
    for case in &golden(fixture)? {
        let ours = model.embed_parts(case.load(fixture)?).await?;
        let cosine = cosine(&ours, &case.embedding);
        eprintln!("  {} tokens: cosine {cosine}", case.tokens);
        anyhow::ensure!(
            cosine > ROUNDED_MIN_COSINE,
            "{} tokens: cosine {cosine}",
            case.tokens
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_uqff_keeps_the_towers() -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURE);
    let cases = golden(fixture)?;
    let dir = checkpoint(&json!({}))?;
    let uqff = tempfile::tempdir()?;
    let quantized = builder(dir.path(), None)
        .with_isq(IsqType::Q8_0)
        .write_uqff(uqff.path().join("model.uqff"))
        .build()
        .await?;
    let mut expected = Vec::new();
    for case in &cases {
        expected.push(quantized.embed_parts(case.load(fixture)?).await?);
    }
    drop(quantized);
    let files = uqff_files(uqff.path())?;
    let reloaded =
        UqffEmbeddingModelBuilder::new(uqff.path().to_string_lossy(), vec![files[0].clone()])
            .into_inner()
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await?;
    for (case, expected) in cases.iter().zip(&expected) {
        let ours = reloaded.embed_parts(case.load(fixture)?).await?;
        assert_eq!(&ours, expected, "{} tokens", case.tokens);
        anyhow::ensure!(max_abs_diff(&ours, &case.embedding) > TOL, "not quantized");
    }
    Ok(())
}

#[test]
fn the_towers_are_counted_in_the_size() -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURE);
    let mut config: Value =
        serde_json::from_str(&std::fs::read_to_string(fixture.join("config.json"))?)?;
    let size = |config: &Value| {
        let pack = PackFactor::ONE;
        let config = config.to_string();
        EmbeddingGemma2Loader.non_mapped_size_in_bytes(&config, DType::F32, pack, None, None)
    };
    let whole = size(&config)?;
    for tower in ["vision_config", "audio_config"] {
        config[tower] = Value::Null;
    }
    let counted = whole - size(&config)?;
    let weights =
        inference_tensor::safetensors::load(fixture.join("model.safetensors"), &Device::Cpu)?;
    let actual: usize = (weights.iter())
        .filter(|(name, _)| !name.starts_with("language_model."))
        .map(|(_, tensor)| tensor.elem_count() * DType::F32.size_in_bytes())
        .sum();
    let off = counted.abs_diff(actual);
    anyhow::ensure!(
        off * 100 < actual,
        "counted {counted} bytes, the towers take {actual}"
    );
    Ok(())
}

/// Checks the published weights of `variable`, as `build` loads them, by the golden of the safetensors checkpoint.
async fn published<F>(
    variable: &str,
    build: impl Fn(PathBuf, Option<&'static str>) -> F,
) -> anyhow::Result<()>
where
    F: Future<Output = anyhow::Result<Model>>,
{
    let (Some(golden_dir), Some(weights)) =
        (std::env::var_os(PUBLISHED_ENV), std::env::var_os(variable))
    else {
        eprintln!("skipped: {PUBLISHED_ENV} or {variable} is not set");
        return Ok(());
    };
    let golden_dir = Path::new(&golden_dir);
    let cases = golden(golden_dir)?;
    for Place {
        device, published, ..
    } in places()
    {
        let model = build(PathBuf::from(&weights), device).await?;
        eprintln!("published weights on {device:?}");
        let off = difference(&model, golden_dir, &cases, 1).await?;
        anyhow::ensure!(off < published, "{device:?}: off by {off}");
    }
    Ok(())
}

#[tokio::test]
async fn published_items_embed_as_the_reference() -> anyhow::Result<()> {
    published(PUBLISHED_ENV, |dir, device| async move {
        Ok(builder(&dir, device).build().await?)
    })
    .await
}

#[tokio::test]
async fn published_gguf_embeds_as_the_reference() -> anyhow::Result<()> {
    published(PUBLISHED_GGUF_ENV, |dir, device| async move {
        load_gguf(&dir, PUBLISHED_GGUF, Some(PUBLISHED_PROJECTOR), device).await
    })
    .await
}
