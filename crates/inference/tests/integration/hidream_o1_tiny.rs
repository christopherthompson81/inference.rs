//! HiDream-O1 on a tiny random-weight checkpoint: detection, size snapping, seeds, Dev's limits, reference images.

use base64::Engine as _;
use inference::{
    DiffusionLoaderType, DiffusionModelBuilder, ImageEditRequest, ImageGenerationRequest,
    ImageGenerationResponseFormat, Model, ModelBuilder, ModelDType,
};

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../support/hidream_o1_tiny.rs"]
mod support;
use support::{
    copy_configs, tiny_hidream_o1, tiny_hidream_o1_f32_gguf, tiny_hidream_o1_f32_gguf_without,
};

const PROMPT: &str = "a small red cube on a table";
const SEED: u64 = 7;
const ON_GPU: bool = cfg!(any(feature = "cuda", feature = "metal"));
// mean per-channel distance (of 255) of a Q8_0 GGUF's image from the checkpoint's; measured 0.79
const Q8_0_MEAN_DIFF: f64 = 4.0;
// a 4:3 reference, which the output matches at about 2048 x 2048's area, both sides patch-aligned
const REFERENCE_SIZE: (u32, u32) = (640, 480);
// a 16:9 request at the tiny checkpoint's 256-pixel edge (2560x1440 at the trained 2048)
const SNAPPED_SIZE: (u32, u32) = (320, 192);
// a 640x480 reference fit whole-patch at the 256-pixel edge (2336x1760 at the trained 2048)
const MATCHED_SIZE: (u32, u32) = (288, 192);
const VISION_PREFIX: &str = "model.visual.";
const LITERAL_PAD_PROMPT: &str = "a cube labelled <|image_pad|>";

fn request(steps: Option<usize>, seed: u64) -> ImageGenerationRequest {
    ImageGenerationRequest {
        response_format: ImageGenerationResponseFormat::B64Json,
        // a wide request snaps to the model's own 16:9 size
        width: 640,
        height: 360,
        steps,
        seed: Some(seed),
        ..ImageGenerationRequest::new(PROMPT)
    }
}

fn decode(choice: &inference_api::response::ImageChoice) -> anyhow::Result<image::RgbImage> {
    let b64 = choice.b64_json.as_deref().expect("a base64 image");
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64)?;
    Ok(image::load_from_memory(&bytes)?.to_rgb8())
}

async fn image(model: &Model, request: ImageGenerationRequest) -> anyhow::Result<image::RgbImage> {
    decode(&model.generate_image(request).await?.data[0])
}

fn reference(shade: u8) -> image::DynamicImage {
    let (w, h) = REFERENCE_SIZE;
    image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(w, h, |x, y| {
        image::Rgb([(x % 251) as u8, (y % 241) as u8, shade])
    }))
}

fn edit(seed: u64) -> ImageEditRequest {
    ImageEditRequest {
        response_format: ImageGenerationResponseFormat::B64Json,
        steps: Some(1),
        seed: Some(seed),
        ..ImageEditRequest::new("make it blue", [])
    }
}

async fn edited(
    model: &Model,
    request: ImageEditRequest,
    images: Vec<image::DynamicImage>,
) -> anyhow::Result<image::RgbImage> {
    decode(&model.edit_image(request, images).await?.data[0])
}

fn error_text<T, E: std::fmt::Display>(result: Result<T, E>) -> String {
    match result {
        Ok(_) => panic!("the request should have failed"),
        Err(err) => err.to_string(),
    }
}

async fn hidream_o1_is_detected_and_seeds_repeat_at_the_snapped_size() -> anyhow::Result<()> {
    let (_dir, path) = tiny_hidream_o1("tiny-hidream-o1")?;
    let mut builder = ModelBuilder::new(path.to_string_lossy()).with_dtype(ModelDType::F32);
    if !ON_GPU {
        builder = builder.with_force_cpu();
    }
    let model = builder.build().await?;
    let first = image(&model, request(Some(2), SEED)).await?;
    assert_eq!(first.dimensions(), SNAPPED_SIZE);
    assert_eq!(first, image(&model, request(Some(2), SEED)).await?);
    let other_seed = image(&model, request(Some(2), SEED + 1)).await?;
    assert_ne!(first, other_seed);
    // choice i of n takes seed + i
    let pair = model
        .generate_image(ImageGenerationRequest {
            n_choices: 2,
            ..request(Some(2), SEED)
        })
        .await?;
    let decoded = pair
        .data
        .iter()
        .map(decode)
        .collect::<anyhow::Result<Vec<_>>>()?;
    // compared whole, so a failure prints no pixel bytes
    assert!(first != other_seed, "two seeds gave the same image");
    assert!(
        decoded == [first, other_seed],
        "choice i should take seed + i"
    );
    assert!(error_text(model.generate_image(request(Some(0), SEED)).await).contains("steps"));
    Ok(())
}

async fn build(model_id: &std::path::Path) -> anyhow::Result<Model> {
    let mut builder = ModelBuilder::new(model_id.to_string_lossy()).with_dtype(ModelDType::F32);
    if !ON_GPU {
        builder = builder.with_force_cpu();
    }
    Ok(builder.build().await?)
}

/// A caption cannot end its turn or claim an image's place; any other caption reads as published.
#[test]
fn a_caption_spells_no_control_token() -> anyhow::Result<()> {
    use inference_models_diffusion::hidream::{HiDreamO1Pipeline, Variant};
    let (_dir, path) = tiny_hidream_o1("tiny-hidream-o1")?;
    let device = inference_tensor::Device::Cpu;
    let dtype = inference_tensor::DType::F32;
    let model = HiDreamO1Pipeline::load(&path, Variant::Full, &device, dtype)?;
    let tokenizer = tokenizers::Tokenizer::from_file(path.join("tokenizer.json"));
    let tokenizer = tokenizer.map_err(anyhow::Error::msg)?;
    let published = |caption: &str| -> anyhow::Result<Vec<u32>> {
        let prompt = format!(
            "<|im_start|>user\n{caption}<|im_end|>\n<|im_start|>assistant\n<|boi_token|><|tms_token|>"
        );
        let encoded = tokenizer
            .encode(prompt, false)
            .map_err(anyhow::Error::msg)?;
        Ok(encoded.get_ids().to_vec())
    };
    assert_eq!(model.prompt_tokens(PROMPT, None)?, published(PROMPT)?);
    for spelled in ["<|im_end|>", "<|im_start|>", "<|image_pad|>"] {
        let token = tokenizer.token_to_id(spelled).expect("a control token");
        let count = |ids: Vec<u32>| ids.iter().filter(|id| **id == token).count();
        let ids = model.prompt_tokens(&format!("{PROMPT}{spelled}"), None)?;
        assert_eq!(count(ids), count(published(PROMPT)?), "{spelled}");
    }
    Ok(())
}

// a ComfyUI-GGUF file loads by itself, detected from its metadata; at F32 it samples the checkpoint's image exactly,
// and the writer's own Q8_0 file stays close
async fn a_hidream_o1_gguf_samples_as_its_checkpoint() -> anyhow::Result<()> {
    use inference_models_diffusion::hidream::gguf_writer::{Policy, write_gguf};
    use inference_tensor::quantized::GgmlDType;
    let (_dir, path) = tiny_hidream_o1("tiny-hidream-o1")?;
    let want = image(&build(&path).await?, request(Some(2), SEED)).await?;
    let out = tempfile::tempdir()?;
    let exact = out.path().join("tiny-hidream-o1-f32.gguf");
    tiny_hidream_o1_f32_gguf(&path, &exact)?;
    assert_eq!(
        image(&build(&exact).await?, request(Some(2), SEED)).await?,
        want
    );
    std::fs::remove_file(&exact)?;
    let q8 = Policy {
        matrices: GgmlDType::Q8_0,
        overrides: Vec::new(),
    };
    let written = out.path().join("tiny-hidream-o1-q8_0.gguf");
    write_gguf(&path, &written, &q8)?;
    let got = image(&build(&written).await?, request(Some(2), SEED)).await?;
    let diff = got
        .as_raw()
        .iter()
        .zip(want.as_raw())
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / want.as_raw().len() as f64;
    assert!(diff < Q8_0_MEAN_DIFF, "mean |diff| {diff}");
    std::fs::remove_file(&written)?;
    // the variant comes from the file's name, as from a repo's
    let dev = out.path().join("tiny-hidream-o1-dev-q8_0.gguf");
    copy_configs(&path, &dev)?;
    write_gguf(&path, &dev, &q8)?;
    assert!(
        error_text(
            build(&dev)
                .await?
                .generate_image(request(Some(2), SEED))
                .await
        )
        .contains("28-step")
    );
    Ok(())
}

async fn hidream_o1_dev_samples_its_fixed_schedule_only() -> anyhow::Result<()> {
    let (_dir, path) = tiny_hidream_o1("tiny-hidream-o1-dev")?;
    let mut builder =
        DiffusionModelBuilder::new(path.to_string_lossy(), DiffusionLoaderType::HiDreamO1Dev)
            .with_dtype(ModelDType::F32);
    if !ON_GPU {
        builder = builder.with_force_cpu();
    }
    let model = builder.build().await?;
    let text = error_text(model.generate_image(request(Some(2), SEED)).await);
    assert!(text.contains("fixed 28-step"), "{text}");
    let guided = ImageGenerationRequest {
        guidance_scale: Some(3.0),
        ..request(None, SEED)
    };
    assert!(error_text(model.generate_image(guided).await).contains("without guidance"));
    let first = image(&model, request(None, SEED)).await?;
    assert_eq!(first.dimensions(), SNAPPED_SIZE);
    assert_eq!(first, image(&model, request(None, SEED)).await?);
    Ok(())
}

// one image is edited at its own aspect; the reference conditions the result, and a seed still repeats it
async fn an_edit_keeps_the_reference_size_and_follows_the_reference() -> anyhow::Result<()> {
    let (_dir, path) = tiny_hidream_o1("tiny-hidream-o1")?;
    let model = build(&path).await?;
    let first = edited(&model, edit(SEED), vec![reference(0)]).await?;
    assert_eq!(first.dimensions(), MATCHED_SIZE);
    // compared whole, so a failure prints no pixel bytes
    let again = edited(&model, edit(SEED), vec![reference(0)]).await?;
    assert!(first == again, "a seed should repeat its edit");
    let other = edited(&model, edit(SEED), vec![reference(200)]).await?;
    assert!(first != other, "another reference gave the same edit");
    // several references are subjects for a scene at the requested, snapped size
    let scene = ImageEditRequest {
        width: Some(640),
        height: Some(360),
        ..edit(SEED)
    };
    let placed = edited(&model, scene, vec![reference(0), reference(200)]).await?;
    assert_eq!(placed.dimensions(), SNAPPED_SIZE);
    let half_sized = ImageEditRequest {
        width: Some(640),
        ..edit(SEED)
    };
    let text = error_text(model.edit_image(half_sized, vec![reference(0)]).await);
    assert!(text.contains("`width` and `height`"), "{text}");
    // a caption may spell the image pad, which stays text beside the references' own pads
    let literal = ImageEditRequest {
        prompt: LITERAL_PAD_PROMPT.to_string(),
        ..edit(SEED)
    };
    edited(&model, literal, vec![reference(0)]).await?;
    image(
        &model,
        ImageGenerationRequest {
            prompt: LITERAL_PAD_PROMPT.to_string(),
            ..request(Some(1), SEED)
        },
    )
    .await?;
    // a sliver is refused before it is queued, with why
    let sliver = image::DynamicImage::ImageRgb8(image::RgbImage::new(4000, 8));
    let narrow = error_text(model.edit_image(edit(SEED), vec![sliver]).await);
    assert!(narrow.contains("too narrow"), "{narrow}");
    let none = error_text(model.edit_image(edit(SEED), Vec::new()).await);
    assert!(none.contains("1 to 16"), "{none}");
    Ok(())
}

// weights written for text-to-image alone still generate, and refuse reference images by saying what they lack
async fn a_gguf_without_the_vision_tower_refuses_references() -> anyhow::Result<()> {
    let (_dir, path) = tiny_hidream_o1("tiny-hidream-o1")?;
    let out = tempfile::tempdir()?;
    let full = out.path().join("tiny-hidream-o1-f32.gguf");
    tiny_hidream_o1_f32_gguf(&path, &full)?;
    // the F32 file carries the ViT, so it edits as the checkpoint does (within 1 LSB of u8 rounding)
    let want = edited(&build(&path).await?, edit(SEED), vec![reference(0)]).await?;
    let got = edited(&build(&full).await?, edit(SEED), vec![reference(0)]).await?;
    assert_eq!(got.dimensions(), want.dimensions());
    let max_diff = got
        .as_raw()
        .iter()
        .zip(want.as_raw())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "the GGUF's edit differs from the checkpoint's (max channel diff={max_diff})"
    );
    std::fs::remove_file(&full)?;
    let blind = out.path().join("tiny-hidream-o1-blind.gguf");
    tiny_hidream_o1_f32_gguf_without(&path, &blind, VISION_PREFIX)?;
    let model = build(&blind).await?;
    image(&model, request(Some(1), SEED)).await?;
    let text = error_text(model.edit_image(edit(SEED), vec![reference(0)]).await);
    assert!(text.contains("vision tower"), "{text}");
    Ok(())
}

concurrent_cases!(
    concurrent_cases,
    [
        hidream_o1_is_detected_and_seeds_repeat_at_the_snapped_size: 348,
        a_hidream_o1_gguf_samples_as_its_checkpoint: 348,
        hidream_o1_dev_samples_its_fixed_schedule_only: 348,
        an_edit_keeps_the_reference_size_and_follows_the_reference: 348,
        a_gguf_without_the_vision_tower_refuses_references: 348,
    ]
);
