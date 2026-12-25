//! Resized images against the pixels of the published processors.
#![allow(clippy::cast_possible_truncation)]

use image::{DynamicImage, Rgb, RgbImage};
use inference_json::FromJson;
use inference_tensor::{DType, Device, Result};

use crate::{deepseek_v4_vl, glm4v, glm5_next_vl};

// `picture` and `show` of scripts/resize_pixels_reference.py, which printed the colors below
fn picture(width: u32, height: u32) -> DynamicImage {
    let rgb = RgbImage::from_fn(width, height, |x, y| {
        let blocks = if (x / 5 + y / 7) % 2 == 0 {
            230
        } else {
            x * y % 200
        };
        Rgb([7 * x + 3 * y, blocks, x * x + 5 * y].map(|c| (c % 256) as u8))
    });
    DynamicImage::ImageRgb8(rgb)
}

fn diagonal(image: &RgbImage) -> [[u8; 3]; 8] {
    let (width, height) = image.dimensions();
    std::array::from_fn(|i| {
        let i = i as u32;
        image.get_pixel(i * (width - 1) / 7, i * (height - 1) / 7).0
    })
}

#[test]
fn glm4v_resizes_as_its_processor() {
    let resized = glm4v::inputs_processor::resize_frame(&picture(150, 90), 28, 84);
    assert_eq!(
        diagonal(&resized),
        [
            [7, 231, 6],
            [172, 81, 212],
            [105, 86, 86],
            [37, 91, 119],
            [226, 147, 116],
            [159, 150, 69],
            [91, 114, 120],
            [23, 93, 87]
        ]
    );
}

#[test]
fn glm5_next_resizes_as_its_processor() {
    let resize = glm5_next_vl::inputs_processor::resize_and_pad_frame;
    let resized = resize(&picture(150, 90), 2, 56, 84, 2, 28, 2);
    assert_eq!(
        diagonal(&resized),
        [
            [4, 230, 2],
            [179, 117, 224],
            [116, 165, 84],
            [53, 205, 146],
            [254, 174, 119],
            [184, 91, 67],
            [121, 111, 170],
            [0, 0, 0]
        ]
    );
}

#[test]
fn deepseek_v4_resizes_as_its_processor() -> Result<()> {
    const PATCH: usize = 14;
    let config = deepseek_v4_vl::DeepseekV4VisionConfig::from_json(
        &serde_json::json!({"hidden_size": 64, "vision_max_n_token": 1024, "vision_min_pixels": 0, "vision_max_wh_ratio": 20}),
    )
    .map_err(inference_tensor::Error::wrap)?;
    let resized = |width: u32| -> Result<RgbImage> {
        let (patches, rows, columns) = deepseek_v4_vl::preprocess::preprocess_image(
            &picture(width, 90),
            &config,
            &Device::Cpu,
        )?;
        let patches = patches.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let size = ((columns * PATCH) as u32, (rows * PATCH) as u32);
        Ok(RgbImage::from_fn(size.0, size.1, |x, y| {
            let (x, y) = (x as usize, y as usize);
            let patch = &patches[y / PATCH * columns + x / PATCH];
            let at = y % PATCH * PATCH + x % PATCH;
            Rgb([0, 1, 2]
                .map(|c| ((patch[c * PATCH * PATCH + at] * 0.5 + 0.5) * 255.0).round() as u8))
        }))
    };
    assert_eq!(
        diagonal(&resized(150)?),
        [
            [127, 127, 127],
            [172, 32, 225],
            [107, 100, 75],
            [42, 147, 86],
            [234, 194, 60],
            [169, 230, 62],
            [104, 230, 135],
            [127, 127, 127]
        ]
    );
    // three columns to pad, two of them ahead of the picture
    assert_eq!(
        diagonal(&resized(100)?),
        [
            [127, 127, 127],
            [119, 142, 200],
            [22, 230, 48],
            [146, 157, 78],
            [30, 230, 63],
            [172, 47, 188],
            [58, 88, 177],
            [127, 127, 127]
        ]
    );
    Ok(())
}
