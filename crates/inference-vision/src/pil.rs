//! PIL's `Image.resize` on 8-bit images, bit for bit: the published image processors resize with Pillow, or with
//! torchvision's antialiased 8-bit path, which is within two levels of it.

use image::{DynamicImage, GrayAlphaImage, GrayImage, RgbImage, RgbaImage};
use rayon::prelude::*;

// PIL's fixed-point coefficient precision for 8-bit resampling: 32 bits less 8 for the pixel and 2 for headroom
const PRECISION_BITS: u32 = 32 - 8 - 2;
// PIL's bicubic: Keys cubic with a = -0.5, support 2
const BICUBIC_A: f64 = -0.5;
const BICUBIC_SUPPORT: f64 = 2.0;
const LANCZOS_SUPPORT: f64 = 3.0;
const BOX_SUPPORT: f64 = 0.5;
const BILINEAR_SUPPORT: f64 = 1.0;
const HAMMING_SUPPORT: f64 = 1.0;
const GRAY: usize = 1;
const GRAY_ALPHA: usize = 2;
const RGB: usize = 3;
const RGBA: usize = 4;

/// PIL's resampling filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PilFilter {
    Nearest,
    Box,
    Bilinear,
    Hamming,
    Bicubic,
    Lanczos,
}

impl PilFilter {
    /// The filter a processor config's `resample` names: the values of `PIL.Image.Resampling`.
    pub fn from_resample(resample: usize) -> Option<Self> {
        Some(match resample {
            0 => Self::Nearest,
            1 => Self::Lanczos,
            2 => Self::Bilinear,
            3 => Self::Bicubic,
            4 => Self::Box,
            5 => Self::Hamming,
            _ => return None,
        })
    }

    fn support(self) -> f64 {
        match self {
            // copies pixels, with no taps
            Self::Nearest => 0.0,
            Self::Box => BOX_SUPPORT,
            Self::Bilinear => BILINEAR_SUPPORT,
            Self::Hamming => HAMMING_SUPPORT,
            Self::Bicubic => BICUBIC_SUPPORT,
            Self::Lanczos => LANCZOS_SUPPORT,
        }
    }

    fn weight(self, x: f64) -> f64 {
        match self {
            Self::Nearest => 1.0,
            Self::Box => f64::from(x > -BOX_SUPPORT && x <= BOX_SUPPORT),
            Self::Bilinear => (1.0 - x.abs()).max(0.0),
            Self::Hamming => hamming(x.abs()),
            Self::Bicubic => bicubic(x),
            Self::Lanczos => lanczos(x),
        }
    }
}

/// `image` as PIL's `Image.resize` resamples it, transparent images through premultiplied alpha. Deeper channels are
/// cut to 8 bits first.
pub fn resize_exact(
    image: &DynamicImage,
    width: u32,
    height: u32,
    filter: PilFilter,
) -> DynamicImage {
    let size = (image.width() as usize, image.height() as usize);
    let new_size = (width as usize, height as usize);
    macro_rules! resized {
        ($buffer:ident, $resize:ident, $pixels:expr, $channels:expr) => {
            $buffer::from_raw(
                width,
                height,
                $resize($pixels, $channels, size, new_size, filter),
            )
            .expect("the buffer holds width * height pixels")
            .into()
        };
    }
    match image {
        DynamicImage::ImageLuma8(src) => resized!(GrayImage, pil_resize, src, GRAY),
        DynamicImage::ImageRgb8(src) => resized!(RgbImage, pil_resize, src, RGB),
        DynamicImage::ImageLumaA8(src) => {
            resized!(GrayAlphaImage, resize_with_alpha, src, GRAY_ALPHA)
        }
        DynamicImage::ImageRgba8(src) => resized!(RgbaImage, resize_with_alpha, src, RGBA),
        deeper => {
            let color = deeper.color();
            let image = match (color.has_color(), color.has_alpha()) {
                (false, false) => deeper.to_luma8().into(),
                (false, true) => deeper.to_luma_alpha8().into(),
                (true, false) => deeper.to_rgb8().into(),
                (true, true) => deeper.to_rgba8().into(),
            };
            resize_exact(&image, width, height, filter)
        }
    }
}

/// RGB pixels `width x height` (three bytes a pixel, row-major) resized to `new_width x new_height` as PIL's 8-bit
/// bicubic does: the horizontal pass first, each skipped when its size is unchanged.
pub fn pil_resize_bicubic(
    pixels: &[u8],
    size: (usize, usize),
    new_size: (usize, usize),
) -> Vec<u8> {
    pil_resize(pixels, RGB, size, new_size, PilFilter::Bicubic)
}

/// [`pil_resize_bicubic`] of an image. Torchvision's antialiased bicubic of 8-bit tensors is within two levels of it.
pub fn pil_resize_rgb_bicubic(image: &RgbImage, width: usize, height: usize) -> RgbImage {
    let size = (image.width() as usize, image.height() as usize);
    let pixels = pil_resize_bicubic(image.as_raw(), size, (width, height));
    RgbImage::from_raw(width as u32, height as u32, pixels)
        .expect("the buffer holds width * height pixels")
}

/// RGBA pixels (four bytes a pixel) resized as PIL's `Image.resize` does an RGBA image: premultiplied by alpha,
/// resampled, then divided back.
pub fn pil_resize_rgba(
    pixels: &[u8],
    size: (usize, usize),
    new_size: (usize, usize),
    filter: PilFilter,
) -> Vec<u8> {
    resize_with_alpha(pixels, RGBA, size, new_size, filter)
}

// the last of the `channels` is alpha
fn resize_with_alpha(
    pixels: &[u8],
    channels: usize,
    size: (usize, usize),
    new_size: (usize, usize),
    filter: PilFilter,
) -> Vec<u8> {
    if size == new_size || filter == PilFilter::Nearest {
        return pil_resize(pixels, channels, size, new_size, filter);
    }
    let mut premultiplied = pixels.to_vec();
    for px in premultiplied.chunks_exact_mut(channels) {
        let (alpha, colors) = px.split_last_mut().expect("a pixel has channels");
        for c in colors {
            let t = u32::from(*c) * u32::from(*alpha) + 128;
            *c = (((t >> 8) + t) >> 8) as u8;
        }
    }
    let mut out = pil_resize(&premultiplied, channels, size, new_size, filter);
    for px in out.chunks_exact_mut(channels) {
        let (alpha, colors) = px.split_last_mut().expect("a pixel has channels");
        if *alpha != 0 && *alpha != 255 {
            for c in colors {
                *c = (255 * u32::from(*c) / u32::from(*alpha)).min(255) as u8;
            }
        }
    }
    out
}

/// Pixels of `channels` bytes each (no alpha handling) resized as PIL's 8-bit `Image.resize` with `filter` does.
pub fn pil_resize(
    pixels: &[u8],
    channels: usize,
    (width, height): (usize, usize),
    (new_width, new_height): (usize, usize),
    filter: PilFilter,
) -> Vec<u8> {
    if filter == PilFilter::Nearest {
        return nearest(pixels, channels, (width, height), (new_width, new_height));
    }
    let horizontal = if new_width == width {
        pixels.to_vec()
    } else {
        resample_rows(pixels, channels, (width, height), new_width, filter)
    };
    if new_height == height {
        return horizontal;
    }
    resample_columns(
        &horizontal,
        channels,
        (new_width, height),
        new_height,
        filter,
    )
}

fn bicubic(x: f64) -> f64 {
    let (a, x) = (BICUBIC_A, x.abs());
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

fn hamming(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else if x >= 1.0 {
        0.0
    } else {
        let x = x * std::f64::consts::PI;
        x.sin() / x * (0.54 + 0.46 * x.cos())
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let x = x * std::f64::consts::PI;
        x.sin() / x
    }
}

fn lanczos(x: f64) -> f64 {
    if (-LANCZOS_SUPPORT..LANCZOS_SUPPORT).contains(&x) {
        sinc(x) * sinc(x / LANCZOS_SUPPORT)
    } else {
        0.0
    }
}

// PIL's `precompute_coeffs` and `normalize_coeffs_8bpc`: each output index's first input index and fixed-point taps
fn coefficients(input: usize, output: usize, filter: PilFilter) -> Vec<(usize, Vec<i32>)> {
    let scale = input as f64 / output as f64;
    let filterscale = scale.max(1.0);
    let support = filter.support() * filterscale;
    let unit = f64::from(1u32 << PRECISION_BITS);
    (0..output)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5) as i64).max(0) as usize;
            let hi = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let weights = (lo..hi)
                .map(|x| filter.weight((x as f64 - center + 0.5) / filterscale))
                .collect::<Vec<_>>();
            let total: f64 = weights.iter().sum();
            let taps = weights
                .iter()
                .map(|&w| {
                    let w = if total != 0.0 { w / total } else { w };
                    if w < 0.0 {
                        (-0.5 + w * unit) as i32
                    } else {
                        (0.5 + w * unit) as i32
                    }
                })
                .collect();
            (lo, taps)
        })
        .collect()
}

// each output index's input index; PIL adds the scale up from one to the next, which rounds unlike multiplying
fn nearest_indices(input: usize, output: usize) -> Vec<usize> {
    let scale = input as f64 / output as f64;
    std::iter::successors(Some(scale * 0.5), |at| Some(at + scale))
        .take(output)
        .map(|at| (at as usize).min(input - 1))
        .collect()
}

fn nearest(
    pixels: &[u8],
    ch: usize,
    (width, height): (usize, usize),
    (new_width, new_height): (usize, usize),
) -> Vec<u8> {
    let columns = nearest_indices(width, new_width);
    let mut out = Vec::with_capacity(new_width * new_height * ch);
    for y in nearest_indices(height, new_height) {
        let row = &pixels[y * width * ch..][..width * ch];
        for &x in &columns {
            out.extend_from_slice(&row[x * ch..][..ch]);
        }
    }
    out
}

// PIL's 8-bit accumulation: start at half a unit, add the taps, shift down and clip
const HALF: i32 = 1 << (PRECISION_BITS - 1);

fn clip8(acc: i32) -> u8 {
    (acc >> PRECISION_BITS).clamp(0, 255) as u8
}

fn resample_rows(
    pixels: &[u8],
    channels: usize,
    (in_width, height): (usize, usize),
    width: usize,
    filter: PilFilter,
) -> Vec<u8> {
    let coeffs = coefficients(in_width, width, filter);
    let resample = match channels {
        GRAY => resample_row::<GRAY>,
        GRAY_ALPHA => resample_row::<GRAY_ALPHA>,
        RGB => resample_row::<RGB>,
        RGBA => resample_row::<RGBA>,
        _ => unreachable!("an image has one to four channels"),
    };
    let mut out = vec![0u8; width * height * channels];
    out.par_chunks_exact_mut(width * channels)
        .zip(pixels.par_chunks_exact(in_width * channels))
        .for_each(|(out, row)| resample(row, &coeffs, out));
    out
}

fn resample_row<const CH: usize>(row: &[u8], coeffs: &[(usize, Vec<i32>)], out: &mut [u8]) {
    let (row, out) = (row.as_chunks::<CH>().0, out.as_chunks_mut::<CH>().0);
    for (out, (lo, taps)) in out.iter_mut().zip(coeffs) {
        let mut acc = [HALF; CH];
        for (px, &t) in row[*lo..].iter().zip(taps) {
            for (acc, &c) in acc.iter_mut().zip(px) {
                *acc += i32::from(c) * t;
            }
        }
        *out = acc.map(clip8);
    }
}

fn resample_columns(
    pixels: &[u8],
    channels: usize,
    (width, in_height): (usize, usize),
    height: usize,
    filter: PilFilter,
) -> Vec<u8> {
    let coeffs = coefficients(in_height, height, filter);
    let stride = width * channels;
    let mut out = vec![0u8; stride * height];
    out.par_chunks_exact_mut(stride).zip(&coeffs).for_each_init(
        || vec![0i32; stride],
        |acc, (out, (lo, taps))| {
            acc.fill(HALF);
            for (row, &t) in pixels[lo * stride..].chunks_exact(stride).zip(taps) {
                for (acc, &c) in acc.iter_mut().zip(row) {
                    *acc += i32::from(c) * t;
                }
            }
            for (out, &acc) in out.iter_mut().zip(&*acc) {
                *out = clip8(acc);
            }
        },
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // `show_pillow_hashes` of scripts/resize_pixels_reference.py: a gray, gray with alpha, RGB and RGBA image
    #[test]
    fn every_filter_and_layout_resizes_as_in_pillow() {
        let color = |x: u32, y: u32| {
            [37 * x + 11 * y, 90 * y + 5 * x, 9 * x * y, 60 * x + 40 * y].map(|c| (c % 256) as u8)
        };
        let images: [DynamicImage; 4] = [
            GrayImage::from_fn(8, 6, |x, y| [color(x, y)[0]].into()).into(),
            GrayAlphaImage::from_fn(8, 6, |x, y| [color(x, y)[0], color(x, y)[3]].into()).into(),
            RgbImage::from_fn(8, 6, |x, y| {
                let [r, g, b, _] = color(x, y);
                [r, g, b].into()
            })
            .into(),
            RgbaImage::from_fn(8, 6, |x, y| color(x, y).into()).into(),
        ];
        let expected = [
            (
                PilFilter::Nearest,
                (3, 2),
                [
                    0xfde0_9df8_4a09_64b0,
                    0x53a4_cd52_4edd_2608,
                    0xa17e_41c4_b057_ea67,
                    0x97ad_0efc_2dfe_a2c1,
                ],
            ),
            (
                PilFilter::Nearest,
                (11, 9),
                [
                    0xe10b_5b54_986a_c54f,
                    0xcce6_b506_88a6_1db1,
                    0x64e5_de32_36ff_13eb,
                    0x1d64_dff9_02d5_6bd7,
                ],
            ),
            (
                PilFilter::Lanczos,
                (3, 2),
                [
                    0x4079_29de_d706_975b,
                    0xc60e_aa14_97b4_c54c,
                    0xcbba_16af_3cc9_a617,
                    0xb6a5_d486_98af_d66c,
                ],
            ),
            (
                PilFilter::Lanczos,
                (11, 9),
                [
                    0xf185_4bbb_7cdd_b77e,
                    0xdf88_ec84_c8b2_e29f,
                    0xc1af_01e6_a449_ecfb,
                    0x68c7_c617_7fd9_b9bb,
                ],
            ),
            (
                PilFilter::Bilinear,
                (3, 2),
                [
                    0x06ae_1f44_3909_e0bf,
                    0x5a0b_c6b7_bdbd_ead8,
                    0x1c97_c598_c03d_52f9,
                    0x38dd_0d11_cf1f_5327,
                ],
            ),
            (
                PilFilter::Bilinear,
                (11, 9),
                [
                    0xeacb_bc8a_1ea4_7dfd,
                    0xfbe8_a96d_e43d_1114,
                    0xd448_25d0_e6e8_057e,
                    0x621d_50df_671c_d7f4,
                ],
            ),
            (
                PilFilter::Bicubic,
                (3, 2),
                [
                    0xe9fb_7dd8_42aa_1a3f,
                    0x5f11_37a4_0188_2211,
                    0x3f00_658b_2f69_b78f,
                    0x7912_7168_5f0f_b4e1,
                ],
            ),
            (
                PilFilter::Bicubic,
                (11, 9),
                [
                    0x71b3_837b_6a70_382f,
                    0x768a_b275_325a_7c2f,
                    0xc44a_231f_b56d_8a0d,
                    0x6f32_ffc2_8138_1ebb,
                ],
            ),
            (
                PilFilter::Box,
                (3, 2),
                [
                    0xe63c_f29b_b015_1c17,
                    0xac4f_91ec_6927_c390,
                    0xf028_7f9f_c546_b61b,
                    0x32f2_e2a2_23c3_9512,
                ],
            ),
            (
                PilFilter::Box,
                (11, 9),
                [
                    0x4141_f5a7_c9e0_c7da,
                    0x07d3_7273_3a5d_cb51,
                    0xd7b2_706e_95ab_0c49,
                    0xc3c1_b5f2_c808_f891,
                ],
            ),
            (
                PilFilter::Hamming,
                (3, 2),
                [
                    0x7e20_b22d_a269_5408,
                    0xf038_cc5c_ae57_5bfa,
                    0x20aa_3444_4366_62ea,
                    0x7776_c1f6_dd9d_4930,
                ],
            ),
            (
                PilFilter::Hamming,
                (11, 9),
                [
                    0xfcdc_32dc_bb28_fa90,
                    0xe708_4063_31f2_593c,
                    0xc134_6115_c6ca_4dc1,
                    0xde50_1d13_8787_b774,
                ],
            ),
        ];
        for (filter, (width, height), hashes) in expected {
            let ours = images.each_ref().map(|image| {
                let resized = resize_exact(image, width, height, filter);
                assert_eq!(resized.color(), image.color());
                resized
                    .as_bytes()
                    .iter()
                    .fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
                        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
                    })
            });
            assert_eq!(ours, hashes, "{filter:?} to {width} x {height}");
        }
    }

    #[test]
    fn an_image_with_transparency_resizes_as_in_pillow() {
        const SIZE: (usize, usize) = (8, 6);
        let color = |x: usize, y: usize| {
            [37 * x + 11 * y, 90 * y + 5 * x, 9 * x * y, 60 * x + 40 * y].map(|c| (c % 256) as u8)
        };
        let pixels = (0..SIZE.0 * SIZE.1)
            .flat_map(|i| color(i % SIZE.0, i / SIZE.0))
            .collect::<Vec<_>>();
        let resized = pil_resize_rgba(&pixels, SIZE, (3, 2), PilFilter::Bicubic);
        // of `Image.fromarray(pixels, "RGBA").resize((3, 2), Image.BICUBIC)`
        let expected = [
            [63, 96, 16, 108],
            [139, 73, 23, 121],
            [144, 123, 73, 145],
            [66, 100, 20, 134],
            [191, 138, 142, 120],
            [182, 145, 159, 123],
        ];
        assert_eq!(resized, expected.as_flattened());
    }
}
