//! Straightened region crops from a page's geometry (PP-DocLayoutV4's deformation head), as PaddleX's PaddleOCR-VL
//! pipeline cuts them with `use_layout_deform` (`page_rectify.py` and `crop_image_regions.rectify_shape_crop`, Apache
//! 2.0): one correction per page, decided from its confidence and how far the fine deformation reaches, applied to
//! each region as it is cut out rather than to the whole page.

use image::{Rgb, RgbImage};

use crate::LayoutDetection;
use crate::page::PageGeometry;

/// A 3x3 matrix, row-major, mapping page pixels to corrected pixels.
pub type Homography = [[f64; 3]; 3];

const QUARTER_TURN_DEGREES: f64 = 90.;
const QUARTER_TURNS: i64 = 4;
// the projective denominator `1 + kx*u/W + ky*v/H` is kept above this (local magnification under ~6.7x)
const MIN_PROJECTIVE_DENOMINATOR: f64 = 0.15;
// keystone beyond this is refused as out of range
const MAX_TILT: f64 = 1.5;
// a region's growth under correction is capped at this many times its sides
const MAX_SCALE: f64 = 4.;
// a corrected crop narrower or shorter than this is dropped for the plain crop
const MIN_CROP_SIDE: i64 = 2;
// np.allclose's tolerances, which decide that a correction is the identity
const ALLCLOSE_RTOL: f64 = 1e-5;
const ALLCLOSE_ATOL: f64 = 1e-8;
const PAPER: Rgb<u8> = Rgb([255, 255, 255]);

/// When a page's correction is worth applying (PaddleX's PP-DocLayoutV4 defaults: confidence 0.9, 2 degrees each).
#[derive(Debug, Clone, Copy)]
pub struct CorrectionThresholds {
    /// Below this quadrant confidence nothing is corrected: a wrong quarter turn hurts more than none.
    pub min_confidence: f32,
    /// Degrees of residual roll (after quarter turns), shear and keystone at which the page is resampled.
    pub min_roll: f32,
    pub min_shear: f32,
    pub min_keystone: f32,
}

impl Default for CorrectionThresholds {
    fn default() -> Self {
        Self {
            min_confidence: 0.9,
            min_roll: 2.,
            min_shear: 2.,
            min_keystone: 2.,
        }
    }
}

/// How every region of one page is corrected.
#[derive(Debug, Clone, PartialEq)]
pub enum PageCorrection {
    /// The full rectification, quarter turn included.
    Homography(Homography),
    /// A bare quarter turn, `k` counter-clockwise turns of each plain crop (exact, no resampling).
    QuarterTurns(u8),
}

fn mul(a: &Homography, b: &Homography) -> Homography {
    let mut m = [[0.; 3]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    m
}

fn identity() -> Homography {
    [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
}

fn invert(m: &Homography) -> Option<Homography> {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if det.abs() < f64::EPSILON {
        return None;
    }
    let inv = [
        [e * i - f * h, c * h - b * i, b * f - c * e],
        [f * g - d * i, a * i - c * g, c * d - a * f],
        [d * h - e * g, b * g - a * h, a * e - b * d],
    ];
    Some(inv.map(|row| row.map(|v| v / det)))
}

fn apply(m: &Homography, (x, y): (f64, f64)) -> (f64, f64) {
    let w = m[2][0] * x + m[2][1] * y + m[2][2];
    (
        (m[0][0] * x + m[0][1] * y + m[0][2]) / w,
        (m[1][0] * x + m[1][1] * y + m[1][2]) / w,
    )
}

fn diag(x: f64, y: f64) -> Homography {
    [[x, 0., 0.], [0., y, 0.], [0., 0., 1.]]
}

// `roll = 90 * q + residual`, q in 0..4 and the residual in [-45, 45]; Python's round, half to even
fn split_roll(roll: f64) -> (i64, f64) {
    let n = (roll / QUARTER_TURN_DEGREES).round_ties_even() as i64;
    (
        n.rem_euclid(QUARTER_TURNS),
        roll - QUARTER_TURN_DEGREES * n as f64,
    )
}

// the keystone as the angle its correction turns the page border by: the larger of the top/bottom and side tilts
fn keystone_degrees((w, h): (f64, f64), kx: f64, ky: f64) -> f64 {
    (kx.abs() * h / (2. * w))
        .atan()
        .max((ky.abs() * w / (2. * h)).atan())
        .to_degrees()
}

fn projective(kx: f64, ky: f64, side: f64) -> Homography {
    let half = 0.5 * (kx.abs() + ky.abs());
    // the same factor on both keeps the direction and only weakens it
    let (kx, ky) = if 1. - half < MIN_PROJECTIVE_DENOMINATOR && half > 1e-12 {
        let s = (1. - MIN_PROJECTIVE_DENOMINATOR) / half;
        (kx * s, ky * s)
    } else {
        (kx, ky)
    };
    [[1., 0., 0.], [0., 1., 0.], [kx / side, ky / side, 1.]]
}

// The rectifying homography in the pixels of a `(w, h)` page: projectivity, then roll, then shear, defined on the page
// squashed to the model's square input and unsquashed to the corrected page's aspect (its sides swap after an odd
// quarter turn). Every stage applies; `None` when the product is the identity
fn page_homography((w, h): (f64, f64), g: &PageGeometry) -> Option<Homography> {
    let (roll, shear, kx, ky) = (g.roll as f64, g.shear as f64, g.kx as f64, g.ky as f64);
    let side = w.max(h);
    let mut m = identity();
    if kx.abs().max(ky.abs()) <= MAX_TILT {
        m = projective(kx, ky, side);
    }
    let (c, s) = (roll.to_radians().cos(), roll.to_radians().sin());
    m = mul(&[[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], &m);
    let t = shear.to_radians().tan();
    m = mul(&[[1., t, 0.], [0., 1., 0.], [0., 0., 1.]], &m);
    let id = identity();
    let close = m.iter().zip(&id).all(|(r, i)| {
        r.iter()
            .zip(i)
            .all(|(a, b)| (a - b).abs() <= ALLCLOSE_ATOL + ALLCLOSE_RTOL * b.abs())
    });
    if close {
        return None;
    }
    let odd = (roll / QUARTER_TURN_DEGREES).round_ties_even() as i64 % 2 != 0;
    let (out_w, out_h) = if odd { (h, w) } else { (w, h) };
    let squash_in = diag(side / w, side / h);
    let unsquash_out = diag(out_w / side, out_h / side);
    let to_center = [[1., 0., -side / 2.], [0., 1., -side / 2.], [0., 0., 1.]];
    let from_center = [[1., 0., side / 2.], [0., 1., side / 2.], [0., 0., 1.]];
    Some(mul(
        &unsquash_out,
        &mul(&from_center, &mul(&m, &mul(&to_center, &squash_in))),
    ))
}

/// How to correct the regions of a `(width, height)` page with geometry `g`, or `None` to keep the plain crops: the
/// full homography when the residual roll, shear or keystone reaches its threshold, else a bare quarter turn when the
/// page is turned, else nothing.
pub fn plan_page_correction(
    (width, height): (u32, u32),
    g: &PageGeometry,
    t: &CorrectionThresholds,
) -> Option<PageCorrection> {
    let values = [g.roll, g.roll_confidence, g.shear, g.kx, g.ky];
    if !values.iter().all(|v| v.is_finite()) || g.roll_confidence < t.min_confidence {
        return None;
    }
    let size = (width as f64, height as f64);
    let (quarters, residual) = split_roll(g.roll as f64);
    let significant = residual.abs() >= t.min_roll as f64
        || (g.shear as f64).abs() >= t.min_shear as f64
        || keystone_degrees(size, g.kx as f64, g.ky as f64) >= t.min_keystone as f64;
    if significant && let Some(m) = page_homography(size, g) {
        return Some(PageCorrection::Homography(m));
    }
    (quarters != 0)
        .then(|| PageCorrection::QuarterTurns(((-quarters).rem_euclid(QUARTER_TURNS)) as u8))
}

// twice the signed area (shoelace)
fn area(points: &[(f64, f64)]) -> f64 {
    let n = points.len();
    let twice: f64 = (0..n)
        .map(|i| {
            let (a, b) = (points[i], points[(i + 1) % n]);
            a.0 * b.1 - b.0 * a.1
        })
        .sum();
    (twice / 2.).abs()
}

// pixel (x, y) is inside the polygon or within half a pixel of its border, as cv2.fillPoly paints it
fn covers(polygon: &[(f64, f64)], x: f64, y: f64) -> bool {
    let n = polygon.len();
    let mut inside = false;
    for i in 0..n {
        let (a, b) = (polygon[i], polygon[(i + 1) % n]);
        if (a.1 > y) != (b.1 > y) && x < a.0 + (y - a.1) * (b.0 - a.0) / (b.1 - a.1) {
            inside = !inside;
        }
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = dx * dx + dy * dy;
        let u = if len > 0. {
            (((x - a.0) * dx + (y - a.1) * dy) / len).clamp(0., 1.)
        } else {
            0.
        };
        let (px, py) = (a.0 + u * dx - x, a.1 + u * dy - y);
        if px * px + py * py <= 0.25 {
            return true;
        }
    }
    inside
}

// bilinear at (x, y) in pixel-centre coordinates, taps outside the page white (cv2's BORDER_CONSTANT)
fn sample(img: &RgbImage, x: f64, y: f64) -> Rgb<u8> {
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let (w, h) = (img.width() as i64, img.height() as i64);
    let tap = |dx: i64, dy: i64| -> [f64; 3] {
        let (px, py) = (x0 as i64 + dx, y0 as i64 + dy);
        let p = if px < 0 || py < 0 || px >= w || py >= h {
            PAPER
        } else {
            *img.get_pixel(px as u32, py as u32)
        };
        p.0.map(f64::from)
    };
    let (a, b, c, d) = (tap(0, 0), tap(1, 0), tap(0, 1), tap(1, 1));
    let mut out = [0u8; 3];
    for k in 0..3 {
        let top = a[k] * (1. - fx) + b[k] * fx;
        let bottom = c[k] * (1. - fx) + d[k] * fx;
        out[k] = (top * (1. - fy) + bottom * fy).round().clamp(0., 255.) as u8;
    }
    Rgb(out)
}

fn region_shape(region: &LayoutDetection) -> Vec<(f64, f64)> {
    if region.polygon.len() >= 3 {
        return region
            .polygon
            .iter()
            .map(|p| (p[0] as f64, p[1] as f64))
            .collect();
    }
    let [x1, y1, x2, y2] = region.bbox.map(f64::from);
    vec![(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
}

// The region's shape moved by the page homography, its bounding box the crop, scaled so the corrected shape covers as
// many pixels as the original (capped at MAX_SCALE growth); outside the shape and the page is white
fn rectified_crop(
    img: &RgbImage,
    shape: &[(f64, f64)],
    homography: &Homography,
) -> Option<RgbImage> {
    let warped: Vec<(f64, f64)> = shape.iter().map(|&p| apply(homography, p)).collect();
    let (area_src, area_dst) = (area(shape), area(&warped));
    let mut scale = if area_src > 0. && area_dst > 0. {
        (area_src / area_dst).sqrt()
    } else {
        1.
    };
    let extent = |pts: &[(f64, f64)]| {
        let xs = pts.iter().map(|p| p.0);
        let ys = pts.iter().map(|p| p.1);
        (
            xs.clone().fold(f64::INFINITY, f64::min),
            ys.clone().fold(f64::INFINITY, f64::min),
            xs.fold(f64::NEG_INFINITY, f64::max),
            ys.fold(f64::NEG_INFINITY, f64::max),
        )
    };
    let sorted = |a: f64, b: f64| if a <= b { (a, b) } else { (b, a) };
    let (sx0, sy0, sx1, sy1) = extent(shape);
    let input = sorted((sx1 - sx0).max(1.), (sy1 - sy0).max(1.));
    let (wx0, wy0, wx1, wy1) = extent(&warped);
    let output = sorted((wx1 - wx0) * scale, (wy1 - wy0) * scale);
    let grow = (output.0 / input.0).max(output.1 / input.1);
    if grow > MAX_SCALE {
        scale *= MAX_SCALE / grow;
    }
    let (left, top) = (wx0 * scale, wy0 * scale);
    let width = ((wx1 * scale) - left).round_ties_even() as i64;
    let height = ((wy1 * scale) - top).round_ties_even() as i64;
    if width < MIN_CROP_SIDE || height < MIN_CROP_SIDE {
        return None;
    }
    let matrix = mul(
        &[[scale, 0., -left], [0., scale, -top], [0., 0., 1.]],
        homography,
    );
    let inverse = invert(&matrix)?;
    let outline: Vec<(f64, f64)> = shape
        .iter()
        .map(|&p| {
            let (x, y) = apply(&matrix, p);
            (x.round_ties_even(), y.round_ties_even())
        })
        .collect();
    let mut crop = RgbImage::new(width as u32, height as u32);
    for (x, y, pixel) in crop.enumerate_pixels_mut() {
        let (fx, fy) = (x as f64, y as f64);
        *pixel = if covers(&outline, fx, fy) {
            let (sx, sy) = apply(&inverse, (fx, fy));
            sample(img, sx, sy)
        } else {
            PAPER
        };
    }
    Some(crop)
}

// The region's box cut out (truncated to whole pixels and clamped to the page), white outside its polygon
fn plain_crop(img: &RgbImage, region: &LayoutDetection) -> RgbImage {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let [x1, y1, x2, y2] = region.bbox.map(|v| v as i64);
    let (left, top) = (x1.clamp(0, w - 1), y1.clamp(0, h - 1));
    let (right, bottom) = (x2.clamp(left + 1, w), y2.clamp(top + 1, h));
    let outline: Vec<(f64, f64)> = if region.polygon.len() >= 3 {
        region
            .polygon
            .iter()
            .map(|p| ((p[0] as i64 - left) as f64, (p[1] as i64 - top) as f64))
            .collect()
    } else {
        Vec::new()
    };
    RgbImage::from_fn((right - left) as u32, (bottom - top) as u32, |x, y| {
        if outline.is_empty() || covers(&outline, x as f64, y as f64) {
            *img.get_pixel(left as u32 + x, top as u32 + y)
        } else {
            PAPER
        }
    })
}

/// The region of `page` the recognizer reads: the plain crop, or straightened by the page's `correction`.
pub fn crop_region(
    page: &RgbImage,
    region: &LayoutDetection,
    correction: Option<&PageCorrection>,
) -> RgbImage {
    if let Some(PageCorrection::Homography(m)) = correction
        && let Some(crop) = rectified_crop(page, &region_shape(region), m)
    {
        return crop;
    }
    let crop = plain_crop(page, region);
    match correction {
        Some(PageCorrection::QuarterTurns(1)) => image::imageops::rotate270(&crop),
        Some(PageCorrection::QuarterTurns(2)) => image::imageops::rotate180(&crop),
        Some(PageCorrection::QuarterTurns(3)) => image::imageops::rotate90(&crop),
        _ => crop,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(roll: f32, confidence: f32, shear: f32, kx: f32, ky: f32) -> PageGeometry {
        PageGeometry {
            roll,
            roll_confidence: confidence,
            shear,
            kx,
            ky,
        }
    }

    fn region(bbox: [f32; 4]) -> LayoutDetection {
        LayoutDetection {
            class_id: 0,
            label: "text".into(),
            score: 1.,
            bbox,
            reading_order: 0,
            polygon: vec![
                [bbox[0], bbox[1]],
                [bbox[2], bbox[1]],
                [bbox[2], bbox[3]],
                [bbox[0], bbox[3]],
            ],
            query: 0,
        }
    }

    #[test]
    fn the_plan_follows_the_thresholds() {
        let t = CorrectionThresholds::default();
        let page = (800, 1000);
        // a flat scan: nothing
        assert_eq!(
            plan_page_correction(page, &geometry(-0.05, 1., 0.07, 0.002, 0.005), &t),
            None
        );
        // unsure of the quadrant: nothing, even when turned
        assert_eq!(
            plan_page_correction(page, &geometry(90., 0.5, 0., 0., 0.), &t),
            None
        );
        // a clean quarter turn: rotated, not resampled
        assert_eq!(
            plan_page_correction(page, &geometry(90.5, 0.99, 0.3, 0., 0.), &t),
            Some(PageCorrection::QuarterTurns(3))
        );
        assert_eq!(
            plan_page_correction(page, &geometry(-90., 0.99, 0., 0., 0.), &t),
            Some(PageCorrection::QuarterTurns(1))
        );
        // tilted past the threshold: the homography
        assert!(matches!(
            plan_page_correction(page, &geometry(5., 0.99, 0., 0., 0.), &t),
            Some(PageCorrection::Homography(_))
        ));
        // a broken prediction: nothing
        assert_eq!(
            plan_page_correction(page, &geometry(f32::NAN, 1., 0., 0., 0.), &t),
            None
        );
    }

    #[test]
    fn a_half_turn_homography_maps_the_page_onto_itself() {
        let m =
            page_homography((400., 300.), &geometry(180., 1., 0., 0., 0.)).expect("a correction");
        let (x, y) = apply(&m, (10., 20.));
        assert!(
            (x - 390.).abs() < 1e-9 && (y - 280.).abs() < 1e-9,
            "({x}, {y})"
        );
    }

    #[test]
    fn a_quarter_turn_rotates_the_plain_crop_exactly() {
        let page = RgbImage::from_fn(40, 30, |x, y| Rgb([x as u8, y as u8, 7]));
        let r = region([5., 4., 15., 10.]);
        let plain = crop_region(&page, &r, None);
        let turned = crop_region(&page, &r, Some(&PageCorrection::QuarterTurns(1)));
        assert_eq!(turned.dimensions(), (plain.height(), plain.width()));
        // np.rot90 k=1: output pixel (x, y) is input (w - 1 - y, x)
        assert_eq!(
            turned.get_pixel(0, 0),
            plain.get_pixel(plain.width() - 1, 0)
        );
    }

    #[test]
    fn a_small_rotation_keeps_the_region_area() {
        let page = RgbImage::from_pixel(400, 300, Rgb([0, 0, 0]));
        let r = region([100., 100., 300., 160.]);
        let m = page_homography((400., 300.), &geometry(5., 1., 0., 0., 0.)).expect("a correction");
        let crop = crop_region(&page, &r, Some(&PageCorrection::Homography(m)));
        let ratio = (crop.width() * crop.height()) as f64 / (200. * 60.);
        // the rotated rectangle's bounding box is a little larger than the rectangle
        assert!(
            (1.0..1.4).contains(&ratio),
            "{:?} ratio {ratio}",
            crop.dimensions()
        );
    }
}
