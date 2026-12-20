//! Exact CPU reference implementation of 3D Gaussian splatting (`kernels/cuda/gsplat.cu`), parallelized with rayon.

use inference_tensor::{DType, Device, Result, Tensor};
use rayon::prelude::*;

use super::{CHANNELS, Camera, Frame, Grads, Render};

const ALPHA_THRESHOLD: f32 = 1.0 / 255.0;
const MAX_ALPHA: f32 = 0.999;
const MIN_TRANSMITTANCE: f32 = 1e-4;
const EXTEND: f32 = 3.33;
const SH_C0: f32 = 0.282_094_8;

// Column-major matrices matching glm / gsplat.cu: m[col][row].
type Mat2 = [[f32; 2]; 2];
type Mat3 = [[f32; 3]; 3];
type Mat3x2 = [[f32; 2]; 3];
type Vec2 = [f32; 2];
type Vec3 = [f32; 3];
type Vec4 = [f32; 4];

fn mul_m3_m3(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut o = [[0.0f32; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            o[c][r] = a[0][r] * b[c][0] + a[1][r] * b[c][1] + a[2][r] * b[c][2];
        }
    }
    o
}

fn mul_m3_v3(a: &Mat3, x: Vec3) -> Vec3 {
    [
        a[0][0] * x[0] + a[1][0] * x[1] + a[2][0] * x[2],
        a[0][1] * x[0] + a[1][1] * x[1] + a[2][1] * x[2],
        a[0][2] * x[0] + a[1][2] * x[1] + a[2][2] * x[2],
    ]
}

fn mul_m2_m2(a: &Mat2, b: &Mat2) -> Mat2 {
    let mut o = [[0.0f32; 2]; 2];
    for c in 0..2 {
        for r in 0..2 {
            o[c][r] = a[0][r] * b[c][0] + a[1][r] * b[c][1];
        }
    }
    o
}

fn mul_m3x2_m3(a: &Mat3x2, b: &Mat3) -> Mat3x2 {
    let mut o = [[0.0f32; 2]; 3];
    for c in 0..3 {
        for r in 0..2 {
            o[c][r] = a[0][r] * b[c][0] + a[1][r] * b[c][1] + a[2][r] * b[c][2];
        }
    }
    o
}

fn mul_m3x2_t_m3x2(a: &Mat3x2, b: &Mat3x2) -> Mat2 {
    // a (2x3) * b^T (3x2) -> 2x2
    let mut o = [[0.0f32; 2]; 2];
    for c in 0..2 {
        for r in 0..2 {
            o[c][r] = a[0][r] * b[0][c] + a[1][r] * b[1][c] + a[2][r] * b[2][c];
        }
    }
    o
}

fn mul_m2_m3x2(a: &Mat2, b: &Mat3x2) -> Mat3x2 {
    let mut o = [[0.0f32; 2]; 3];
    for c in 0..3 {
        for r in 0..2 {
            o[c][r] = a[0][r] * b[c][0] + a[1][r] * b[c][1];
        }
    }
    o
}

fn mul_t_m3x2_m3x2(a: &Mat3x2, b: &Mat3x2) -> Mat3 {
    // a^T (3x2) * b (2x3) -> 3x3
    let mut o = [[0.0f32; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            o[c][r] = a[r][0] * b[c][0] + a[r][1] * b[c][1];
        }
    }
    o
}

fn transpose3(a: &Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

fn transpose2(a: &Mat2) -> Mat2 {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}

fn inverse2(a: &Mat2) -> Mat2 {
    let inv_det = 1.0 / (a[0][0] * a[1][1] - a[1][0] * a[0][1]);
    [
        [a[1][1] * inv_det, -a[0][1] * inv_det],
        [-a[1][0] * inv_det, a[0][0] * inv_det],
    ]
}

fn viewmat_rt(vm: &[f32; 16]) -> (Mat3, Vec3) {
    let mut r = [[0.0f32; 3]; 3];
    for c in 0..3 {
        for row in 0..3 {
            r[c][row] = vm[row * 4 + c];
        }
    }
    (r, [vm[3], vm[7], vm[11]])
}

fn diag3(s: Vec3) -> Mat3 {
    [[s[0], 0.0, 0.0], [0.0, s[1], 0.0], [0.0, 0.0, s[2]]]
}

fn quat_to_rotmat(q: Vec4) -> Mat3 {
    let inv = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        .sqrt()
        .recip();
    let (w, x, y, z) = (q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv);
    let (x2, y2, z2) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    [
        [1.0 - 2.0 * (y2 + z2), 2.0 * (xy + wz), 2.0 * (xz - wy)],
        [2.0 * (xy - wz), 1.0 - 2.0 * (x2 + z2), 2.0 * (yz + wx)],
        [2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (x2 + y2)],
    ]
}

fn quat_to_rotmat_vjp(q: Vec4, v_r: &Mat3) -> Vec4 {
    let inv = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        .sqrt()
        .recip();
    let (w, x, y, z) = (q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv);
    let vn = [
        2.0 * (x * (v_r[1][2] - v_r[2][1])
            + y * (v_r[2][0] - v_r[0][2])
            + z * (v_r[0][1] - v_r[1][0])),
        2.0 * (-2.0 * x * (v_r[1][1] + v_r[2][2])
            + y * (v_r[0][1] + v_r[1][0])
            + z * (v_r[0][2] + v_r[2][0])
            + w * (v_r[1][2] - v_r[2][1])),
        2.0 * (x * (v_r[0][1] + v_r[1][0]) - 2.0 * y * (v_r[0][0] + v_r[2][2])
            + z * (v_r[1][2] + v_r[2][1])
            + w * (v_r[2][0] - v_r[0][2])),
        2.0 * (x * (v_r[0][2] + v_r[2][0]) + y * (v_r[1][2] + v_r[2][1])
            - 2.0 * z * (v_r[0][0] + v_r[1][1])
            + w * (v_r[0][1] - v_r[1][0])),
    ];
    let qn = [w, x, y, z];
    let d = vn[0] * qn[0] + vn[1] * qn[1] + vn[2] * qn[2] + vn[3] * qn[3];
    [
        (vn[0] - d * qn[0]) * inv,
        (vn[1] - d * qn[1]) * inv,
        (vn[2] - d * qn[2]) * inv,
        (vn[3] - d * qn[3]) * inv,
    ]
}

struct Persp {
    rz: f32,
    rz2: f32,
    tx: f32,
    ty: f32,
    lim_x_pos: f32,
    lim_x_neg: f32,
    lim_y_pos: f32,
    lim_y_neg: f32,
    j: Mat3x2,
}

#[allow(clippy::cast_precision_loss)]
fn persp(p: Vec3, fx: f32, fy: f32, cx: f32, cy: f32, w: usize, h: usize) -> Persp {
    let (fw, fh) = (w as f32, h as f32);
    let (tan_fovx, tan_fovy) = (0.5 * fw / fx, 0.5 * fh / fy);
    let lim_x_pos = (fw - cx) / fx + 0.3 * tan_fovx;
    let lim_x_neg = cx / fx + 0.3 * tan_fovx;
    let lim_y_pos = (fh - cy) / fy + 0.3 * tan_fovy;
    let lim_y_neg = cy / fy + 0.3 * tan_fovy;
    let rz = 1.0 / p[2];
    let rz2 = rz * rz;
    let tx = p[2] * (p[0] * rz).clamp(-lim_x_neg, lim_x_pos);
    let ty = p[2] * (p[1] * rz).clamp(-lim_y_neg, lim_y_pos);
    let j = [
        [fx * rz, 0.0],
        [0.0, fy * rz],
        [-fx * tx * rz2, -fy * ty * rz2],
    ];
    Persp {
        rz,
        rz2,
        tx,
        ty,
        lim_x_pos,
        lim_x_neg,
        lim_y_pos,
        lim_y_neg,
        j,
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn tile_rect(
    rx: i32,
    ry: i32,
    mx: f32,
    my: f32,
    ts: usize,
    tw: usize,
    th: usize,
) -> (usize, usize, usize, usize) {
    let inv_ts = 1.0 / ts as f32;
    let (trx, try_) = (rx as f32 * inv_ts, ry as f32 * inv_ts);
    let (tx, ty) = (mx * inv_ts, my * inv_ts);
    let clamp = |v: f32, hi: usize| (v as isize).clamp(0, hi as isize) as usize;
    (
        clamp((tx - trx).floor(), tw),
        clamp((ty - try_).floor(), th),
        clamp((tx + trx).ceil(), tw),
        clamp((ty + try_).ceil(), th),
    )
}

fn flat_f32(t: &Tensor) -> Result<Vec<f32>> {
    t.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()
}

fn flat_i32(t: &Tensor) -> Result<Vec<i32>> {
    t.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<i32>()
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub(super) fn render(frame: &Frame<'_>) -> Result<Render> {
    let g = &frame.gaussians;
    let n = g.means.dim(0)?;
    let dev = g.means.device().clone();
    let cam = &frame.camera;
    let set = &frame.settings;
    let (w, h, ts) = (cam.width, cam.height, set.tile_size);
    let (tw, th) = (w.div_ceil(ts), h.div_ceil(ts));
    let n_tiles = tw * th;

    let means = flat_f32(g.means)?;
    let quats = flat_f32(g.quats)?;
    let log_scales = flat_f32(g.log_scales)?;
    let logits = flat_f32(g.logit_opacities)?;
    let sh0 = flat_f32(g.sh0)?;
    let gate = frame.gate.map(flat_f32).transpose()?;

    let (rot_view, t_view) = viewmat_rt(&cam.viewmat);
    let rot_view_t = transpose3(&rot_view);
    let (fx, fy, cx, cy) = (cam.k[0], cam.k[4], cam.k[2], cam.k[5]);

    // Forward projection per Gaussian in parallel
    let proj: Vec<_> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut rad = [0i32; 2];
            let mut m2d = [0.0f32; 2];
            let mut depth = 0.0f32;
            let mut conic_out = [0.0f32; 3];
            let mut comp = 0.0f32;
            let mut opac = 0.0f32;
            let mut col = [0.0f32; CHANNELS];

            let mean = [means[3 * i], means[3 * i + 1], means[3 * i + 2]];
            let mut mc = mul_m3_v3(&rot_view, mean);
            for k in 0..3 {
                mc[k] += t_view[k];
            }
            if mc[2] < set.near_plane || mc[2] > set.far_plane {
                return (rad, m2d, depth, conic_out, comp, opac, col);
            }
            let q = [
                quats[4 * i],
                quats[4 * i + 1],
                quats[4 * i + 2],
                quats[4 * i + 3],
            ];
            let s = [
                log_scales[3 * i].exp(),
                log_scales[3 * i + 1].exp(),
                log_scales[3 * i + 2].exp(),
            ];
            let m = mul_m3_m3(&quat_to_rotmat(q), &diag3(s));
            let covar = mul_m3_m3(&m, &transpose3(&m));
            let covar_c = mul_m3_m3(&mul_m3_m3(&rot_view, &covar), &rot_view_t);
            let pj = persp(mc, fx, fy, cx, cy, w, h);
            let mut cov2d = mul_m3x2_t_m3x2(&mul_m3x2_m3(&pj.j, &covar_c), &pj.j);
            let mean2d = [fx * mc[0] * pj.rz + cx, fy * mc[1] * pj.rz + cy];
            let det_orig = cov2d[0][0] * cov2d[1][1] - cov2d[0][1] * cov2d[1][0];
            cov2d[0][0] += set.eps2d;
            cov2d[1][1] += set.eps2d;
            let det = cov2d[0][0] * cov2d[1][1] - cov2d[0][1] * cov2d[1][0];
            if det <= 0.0 {
                return (rad, m2d, depth, conic_out, comp, opac, col);
            }
            let compensation = if set.antialiased {
                (det_orig / det).max(0.0).sqrt()
            } else {
                1.0
            };
            let conic = inverse2(&cov2d);
            let opacity = compensation / (1.0 + (-logits[i]).exp());
            if opacity < ALPHA_THRESHOLD {
                return (rad, m2d, depth, conic_out, comp, opac, col);
            }
            let extend = EXTEND.min((2.0 * (opacity / ALPHA_THRESHOLD).ln()).sqrt());
            let rx = (extend * cov2d[0][0].sqrt()).ceil();
            let ry = (extend * cov2d[1][1].sqrt()).ceil();
            if rx <= set.radius_clip && ry <= set.radius_clip {
                return (rad, m2d, depth, conic_out, comp, opac, col);
            }
            if mean2d[0] + rx <= 0.0
                || mean2d[0] - rx >= w as f32
                || mean2d[1] + ry <= 0.0
                || mean2d[1] - ry >= h as f32
            {
                return (rad, m2d, depth, conic_out, comp, opac, col);
            }
            rad = [rx as i32, ry as i32];
            m2d = mean2d;
            depth = mc[2];
            conic_out = [conic[0][0], conic[0][1], conic[1][1]];
            comp = compensation;
            opac = opacity;
            for c in 0..3 {
                col[c] = (SH_C0 * sh0[3 * i + c] + 0.5).max(0.0);
            }
            col[3] = mc[2];
            (rad, m2d, depth, conic_out, comp, opac, col)
        })
        .collect();

    let mut radii = vec![0i32; n * 2];
    let mut means2d = vec![0.0f32; n * 2];
    let mut depths = vec![0.0f32; n];
    let mut conics = vec![0.0f32; n * 3];
    let mut compensations = vec![0.0f32; n];
    let mut opacities = vec![0.0f32; n];
    let mut colors = vec![0.0f32; n * CHANNELS];
    let mut buckets: Vec<Vec<(u32, i32)>> = vec![Vec::new(); n_tiles];

    for (i, (rad, m2d, depth, con, comp, opac, col)) in proj.into_iter().enumerate() {
        radii[2 * i..2 * i + 2].copy_from_slice(&rad);
        means2d[2 * i..2 * i + 2].copy_from_slice(&m2d);
        depths[i] = depth;
        conics[3 * i..3 * i + 3].copy_from_slice(&con);
        compensations[i] = comp;
        opacities[i] = opac;
        colors[CHANNELS * i..CHANNELS * (i + 1)].copy_from_slice(&col);
        if rad[0] > 0 && rad[1] > 0 {
            let (lx, ly, hx, hy) = tile_rect(rad[0], rad[1], m2d[0], m2d[1], ts, tw, th);
            let dbits = depth.to_bits();
            for ty in ly..hy {
                for tx in lx..hx {
                    buckets[ty * tw + tx].push((dbits, i as i32));
                }
            }
        }
    }

    buckets.par_iter_mut().for_each(|b| b.sort_unstable());
    let mut offsets = Vec::with_capacity(n_tiles);
    let mut flatten_ids = Vec::new();
    for b in &buckets {
        offsets.push(flatten_ids.len() as i32);
        flatten_ids.extend(b.iter().map(|&(_, id)| id));
    }
    let n_isects = flatten_ids.len();
    if flatten_ids.is_empty() {
        flatten_ids.push(0);
    }

    // Forward rasterization per pixel row in parallel
    let mut image = vec![0.0f32; h * w * CHANNELS];
    let mut alpha = vec![0.0f32; h * w];
    let mut last_ids = vec![0i32; h * w];
    let gate_ref = gate.as_deref();
    let offsets_ref = &offsets;
    let flatten_ref = &flatten_ids;
    let means2d_ref = &means2d;
    let conics_ref = &conics;
    let colors_ref = &colors;
    let opacities_ref = &opacities;

    image
        .par_chunks_mut(w * CHANNELS)
        .zip(alpha.par_chunks_mut(w))
        .zip(last_ids.par_chunks_mut(w))
        .enumerate()
        .for_each(|(i, ((img_row, a_row), lid_row))| {
            let ty = i / ts;
            let py = i as f32 + 0.5;
            for j in 0..w {
                let tx = j / ts;
                let tile_id = ty * tw + tx;
                let start = offsets_ref[tile_id] as usize;
                let end = if tile_id + 1 == n_tiles {
                    n_isects
                } else {
                    offsets_ref[tile_id + 1] as usize
                };
                let px = j as f32 + 0.5;
                let mut t_trans = 1.0f32;
                let mut cur_idx = 0i32;
                let mut out_c = [0.0f32; CHANNELS];
                for (idx, &gid) in flatten_ref[start..end].iter().enumerate() {
                    let ug = gid as usize;
                    let dx = means2d_ref[2 * ug] - px;
                    let dy = means2d_ref[2 * ug + 1] - py;
                    let cx0 = conics_ref[3 * ug];
                    let cx1 = conics_ref[3 * ug + 1];
                    let cx2 = conics_ref[3 * ug + 2];
                    let sigma = 0.5 * (cx0 * dx * dx + cx2 * dy * dy) + cx1 * dx * dy;
                    let a = MAX_ALPHA.min(opacities_ref[ug] * (-sigma).exp());
                    if sigma < 0.0 || a < ALPHA_THRESHOLD {
                        continue;
                    }
                    let gm = gate_ref.map_or(1.0, |gt| gt[ug]);
                    let next_t = t_trans * (1.0 - gm * a);
                    if next_t <= MIN_TRANSMITTANCE {
                        break;
                    }
                    let vis = gm * a * t_trans;
                    for ch in 0..CHANNELS {
                        out_c[ch] += colors_ref[CHANNELS * ug + ch] * vis;
                    }
                    cur_idx = (start + idx) as i32;
                    t_trans = next_t;
                }
                a_row[j] = 1.0 - t_trans;
                img_row[CHANNELS * j..CHANNELS * (j + 1)].copy_from_slice(&out_c);
                lid_row[j] = cur_idx;
            }
        });

    let to_f32 = |v: Vec<f32>, dims: &[usize]| Tensor::from_vec(v, dims, &dev);
    let to_i32 = |v: Vec<i32>, dims: &[usize]| Tensor::from_vec(v, dims, &dev);
    Ok(Render {
        image: to_f32(image, &[h, w, CHANNELS])?,
        alpha: to_f32(alpha, &[h, w])?,
        radii: to_i32(radii, &[n, 2])?,
        means2d: to_f32(means2d, &[n, 2])?,
        depths: to_f32(depths, &[n])?,
        conics: to_f32(conics, &[n, 3])?,
        compensations: to_f32(compensations, &[n])?,
        opacities: to_f32(opacities, &[n])?,
        colors: to_f32(colors, &[n, CHANNELS])?,
        offsets: to_i32(offsets, &[th, tw])?,
        flatten_ids: to_i32(flatten_ids, &[n_isects.max(1)])?,
        last_ids: to_i32(last_ids, &[h, w])?,
        n_isects,
    })
}

struct BwdAccum {
    v_means2d: Vec<f32>,
    v_means2d_abs: Vec<f32>,
    v_conics: Vec<f32>,
    v_colors: Vec<f32>,
    v_opacities: Vec<f32>,
    v_gate: Vec<f32>,
}

impl BwdAccum {
    fn new(n: usize, abs_grad: bool, has_gate: bool) -> Self {
        Self {
            v_means2d: vec![0.0; n * 2],
            v_means2d_abs: if abs_grad {
                vec![0.0; n * 2]
            } else {
                Vec::new()
            },
            v_conics: vec![0.0; n * 3],
            v_colors: vec![0.0; n * CHANNELS],
            v_opacities: vec![0.0; n],
            v_gate: if has_gate { vec![0.0; n] } else { Vec::new() },
        }
    }

    fn merge(mut self, other: Self) -> Self {
        for (a, b) in self.v_means2d.iter_mut().zip(other.v_means2d) {
            *a += b;
        }
        for (a, b) in self.v_means2d_abs.iter_mut().zip(other.v_means2d_abs) {
            *a += b;
        }
        for (a, b) in self.v_conics.iter_mut().zip(other.v_conics) {
            *a += b;
        }
        for (a, b) in self.v_colors.iter_mut().zip(other.v_colors) {
            *a += b;
        }
        for (a, b) in self.v_opacities.iter_mut().zip(other.v_opacities) {
            *a += b;
        }
        for (a, b) in self.v_gate.iter_mut().zip(other.v_gate) {
            *a += b;
        }
        self
    }
}

#[allow(clippy::cast_precision_loss)]
pub(super) fn render_backward(
    frame: &Frame<'_>,
    render: &Render,
    v_image: &Tensor,
    v_alpha: &Tensor,
    abs_grad: bool,
) -> Result<Grads> {
    let g = &frame.gaussians;
    let n = g.means.dim(0)?;
    let dev = g.means.device().clone();
    let cam = &frame.camera;
    let set = &frame.settings;
    let (w, h, ts) = (cam.width, cam.height, set.tile_size);
    let (tw, th) = (w.div_ceil(ts), h.div_ceil(ts));
    let n_tiles = tw * th;

    let means2d = flat_f32(&render.means2d)?;
    let conics = flat_f32(&render.conics)?;
    let colors = flat_f32(&render.colors)?;
    let opacities = flat_f32(&render.opacities)?;
    let gate = frame.gate.map(flat_f32).transpose()?;
    let offsets = flat_i32(&render.offsets)?;
    let flatten_ids = flat_i32(&render.flatten_ids)?;
    let alphas = flat_f32(&render.alpha)?;
    let last_ids = flat_i32(&render.last_ids)?;
    let v_img = flat_f32(v_image)?;
    let v_alp = flat_f32(v_alpha)?;
    let has_gate = gate.is_some();

    let acc = (0..h)
        .into_par_iter()
        .fold(
            || BwdAccum::new(n, abs_grad, has_gate),
            |mut acc, i| {
                let ty = i / ts;
                let py = i as f32 + 0.5;
                for j in 0..w {
                    let tx = j / ts;
                    let tile_id = ty * tw + tx;
                    let start = offsets[tile_id] as usize;
                    let end = if tile_id + 1 == n_tiles {
                        render.n_isects
                    } else {
                        offsets[tile_id + 1] as usize
                    };
                    if start >= end {
                        continue;
                    }
                    let pix = i * w + j;
                    let bin_final = last_ids[pix];
                    let t_final = 1.0 - alphas[pix];
                    let mut t_trans = t_final;
                    let mut buf = [0.0f32; CHANNELS];
                    let v_rc = [
                        v_img[CHANNELS * pix],
                        v_img[CHANNELS * pix + 1],
                        v_img[CHANNELS * pix + 2],
                        v_img[CHANNELS * pix + 3],
                    ];
                    let v_ra = v_alp[pix];
                    let px = j as f32 + 0.5;
                    let stop = (bin_final as usize + 1).min(end);
                    for idx in (start..stop).rev() {
                        let ug = flatten_ids[idx] as usize;
                        let dx = means2d[2 * ug] - px;
                        let dy = means2d[2 * ug + 1] - py;
                        let cx0 = conics[3 * ug];
                        let cx1 = conics[3 * ug + 1];
                        let cx2 = conics[3 * ug + 2];
                        let sigma = 0.5 * (cx0 * dx * dx + cx2 * dy * dy) + cx1 * dx * dy;
                        let opac = opacities[ug];
                        let vis = (-sigma).exp();
                        let a = MAX_ALPHA.min(opac * vis);
                        if sigma < 0.0 || a < ALPHA_THRESHOLD {
                            continue;
                        }
                        let gm = gate.as_deref().map_or(1.0, |gt| gt[ug]);
                        let ma = gm * a;
                        let ra = 1.0 / (1.0 - ma);
                        t_trans *= ra;
                        let fac = ma * t_trans;
                        let mut v_ma = 0.0f32;
                        for ch in 0..CHANNELS {
                            let c = colors[CHANNELS * ug + ch];
                            acc.v_colors[CHANNELS * ug + ch] += fac * v_rc[ch];
                            v_ma += (c * t_trans - buf[ch] * ra) * v_rc[ch];
                            buf[ch] += c * fac;
                        }
                        v_ma += t_final * ra * v_ra;
                        let v_alpha = v_ma * gm;
                        if has_gate {
                            acc.v_gate[ug] += v_ma * a;
                        }
                        if opac * vis <= MAX_ALPHA {
                            let v_sigma = -opac * vis * v_alpha;
                            acc.v_conics[3 * ug] += 0.5 * v_sigma * dx * dx;
                            acc.v_conics[3 * ug + 1] += v_sigma * dx * dy;
                            acc.v_conics[3 * ug + 2] += 0.5 * v_sigma * dy * dy;
                            let vx = v_sigma * (cx0 * dx + cx1 * dy);
                            let vy = v_sigma * (cx1 * dx + cx2 * dy);
                            acc.v_means2d[2 * ug] += vx;
                            acc.v_means2d[2 * ug + 1] += vy;
                            if abs_grad {
                                acc.v_means2d_abs[2 * ug] += vx.abs();
                                acc.v_means2d_abs[2 * ug + 1] += vy.abs();
                            }
                            acc.v_opacities[ug] += vis * v_alpha;
                        }
                    }
                }
                acc
            },
        )
        .reduce(|| BwdAccum::new(n, abs_grad, has_gate), BwdAccum::merge);

    // Backward projection per Gaussian in parallel
    let means = flat_f32(g.means)?;
    let quats = flat_f32(g.quats)?;
    let log_scales = flat_f32(g.log_scales)?;
    let logits = flat_f32(g.logit_opacities)?;
    let sh0 = flat_f32(g.sh0)?;
    let radii = flat_i32(&render.radii)?;
    let compensations = flat_f32(&render.compensations)?;

    let (rot_view, t_view) = viewmat_rt(&cam.viewmat);
    let rot_view_t = transpose3(&rot_view);
    let (fx, fy, cx, cy) = (cam.k[0], cam.k[4], cam.k[2], cam.k[5]);

    let proj_bwd: Vec<_> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut v_mean = [0.0f32; 3];
            let mut v_quat = [0.0f32; 4];
            let mut v_ls = [0.0f32; 3];
            let mut v_logit = 0.0f32;
            let mut v_sh = [0.0f32; 3];
            if radii[2 * i] <= 0 || radii[2 * i + 1] <= 0 {
                return (v_mean, v_quat, v_ls, v_logit, v_sh);
            }
            for c in 0..3 {
                if SH_C0 * sh0[3 * i + c] + 0.5 >= 0.0 {
                    v_sh[c] = SH_C0 * acc.v_colors[CHANNELS * i + c];
                }
            }
            let sig = 1.0 / (1.0 + (-logits[i]).exp());
            let comp = compensations[i];
            let v_opac = acc.v_opacities[i];
            v_logit = v_opac * comp * sig * (1.0 - sig);
            let v_comp = v_opac * sig;

            let conic = [
                [conics[3 * i], conics[3 * i + 1]],
                [conics[3 * i + 1], conics[3 * i + 2]],
            ];
            let v_conic = [
                [acc.v_conics[3 * i], acc.v_conics[3 * i + 1] * 0.5],
                [acc.v_conics[3 * i + 1] * 0.5, acc.v_conics[3 * i + 2]],
            ];
            let prod = mul_m2_m2(&mul_m2_m2(&conic, &v_conic), &conic);
            let mut v_cov2d = [[-prod[0][0], -prod[0][1]], [-prod[1][0], -prod[1][1]]];
            if set.antialiased {
                let det_conic = conic[0][0] * conic[1][1] - conic[0][1] * conic[1][0];
                let v_sqr = v_comp * 0.5 / (comp + 1e-6);
                let one_minus = 1.0 - comp * comp;
                v_cov2d[0][0] += v_sqr * (one_minus * conic[0][0] - set.eps2d * det_conic);
                v_cov2d[0][1] += v_sqr * (one_minus * conic[0][1]);
                v_cov2d[1][0] += v_sqr * (one_minus * conic[1][0]);
                v_cov2d[1][1] += v_sqr * (one_minus * conic[1][1] - set.eps2d * det_conic);
            }

            let mean = [means[3 * i], means[3 * i + 1], means[3 * i + 2]];
            let q = [
                quats[4 * i],
                quats[4 * i + 1],
                quats[4 * i + 2],
                quats[4 * i + 3],
            ];
            let s = [
                log_scales[3 * i].exp(),
                log_scales[3 * i + 1].exp(),
                log_scales[3 * i + 2].exp(),
            ];
            let rot = quat_to_rotmat(q);
            let m = mul_m3_m3(&rot, &diag3(s));
            let covar = mul_m3_m3(&m, &transpose3(&m));
            let mut mc = mul_m3_v3(&rot_view, mean);
            for k in 0..3 {
                mc[k] += t_view[k];
            }
            let covar_c = mul_m3_m3(&mul_m3_m3(&rot_view, &covar), &rot_view_t);
            let pj = persp(mc, fx, fy, cx, cy, w, h);
            let v_m2d: Vec2 = [acc.v_means2d[2 * i], acc.v_means2d[2 * i + 1]];
            let v_covar_c = mul_t_m3x2_m3x2(&pj.j, &mul_m2_m3x2(&v_cov2d, &pj.j));
            let mut v_mc = [
                fx * pj.rz * v_m2d[0],
                fy * pj.rz * v_m2d[1],
                -(fx * mc[0] * v_m2d[0] + fy * mc[1] * v_m2d[1]) * pj.rz2,
            ];
            let rz3 = pj.rz2 * pj.rz;
            let a_j = mul_m3x2_m3(&mul_m2_m3x2(&v_cov2d, &pj.j), &transpose3(&covar_c));
            let b_j = mul_m3x2_m3(&mul_m2_m3x2(&transpose2(&v_cov2d), &pj.j), &covar_c);
            let mut v_j = [[0.0f32; 2]; 3];
            for c in 0..3 {
                for r in 0..2 {
                    v_j[c][r] = a_j[c][r] + b_j[c][r];
                }
            }
            if mc[0] * pj.rz <= pj.lim_x_pos && mc[0] * pj.rz >= -pj.lim_x_neg {
                v_mc[0] += -fx * pj.rz2 * v_j[2][0];
            } else {
                v_mc[2] += -fx * rz3 * v_j[2][0] * pj.tx;
            }
            if mc[1] * pj.rz <= pj.lim_y_pos && mc[1] * pj.rz >= -pj.lim_y_neg {
                v_mc[1] += -fy * pj.rz2 * v_j[2][1];
            } else {
                v_mc[2] += -fy * rz3 * v_j[2][1] * pj.ty;
            }
            v_mc[2] += -fx * pj.rz2 * v_j[0][0] - fy * pj.rz2 * v_j[1][1]
                + 2.0 * fx * pj.tx * rz3 * v_j[2][0]
                + 2.0 * fy * pj.ty * rz3 * v_j[2][1]
                + acc.v_colors[CHANNELS * i + 3];

            v_mean = mul_m3_v3(&rot_view_t, v_mc);
            let v_covar = mul_m3_m3(&mul_m3_m3(&rot_view_t, &v_covar_c), &rot_view);
            let v_covar_t = transpose3(&v_covar);
            let mut sym = [[0.0f32; 3]; 3];
            for c in 0..3 {
                for r in 0..3 {
                    sym[c][r] = v_covar[c][r] + v_covar_t[c][r];
                }
            }
            let v_m = mul_m3_m3(&sym, &m);
            let v_rot = mul_m3_m3(&v_m, &diag3(s));
            v_quat = quat_to_rotmat_vjp(q, &v_rot);
            for k in 0..3 {
                let v_s = rot[k][0] * v_m[k][0] + rot[k][1] * v_m[k][1] + rot[k][2] * v_m[k][2];
                v_ls[k] = v_s * s[k];
            }
            (v_mean, v_quat, v_ls, v_logit, v_sh)
        })
        .collect();

    let mut v_means = vec![0.0f32; n * 3];
    let mut v_quats = vec![0.0f32; n * 4];
    let mut v_log_scales = vec![0.0f32; n * 3];
    let mut v_logit_opacities = vec![0.0f32; n];
    let mut v_sh0 = vec![0.0f32; n * 3];
    for (i, (vm, vq, vls, vlo, vsh)) in proj_bwd.into_iter().enumerate() {
        v_means[3 * i..3 * i + 3].copy_from_slice(&vm);
        v_quats[4 * i..4 * i + 4].copy_from_slice(&vq);
        v_log_scales[3 * i..3 * i + 3].copy_from_slice(&vls);
        v_logit_opacities[i] = vlo;
        v_sh0[3 * i..3 * i + 3].copy_from_slice(&vsh);
    }

    let to_f32 = |v: Vec<f32>, dims: &[usize]| Tensor::from_vec(v, dims, &dev);
    Ok(Grads {
        means: to_f32(v_means, &[n, 3])?,
        quats: to_f32(v_quats, &[n, 4])?,
        log_scales: to_f32(v_log_scales, &[n, 3])?,
        logit_opacities: to_f32(v_logit_opacities, &[n])?,
        sh0: to_f32(v_sh0, &[n, 3])?,
        gate: has_gate.then(|| to_f32(acc.v_gate, &[n])).transpose()?,
        means2d: to_f32(acc.v_means2d, &[n, 2])?,
        means2d_abs: abs_grad
            .then(|| to_f32(acc.v_means2d_abs, &[n, 2]))
            .transpose()?,
    })
}

#[allow(clippy::cast_precision_loss)]
pub(super) fn densify_stats(
    render: &Render,
    v_means2d: &Tensor,
    camera: &Camera,
    grad2d: &Tensor,
    count: &Tensor,
    max_radii: &Tensor,
) -> Result<()> {
    let n = render.radii.dim(0)?;
    if n == 0 {
        return Ok(());
    }
    let dev = grad2d.device().clone();
    let vm = flat_f32(v_means2d)?;
    let rad = flat_i32(&render.radii)?;
    let mut g2d = flat_f32(grad2d)?;
    let mut cnt = flat_f32(count)?;
    let mut mr = flat_f32(max_radii)?;
    let half_w = 0.5 * camera.width as f32;
    let half_h = 0.5 * camera.height as f32;
    let inv_max = 1.0 / camera.width.max(camera.height) as f32;
    for i in 0..n {
        let (rx, ry) = (rad[2 * i], rad[2 * i + 1]);
        if rx <= 0 || ry <= 0 {
            continue;
        }
        let gx = vm[2 * i] * half_w;
        let gy = vm[2 * i + 1] * half_h;
        g2d[i] += (gx * gx + gy * gy).sqrt();
        cnt[i] += 1.0;
        mr[i] = mr[i].max(rx.max(ry) as f32 * inv_max);
    }
    let put = |dst: &Tensor, vals: Vec<f32>| -> Result<()> {
        let src = Tensor::from_vec(vals, (n,), &dev)?.to_dtype(DType::F32)?;
        dst.slice_set(&src, 0, 0)
    };
    put(grad2d, g2d)?;
    put(count, cnt)?;
    put(max_radii, mr)?;
    Ok(())
}
