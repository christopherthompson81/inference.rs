//! 3D Gaussian splatting for one pinhole camera across CPU, CUDA, and Vulkan: renders RGB plus accumulated z-depth
//! from raw Gaussian parameters, computes exact gradients, and accumulates DefaultStrategy densification statistics.

use inference_tensor::{DType, Result, Tensor};

mod cpu;

/// Channels of a render: rgb, then z accumulated by weight.
pub const CHANNELS: usize = 4;

/// Gaussians as optimized: centres `[n, 3]`, quaternions (w, x, y, z) `[n, 4]` (normalized inside), log scales
/// `[n, 3]`, opacity logits `[n]`, degree-0 SH `[n, 3]`; all contiguous f32 on one device.
pub struct Gaussians<'a> {
    pub means: &'a Tensor,
    pub quats: &'a Tensor,
    pub log_scales: &'a Tensor,
    pub logit_opacities: &'a Tensor,
    pub sh0: &'a Tensor,
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    /// world-to-camera, row-major, OpenCV axes
    pub viewmat: [f32; 16],
    /// intrinsics, row-major
    pub k: [f32; 9],
    pub width: usize,
    pub height: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct RasterSettings {
    /// added to the projected covariance's diagonal
    pub eps2d: f32,
    /// opacity scaled by the blur's area change (gsplat's antialiased mode), else left as is (classic)
    pub antialiased: bool,
    pub near_plane: f32,
    pub far_plane: f32,
    pub radius_clip: f32,
    pub tile_size: usize,
}

impl Default for RasterSettings {
    fn default() -> Self {
        Self {
            eps2d: 0.3,
            antialiased: true,
            near_plane: 0.01,
            far_plane: 1e10,
            radius_clip: 0.0,
            tile_size: 16,
        }
    }
}

/// One render's inputs: `gate` (`[n]`, MaskGaussian) multiplies each Gaussian's alpha in compositing.
pub struct Frame<'a> {
    pub gaussians: Gaussians<'a>,
    pub gate: Option<&'a Tensor>,
    pub camera: Camera,
    pub settings: RasterSettings,
}

/// A render and what its backward pass reads.
pub struct Render {
    /// `[h, w, CHANNELS]`: rgb and z accumulated by weight (divide by alpha for the expected depth)
    pub image: Tensor,
    /// `[h, w]`
    pub alpha: Tensor,
    /// `[n, 2]` i32 pixel radii, 0 where culled
    pub radii: Tensor,
    /// `[n, 2]` projected centres
    pub means2d: Tensor,
    pub depths: Tensor,
    pub(crate) conics: Tensor,
    pub(crate) compensations: Tensor,
    pub(crate) opacities: Tensor,
    pub(crate) colors: Tensor,
    pub(crate) offsets: Tensor,
    pub(crate) flatten_ids: Tensor,
    pub(crate) last_ids: Tensor,
    pub(crate) n_isects: usize,
}

/// Gradients of the raw parameters, plus those of the projected centres the densification reads.
pub struct Grads {
    pub means: Tensor,
    pub quats: Tensor,
    pub log_scales: Tensor,
    pub logit_opacities: Tensor,
    pub sh0: Tensor,
    /// set when the render had a gate
    pub gate: Option<Tensor>,
    pub means2d: Tensor,
    /// summed absolute per-pixel gradients of the projected centres, when asked for
    pub means2d_abs: Option<Tensor>,
}

pub(crate) fn check(t: &Tensor, dims: &[usize], what: &str) -> Result<()> {
    if t.dtype() != DType::F32 || !t.is_contiguous() || t.dims() != dims {
        inference_tensor::bail!(
            "{what} must be contiguous f32 {dims:?}, got {:?} {:?}",
            t.dtype(),
            t.dims()
        );
    }
    Ok(())
}

impl Gaussians<'_> {
    pub(crate) fn validate(&self, gate: Option<&Tensor>) -> Result<usize> {
        let n = self.means.dim(0)?;
        check(self.means, &[n, 3], "means")?;
        check(self.quats, &[n, 4], "quats")?;
        check(self.log_scales, &[n, 3], "log scales")?;
        check(self.logit_opacities, &[n], "opacity logits")?;
        check(self.sh0, &[n, 3], "sh0")?;
        if let Some(gate) = gate {
            check(gate, &[n], "gate")?;
        }
        Ok(n)
    }
}

#[cfg(feature = "vulkan")]
fn vk_frame<'a>(frame: &'a Frame<'a>) -> inference_tensor::vulkan::GsplatFrame<'a> {
    inference_tensor::vulkan::GsplatFrame {
        means: frame.gaussians.means,
        quats: frame.gaussians.quats,
        log_scales: frame.gaussians.log_scales,
        logit_opacities: frame.gaussians.logit_opacities,
        sh0: frame.gaussians.sh0,
        gate: frame.gate,
        viewmat: frame.camera.viewmat,
        k: frame.camera.k,
        width: frame.camera.width,
        height: frame.camera.height,
        eps2d: frame.settings.eps2d,
        antialiased: frame.settings.antialiased,
        near_plane: frame.settings.near_plane,
        far_plane: frame.settings.far_plane,
        radius_clip: frame.settings.radius_clip,
        tile_size: frame.settings.tile_size,
    }
}

pub fn render(frame: &Frame<'_>) -> Result<Render> {
    frame.gaussians.validate(frame.gate)?;
    let device = frame.gaussians.means.device();
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        return crate::cuda::gsplat::render_cuda(frame);
    }
    #[cfg(feature = "vulkan")]
    if device.is_vulkan() {
        let r = inference_tensor::vulkan::gsplat_render(&vk_frame(frame))?;
        return Ok(Render {
            image: r.image,
            alpha: r.alpha,
            radii: r.radii,
            means2d: r.means2d,
            depths: r.depths,
            conics: r.conics,
            compensations: r.compensations,
            opacities: r.opacities,
            colors: r.colors,
            offsets: r.offsets,
            flatten_ids: r.flatten_ids,
            last_ids: r.last_ids,
            n_isects: r.n_isects,
        });
    }
    let _ = device;
    cpu::render(frame)
}

/// The parameter gradients given the gradients of `render.image` and `render.alpha`.
pub fn render_backward(
    frame: &Frame<'_>,
    render: &Render,
    v_image: &Tensor,
    v_alpha: &Tensor,
    abs_grad: bool,
) -> Result<Grads> {
    frame.gaussians.validate(frame.gate)?;
    let (w, h) = (frame.camera.width, frame.camera.height);
    check(v_image, &[h, w, CHANNELS], "image gradient")?;
    check(v_alpha, &[h, w], "alpha gradient")?;
    let device = frame.gaussians.means.device();
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        return crate::cuda::gsplat::render_backward_cuda(
            frame, render, v_image, v_alpha, abs_grad,
        );
    }
    #[cfg(feature = "vulkan")]
    if device.is_vulkan() {
        let vk_r = inference_tensor::vulkan::GsplatRender {
            image: render.image.clone(),
            alpha: render.alpha.clone(),
            radii: render.radii.clone(),
            means2d: render.means2d.clone(),
            depths: render.depths.clone(),
            conics: render.conics.clone(),
            compensations: render.compensations.clone(),
            opacities: render.opacities.clone(),
            colors: render.colors.clone(),
            offsets: render.offsets.clone(),
            flatten_ids: render.flatten_ids.clone(),
            last_ids: render.last_ids.clone(),
            n_isects: render.n_isects,
        };
        let g = inference_tensor::vulkan::gsplat_render_backward(
            &vk_frame(frame),
            &vk_r,
            v_image,
            v_alpha,
            abs_grad,
        )?;
        return Ok(Grads {
            means: g.means,
            quats: g.quats,
            log_scales: g.log_scales,
            logit_opacities: g.logit_opacities,
            sh0: g.sh0,
            gate: g.gate,
            means2d: g.means2d,
            means2d_abs: g.means2d_abs,
        });
    }
    let _ = device;
    cpu::render_backward(frame, render, v_image, v_alpha, abs_grad)
}

/// Adds one render's DefaultStrategy statistics: `grad2d += |v_means2d * (w/2, h/2)|`, `count += 1` and
/// `max_radii = max(max_radii, radius / max(w, h))` over the Gaussians the render saw (all three `[n]` f32).
pub fn densify_stats(
    render: &Render,
    v_means2d: &Tensor,
    camera: &Camera,
    grad2d: &Tensor,
    count: &Tensor,
    max_radii: &Tensor,
) -> Result<()> {
    let n = render.radii.dim(0)?;
    check(v_means2d, &[n, 2], "means2d gradient")?;
    for (t, what) in [
        (grad2d, "grad2d"),
        (count, "count"),
        (max_radii, "max radii"),
    ] {
        check(t, &[n], what)?;
    }
    let device = render.radii.device();
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        return crate::cuda::gsplat::densify_stats_cuda(
            render, v_means2d, camera, grad2d, count, max_radii,
        );
    }
    #[cfg(feature = "vulkan")]
    if device.is_vulkan() {
        return inference_tensor::vulkan::gsplat_densify_stats(
            v_means2d,
            &render.radii,
            camera.width,
            camera.height,
            grad2d,
            count,
            max_radii,
        );
    }
    let _ = device;
    cpu::densify_stats(render, v_means2d, camera, grad2d, count, max_radii)
}

#[cfg(test)]
mod tests {
    use inference_tensor::Device;

    use super::*;

    struct TestScene {
        params: Vec<Vec<f32>>,
        dims: [&'static [usize]; 6],
        weights_image: Vec<f32>,
        weights_alpha: Vec<f32>,
        camera: Camera,
    }

    #[allow(clippy::cast_precision_loss)]
    fn test_scene() -> TestScene {
        const N: usize = 24;
        const W: usize = 64;
        const H: usize = 48;
        let mut state = 12_345u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        let params: Vec<Vec<f32>> = vec![
            (0..N)
                .flat_map(|_| [next() * 2.0 - 1.0, next() * 1.4 - 0.7, 3.0 + next() * 2.0])
                .collect(),
            (0..N * 4).map(|_| next() * 2.0 - 1.0).collect(),
            (0..N * 3).map(|_| -2.2 + next() * 0.8).collect(),
            (0..N).map(|_| next() * 2.0 - 0.5).collect(),
            (0..N * 3).map(|_| next() * 2.0 - 1.0).collect(),
            (0..N).map(|_| 0.3 + next() * 0.7).collect(),
        ];
        let dims: [&'static [usize]; 6] = [&[N, 3], &[N, 4], &[N, 3], &[N], &[N, 3], &[N]];
        let weights_image = (0..H * W * CHANNELS).map(|_| next()).collect::<Vec<_>>();
        let weights_alpha = (0..H * W).map(|_| next()).collect::<Vec<_>>();
        let camera = Camera {
            viewmat: [
                1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
            ],
            k: [60., 0., W as f32 / 2.0, 0., 60., H as f32 / 2.0, 0., 0., 1.],
            width: W,
            height: H,
        };
        TestScene {
            params,
            dims,
            weights_image,
            weights_alpha,
            camera,
        }
    }

    fn check_finite_diff(dev: &Device) -> Result<()> {
        const STEP: f32 = 2e-3;
        const MIN_COSINE: f64 = 0.99;
        let TestScene {
            mut params,
            dims,
            weights_image,
            weights_alpha,
            camera,
        } = test_scene();
        let (h, w) = (camera.height, camera.width);
        let names = [
            "means",
            "quats",
            "log scales",
            "opacity logits",
            "sh0",
            "gate",
        ];
        let tensors = |params: &[Vec<f32>]| -> Result<Vec<Tensor>> {
            params
                .iter()
                .zip(dims)
                .map(|(p, d)| Tensor::from_vec(p.clone(), d, dev))
                .collect()
        };
        let frame = |t: &[Tensor]| -> Result<Render> {
            render(&Frame {
                gaussians: Gaussians {
                    means: &t[0],
                    quats: &t[1],
                    log_scales: &t[2],
                    logit_opacities: &t[3],
                    sh0: &t[4],
                },
                gate: Some(&t[5]),
                camera,
                settings: RasterSettings::default(),
            })
        };
        let loss = |r: &Render| -> Result<f64> {
            let image = r
                .image
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let alpha = r
                .alpha
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let a = image
                .iter()
                .zip(&weights_image)
                .map(|(x, w)| f64::from(x * w))
                .sum::<f64>();
            Ok(a + alpha
                .iter()
                .zip(&weights_alpha)
                .map(|(x, w)| f64::from(x * w))
                .sum::<f64>())
        };
        let t = tensors(&params)?;
        let r = frame(&t)?;
        let g = render_backward(
            &Frame {
                gaussians: Gaussians {
                    means: &t[0],
                    quats: &t[1],
                    log_scales: &t[2],
                    logit_opacities: &t[3],
                    sh0: &t[4],
                },
                gate: Some(&t[5]),
                camera,
                settings: RasterSettings::default(),
            },
            &r,
            &Tensor::from_vec(weights_image.clone(), (h, w, CHANNELS), dev)?,
            &Tensor::from_vec(weights_alpha.clone(), (h, w), dev)?,
            true,
        )?;
        let analytic = [
            &g.means,
            &g.quats,
            &g.log_scales,
            &g.logit_opacities,
            &g.sh0,
            g.gate.as_ref().expect("gated"),
        ];
        for (k, name) in names.iter().enumerate() {
            let want = analytic[k]
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut numeric = Vec::with_capacity(want.len());
            for j in 0..params[k].len() {
                let base = params[k][j];
                params[k][j] = base + STEP;
                let up = loss(&frame(&tensors(&params)?)?)?;
                params[k][j] = base - STEP;
                let down = loss(&frame(&tensors(&params)?)?)?;
                params[k][j] = base;
                numeric.push((up - down) / (2.0 * f64::from(STEP)));
            }
            let dot = want
                .iter()
                .zip(&numeric)
                .map(|(a, b)| f64::from(*a) * b)
                .sum::<f64>();
            let na = want
                .iter()
                .map(|a| f64::from(*a).powi(2))
                .sum::<f64>()
                .sqrt();
            let nb = numeric.iter().map(|b| b.powi(2)).sum::<f64>().sqrt();
            let cosine = dot / (na * nb).max(1e-30);
            assert!(cosine > MIN_COSINE, "{name}: cosine {cosine}");
        }
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "vulkan"))]
    fn check_matches_cpu(dev: &Device) -> Result<()> {
        let TestScene {
            params,
            dims,
            weights_image,
            weights_alpha,
            camera,
        } = test_scene();
        let (h, w) = (camera.height, camera.width);
        let run_on = |d: &Device| -> Result<(Render, Grads, Tensor, Tensor, Tensor)> {
            let t: Vec<Tensor> = params
                .iter()
                .zip(dims)
                .map(|(p, sh)| Tensor::from_vec(p.clone(), sh, d))
                .collect::<Result<_>>()?;
            let f = Frame {
                gaussians: Gaussians {
                    means: &t[0],
                    quats: &t[1],
                    log_scales: &t[2],
                    logit_opacities: &t[3],
                    sh0: &t[4],
                },
                gate: Some(&t[5]),
                camera,
                settings: RasterSettings::default(),
            };
            let r = render(&f)?;
            let g = render_backward(
                &f,
                &r,
                &Tensor::from_vec(weights_image.clone(), (h, w, CHANNELS), d)?,
                &Tensor::from_vec(weights_alpha.clone(), (h, w), d)?,
                true,
            )?;
            let n = t[0].dim(0)?;
            let g2d = Tensor::zeros((n,), DType::F32, d)?;
            let cnt = Tensor::zeros((n,), DType::F32, d)?;
            let mr = Tensor::zeros((n,), DType::F32, d)?;
            densify_stats(&r, &g.means2d, &camera, &g2d, &cnt, &mr)?;
            Ok((r, g, g2d, cnt, mr))
        };
        let (r_cpu, g_cpu, g2d_cpu, cnt_cpu, mr_cpu) = run_on(&Device::Cpu)?;
        let (r_dev, g_dev, g2d_dev, cnt_dev, mr_dev) = run_on(dev)?;
        let assert_close = |name: &str, got: &Tensor, want: &Tensor, tol: f32| -> Result<()> {
            let g = got
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let w = want.flatten_all()?.to_vec1::<f32>()?;
            let max_err = g
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let scale = w.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            assert!(
                max_err <= tol * scale,
                "{name}: max_err={max_err} scale={scale} (tol={tol})"
            );
            Ok(())
        };
        assert_close("image", &r_dev.image, &r_cpu.image, 1e-4)?;
        assert_close("alpha", &r_dev.alpha, &r_cpu.alpha, 1e-4)?;
        assert_close("means", &g_dev.means, &g_cpu.means, 1e-3)?;
        assert_close("quats", &g_dev.quats, &g_cpu.quats, 1e-3)?;
        assert_close("log_scales", &g_dev.log_scales, &g_cpu.log_scales, 1e-3)?;
        assert_close(
            "logit_opacities",
            &g_dev.logit_opacities,
            &g_cpu.logit_opacities,
            1e-3,
        )?;
        assert_close("sh0", &g_dev.sh0, &g_cpu.sh0, 1e-3)?;
        assert_close(
            "gate",
            g_dev.gate.as_ref().expect("gate"),
            g_cpu.gate.as_ref().expect("gate"),
            1e-3,
        )?;
        assert_close(
            "means2d_abs",
            g_dev.means2d_abs.as_ref().expect("abs"),
            g_cpu.means2d_abs.as_ref().expect("abs"),
            1e-3,
        )?;
        assert_close("grad2d", &g2d_dev, &g2d_cpu, 1e-3)?;
        assert_close("count", &cnt_dev, &cnt_cpu, 1e-4)?;
        assert_close("max_radii", &mr_dev, &mr_cpu, 1e-4)?;
        Ok(())
    }

    fn check_edge_cases(dev: &Device) -> Result<()> {
        let camera = Camera {
            viewmat: [
                1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
            ],
            k: [60., 0., 8., 0., 60., 8., 0., 0., 1.],
            width: 16,
            height: 16,
        };
        // Empty scene (n = 0)
        let means0 = Tensor::zeros((0, 3), DType::F32, dev)?;
        let quats0 = Tensor::zeros((0, 4), DType::F32, dev)?;
        let scales0 = Tensor::zeros((0, 3), DType::F32, dev)?;
        let logits0 = Tensor::zeros((0,), DType::F32, dev)?;
        let sh0_0 = Tensor::zeros((0, 3), DType::F32, dev)?;
        let f0 = Frame {
            gaussians: Gaussians {
                means: &means0,
                quats: &quats0,
                log_scales: &scales0,
                logit_opacities: &logits0,
                sh0: &sh0_0,
            },
            gate: None,
            camera,
            settings: RasterSettings {
                antialiased: false,
                ..RasterSettings::default()
            },
        };
        let r0 = render(&f0)?;
        let v_img0 = Tensor::ones((16, 16, CHANNELS), DType::F32, dev)?;
        let v_alp0 = Tensor::ones((16, 16), DType::F32, dev)?;
        let g0 = render_backward(&f0, &r0, &v_img0, &v_alp0, false)?;
        assert!(g0.gate.is_none());
        assert!(g0.means2d_abs.is_none());
        let g2d0 = Tensor::zeros((0,), DType::F32, dev)?;
        let cnt0 = Tensor::zeros((0,), DType::F32, dev)?;
        let mr0 = Tensor::zeros((0,), DType::F32, dev)?;
        densify_stats(&r0, &g0.means2d, &camera, &g2d0, &cnt0, &mr0)?;

        // Ungated, non-antialiased, abs_grad=false against CPU
        let TestScene {
            params,
            dims,
            weights_image,
            weights_alpha,
            camera,
        } = test_scene();
        let (h, w) = (camera.height, camera.width);
        let run = |d: &Device| -> Result<(Tensor, Tensor)> {
            let t: Vec<Tensor> = params[..5]
                .iter()
                .zip(&dims[..5])
                .map(|(p, sh)| Tensor::from_vec(p.clone(), *sh, d))
                .collect::<Result<_>>()?;
            let f = Frame {
                gaussians: Gaussians {
                    means: &t[0],
                    quats: &t[1],
                    log_scales: &t[2],
                    logit_opacities: &t[3],
                    sh0: &t[4],
                },
                gate: None,
                camera,
                settings: RasterSettings {
                    antialiased: false,
                    ..RasterSettings::default()
                },
            };
            let r = render(&f)?;
            let g = render_backward(
                &f,
                &r,
                &Tensor::from_vec(weights_image.clone(), (h, w, CHANNELS), d)?,
                &Tensor::from_vec(weights_alpha.clone(), (h, w), d)?,
                false,
            )?;
            Ok((r.image, g.means))
        };
        let (img_cpu, gm_cpu) = run(&Device::Cpu)?;
        let (img_dev, gm_dev) = run(dev)?;
        for (name, got, want) in [
            ("ungated_image", &img_dev, &img_cpu),
            ("ungated_means", &gm_dev, &gm_cpu),
        ] {
            let g = got
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let w = want.flatten_all()?.to_vec1::<f32>()?;
            let err = g
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let scale = w.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            assert!(err <= 1e-3 * scale, "{name}: err={err} scale={scale}");
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[allow(clippy::cast_precision_loss)]
    fn check_overflow_tile_matches_cpu(dev: &Device) -> Result<()> {
        // 2500 visible Gaussians in a single 16x16 tile exceeds GSPLAT_TILE_SORT_SHARED_MAX (2048)
        // and exercises the global bitonic sort path.
        const N: usize = 2500;
        const W: usize = 16;
        const H: usize = 16;
        let mut state = 0x5EED_CAFE_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        let means: Vec<f32> = (0..N)
            .flat_map(|_| [next() * 0.2 - 0.1, next() * 0.2 - 0.1, 2.0 + next() * 8.0])
            .collect();
        let quats: Vec<f32> = (0..N).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
        let scales: Vec<f32> = (0..N * 3).map(|_| -3.0 + next() * 0.4).collect();
        let logits: Vec<f32> = (0..N).map(|_| -4.0 + next() * 0.5).collect();
        let sh0: Vec<f32> = (0..N * 3).map(|_| next() * 2.0 - 1.0).collect();
        let camera = Camera {
            viewmat: [
                1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
            ],
            k: [60., 0., W as f32 / 2.0, 0., 60., H as f32 / 2.0, 0., 0., 1.],
            width: W,
            height: H,
        };
        let run = |d: &Device| -> Result<(Tensor, Tensor, usize)> {
            let m = Tensor::from_vec(means.clone(), (N, 3), d)?;
            let q = Tensor::from_vec(quats.clone(), (N, 4), d)?;
            let s = Tensor::from_vec(scales.clone(), (N, 3), d)?;
            let l = Tensor::from_vec(logits.clone(), (N,), d)?;
            let c = Tensor::from_vec(sh0.clone(), (N, 3), d)?;
            let f = Frame {
                gaussians: Gaussians {
                    means: &m,
                    quats: &q,
                    log_scales: &s,
                    logit_opacities: &l,
                    sh0: &c,
                },
                gate: None,
                camera,
                settings: RasterSettings::default(),
            };
            let r = render(&f)?;
            Ok((r.image, r.alpha, r.n_isects))
        };
        let (img_cpu, alp_cpu, n_cpu) = run(&Device::Cpu)?;
        let (img_vk, alp_vk, n_vk) = run(dev)?;
        assert!(n_cpu > 2048, "expected overflow tile, got {n_cpu}");
        assert_eq!(n_vk, n_cpu);
        for (name, got, want) in [
            ("overflow_img", &img_vk, &img_cpu),
            ("overflow_alp", &alp_vk, &alp_cpu),
        ] {
            let g = got
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let w = want.flatten_all()?.to_vec1::<f32>()?;
            let err = g
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let scale = w.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            assert!(err <= 1e-3 * scale, "{name}: err={err} scale={scale}");
        }
        Ok(())
    }

    #[test]
    fn cpu_gradients_match_finite_differences() -> Result<()> {
        check_finite_diff(&Device::Cpu)?;
        check_edge_cases(&Device::Cpu)
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_matches_cpu_with_zero_fallbacks() -> Result<()> {
        let Ok(dev) = Device::new_vulkan(0) else {
            eprintln!("skipping: no Vulkan device");
            return Ok(());
        };
        let before = inference_tensor::vulkan::cpu_fallbacks();
        check_matches_cpu(&dev)?;
        check_edge_cases(&dev)?;
        check_overflow_tile_matches_cpu(&dev)?;
        check_finite_diff(&dev)?;
        assert_eq!(inference_tensor::vulkan::cpu_fallbacks(), before);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_matches_cpu() -> Result<()> {
        skip_without_cuda!();
        let dev = Device::new_cuda(0)?;
        check_matches_cpu(&dev)?;
        check_edge_cases(&dev)
    }
}
