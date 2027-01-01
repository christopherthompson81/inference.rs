//! Distilled 2-stage LTX-2.5 audio-video generation pipeline with sequential stage offloading.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result};
use image::{RgbImage, imageops::FilterType};
use inference_quant::IsqType;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use serde::Serialize;

use crate::ltx2::audio_vae::Ltx2AudioPipeline;
use crate::ltx2::read_safetensors_config;
use crate::ltx2::rope::{
    SpatioTemporalScaleFactors, audio_time_coords, patchify_audio, patchify_video,
    unpatchify_audio, unpatchify_video, video_pixel_coords,
};
use crate::ltx2::text_encoder::{Ltx2Connectors, Ltx2TextEncoder, load_embedded_tokenizer};
use crate::ltx2::transformer::{Ltx2ModalityInput, Ltx2Transformer, euler_ancestral_step};
use crate::ltx2::upsampler::LatentUpsampler;
use crate::ltx2::video_vae::ConvVideoDecoder;

/// LTX-2.5 distilled Stage 1 noise schedule (8 steps).
pub const DISTILLED_SIGMAS: [f32; 9] = [
    1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0,
];

/// LTX-2.5 distilled Stage 2 refinement schedule (3 steps).
pub const STAGE_2_DISTILLED_SIGMAS: [f32; 4] = [0.909375, 0.725, 0.421875, 0.0];

/// Ancestral SDE sampler parameters used by LTX-2.5 distilled pipelines.
pub const DEFAULT_ANCESTRAL_ETA: f32 = 1.0;
pub const DEFAULT_ANCESTRAL_S_NOISE: f32 = 1.0;
const ANCESTRAL_STAGE1_SEED_OFFSET: u64 = 10_000;
const ANCESTRAL_STAGE2_SEED_OFFSET: u64 = 20_000;

const VIDEO_LATENT_CHANNELS: usize = 128;
const AUDIO_LATENT_CHANNELS: usize = 8;
const AUDIO_MEL_LATENT_BINS: usize = 16;
const AUDIO_SAMPLE_RATE_LATENT: usize = 16_000;
const AUDIO_HOP_LENGTH: usize = 160;
const AUDIO_DOWNSAMPLE_FACTOR: usize = 4;

/// Paths to the modular LTX-2.5 `.safetensors` files and optional external tokenizer.
#[derive(Clone, Debug)]
pub struct Ltx2ModelPaths {
    pub transformer: PathBuf,
    pub text_encoder: PathBuf,
    pub tokenizer: Option<PathBuf>,
    pub video_vae: PathBuf,
    pub audio_vae: Option<PathBuf>,
    pub spatial_upsampler: Option<PathBuf>,
}

/// Generation parameters for `generate_video`.
#[derive(Clone, Debug)]
pub struct Ltx2GenerateOptions {
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    pub fps: f32,
    pub seed: u64,
    pub ancestral_eta: f32,
    pub isq: Option<IsqType>,
    pub two_stage: bool,
    pub generate_audio: bool,
    pub init_image: Option<PathBuf>,
}

impl Default for Ltx2GenerateOptions {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            width: 768,
            height: 512,
            num_frames: 121,
            fps: 24.0,
            seed: 42,
            ancestral_eta: DEFAULT_ANCESTRAL_ETA,
            isq: None,
            two_stage: true,
            generate_audio: true,
            init_image: None,
        }
    }
}

/// Progress and cancellation hook for multi-stage LTX-2.5 generation.
pub trait Ltx2Progress: Sync {
    fn stage(&self, name: &str, total: usize);
    fn advance(&self, done: usize);
    fn is_cancelled(&self) -> bool {
        false
    }
}

/// No-op progress reporter.
pub struct NoLtx2Progress;
impl Ltx2Progress for NoLtx2Progress {
    fn stage(&self, _name: &str, _total: usize) {}
    fn advance(&self, _done: usize) {}
}

/// Summary written to `meta.json` and returned by `generate_video`.
#[derive(Clone, Debug, Serialize)]
pub struct Ltx2RunReport {
    pub video_path: PathBuf,
    pub audio_path: Option<PathBuf>,
    pub preview_path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    pub fps: f32,
    pub seed: u64,
    pub sample_rate: Option<u32>,
}

fn randn_tensor(shape: &[usize], seed: u64, dtype: DType, device: &Device) -> Result<Tensor> {
    let mut rng = StdRng::seed_from_u64(seed);
    let n: usize = shape.iter().product();
    let vals: Vec<f32> = (0..n).map(|_| StandardNormal.sample(&mut rng)).collect();
    Ok(Tensor::from_vec(vals, shape, device)?.to_dtype(dtype)?)
}

fn snap_video_dims(
    width: usize,
    height: usize,
    num_frames: usize,
    two_stage: bool,
) -> (usize, usize, usize) {
    let align = if two_stage { 64 } else { 32 };
    let w = (width.max(align) / align) * align;
    let h = (height.max(align) / align) * align;
    // Video VAE temporal rule: F = 8 * (F' - 1) + 1.
    let f_lat = num_frames.saturating_sub(1).div_ceil(8).max(1);
    let f = f_lat * 8 + 1;
    (w, h, f)
}

fn encode_prompt_stage(
    paths: &Ltx2ModelPaths,
    transformer_meta: &serde_json::Value,
    prompt: &str,
    dtype: DType,
    isq: Option<IsqType>,
    device: &Device,
) -> Result<(Tensor, Option<Tensor>)> {
    let tokenizer = match load_embedded_tokenizer(&paths.text_encoder)? {
        Some(t) => t,
        None => {
            let tok_path = paths.tokenizer.as_ref().ok_or_else(|| {
                anyhow::anyhow!("no embedded tokenizer_json and no external tokenizer path given")
            })?;
            tokenizers::Tokenizer::from_file(tok_path)
                .map_err(|e| anyhow::anyhow!("loading tokenizer {}: {e}", tok_path.display()))?
        }
    };
    let enc = tokenizer
        .encode(prompt, true)
        .map_err(|e| anyhow::anyhow!("tokenizing prompt: {e}"))?;
    let mut ids: Vec<u32> = enc.get_ids().to_vec();
    let max_len = 256usize.max(ids.len().div_ceil(128) * 128).min(1024);
    ids.truncate(max_len);
    let valid_len = ids.len();
    let mut mask = vec![1u32; valid_len];
    ids.resize(max_len, 0);
    mask.resize(max_len, 0);

    let input_ids = Tensor::from_vec(ids, (1, max_len), device)?;
    let attn_mask = Tensor::from_vec(mask, (1, max_len), device)?;

    let text_encoder = Ltx2TextEncoder::load_safetensors(
        &paths.text_encoder,
        transformer_meta,
        dtype,
        isq,
        device,
    )?;
    let has_inline_connectors = text_encoder.video_connector.is_some();
    let out = text_encoder.encode_tokens(&input_ids, &attn_mask)?;
    drop(text_encoder);

    // In LTX-2.5 the 1D connectors live in the transformer checkpoint.
    let (v_ctx, a_ctx) = if has_inline_connectors {
        (out.video_context, out.audio_context)
    } else {
        let connectors =
            Ltx2Connectors::load_safetensors(&paths.transformer, transformer_meta, dtype, device)?;
        let c_out =
            connectors.forward(&out.video_context, out.audio_context.as_ref(), &attn_mask)?;
        (c_out.video_context, c_out.audio_context)
    };
    let v_ctx = v_ctx.to_device(&Device::Cpu)?;
    let a_ctx = a_ctx.map(|t| t.to_device(&Device::Cpu)).transpose()?;
    Ok((v_ctx, a_ctx))
}

#[allow(clippy::too_many_arguments)]
fn denoise_stage(
    transformer: &Ltx2Transformer,
    sigmas: &[f32],
    mut v_latent: Tensor,
    mut a_latent: Option<Tensor>,
    v_ctx: &Tensor,
    a_ctx: Option<&Tensor>,
    fps: f32,
    eta: f32,
    noise_seed: u64,
    stage_name: &str,
    progress: &dyn Ltx2Progress,
) -> Result<(Tensor, Option<Tensor>)> {
    let device = v_latent.device().clone();
    let dtype = v_latent.dtype();
    let (b, _vc, vf, vh, vw) = v_latent.dims5()?;
    let v_tokens = vf * vh * vw;
    let v_pos = video_pixel_coords(
        b,
        vf,
        vh,
        vw,
        SpatioTemporalScaleFactors::default(),
        fps,
        true,
        &device,
    )?;

    let (a_pos, a_meta) = match &a_latent {
        Some(al) => {
            let (_ab, ac, af, am) = al.dims4()?;
            let pos = audio_time_coords(
                b,
                af,
                AUDIO_SAMPLE_RATE_LATENT,
                AUDIO_HOP_LENGTH,
                AUDIO_DOWNSAMPLE_FACTOR,
                true,
                &device,
            )?;
            (Some(pos), Some((ac, af, am)))
        }
        None => (None, None),
    };

    let steps = sigmas.len().saturating_sub(1);
    progress.stage(stage_name, steps);

    for step in 0..steps {
        if progress.is_cancelled() {
            anyhow::bail!("cancelled");
        }
        let sigma = sigmas[step];
        let sigma_next = sigmas[step + 1];

        let v_pat = patchify_video(&v_latent)?;
        let v_ts = Tensor::full(sigma, (b, v_tokens), &device)?;
        let v_in = Ltx2ModalityInput {
            latent: v_pat.clone(),
            timesteps: v_ts,
            positions: v_pos.clone(),
            context: v_ctx.clone(),
            context_mask: None,
            sigma,
        };

        let a_pat = match &a_latent {
            Some(al) => Some(patchify_audio(al)?),
            None => None,
        };
        let a_in = match (&a_pat, &a_pos, a_ctx, a_meta) {
            (Some(ap), Some(apos), Some(ac), Some((_, af, _))) => Some(Ltx2ModalityInput {
                latent: ap.clone(),
                timesteps: Tensor::full(sigma, (b, af), &device)?,
                positions: apos.clone(),
                context: ac.clone(),
                context_mask: None,
                sigma,
            }),
            _ => None,
        };

        let (v_x0, a_x0) = transformer.forward_x0(&v_in, a_in.as_ref())?;
        let v_noise = if eta > 0.0 && sigma_next > 0.0 {
            Some(randn_tensor(
                v_pat.dims(),
                noise_seed + step as u64,
                dtype,
                &device,
            )?)
        } else {
            None
        };
        let v_next = euler_ancestral_step(
            &v_pat,
            &v_x0,
            sigma,
            sigma_next,
            eta,
            DEFAULT_ANCESTRAL_S_NOISE,
            v_noise.as_ref(),
        )?;
        v_latent = unpatchify_video(&v_next, vf, vh, vw)?;

        if let (Some(ap), Some(ax0), Some((ac, _, am))) = (&a_pat, &a_x0, a_meta) {
            let a_noise = if eta > 0.0 && sigma_next > 0.0 {
                Some(randn_tensor(
                    ap.dims(),
                    noise_seed + 5000 + step as u64,
                    dtype,
                    &device,
                )?)
            } else {
                None
            };
            let a_next = euler_ancestral_step(
                ap,
                ax0,
                sigma,
                sigma_next,
                eta,
                DEFAULT_ANCESTRAL_S_NOISE,
                a_noise.as_ref(),
            )?;
            a_latent = Some(unpatchify_audio(&a_next, ac, am)?);
        }
        progress.advance(step + 1);
    }

    Ok((v_latent, a_latent))
}

/// Writes stereo f32 PCM `[2, samples]` as 16-bit PCM WAV.
pub fn write_stereo_wav(path: &Path, waveform: &Tensor, sample_rate: u32) -> Result<()> {
    let (channels, n_samples) = waveform.dims2()?;
    let data = waveform
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .to_vec2::<f32>()?;
    let mut pcm = Vec::with_capacity(n_samples * channels * 2);
    for i in 0..n_samples {
        for ch in data.iter().take(channels) {
            let s = (ch[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
            pcm.extend_from_slice(&s.to_le_bytes());
        }
    }
    let data_bytes = pcm.len() as u32;
    let byte_rate = sample_rate * (channels as u32) * 2;
    let block_align = (channels as u16) * 2;

    let mut f = std::fs::File::create(path)?;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_bytes).to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&(channels as u16).to_le_bytes())?;
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&byte_rate.to_le_bytes())?;
    f.write_all(&block_align.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    f.write_all(&pcm)?;
    Ok(())
}

/// Encodes RGB frames `(F, H, W, 3)` u8 and optional WAV into an H.264/AAC MP4 via `ffmpeg`.
pub fn mux_mp4_with_ffmpeg(
    video_path: &Path,
    frames_rgb: &[u8],
    width: usize,
    height: usize,
    fps: f32,
    audio_wav: Option<&Path>,
) -> Result<()> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{width}x{height}"),
        "-r",
        &format!("{fps}"),
        "-i",
        "pipe:0",
    ]);
    if let Some(wav) = audio_wav {
        cmd.arg("-i").arg(wav);
        cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
    }
    cmd.args([
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
    ]);
    cmd.arg(video_path);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .context("spawning ffmpeg (required for MP4 muxing)")?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(frames_rgb)?;
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("ffmpeg failed ({}): {stderr}", output.status);
    }
    Ok(())
}

/// Converts decoded video tensor `(1, 3, F, H, W)` in `[-1, 1]` to packed RGB24 bytes `(F * H * W * 3)`.
pub fn video_tensor_to_rgb24(video: &Tensor) -> Result<(Vec<u8>, usize, usize, usize)> {
    let (_b, _c, f, h, w) = video.dims5()?;
    // (F, H, W, 3) in [0, 255]
    let cpu = video
        .squeeze(0)?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .permute((1, 2, 3, 0))?
        .contiguous()?;
    let vals = cpu.flatten_all()?.to_vec1::<f32>()?;
    let mut rgb = Vec::with_capacity(vals.len());
    for v in vals {
        let u = (((v + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
        rgb.push(u);
    }
    Ok((rgb, f, h, w))
}

/// Runs the full distilled 2-stage LTX-2.5 audio-video generation pipeline with sequential stage offloading.
pub fn generate_video(
    paths: &Ltx2ModelPaths,
    out_dir: &Path,
    options: &Ltx2GenerateOptions,
    device: &Device,
    progress: &dyn Ltx2Progress,
) -> Result<Ltx2RunReport> {
    std::fs::create_dir_all(out_dir)?;
    let dtype = crate::ltx2::preferred_dtype(device);
    let use_two_stage = options.two_stage && paths.spatial_upsampler.is_some();
    let (width, height, num_frames) = snap_video_dims(
        options.width,
        options.height,
        options.num_frames,
        use_two_stage,
    );
    let transformer_meta = read_safetensors_config(&paths.transformer)?;

    // Stage 1: Text encoding (load Gemma4 + connectors, encode, then drop).
    progress.stage("encode_prompt", 1);
    let (v_ctx_cpu, a_ctx_cpu) = encode_prompt_stage(
        paths,
        &transformer_meta,
        &options.prompt,
        dtype,
        options.isq,
        device,
    )?;
    progress.advance(1);
    if progress.is_cancelled() {
        anyhow::bail!("cancelled");
    }

    let v_ctx = v_ctx_cpu.to_device(device)?;
    let a_ctx = a_ctx_cpu.map(|t| t.to_device(device)).transpose()?;

    // Compute Stage 1 latent dimensions (half spatial res when two-stage).
    let s1_w = if use_two_stage { width / 2 } else { width };
    let s1_h = if use_two_stage { height / 2 } else { height };
    let vf = (num_frames - 1) / 8 + 1;
    let vh1 = s1_h / 32;
    let vw1 = s1_w / 32;

    let want_audio = options.generate_audio && paths.audio_vae.is_some() && a_ctx.is_some();
    let af = ((num_frames as f32 / options.fps)
        * (AUDIO_SAMPLE_RATE_LATENT as f32 / (AUDIO_HOP_LENGTH * AUDIO_DOWNSAMPLE_FACTOR) as f32))
        .round()
        .max(1.0) as usize;

    let v_init = randn_tensor(
        &[1, VIDEO_LATENT_CHANNELS, vf, vh1, vw1],
        options.seed,
        dtype,
        device,
    )?;
    let a_init = if want_audio {
        Some(randn_tensor(
            &[1, AUDIO_LATENT_CHANNELS, af, AUDIO_MEL_LATENT_BINS],
            options.seed.wrapping_add(1),
            dtype,
            device,
        )?)
    } else {
        None
    };

    // Stage 2: Load DiT and run Stage 1 denoising.
    let (mut v_lat, mut a_lat) = {
        let transformer =
            Ltx2Transformer::load_safetensors(&paths.transformer, dtype, options.isq, device)?;
        let (v1, a1) = denoise_stage(
            &transformer,
            &DISTILLED_SIGMAS,
            v_init,
            a_init,
            &v_ctx,
            a_ctx.as_ref(),
            options.fps,
            options.ancestral_eta,
            options.seed.wrapping_add(ANCESTRAL_STAGE1_SEED_OFFSET),
            "denoise_stage_1",
            progress,
        )?;
        // Move latents to CPU if we need to swap in the upsampler before Stage 2.
        if use_two_stage {
            let v1_cpu = v1.to_device(&Device::Cpu)?;
            let a1_cpu = a1.map(|t| t.to_device(&Device::Cpu)).transpose()?;
            drop(transformer);

            // Stage 3: Latent x2 spatial upsampling.
            progress.stage("upsample_latents", 1);
            let upsampler_path = paths.spatial_upsampler.as_ref().expect("upsampler");
            let vae_stats = ConvVideoDecoder::load_safetensors(&paths.video_vae, dtype, device)?
                .per_channel_statistics;
            let upsampler = LatentUpsampler::load_safetensors(upsampler_path, dtype, device)?;
            let v_up = upsampler.upsample_normalized(&v1_cpu.to_device(device)?, &vae_stats)?;
            drop(upsampler);
            progress.advance(1);

            // Re-noise slightly to Stage 2 starting sigma and refine.
            let s2_sigma0 = STAGE_2_DISTILLED_SIGMAS[0] as f64;
            let s2_noise = randn_tensor(v_up.dims(), options.seed.wrapping_add(2), dtype, device)?;
            let v_s2_in = ((&v_up * (1.0 - s2_sigma0))? + (&s2_noise * s2_sigma0)?)?;
            let a_s2_in = match a1_cpu {
                Some(a_c) => {
                    let a_d = a_c.to_device(device)?;
                    let an = randn_tensor(a_d.dims(), options.seed.wrapping_add(3), dtype, device)?;
                    Some(((&a_d * (1.0 - s2_sigma0))? + (&an * s2_sigma0)?)?)
                }
                None => None,
            };

            let transformer2 =
                Ltx2Transformer::load_safetensors(&paths.transformer, dtype, options.isq, device)?;
            denoise_stage(
                &transformer2,
                &STAGE_2_DISTILLED_SIGMAS,
                v_s2_in,
                a_s2_in,
                &v_ctx,
                a_ctx.as_ref(),
                options.fps,
                options.ancestral_eta,
                options.seed.wrapping_add(ANCESTRAL_STAGE2_SEED_OFFSET),
                "denoise_stage_2",
                progress,
            )?
        } else {
            (v1, a1)
        }
    };

    // Keep latents cleanly owned and release conditioning tensors before VAE decode.
    drop(v_ctx);
    drop(a_ctx);
    let _ = &mut v_lat;

    // Stage 4: Video VAE decode.
    progress.stage("decode_video", 1);
    let video_vae = ConvVideoDecoder::load_safetensors(&paths.video_vae, dtype, device)?;
    let decoded_video = video_vae.decode(&v_lat, None)?;
    drop(video_vae);
    let (rgb_bytes, out_f, out_h, out_w) = video_tensor_to_rgb24(&decoded_video)?;
    progress.advance(1);

    // Save first frame preview PNG.
    let preview_path = out_dir.join("preview.png");
    let frame0 = &rgb_bytes[..out_h * out_w * 3];
    let img = RgbImage::from_raw(out_w as u32, out_h as u32, frame0.to_vec())
        .context("building preview image")?;
    let thumb = if out_w > 512 {
        let th = (out_h * 512 / out_w).max(1) as u32;
        image::DynamicImage::ImageRgb8(img).resize(512, th, FilterType::Triangle)
    } else {
        image::DynamicImage::ImageRgb8(img)
    };
    thumb.save(&preview_path)?;

    // Stage 5: Optional Audio VAE + Vocoder decode.
    let (audio_path, sample_rate) = match (a_lat.take(), &paths.audio_vae) {
        (Some(al), Some(avae_path)) => {
            progress.stage("decode_audio", 1);
            let audio_pipe = Ltx2AudioPipeline::load_safetensors(avae_path, dtype, device)?;
            let (wav, sr) = audio_pipe.decode_waveform(&al)?;
            let wav_path = out_dir.join("audio.wav");
            write_stereo_wav(&wav_path, &wav, sr)?;
            progress.advance(1);
            (Some(wav_path), Some(sr))
        }
        _ => (None, None),
    };

    // Stage 6: Mux MP4 via ffmpeg.
    progress.stage("mux_video", 1);
    let video_path = out_dir.join("video.mp4");
    mux_mp4_with_ffmpeg(
        &video_path,
        &rgb_bytes,
        out_w,
        out_h,
        options.fps,
        audio_path.as_deref(),
    )?;
    progress.advance(1);

    let report = Ltx2RunReport {
        video_path,
        audio_path,
        preview_path,
        width: out_w,
        height: out_h,
        num_frames: out_f,
        fps: options.fps,
        seed: options.seed,
        sample_rate,
    };
    std::fs::write(
        out_dir.join("meta.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(report)
}
