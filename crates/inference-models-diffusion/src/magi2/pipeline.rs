//! End-to-end MAGI-2 shifted-Euler audio-video generation pipeline.
//!
//! Supports both `Magi2ExecutionMode::Streaming` (layer/expert streaming from mmap
//! shards, allowing the 482B W3A8 model to run without fitting in VRAM) and
//! `Magi2ExecutionMode::Resident` (full in-memory weights for small models or
//! high-VRAM hosts).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use anyhow::{Context, Result};
use image::{RgbImage, imageops::FilterType};
use inference_tensor::{DType, Device, Tensor};
use serde::Serialize;

use crate::ltx2::preferred_dtype;
use crate::magi2::ear_vae::{AudioVae, EarVaeConfig};
use crate::magi2::rope::{Magi2References, Magi2Sequence};
use crate::magi2::streaming::Magi2ShardStore;
use crate::magi2::text_encoder::{Magi2TextConditioner, PrecomputedTextConditioner};
use crate::magi2::transformer::{Magi2ExecutionMode, Magi2Transformer};
use crate::magi2::turbo_vaed::TurboVaed;
use crate::magi2::{
    Magi2Config, Magi2DataProxyConfig, Magi2SamplingConfig, latent_lengths, preset_dimensions,
    sample_noise, tail_frames,
};

/// Paths to MAGI-2 model components.
#[derive(Clone, Debug)]
pub struct Magi2ModelPaths {
    /// Directory containing MAGI-2 DiT `config.json` and `model.safetensors.index.json` + shards.
    pub transformer_dir: PathBuf,
    /// Directory containing `sand-ai/MAGI-2-TurboVAED` (`config.json` + `model.safetensors`).
    pub turbo_vae_dir: Option<PathBuf>,
    /// Path to εar-VAE `.safetensors` weights.
    pub audio_vae_weights: Option<PathBuf>,
    /// Path to `audio_latent_stats.safetensors` (`mean` / `std`).
    pub audio_latent_stats: Option<PathBuf>,
    /// Optional precomputed Qwen3.5-27B prompt embeddings `.safetensors` (`[L, 5120]`).
    pub text_embeds: Option<PathBuf>,
}

/// Generation options for MAGI-2.
#[derive(Clone, Debug)]
pub struct Magi2GenerateOptions {
    pub prompt: String,
    pub resolution: String,
    pub aspect_ratio: String,
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub seconds: f64,
    pub fps: f64,
    pub steps: usize,
    pub video_shift: f32,
    pub audio_shift: f32,
    pub seed: u64,
    /// Stream weights per layer/expert from mmap shards instead of holding the full model in VRAM.
    pub streaming: bool,
    pub generate_audio: bool,
}

impl Default for Magi2GenerateOptions {
    fn default() -> Self {
        let sampling = Magi2SamplingConfig::default();
        Self {
            prompt: String::new(),
            resolution: "720p".to_string(),
            aspect_ratio: "16:9".to_string(),
            width: None,
            height: None,
            seconds: 5.0,
            fps: 25.0,
            steps: sampling.num_inference_steps,
            video_shift: sampling.video_shift,
            audio_shift: sampling.audio_shift,
            seed: 42,
            streaming: true,
            generate_audio: true,
        }
    }
}

/// Progress and cancellation hook for MAGI-2 generation.
pub trait Magi2Progress: Sync {
    fn stage(&self, name: &str, total: usize);
    fn advance(&self, done: usize);
    fn is_cancelled(&self) -> bool {
        false
    }
}

/// No-op progress reporter.
pub struct NoMagi2Progress;
impl Magi2Progress for NoMagi2Progress {
    fn stage(&self, _name: &str, _total: usize) {}
    fn advance(&self, _done: usize) {}
}

/// Summary written to `meta.json` and returned by `generate_video`.
#[derive(Clone, Debug, Serialize)]
pub struct Magi2RunReport {
    pub video_path: Option<PathBuf>,
    pub audio_path: Option<PathBuf>,
    pub preview_path: Option<PathBuf>,
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    pub fps: f64,
    pub seed: u64,
    pub streaming: bool,
    pub sample_rate: Option<u32>,
}

/// Shifted flow-matching timestep transform: `shift * t / (1 + (shift - 1) * t)`.
pub fn shift_timestep(t: f32, shift: f32) -> f32 {
    shift * t / (1.0 + (shift - 1.0) * t)
}

/// Builds a shifted schedule of length `steps + 1` from `1.0` down to `0.0`.
pub fn shifted_schedule(steps: usize, shift: f32) -> Vec<f32> {
    (0..=steps)
        .map(|i| {
            let t = 1.0 - (i as f32) / (steps as f32);
            shift_timestep(t, shift)
        })
        .collect()
}

/// Shifted Euler flow-matching denoising loop (no CFG), matching `pipeline.py:denoise`.
///
/// - `video`: `[C, T, H, W]` initial standard normal noise
/// - `audio`: `[A, C_a]` initial standard normal noise
/// - `first_frame`: optional `[C, 1, H, W]` clean I2V conditioning held at `t = 0`
#[allow(clippy::too_many_arguments)]
pub fn denoise(
    model: &Magi2Transformer,
    seq: &Magi2Sequence,
    mut video: Tensor,
    mut audio: Tensor,
    first_frame: Option<&Tensor>,
    steps: usize,
    video_shift: f32,
    audio_shift: f32,
    progress: &dyn Magi2Progress,
) -> inference_tensor::Result<(Tensor, Tensor)> {
    let video_ts = shifted_schedule(steps, video_shift);
    let audio_ts = shifted_schedule(steps, audio_shift);
    let t_frames = video.dim(1)?;

    let hold = |x: Tensor| -> inference_tensor::Result<Tensor> {
        if let Some(ff) = first_frame {
            let ff_cast = ff.to_dtype(x.dtype())?;
            let rest = x.narrow(1, 1, t_frames - 1)?;
            Tensor::cat(&[&ff_cast, &rest], 1)
        } else {
            Ok(x)
        }
    };

    progress.stage("denoise", steps);
    for i in 0..steps {
        if progress.is_cancelled() {
            inference_tensor::bail!("MAGI-2 generation cancelled");
        }
        video = hold(video)?;
        let mut vt_vec = vec![video_ts[i]; t_frames];
        if first_frame.is_some() {
            vt_vec[0] = 0.0;
        }
        let (v_video, v_audio) = seq.forward(model, &video, &vt_vec, &audio, audio_ts[i])?;

        let dt_v = (video_ts[i] - video_ts[i + 1]) as f64;
        let dt_a = (audio_ts[i] - audio_ts[i + 1]) as f64;
        video = hold((video - (v_video * dt_v)?)?)?;
        audio = (audio - (v_audio * dt_a)?)?;
        progress.advance(i + 1);
    }
    Ok((video, audio))
}

/// Converts decoded video `[3, T, H, W]` in `[-1, 1]` to interleaved RGB24 bytes `(bytes, T + tail, H, W)`.
pub fn video_tensor_to_rgb24(
    video: &Tensor,
    tail: usize,
) -> Result<(Vec<u8>, usize, usize, usize)> {
    let (c, t, h, w) = video.dims4()?;
    anyhow::ensure!(c == 3, "expected 3 RGB channels, got {c}");
    let v = video
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .permute((1, 2, 3, 0))?
        .contiguous()?;
    let data = v.flatten_all()?.to_vec1::<f32>()?;
    let frame_len = h * w * 3;
    let mut out = Vec::with_capacity((t + tail) * frame_len);
    for &x in &data {
        let px = ((x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
        out.push(px);
    }
    if tail > 0 && t > 0 {
        let last_start = (t - 1) * frame_len;
        let last_frame = out[last_start..last_start + frame_len].to_vec();
        for _ in 0..tail {
            out.extend_from_slice(&last_frame);
        }
    }
    Ok((out, t + tail, h, w))
}

/// Writes `[2, S]` float32 stereo waveform in `[-1, 1]` to a 16-bit PCM WAV file.
pub fn write_stereo_wav(path: &Path, waveform: &Tensor, sample_rate: u32) -> Result<()> {
    let (ch, num_samples) = waveform.dims2()?;
    anyhow::ensure!(
        ch == 2,
        "expected stereo [2, S] waveform, got [{ch}, {num_samples}]"
    );
    let interleaved = waveform
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .transpose(0, 1)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let data_bytes = (interleaved.len() * 2) as u32;
    let mut f = std::fs::File::create(path)?;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_bytes).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?; // PCM chunk size
    f.write_all(&1u16.to_le_bytes())?; // PCM format
    f.write_all(&2u16.to_le_bytes())?; // 2 channels
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&(sample_rate * 4).to_le_bytes())?; // byte rate
    f.write_all(&4u16.to_le_bytes())?; // block align
    f.write_all(&16u16.to_le_bytes())?; // bits per sample
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    for s in interleaved {
        let pcm = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        f.write_all(&pcm.to_le_bytes())?;
    }
    Ok(())
}

/// Muxes raw RGB24 frames and an optional stereo WAV into an H.264/AAC MP4 via `ffmpeg`.
pub fn mux_mp4_with_ffmpeg(
    out_path: &Path,
    rgb24: &[u8],
    width: usize,
    height: usize,
    fps: f64,
    audio_wav: Option<&Path>,
) -> Result<()> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-loglevel", "error"]).args([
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
    }
    cmd.args([
        "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-bf", "0",
    ]);
    if audio_wav.is_some() {
        cmd.args(["-c:a", "aac", "-shortest"]);
    }
    cmd.arg(out_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .context("spawning ffmpeg for MAGI-2 MP4 muxing")?;
    {
        let stdin = child.stdin.as_mut().context("opening ffmpeg stdin")?;
        stdin.write_all(rgb24)?;
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        anyhow::bail!(
            "ffmpeg exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    Ok(())
}

/// Runs end-to-end MAGI-2 generation on `device`.
pub fn generate_video(
    paths: &Magi2ModelPaths,
    out_dir: &Path,
    options: &Magi2GenerateOptions,
    device: &Device,
    progress: &dyn Magi2Progress,
) -> Result<Magi2RunReport> {
    std::fs::create_dir_all(out_dir)?;
    let dtype = preferred_dtype(device);
    let sampling = Magi2SamplingConfig::default();

    let (width, height) = match (options.width, options.height) {
        (Some(w), Some(h)) => (w, h),
        _ => preset_dimensions(&options.resolution, &options.aspect_ratio).ok_or_else(|| {
            anyhow::anyhow!(
                "unsupported MAGI-2 resolution/aspect ratio: {}/{}",
                options.resolution,
                options.aspect_ratio
            )
        })?,
    };
    let (t_lat, a_lat) = latent_lengths(options.seconds, options.fps, sampling.vae_stride.0)?;

    // 1. Load MAGI-2 config + text features.
    let cfg_path = paths.transformer_dir.join("config.json");
    let config: Magi2Config = if cfg_path.is_file() {
        serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?
    } else {
        Magi2Config::default()
    };

    let text_embeds = if let Some(te_path) = &paths.text_embeds {
        let cond = PrecomputedTextConditioner::new(te_path, config.text_in_channels);
        cond.encode(&options.prompt, &[], dtype, device)?
    } else {
        anyhow::bail!(
            "MAGI-2 requires --text-embeds <path.safetensors> (precomputed Qwen3.5-27B hidden_states[-3])"
        );
    };

    // 2. Load MAGI-2 DiT (Streaming mode keeps VRAM tiny; Resident mode keeps all weights in RAM/VRAM).
    progress.stage("load_transformer", 1);
    let mode = if options.streaming {
        Magi2ExecutionMode::Streaming
    } else {
        Magi2ExecutionMode::Resident
    };
    let store = Arc::new(Magi2ShardStore::open(&paths.transformer_dir)?);
    let model = Magi2Transformer::load(config.clone(), store, mode, device, dtype)?;
    progress.advance(1);

    // 3. Build sequence & run shifted Euler denoising.
    let grid = (
        t_lat,
        height / sampling.vae_stride.1,
        width / sampling.vae_stride.2,
    );
    let seq = Magi2Sequence::new(
        Magi2DataProxyConfig::default(),
        grid,
        options.fps,
        sampling.vae_stride.0,
        a_lat,
        text_embeds,
        &Magi2References::default(),
        device,
    )?;

    let v_noise = sample_noise(
        &[config.video_in_channels, grid.0, grid.1, grid.2],
        options.seed,
        "base_video",
        device,
    )?;
    let a_noise = sample_noise(
        &[a_lat, config.audio_in_channels],
        options.seed,
        "base_audio",
        device,
    )?;

    let (video_lat, audio_lat) = denoise(
        &model,
        &seq,
        v_noise,
        a_noise,
        None,
        options.steps,
        options.video_shift,
        options.audio_shift,
        progress,
    )?;
    drop(seq);
    drop(model);

    // 4. Decode audio (optional).
    let (audio_path, sample_rate) = if options.generate_audio {
        if let Some(avae_path) = &paths.audio_vae_weights {
            progress.stage("decode_audio", 1);
            let avae = AudioVae::load_safetensors(
                &EarVaeConfig::default(),
                avae_path,
                paths.audio_latent_stats.as_deref(),
                DType::F32,
                device,
            )?;
            let wav = avae.decode(&audio_lat)?;
            let sr = avae.sample_rate();
            let wav_path = out_dir.join("audio.wav");
            write_stereo_wav(&wav_path, &wav, sr)?;
            progress.advance(1);
            (Some(wav_path), Some(sr))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    // 5. Decode video (optional if TurboVAED weights are supplied).
    let (video_path, preview_path, out_w, out_h, out_f) =
        if let Some(vae_dir) = &paths.turbo_vae_dir {
            progress.stage("decode_video", 1);
            let turbo_vae = TurboVaed::load_dir(vae_dir, dtype, device)?;
            let decoded = turbo_vae.decode(&video_lat.unsqueeze(0)?)?.squeeze(0)?;
            drop(turbo_vae);
            let (rgb_bytes, num_f, dec_h, dec_w) =
                video_tensor_to_rgb24(&decoded, tail_frames(options.fps))?;
            progress.advance(1);

            let preview_path = out_dir.join("preview.png");
            let frame0 = &rgb_bytes[..dec_h * dec_w * 3];
            let img = RgbImage::from_raw(dec_w as u32, dec_h as u32, frame0.to_vec())
                .context("building MAGI-2 preview image")?;
            let thumb = if dec_w > 512 {
                let th = (dec_h * 512 / dec_w).max(1) as u32;
                image::DynamicImage::ImageRgb8(img).resize(512, th, FilterType::Triangle)
            } else {
                image::DynamicImage::ImageRgb8(img)
            };
            thumb.save(&preview_path)?;

            progress.stage("mux_video", 1);
            let video_path = out_dir.join("video.mp4");
            mux_mp4_with_ffmpeg(
                &video_path,
                &rgb_bytes,
                dec_w,
                dec_h,
                options.fps,
                audio_path.as_deref(),
            )?;
            progress.advance(1);
            (Some(video_path), Some(preview_path), dec_w, dec_h, num_f)
        } else {
            (None, None, width, height, t_lat)
        };

    let report = Magi2RunReport {
        video_path,
        audio_path,
        preview_path,
        width: out_w,
        height: out_h,
        num_frames: out_f,
        fps: options.fps,
        seed: options.seed,
        streaming: options.streaming,
        sample_rate,
    };
    std::fs::write(
        out_dir.join("meta.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(report)
}
