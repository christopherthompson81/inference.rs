//! Video frame extraction: FFmpeg for general formats, `image` crate for GIFs.
//!
//! Both the HTTP server and the CLI use this module to decode video files
//! into frames suitable for multimodal model input.
//!
//! ## FFmpeg requirement
//!
//! For non-GIF formats (mp4, avi, mov, mkv, webm, etc.) the `ffmpeg` binary
//! must be installed and available on `$PATH`. If it is not found the module
//! falls back to GIF-only support via the `image` crate.
//!
//! Install FFmpeg:
//! - **Linux**: `apt install ffmpeg` / `dnf install ffmpeg`
//! - **macOS**: `brew install ffmpeg`
//! - **Windows**: <https://ffmpeg.org/download.html>
//!
//! See <https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/models/video-setup.md> for full details.

use anyhow::{Context, Result, bail};
use image::codecs::{gif::GifDecoder, png::PngDecoder};
use image::{AnimationDecoder, DynamicImage, ImageDecoder, Limits};
use inference_core::{AudioInput, VideoFrameSampling, VideoInput, sample_frame_indices};
use std::fs::File;
use std::io::{BufReader, Cursor};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::{fs, io::AsyncWriteExt};

use crate::media_source::{LoadedMedia, Media, MediaAttachments, SERVER_VIDEO_FRAME_LIMIT};

/// Default frames-per-second assumed when metadata is unavailable (e.g. GIF).
const DEFAULT_FPS: f64 = 24.0;

// what the models that hear a video take
const SOUND_SAMPLE_RATE: u32 = 16_000;
// Qwen3-Omni's context holds 87 minutes, Qwen2.5-Omni's 22
const MAX_SOUND_SECONDS: usize = 2 * 60 * 60;

const RGB_BYTES_PER_PIXEL: u64 = 3;
// 16-bit RGBA, for a pixel format not known to decode to plain RGB
const DEEPEST_BYTES_PER_PIXEL: u64 = 8;
const PLAIN_PIXEL_FORMATS: [&str; 10] = [
    "yuv420p", "yuvj420p", "yuv422p", "yuvj422p", "yuv444p", "yuvj444p", "nv12", "rgb24", "bgr24",
    "gbrp",
];

// every GIF frame is materialized as a full RGBA canvas before sampling
const MAX_GIF_DIMENSION: u32 = 8192;
const MAX_GIF_FRAMES: usize = 4096;
const MAX_DECODED_GIF_BYTES: u64 = 1 << 30;
// ffmpeg's option for writing only the selected frames: from 5.1, and before it (9 no longer takes the old one)
const FPS_MODE: &str = "-fps_mode";
const OLD_FPS_MODE: &str = "-vsync";
const RGBA_BYTES_PER_PIXEL: u64 = 4;

const FFMPEG_INSTALL_HELP: &str = "\
FFmpeg is required for video input (non-GIF formats). Install it:
  - Linux:   apt install ffmpeg  /  dnf install ffmpeg
  - macOS:   brew install ffmpeg
  - Windows: https://ffmpeg.org/download.html
See https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/models/video-setup.md for details.";

/// The video `source` names (an attachment, a `data:` URL, or anything the attachments' fetcher resolves), decoded
/// into sampled frames.
///
/// GIF files are decoded with the `image` crate. All other formats require
/// FFmpeg. With `sound`, the video's own is decoded too, and a video without any is an error.
pub async fn parse_video_url(
    source: &str,
    sampling: VideoFrameSampling,
    sound: bool,
    attachments: &MediaAttachments,
) -> Result<VideoInput> {
    if let Some(Media::Video(video)) = attachments.attached(source, "video")? {
        return Ok(video.clone());
    }
    let media = attachments.load(source, "video").await?;
    if is_gif_source(source, &media) {
        if sound {
            bail!("a GIF has no sound to use");
        }
        decode_gif_frames(&media.bytes, sampling)
    } else {
        let budget = sampling.decoded_bytes();
        decode_video_ffmpeg(&media.bytes, sampling, budget, sound, source).await
    }
}

fn is_gif_source(source: &str, media: &LoadedMedia) -> bool {
    let lower = source.to_lowercase();
    lower.ends_with(".gif")
        || media
            .mime_type
            .as_deref()
            .is_some_and(|mime| mime.eq_ignore_ascii_case("image/gif"))
        || media.bytes.starts_with(b"GIF89a")
        || media.bytes.starts_with(b"GIF87a")
}

/// Decode a GIF into frames using the `image` crate.
fn decode_gif_frames(bytes: &[u8], sampling: VideoFrameSampling) -> Result<VideoInput> {
    let mut decoder = GifDecoder::new(Cursor::new(bytes)).context("Failed to decode GIF")?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_GIF_DIMENSION);
    limits.max_image_height = Some(MAX_GIF_DIMENSION);
    limits.max_alloc = Some(MAX_DECODED_GIF_BYTES);
    decoder
        .set_limits(limits)
        .context("GIF exceeds decode limits")?;

    let (width, height) = decoder.dimensions();
    let frame_bytes = u64::from(width) * u64::from(height) * RGBA_BYTES_PER_PIXEL;
    let max_frames = usize::try_from(MAX_DECODED_GIF_BYTES / frame_bytes.max(1))
        .unwrap_or(usize::MAX)
        .min(MAX_GIF_FRAMES);
    let mut raw_frames = Vec::new();
    for frame in decoder.into_frames() {
        if raw_frames.len() == max_frames {
            bail!(
                "GIF exceeds the {max_frames} frame decode limit for its {width}x{height} canvas"
            );
        }
        raw_frames.push(frame?);
    }
    let total = raw_frames.len();
    if total == 0 {
        bail!("GIF contains no frames");
    }

    // Estimate FPS from average frame delay
    let total_delay_ms: u32 = raw_frames
        .iter()
        .map(|f| {
            let (num, den) = f.delay().numer_denom_ms();
            (num * 1000).checked_div(den).unwrap_or(100)
        })
        .sum();
    let fps = if total_delay_ms > 0 {
        (total as f64 * 1000.0) / total_delay_ms as f64
    } else {
        DEFAULT_FPS
    };

    let indices = sampling.frame_indices(total, fps);
    let mut wanted = indices.iter().copied().peekable();
    let frames = raw_frames
        .into_iter()
        .enumerate()
        .filter_map(|(i, frame)| {
            wanted.next_if_eq(&i)?;
            Some(DynamicImage::ImageRgba8(frame.into_buffer()))
        })
        .collect();

    Ok(VideoInput {
        frames,
        fps,
        total_num_frames: total,
        sampled_indices: indices,
        audio: None,
    })
}

/// What `ffprobe` says of a file's video; zeros for what it does not.
struct Probe {
    fps: f64,
    frames: usize,
    width: u64,
    height: u64,
    plain: bool,
}

impl Probe {
    /// The `(width, height)` that `frames` frames are scaled down to so that they decode into `budget` bytes, or nothing
    /// if they fit as they are.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    fn scaled_to(&self, frames: usize, budget: u64) -> Option<(u64, u64)> {
        let pixels = frames as u64 * self.width * self.height;
        let depth = if self.plain {
            RGB_BYTES_PER_PIXEL
        } else {
            DEEPEST_BYTES_PER_PIXEL
        };
        if pixels.saturating_mul(depth) <= budget {
            return None;
        }
        let scale = (budget as f64 / (pixels * RGB_BYTES_PER_PIXEL) as f64)
            .sqrt()
            .min(1.0);
        let side = |side: u64| ((side as f64 * scale) as u64).max(1);
        Some((side(self.width), side(self.height)))
    }
}

/// An ffmpeg expression true at `frames`.
fn select_expression(frames: &[usize]) -> String {
    let terms = frames.iter().map(|frame| format!("eq(n,{frame})"));
    terms.collect::<Vec<_>>().join("+")
}

// Writes the `count` frames `filter` selects beside `input`, as PNGs numbered from 1
async fn extract_frames(
    input: &Path,
    filter: &str,
    count: usize,
    fps_mode: &str,
) -> Result<std::process::ExitStatus> {
    tokio::process::Command::new("ffmpeg")
        .arg("-i")
        .arg(input)
        .args(["-vf", filter, fps_mode, "vfr", "-frames:v"])
        .arg(count.to_string())
        .arg(input.with_file_name("frame_%010d.png"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .status()
        .await
        .context("Failed to run ffmpeg")
}

/// Decode a video file's sampled frames with `ffprobe` and `ffmpeg`, scaled down where they would pass `budget` bytes.
async fn decode_video_ffmpeg(
    bytes: &[u8],
    sampling: VideoFrameSampling,
    budget: u64,
    sound: bool,
    source_hint: &str,
) -> Result<VideoInput> {
    let ffmpeg_ok = tokio::process::Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await
        .is_ok();
    if !ffmpeg_ok {
        bail!("Cannot decode video '{source_hint}': FFmpeg not found.\n{FFMPEG_INSTALL_HELP}");
    }

    // removed when dropped, on every way out
    let dir = tempfile::Builder::new()
        .prefix("inference_video")
        .tempdir()?;
    let input_path = dir.path().join("input.video");
    // `fs::write` would copy the whole file first
    let mut input = fs::File::create(&input_path).await?;
    input.write_all(bytes).await?;
    input.flush().await?;
    drop(input);
    let probe = probe_video(&input_path).await?;

    // Without a probed frame count, rate-based sampling cannot size itself; fall back to a fixed cap.
    let indices = match (probe.frames, sampling) {
        (0, VideoFrameSampling::Uniform(count)) => (0..count).collect(),
        (0, _) => (0..SERVER_VIDEO_FRAME_LIMIT).collect(),
        (total, _) => sampling.frame_indices(total, probe.fps),
    };
    let mut filter = format!("select='{}'", select_expression(&indices));
    if let Some((width, height)) = probe.scaled_to(indices.len(), budget) {
        tracing::warn!(
            "{} frames of {}x{} take more than {} MiB decoded: scaled down to {width}x{height}",
            indices.len(),
            probe.width,
            probe.height,
            budget >> 20
        );
        // by area, as ffmpeg turns a rotated video's sides itself
        let scale = format!("sqrt({}/(iw*ih))", width * height);
        filter += &format!(",scale=w='trunc(iw*{scale})':h='trunc(ih*{scale})',format=rgb24");
    }
    let mut status = extract_frames(&input_path, &filter, indices.len(), FPS_MODE).await?;
    if !status.success() {
        status = extract_frames(&input_path, &filter, indices.len(), OLD_FPS_MODE).await?;
    }
    if !status.success() {
        bail!(
            "FFmpeg failed to extract frames from '{source_hint}' (exit code: {:?})",
            status.code()
        );
    }

    let mut frame_paths = Vec::new();
    let mut entries = fs::read_dir(dir.path()).await?;
    while let Some(entry) = entries.next_entry().await? {
        if entry.path().extension().is_some_and(|ext| ext == "png") {
            frame_paths.push(entry.path());
        }
    }
    frame_paths.sort();
    if frame_paths.is_empty() {
        bail!("FFmpeg extracted 0 frames from '{source_hint}'. The file may be corrupt or empty.");
    }
    let frames = load_frames(&frame_paths, budget)
        .with_context(|| format!("Failed to load the frames of '{source_hint}'"))?;

    let audio = match sound {
        true => Some(
            decode_sound(&input_path)
                .await
                .with_context(|| format!("no sound to use in '{source_hint}'"))?,
        ),
        false => None,
    };
    let total_num_frames = probe.frames.max(indices.len());
    let sampled_indices = match frames.len() < indices.len() {
        true => sample_frame_indices(total_num_frames, frames.len()),
        false => indices,
    };
    Ok(VideoInput {
        frames,
        fps: probe.fps,
        total_num_frames,
        sampled_indices,
        audio,
    })
}

// the budget again, for a file whose frames are not what the probe said
fn load_frames(paths: &[PathBuf], budget: u64) -> Result<Vec<DynamicImage>> {
    let mut left = budget;
    let mut frames = Vec::with_capacity(paths.len());
    for path in paths {
        let decoder = PngDecoder::new(BufReader::new(File::open(path)?))?;
        left = left
            .checked_sub(decoder.total_bytes())
            .with_context(|| format!("they take more than {} MiB", budget >> 20))?;
        frames.push(DynamicImage::from_decoder(decoder)?);
    }
    Ok(frames)
}

async fn decode_sound(path: &Path) -> Result<AudioInput> {
    let output = tokio::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:a:0", "-ac", "1", "-ar"])
        .arg(SOUND_SAMPLE_RATE.to_string())
        .args(["-t", &(MAX_SOUND_SECONDS + 1).to_string()])
        .args(["-f", "f32le", "pipe:1"])
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .context("Failed to run ffmpeg")?;
    if !output.status.success() {
        bail!("{}", String::from_utf8_lossy(&output.stderr).trim());
    }
    let (samples, _) = output.stdout.as_chunks::<{ size_of::<f32>() }>();
    if samples.len() > MAX_SOUND_SECONDS * SOUND_SAMPLE_RATE as usize {
        bail!("it is longer than {MAX_SOUND_SECONDS} seconds");
    }
    Ok(AudioInput {
        samples: samples.iter().copied().map(f32::from_le_bytes).collect(),
        sample_rate: SOUND_SAMPLE_RATE,
        channels: 1,
    })
}

async fn probe_video(path: &Path) -> Result<Probe> {
    let output = tokio::process::Command::new("ffprobe")
        // counting frames decodes them all, by default on one thread
        .args(["-v", "error", "-threads", "0"])
        .args(["-select_streams", "v:0", "-count_frames"])
        .args([
            "-show_entries",
            "stream=r_frame_rate,width,height,pix_fmt,nb_read_frames",
        ])
        .args(["-of", "default=noprint_wrappers=1"])
        .arg(path)
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .context("Failed to run ffprobe")?;
    let output = String::from_utf8_lossy(&output.stdout);
    let field = |name: &str| {
        let mut fields = output.lines().filter_map(|line| line.split_once('='));
        fields.find_map(|(key, value)| (key == name).then(|| value.trim()))
    };
    let count = |name| field(name).and_then(|value| value.parse::<u32>().ok());
    Ok(Probe {
        fps: field("r_frame_rate")
            .and_then(parse_fps_fraction)
            .unwrap_or(DEFAULT_FPS),
        frames: count("nb_read_frames").unwrap_or(0) as usize,
        width: count("width").unwrap_or(0).into(),
        height: count("height").unwrap_or(0).into(),
        plain: field("pix_fmt").is_some_and(|format| PLAIN_PIXEL_FORMATS.contains(&format)),
    })
}

/// Parse a fractional FPS string like "30000/1001" or "30" into f64.
fn parse_fps_fraction(s: &str) -> Option<f64> {
    if let Some((num, den)) = s.split_once('/') {
        let n: f64 = num.parse().ok()?;
        let d: f64 = den.parse().ok()?;
        if d > 0.0 { Some(n / d) } else { None }
    } else {
        s.parse().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIF_HEADER: &[u8] = b"GIF89a";
    const GIF_SCREEN_TAIL: &[u8] = &[0x80, 0, 0, 0, 0, 0, 0xff, 0xff, 0xff];
    const GIF_1X1_FRAME: &[u8] = &[0x2c, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0x02, 0x02, 0x44, 0x01, 0];
    const GIF_TRAILER: u8 = 0x3b;

    fn gif(width: u16, height: u16, frames: usize) -> Vec<u8> {
        let mut bytes = GIF_HEADER.to_vec();
        bytes.extend(width.to_le_bytes());
        bytes.extend(height.to_le_bytes());
        bytes.extend(GIF_SCREEN_TAIL);
        for _ in 0..frames {
            bytes.extend(GIF_1X1_FRAME);
        }
        bytes.push(GIF_TRAILER);
        bytes
    }

    #[test]
    fn gif_decodes_within_limits() {
        let video = decode_gif_frames(&gif(1, 1, 3), VideoFrameSampling::default()).unwrap();
        assert_eq!(video.total_num_frames, 3);
    }

    #[test]
    fn gif_rejects_oversized_canvas() {
        assert!(
            decode_gif_frames(&gif(u16::MAX, u16::MAX, 1), VideoFrameSampling::default()).is_err()
        );
    }

    #[test]
    fn gif_rejects_too_many_frames() {
        assert!(
            decode_gif_frames(
                &gif(1, 1, MAX_GIF_FRAMES + 1),
                VideoFrameSampling::default()
            )
            .is_err()
        );
    }

    #[test]
    fn a_video_past_the_budget_is_scaled_to_it() {
        let probe = |width, height, plain| Probe {
            fps: 30.0,
            frames: 0,
            width,
            height,
            plain,
        };
        let budget = VideoFrameSampling::default().decoded_bytes();
        let full_hd = probe(1920, 1080, true);
        assert_eq!(full_hd.scaled_to(345, budget), None);
        for frames in [346, 640, 4096] {
            let (width, height) = full_hd.scaled_to(frames, budget).unwrap();
            let bytes = |width, height| frames as u64 * width * height * RGB_BYTES_PER_PIXEL;
            assert!(bytes(width, height) <= budget);
            assert!(bytes(width + 2, height + 2) > budget);
            assert!((width * 9).abs_diff(height * 16) <= 16);
        }
        // deeper pixels may only need to become plain ones
        assert_eq!(
            probe(1920, 1080, false).scaled_to(345, budget),
            Some((1920, 1080))
        );
        assert_eq!(probe(0, 0, true).scaled_to(640, budget), None);
    }

    #[test]
    fn the_longest_selection_fits_an_argument() {
        const LINUX_ARGUMENT_BYTES: usize = 128 << 10;
        let frames = (0..4096).map(|i| 1_000_000_000 + i).collect::<Vec<_>>();
        assert!(select_expression(&frames).len() < LINUX_ARGUMENT_BYTES);
    }

    // three seconds at ten frames a second, each frame its own gray, or nothing without ffmpeg
    fn clip(options: &[&str]) -> Option<Vec<u8>> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("clip.mkv");
        let status = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-t", "3", "-i"])
            .arg("color=black:size=320x240:rate=10,geq=lum='16+7*N':cb=128:cr=128")
            .args(["-c:v", "ffv1"])
            .args(options)
            .arg(&path)
            .status()
            .ok()?;
        assert!(status.success());
        Some(std::fs::read(path).unwrap())
    }

    #[tokio::test]
    async fn a_clip_past_the_budget_decodes_small_and_whole() {
        let Some(bytes) = clip(&["-pix_fmt", "yuv420p"]) else {
            eprintln!("skipped: no ffmpeg");
            return;
        };
        let sampling = VideoFrameSampling::Uniform(20);
        let decode = async |budget| {
            decode_video_ffmpeg(&bytes, sampling, budget, false, "clip")
                .await
                .unwrap()
        };
        let whole = decode(20 * 320 * 240 * 3).await;
        assert_eq!(
            (whole.frames[0].width(), whole.frames[0].height()),
            (320, 240)
        );
        let small = decode(20 * 160 * 120 * 3).await;
        assert_eq!(
            (small.frames[0].width(), small.frames[0].height()),
            (160, 120)
        );
        assert_eq!(small.sampled_indices, sampling.frame_indices(30, 10.0));
        for video in [&whole, &small] {
            let shades = video.frames.iter().map(|frame| frame.to_luma8()[(9, 9)][0]);
            let shades = shades.collect::<Vec<_>>();
            assert_eq!(shades.len(), 20);
            for (shade, &index) in shades.iter().zip(&video.sampled_indices) {
                let wanted = index as f64 * 7.0 * 255.0 / 219.0;
                assert!((f64::from(*shade) - wanted).abs() < 3.0, "{index}: {shade}");
            }
        }
        // sixteen bits a channel fit as eight
        let deep = clip(&["-pix_fmt", "yuv420p10le"]).unwrap();
        let deep = decode_video_ffmpeg(&deep, sampling, 20 * 320 * 240 * 3, false, "deep");
        assert_eq!(deep.await.unwrap().frames[0].width(), 320);
        let none = decode_video_ffmpeg(b"not a video", sampling, 1, false, "text").await;
        assert!(none.is_err());
    }

    #[test]
    fn frames_the_probe_did_not_announce_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("frame.png");
        DynamicImage::new_rgb8(8, 8).save(&path).unwrap();
        let paths = [path.clone(), path];
        assert_eq!(load_frames(&paths, 2 * 8 * 8 * 3).unwrap().len(), 2);
        assert!(load_frames(&paths, 2 * 8 * 8 * 3 - 1).is_err());
    }

    #[test]
    fn test_parse_fps_fraction() {
        assert!((parse_fps_fraction("30000/1001").unwrap() - 29.97).abs() < 0.01);
        assert!((parse_fps_fraction("30").unwrap() - 30.0).abs() < 0.01);
        assert!((parse_fps_fraction("24/1").unwrap() - 24.0).abs() < 0.01);
        assert!(parse_fps_fraction("").is_none());
        assert!(parse_fps_fraction("abc").is_none());
    }

    #[tokio::test]
    async fn a_video_path_needs_a_fetcher() {
        let none = MediaAttachments::default();
        assert!(
            parse_video_url(
                "resources/rust-logo-32x32.png",
                VideoFrameSampling::default(),
                false,
                &none
            )
            .await
            .is_err()
        );
    }
}
