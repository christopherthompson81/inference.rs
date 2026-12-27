use image::DynamicImage;
use inference_audio::AudioInput;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

// more pixels than any processor that limits a whole video keeps of one
const MAX_DECODED_VIDEO_BYTES: u64 = 2 << 30;

// a video whose rate is not known
const DEFAULT_FPS: f64 = 24.0;

/// Frame count cap applied when a model does not declare its own sampling policy.
pub const DEFAULT_VIDEO_FRAME_LIMIT: usize = 32;

/// How a model wants video frames sampled at decode time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VideoFrameSampling {
    /// Uniformly sample up to this many frames across the whole video.
    Uniform(usize),
    /// Sample at a target rate, clamped to a frame-count range (HF `BaseVideoProcessor.sample_frames`).
    Fps {
        fps: f64,
        min_frames: usize,
        max_frames: usize,
    },
    /// As many as `Fps` gives, evenly from the first frame to the last, rounded (HF `Qwen3VLVideoProcessor`).
    FpsEnds {
        fps: f64,
        min_frames: usize,
        max_frames: usize,
    },
    /// The first frame at or after each period of a target rate (HF `Glm4vVideoProcessor`); a video past `max_seconds`
    /// gives as many frames as one that long, spread over all of it.
    Periods { fps: f64, max_seconds: f64 },
    /// As `Periods`, at a rate the video's length chooses (HF `Glm46VVideoProcessor`): the first of the ascending
    /// `(seconds, fps)` it fits in, the last one's seconds bounding its length.
    ByLength {
        rates: &'static [(f64, f64)],
        max_frames: usize,
    },
    /// The frame each second begins with; of a video with more seconds than `max_frames`, that many of the frames at
    /// its tenths of a second, spread evenly (HF `MiniCPMV4_6VideoProcessor`).
    Seconds { max_frames: usize },
    /// Evenly from the first frame to the last, as many as a target rate gives (MoonViT's processors), decoded into at
    /// most `bytes`.
    Ends {
        fps: f64,
        max_frames: usize,
        bytes: u64,
    },
    /// Evenly from the first frame to the last, rounded to even: as many as the first of the ascending
    /// `(seconds, frames)` that the video is shorter than gives, or `max_frames` (Mage-VL's processor).
    Counted {
        counts: &'static [(f64, usize)],
        max_frames: usize,
    },
    /// Evenly from the first frame to the last, rounded down, a multiple of `step` of them (HF
    /// `MuseGlimmerVideoProcessor`).
    Stepped {
        fps: f64,
        step: usize,
        max_frames: usize,
    },
}

impl Default for VideoFrameSampling {
    fn default() -> Self {
        Self::Uniform(DEFAULT_VIDEO_FRAME_LIMIT)
    }
}

// numpy's `linspace(start, stop, count)`
#[allow(clippy::cast_precision_loss)]
fn linspace(start: f64, stop: f64, count: usize) -> impl Iterator<Item = f64> {
    let step = (stop - start) / count.saturating_sub(1).max(1) as f64;
    (0..count).map(move |i| match i + 1 == count && count > 1 {
        true => stop,
        false => i as f64 * step + start,
    })
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
impl VideoFrameSampling {
    /// The most bytes a video's decoded frames may hold; a video past it is scaled down to fit.
    pub fn decoded_bytes(&self) -> u64 {
        match *self {
            Self::Ends { bytes, .. } => bytes,
            _ => MAX_DECODED_VIDEO_BYTES,
        }
    }

    /// The ascending frames to take from a video with the given native frame count and rate.
    pub fn frame_indices(&self, total_frames: usize, native_fps: f64) -> Vec<usize> {
        let Some(last) = total_frames.checked_sub(1) else {
            return Vec::new();
        };
        let native_fps = if native_fps > 0.0 {
            native_fps
        } else {
            DEFAULT_FPS
        };
        let seconds = total_frames as f64 / native_fps;
        let mut indices = match *self {
            Self::Uniform(count) => sample_frame_indices(total_frames, count),
            Self::Fps {
                fps,
                min_frames,
                max_frames,
            } => {
                let count = (seconds * fps) as usize;
                sample_frame_indices(total_frames, count.max(min_frames).min(max_frames))
            }
            Self::FpsEnds {
                fps,
                min_frames,
                max_frames,
            } => {
                let count = (total_frames as f64 / native_fps * fps) as usize;
                let count = count.max(min_frames).min(max_frames).min(total_frames);
                linspace(0.0, last as f64, count)
                    .map(|i| i.round_ties_even() as usize)
                    .collect()
            }
            Self::Periods { fps, max_seconds } if seconds <= max_seconds => {
                let count = ((seconds * fps) as usize).max(1);
                let frame = |i| (i as f64 * native_fps / fps).ceil() as usize;
                (0..count).map(|i| frame(i).min(last)).collect()
            }
            Self::Periods { fps, max_seconds } => {
                let count = (max_seconds * fps) as usize;
                match count >= total_frames {
                    true => (0..total_frames).collect(),
                    false => linspace(0.0, seconds, count)
                        .map(|t| ((t * native_fps).ceil() as usize).min(last))
                        .collect(),
                }
            }
            Self::ByLength { rates, max_frames } => {
                let (longest, slowest) = rates.last().copied().unwrap_or((seconds, native_fps));
                let read = seconds.min(longest);
                let rate = rates.iter().find(|(limit, _)| read <= *limit);
                let fps = rate.map_or(slowest, |(_, fps)| *fps);
                let count = ((read * fps) as usize).clamp(1, max_frames);
                let spread = |from: usize, to: usize| {
                    linspace(from as f64, to as f64, count)
                        .map(|i| i as usize)
                        .collect()
                };
                let mut stepped = Vec::new();
                if total_frames >= count {
                    let (mut second, end) = (0.0, seconds.trunc());
                    for frame in 0..total_frames {
                        if frame as f64 * (1.0 / native_fps) >= second {
                            second += 1.0 / fps;
                            stepped.push(frame);
                            if second >= end {
                                break;
                            }
                        }
                    }
                }
                match (stepped.first(), stepped.last()) {
                    (Some(&from), Some(&to)) if stepped.len() < count => spread(from, to),
                    (Some(_), _) if stepped.len() == count => stepped,
                    _ => spread(0, last),
                }
            }
            Self::Seconds { max_frames } if seconds <= max_frames as f64 => {
                let frame = |second| (second as f64 * native_fps) as usize;
                (0..seconds.ceil() as usize)
                    .map(|second| frame(second).min(last))
                    .collect()
            }
            Self::Seconds { max_frames } => {
                let tenths = (seconds / 0.1) as usize;
                let frame = |tenth: usize| (tenth as f64 / 10.0 * native_fps) as usize;
                linspace(0.0, tenths.saturating_sub(1) as f64, max_frames)
                    .map(|tenth| frame(tenth as usize).min(last))
                    .collect()
            }
            Self::Ends {
                fps, max_frames, ..
            } => {
                let count = total_frames as f64 * fps.min(native_fps) / native_fps;
                let count = (count.round_ties_even() as usize).clamp(1, max_frames);
                linspace(0.0, last as f64, count)
                    .map(|i| i.round_ties_even() as usize)
                    .collect()
            }
            Self::Counted { counts, max_frames } => {
                let shorter = counts.iter().find(|(limit, _)| seconds < *limit);
                let count = shorter.map_or(max_frames, |(_, count)| *count);
                spaced_f32(total_frames, count.min(total_frames))
                    .map(|i| i.round_ties_even() as usize)
                    .collect()
            }
            Self::Stepped {
                fps,
                step,
                max_frames,
            } => {
                let count = ((total_frames as f64 * fps / native_fps) as usize).min(max_frames);
                let count = (count / step * step).max(step).min(total_frames);
                evenly_spaced_frames(total_frames, count)
            }
        };
        indices.dedup();
        indices
    }
}

/// Decoded video input: a sequence of frames with metadata for timestamp generation.
///
/// Create from pre-decoded frames with [`VideoInput::from_frames`], or use the
/// server-core `parse_video_url` helper to decode from a video file (requires FFmpeg
/// for non-GIF formats).
#[derive(Clone, PartialEq)]
pub struct VideoInput {
    /// Decoded video frames (RGB images).
    pub frames: Vec<DynamicImage>,
    /// Frames per second of the *original* video. Used to compute per-frame
    /// timestamps for the prompt (e.g. `"00:05"`). Defaults to 24.0.
    pub fps: f64,
    /// Total number of frames in the original video before sampling.
    pub total_num_frames: usize,
    /// Indices of the frames that were sampled from the original video.
    /// Length must equal `frames.len()`.
    pub sampled_indices: Vec<usize>,
    /// The video's own sound, for a model that hears it along with the frames.
    pub audio: Option<AudioInput>,
}

impl std::fmt::Debug for VideoInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoInput")
            .field("num_frames", &self.frames.len())
            .field("fps", &self.fps)
            .field("total_num_frames", &self.total_num_frames)
            .finish()
    }
}

impl VideoInput {
    /// Create a `VideoInput` from pre-decoded frames.
    ///
    /// `fps` is the original video frame rate (used for timestamp generation).
    /// If the frames were not sampled (i.e. all frames are provided), pass `None`
    /// for `sampled_indices` and they will default to `0..frames.len()`.
    pub fn from_frames(
        frames: Vec<DynamicImage>,
        fps: f64,
        sampled_indices: Option<Vec<usize>>,
    ) -> Self {
        let n = frames.len();
        let sampled_indices = sampled_indices.unwrap_or_else(|| (0..n).collect());
        Self {
            frames,
            fps,
            total_num_frames: *sampled_indices.last().unwrap_or(&0) + 1,
            sampled_indices,
            audio: None,
        }
    }

    /// Compute per-frame timestamps in seconds.
    #[allow(clippy::cast_precision_loss)]
    pub fn timestamps_secs(&self) -> Vec<f64> {
        self.sampled_indices
            .iter()
            .map(|&idx| idx as f64 / self.fps)
            .collect()
    }

    /// Format timestamps as `"mm:ss"` strings.
    #[allow(clippy::cast_possible_truncation)]
    pub fn timestamp_strings(&self) -> Vec<String> {
        self.timestamps_secs()
            .iter()
            .map(|&secs| {
                let minutes = (secs / 60.0) as u32;
                let seconds = (secs % 60.0) as u32;
                format!("{minutes:02}:{seconds:02}")
            })
            .collect()
    }

    /// Compute a content hash for each frame (for prefix caching).
    pub fn frame_hashes(&self) -> Vec<u64> {
        self.frames
            .iter()
            .map(|img| {
                let mut hasher = DefaultHasher::new();
                img.as_bytes().hash(&mut hasher);
                hasher.finish()
            })
            .collect()
    }
}

/// Sample `num_frames` frame indices uniformly from a video with `total_frames` frames.
///
/// Matches the HF reference: `torch.arange(0, total, total / num_frames).int()`
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn sample_frame_indices(total_frames: usize, num_frames: usize) -> Vec<usize> {
    if num_frames == 0 || total_frames == 0 {
        return Vec::new();
    }
    let n = num_frames.min(total_frames);
    (0..n)
        .map(|i| ((i as f64) * (total_frames as f64) / (n as f64)) as usize)
        .collect()
}

/// `torch.linspace(0, total_frames - 1, count)` in its single precision.
#[allow(clippy::cast_precision_loss)]
fn spaced_f32(total_frames: usize, count: usize) -> impl Iterator<Item = f32> {
    let last = total_frames.saturating_sub(1) as f32;
    let step = last / count.saturating_sub(1).max(1) as f32;
    (0..count).map(move |i| match i < count / 2 || count == 1 {
        true => step * i as f32,
        false => last - step * (count - 1 - i) as f32,
    })
}

/// `torch.linspace(0, total_frames - 1, count).long()`, rounded as its single precision is.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn evenly_spaced_frames(total_frames: usize, count: usize) -> Vec<usize> {
    spaced_f32(total_frames, count)
        .map(|i| i as usize)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stepped_sampling_keeps_both_ends() {
        let stepped = VideoFrameSampling::Stepped {
            fps: 2.0,
            step: 2,
            max_frames: 600,
        };
        assert_eq!(stepped.frame_indices(61, 24.0), [0, 20, 40, 60]);
        assert_eq!(stepped.frame_indices(30, 24.0), [0, 29]);
        assert_eq!(stepped.frame_indices(1, 24.0), [0]);
        assert_eq!(stepped.frame_indices(36_000, 30.0).len(), 600);
        assert_eq!(evenly_spaced_frames(6, 6), [0, 1, 2, 3, 4, 5]);
    }

    // the number of frames and their sum, from Mage-VL's published processor
    #[test]
    fn counted_sampling_goes_by_length_and_rounds_in_single_precision() {
        let counted = VideoFrameSampling::Counted {
            counts: &[(10.0, 8), (30.0, 16)],
            max_frames: 32,
        };
        assert_eq!(counted.frame_indices(12, 2.0), [0, 2, 3, 5, 6, 8, 9, 11]);
        for (frames, fps, len, sum) in [
            (5, 2.0, 5, 10),
            (239, 24.0, 8, 952),
            (240, 24.0, 16, 1912),
            (719, 24.0, 16, 5744),
            (720, 24.0, 32, 11_504),
            (899, 29.97, 16, 7184),
            (900, 29.97, 32, 14_384),
            (100_003, 30.0, 32, 1_600_032),
        ] {
            let sampled = counted.frame_indices(frames, fps);
            assert_eq!((sampled.len(), sampled.iter().sum()), (len, sum));
        }
    }

    #[test]
    fn frames_of_a_rate_keep_both_ends() {
        let ends = VideoFrameSampling::FpsEnds {
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
        };
        assert_eq!(
            ends.frame_indices(100, 24.0),
            [0, 14, 28, 42, 57, 71, 85, 99]
        );
        assert_eq!(ends.frame_indices(10, 24.0), [0, 3, 6, 9]);
        assert_eq!(ends.frame_indices(3, 24.0), [0, 1, 2]);
        assert_eq!(ends.frame_indices(36_000, 30.0).len(), 768);
    }

    #[test]
    fn a_frame_for_each_second_matches_hf_minicpm_v() {
        let seconds = VideoFrameSampling::Seconds { max_frames: 128 };
        assert_eq!(seconds.frame_indices(10, 24.0), [0]);
        assert_eq!(seconds.frame_indices(61, 24.0), [0, 24, 48]);
        assert_eq!(seconds.frame_indices(100, 29.97), [0, 29, 59, 89]);
        // the frames, their number and their sum
        for (frames, fps, sum) in [
            (3840, 30.0, 243_840),
            (9000, 30.0, 575_616),
            (5000, 29.97, 319_491),
        ] {
            let sampled = seconds.frame_indices(frames, fps);
            assert_eq!((sampled.len(), sampled.iter().sum()), (128, sum));
        }
    }

    #[test]
    fn fps_sampling_matches_hf_sample_frames() {
        let fps = VideoFrameSampling::Fps {
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
        };
        assert_eq!(fps.frame_indices(240, 24.0).len(), 20);
        assert_eq!(fps.frame_indices(16, 8.0).len(), 4);
        // min_frames floor clamps back down to the actual frame count.
        assert_eq!(fps.frame_indices(3, 24.0).len(), 3);
        assert_eq!(fps.frame_indices(18000, 30.0).len(), 768);
        assert_eq!(fps.frame_indices(6, 2.0).len(), 6);
        assert_eq!(
            VideoFrameSampling::Uniform(32)
                .frame_indices(1000, 30.0)
                .len(),
            32
        );
        assert_eq!(
            VideoFrameSampling::Uniform(32)
                .frame_indices(10, 30.0)
                .len(),
            10
        );
    }

    #[test]
    fn test_sample_frame_indices() {
        let indices = sample_frame_indices(96, 32);
        assert_eq!(indices.len(), 32);
        assert_eq!(indices[0], 0);
        assert_eq!(indices[1], 3);
        assert_eq!(indices[31], 93);
    }

    #[test]
    fn test_sample_frame_indices_equal() {
        let indices = sample_frame_indices(5, 5);
        assert_eq!(indices, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn test_sample_frame_indices_more_than_total() {
        let indices = sample_frame_indices(3, 10);
        assert_eq!(indices.len(), 3);
    }

    #[test]
    fn test_timestamp_strings() {
        let vi = VideoInput {
            frames: Vec::new(),
            fps: 24.0,
            total_num_frames: 2880,
            sampled_indices: vec![0, 720, 1440, 2160],
            audio: None,
        };
        let ts = vi.timestamp_strings();
        assert_eq!(ts, vec!["00:00", "00:30", "01:00", "01:30"]);
    }
}
