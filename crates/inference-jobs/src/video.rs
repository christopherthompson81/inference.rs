//! Audio-video generation with Lightricks LTX-2.5 (distilled 2-stage T2V/I2V with Conv Video VAE,
//! spatial latent upsampler, Audio VAE + BigVGAN vocoder, and ffmpeg MP4 muxing).

use std::path::{Path, PathBuf};

use inference_models_diffusion::ltx2::pipeline::Ltx2Progress;
use inference_models_diffusion::magi2::pipeline::Magi2Progress;
use inference_quant::IsqType;
use inference_recon::progress::Progress;
use inference_tensor::Device;

pub use inference_models_diffusion::ltx2::pipeline::{
    DEFAULT_ANCESTRAL_ETA, DISTILLED_SIGMAS, Ltx2GenerateOptions, Ltx2ModelPaths, Ltx2RunReport,
    STAGE_2_DISTILLED_SIGMAS,
};
pub use inference_models_diffusion::magi2::pipeline::{
    Magi2GenerateOptions, Magi2ModelPaths, Magi2RunReport,
};
pub use inference_recon::progress::NoProgress;

/// Where LTX-2.5 modular weights are fetched from when no local folder is configured.
pub const LTX2_REPO: &str = "Lightricks/LTX-2.5";
/// Where the Gemma4 tokenizer JSON is fetched from when not present beside local weights.
pub const LTX2_TOKENIZER_REPO: &str = "Lightricks/LTX-2.5-Diffusers";

const TRANSFORMER_BF16: &str =
    "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors";
const TRANSFORMER_INT8: &str =
    "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors";
const TEXT_ENCODER_BF16: &str = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors";
const TEXT_ENCODER_INT8: &str =
    "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors";
const VIDEO_VAE_CONV: &str = "vae/ltx-2.5-video-vae-conv-bf16.safetensors";
const AUDIO_VAE: &str = "vae/ltx-2.5-audio-vae-bf16.safetensors";
const SPATIAL_UPSAMPLER: &str =
    "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors";
const TOKENIZER_FILE: &str = "processor/tokenizer.json";

/// Resolves local LTX-2.5 component paths under `dir`, falling back to Hugging Face hub cache.
pub fn fetch_models(
    ltx2_dir: Option<PathBuf>,
    prefer_int8: bool,
    two_stage: bool,
    generate_audio: bool,
    progress: &dyn Progress,
) -> anyhow::Result<Ltx2ModelPaths> {
    let tx_rel = if prefer_int8 {
        TRANSFORMER_INT8
    } else {
        TRANSFORMER_BF16
    };
    let te_rel = if prefer_int8 {
        TEXT_ENCODER_INT8
    } else {
        TEXT_ENCODER_BF16
    };

    if let Some(dir) = ltx2_dir {
        let transformer = pick_existing(&dir, &[tx_rel, TRANSFORMER_BF16, TRANSFORMER_INT8])
            .ok_or_else(|| {
                anyhow::anyhow!("missing LTX-2.5 transformer under {}", dir.display())
            })?;
        let text_encoder = pick_existing(&dir, &[te_rel, TEXT_ENCODER_BF16, TEXT_ENCODER_INT8])
            .ok_or_else(|| {
                anyhow::anyhow!("missing LTX-2.5 text encoder under {}", dir.display())
            })?;
        let video_vae = pick_existing(&dir, &[VIDEO_VAE_CONV]).ok_or_else(|| {
            anyhow::anyhow!("missing LTX-2.5 conv video VAE under {}", dir.display())
        })?;
        let audio_vae = if generate_audio {
            pick_existing(&dir, &[AUDIO_VAE])
        } else {
            None
        };
        let spatial_upsampler = if two_stage {
            pick_existing(&dir, &[SPATIAL_UPSAMPLER])
        } else {
            None
        };
        let tokenizer = pick_existing(&dir, &[TOKENIZER_FILE, "tokenizer.json"]);
        return Ok(Ltx2ModelPaths {
            transformer,
            text_encoder,
            tokenizer,
            video_vae,
            audio_vae,
            spatial_upsampler,
        });
    }

    let mut files = vec![tx_rel, te_rel, VIDEO_VAE_CONV];
    if generate_audio {
        files.push(AUDIO_VAE);
    }
    if two_stage {
        files.push(SPATIAL_UPSAMPLER);
    }
    let root = crate::image_to_3d::fetch_files(LTX2_REPO, &files, progress)?;
    Ok(Ltx2ModelPaths {
        transformer: root.join(tx_rel),
        text_encoder: root.join(te_rel),
        tokenizer: None,
        video_vae: root.join(VIDEO_VAE_CONV),
        audio_vae: generate_audio.then(|| root.join(AUDIO_VAE)),
        spatial_upsampler: two_stage.then(|| root.join(SPATIAL_UPSAMPLER)),
    })
}

fn pick_existing(root: &Path, candidates: &[&str]) -> Option<PathBuf> {
    candidates
        .iter()
        .map(|rel| root.join(rel))
        .find(|p| p.is_file())
}

/// Parses an optional ISQ type string (e.g. `"Q4K"`, `"Q8_0"`, `"FP8"`).
pub fn parse_isq(s: Option<&str>) -> anyhow::Result<Option<IsqType>> {
    match s {
        None | Some("") => Ok(None),
        Some(raw) => inference_quant::parse_isq_value(raw, None)
            .map(Some)
            .map_err(|e| anyhow::anyhow!("invalid ISQ type `{raw}`: {e}")),
    }
}

struct ProgressBridge<'a>(&'a dyn Progress);

impl Ltx2Progress for ProgressBridge<'_> {
    fn stage(&self, name: &str, total: usize) {
        self.0.stage(name, total);
    }

    fn advance(&self, done: usize) {
        self.0.advance(done);
    }

    fn is_cancelled(&self) -> bool {
        self.0.cancelled()
    }
}

impl Magi2Progress for ProgressBridge<'_> {
    fn stage(&self, name: &str, total: usize) {
        self.0.stage(name, total);
    }

    fn advance(&self, done: usize) {
        self.0.advance(done);
    }

    fn is_cancelled(&self) -> bool {
        self.0.cancelled()
    }
}

/// Resolves local MAGI-2 component paths under `magi2_dir`.
pub fn resolve_magi2_models(
    magi2_dir: PathBuf,
    turbo_vae_dir: Option<PathBuf>,
    audio_vae_weights: Option<PathBuf>,
    audio_latent_stats: Option<PathBuf>,
    text_embeds: Option<PathBuf>,
) -> Magi2ModelPaths {
    let audio_latent_stats = audio_latent_stats.or_else(|| {
        let candidate = magi2_dir.join("audio_latent_stats.safetensors");
        candidate.is_file().then_some(candidate)
    });
    let turbo_vae_dir = turbo_vae_dir.or_else(|| {
        let sub = magi2_dir.join("turbo_vaed");
        if sub.is_dir() {
            return Some(sub);
        }
        magi2_dir
            .parent()
            .map(|p| p.join("MAGI-2-TurboVAED"))
            .filter(|p| p.is_dir())
    });
    Magi2ModelPaths {
        transformer_dir: magi2_dir,
        turbo_vae_dir,
        audio_vae_weights,
        audio_latent_stats,
        text_embeds,
    }
}

/// Generates an audio-video clip with MAGI-2 on `device`.
pub fn generate_magi2_video_on(
    paths: &Magi2ModelPaths,
    out_dir: &Path,
    options: &Magi2GenerateOptions,
    progress: &dyn Progress,
    device: &Device,
) -> anyhow::Result<Magi2RunReport> {
    let bridge = ProgressBridge(progress);
    inference_models_diffusion::magi2::pipeline::generate_video(
        paths, out_dir, options, device, &bridge,
    )
}

/// Generates an audio-video clip with MAGI-2 on CUDA 0 (or CPU when `cpu` is true).
pub fn generate_magi2_video(
    paths: &Magi2ModelPaths,
    out_dir: &Path,
    options: &Magi2GenerateOptions,
    progress: &dyn Progress,
    cpu: bool,
) -> anyhow::Result<Magi2RunReport> {
    let device = if cpu {
        Device::Cpu
    } else {
        Device::cuda_if_available(0)?
    };
    generate_magi2_video_on(paths, out_dir, options, progress, &device)
}

/// Generates an audio-video clip with LTX-2.5 on `device`.
pub fn generate_video_on(
    paths: &Ltx2ModelPaths,
    out_dir: &Path,
    options: &Ltx2GenerateOptions,
    progress: &dyn Progress,
    device: &Device,
) -> anyhow::Result<Ltx2RunReport> {
    let bridge = ProgressBridge(progress);
    inference_models_diffusion::ltx2::pipeline::generate_video(
        paths, out_dir, options, device, &bridge,
    )
}

/// Generates an audio-video clip with LTX-2.5 on CUDA 0 (or CPU when `cpu` is true).
pub fn generate_video(
    paths: &Ltx2ModelPaths,
    out_dir: &Path,
    options: &Ltx2GenerateOptions,
    progress: &dyn Progress,
    cpu: bool,
) -> anyhow::Result<Ltx2RunReport> {
    let device = if cpu {
        Device::Cpu
    } else {
        Device::cuda_if_available(0)?
    };
    generate_video_on(paths, out_dir, options, progress, &device)
}

#[cfg(test)]
mod tests {
    use crate::{JobRequest, VideoJob};

    #[test]
    fn video_job_json_roundtrip() {
        let req = JobRequest::Video(VideoJob {
            prompt: "a glowing lighthouse in a storm".into(),
            width: Some(768),
            height: Some(512),
            num_frames: Some(49),
            fps: Some(24.0),
            seed: Some(7),
            two_stage: Some(true),
            generate_audio: Some(true),
            int8: Some(true),
            isq: Some("Q4K".into()),
            placement: None,
        });
        let json = serde_json::to_string(&req).unwrap();
        assert!(json.contains("\"kind\":\"video\""));
        let parsed: JobRequest = serde_json::from_str(&json).unwrap();
        assert!(matches!(parsed, JobRequest::Video(_)));
    }
}
