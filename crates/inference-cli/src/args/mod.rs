//! CLI argument definitions for inference-cli
//!
//! This module provides cleanly organized argument structs using clap's derive macros.
//! Arguments are grouped logically to improve discoverability and reduce duplication.

mod agent;
mod model;
mod paged_attn;
mod quantize;
mod sandbox;
mod server;

pub use agent::*;
pub use model::*;
pub use paged_attn::*;
pub use quantize::*;
pub use sandbox::*;
pub use server::*;

use clap::{Parser, Subcommand, ValueEnum};
use clap_complete::Shell;
use inference_api::{
    engine::{DEFAULT_MAX_DECODE_STEPS_BEFORE_PREFILL, DEFAULT_MAX_SEQS, TokenSource},
    engine_chat::ReasoningEffort,
};
use std::{
    num::{NonZeroU64, NonZeroUsize},
    path::PathBuf,
};

/// Fast LLM inference engine
#[derive(Parser)]
#[command(name = "inference")]
#[command(version, about, long_about = None)]
#[command(propagate_version = true)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,

    #[command(flatten)]
    pub global: GlobalOptions,
}

/// A coding agent `inference launch` runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum LaunchAgent {
    /// Claude Code, over the Anthropic Messages API
    Claude,
    /// opencode, over the OpenAI-compatible chat API
    Opencode,
    /// Codex, over the OpenAI Responses API
    Codex,
}

impl LaunchAgent {
    pub fn program(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Opencode => "opencode",
            Self::Codex => "codex",
        }
    }
}

#[derive(Subcommand)]
pub enum Command {
    /// Start HTTP/MCP server and (optionally) the UI at /ui
    Serve {
        #[command(subcommand)]
        model_type: Option<ModelType>,

        /// Default model options (used when model type is not specified)
        #[command(flatten)]
        default_model: DefaultModelOptions,

        #[command(flatten)]
        server: ServerOptions,

        #[command(flatten)]
        runtime: RuntimeOptions,

        #[command(flatten)]
        agent_options: AgentCliOptions,

        #[command(flatten)]
        sandbox: SandboxOptions,
    },

    /// Run model in interactive mode, or one-shot mode with `-i`
    Run {
        #[command(subcommand)]
        model_type: Option<ModelType>,

        /// Default model options (used when model type is not specified)
        #[command(flatten)]
        default_model: DefaultModelOptions,

        #[command(flatten)]
        runtime: RuntimeOptions,

        #[command(flatten)]
        agent_options: AgentCliOptions,

        #[command(flatten)]
        sandbox: SandboxOptions,

        /// Control thinking mode for models that support it.
        /// Use --thinking or --thinking true to force on, --thinking false to force off.
        /// If both reasoning controls are omitted, the model's chat template decides whether it thinks.
        #[arg(long, num_args = 0..=1, default_missing_value = "true", value_parser = clap::value_parser!(bool))]
        thinking: Option<bool>,

        /// Set reasoning effort without changing the model's sampling parameters.
        /// Values are off, low, medium, high, xhigh, or max. "none" is an alias for off.
        #[arg(long)]
        reasoning_effort: Option<ReasoningEffort>,

        /// One-shot text prompt. When provided, sends a single request and exits
        /// instead of entering interactive mode.
        /// Combine with --image, --video, or --audio for multimodal requests.
        #[arg(short = 'i', long)]
        input: Option<String>,

        /// Image URL(s) or file path(s) to include in the request (requires -i).
        /// Can be specified multiple times: --image img1.jpg --image img2.png
        #[arg(long, requires = "input")]
        image: Vec<String>,

        /// Video URL(s) or file path(s) to include in the request (requires -i).
        /// Can be specified multiple times: --video vid1.mp4 --video vid2.webm
        #[arg(long, requires = "input")]
        video: Vec<String>,

        /// Audio URL(s) or file path(s) to include in the request (requires -i).
        /// Can be specified multiple times: --audio audio1.wav --audio audio2.mp3
        #[arg(long, requires = "input")]
        audio: Vec<String>,

        /// LoRA adapter alias to use for requests. Omit to run the base model.
        #[arg(long)]
        adapter: Option<String>,
    },

    /// Run Claude Code, opencode or Codex against an inference server, configured through their environment (no agent config
    /// file is written): a running server (`--url`, or localhost:1234), or one started from `--config` and stopped after
    Launch {
        /// The agent to run
        agent: LaunchAgent,

        /// Server to use (default http://127.0.0.1:1234, or the `--config` server's port)
        #[arg(long)]
        url: Option<String>,

        /// Server config, as `from-config` takes, to start when nothing answers yet (and stop when the agent exits)
        #[arg(long)]
        config: Option<PathBuf>,

        /// File holding the server API key (first line: the key or `name=key`); unset, `INFERENCE_API_KEY`, then the
        /// `--config` server's keys file
        #[arg(long)]
        api_key_file: Option<PathBuf>,

        /// Model id on the server; unset, its default model
        #[arg(long)]
        model: Option<String>,

        /// Arguments passed to the agent, after `--`
        #[arg(last = true)]
        agent_args: Vec<String>,
    },

    /// Coding agent: a tool loop (read, write, edit, bash, grep, glob) over the project directory, with the model in
    /// this process or on a server (`--url`)
    Agent {
        #[command(subcommand)]
        model_type: Option<ModelType>,

        /// Default model options (used when model type is not specified)
        #[command(flatten)]
        default_model: DefaultModelOptions,

        #[command(flatten)]
        runtime: RuntimeOptions,

        #[command(flatten)]
        sandbox: SandboxOptions,

        #[command(flatten)]
        coder: CoderOptions,

        /// Control thinking mode for models that support it.
        /// Use --thinking or --thinking true to force on, --thinking false to force off.
        #[arg(long, num_args = 0..=1, default_missing_value = "true", value_parser = clap::value_parser!(bool))]
        thinking: Option<bool>,

        /// Set reasoning effort: off, low, medium, high, xhigh, or max. "none" is an alias for off.
        #[arg(long)]
        reasoning_effort: Option<ReasoningEffort>,
    },

    /// Generate shell completions
    Completions {
        /// Shell to generate completions for
        #[arg(value_enum)]
        shell: Shell,
    },

    /// Generate a UQFF quantized model file, or an `asr` GGUF of a speech recogniser
    Quantize {
        #[command(subcommand)]
        model_type: Option<QuantizeCommand>,

        /// Default quantize options (used when model type is not specified)
        #[command(flatten)]
        default_quantize: QuantizeDefaultOptions,
    },

    /// Inspect, report, or verify UQFF artifacts
    Uqff {
        #[command(subcommand)]
        command: UqffCommand,
    },

    /// Run system diagnostics and environment checks
    Doctor {
        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,
    },

    /// Recommend quantization + device mapping for a model.
    /// Rejects `--quant auto`; pass `--quant <level>` or `--isq <level>` to bias
    /// the recommendation toward a specific quantization target. Adapter options
    /// are rejected because adapter memory is not included in the estimate.
    Tune {
        #[command(subcommand)]
        model_type: Option<ModelType>,

        /// Default model options (used when model type is not specified)
        #[command(flatten)]
        default_model: DefaultModelOptions,

        /// Tuning profile (quality, balanced, fast)
        #[arg(long, value_enum, default_value = "balanced")]
        profile: TuneProfileArg,

        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,

        /// Emit a TOML config file with the recommended settings
        #[arg(long)]
        emit_config: Option<PathBuf>,
    },

    /// Authenticate with Hugging Face Hub
    Login {
        /// Provide token directly (non-interactive)
        #[arg(long)]
        token: Option<String>,
    },

    /// Manage the Hugging Face model cache
    Cache {
        #[command(subcommand)]
        cmd: CacheCommand,
    },

    /// Manage the CUDA kernel libraries: download them for offline use, prune old ones
    Kernels {
        #[command(subcommand)]
        cmd: KernelsCommand,
    },

    /// Reconstruct a scene from photos with WorldMirror 2.0: cameras, depth, normals, a point cloud and standard 3D
    /// Gaussian splats, written to a folder with a meta.json of conventions and settings
    Reconstruct {
        /// The WorldMirror checkpoint folder (config.json and model.safetensors)
        #[arg(long)]
        model: PathBuf,

        /// A folder of images (jpg, jpeg, png, webp, read in name order), one image, or a video (mp4, mov, avi,
        /// mkv, webm, gif; FFmpeg for all but GIF)
        #[arg(long)]
        input: PathBuf,

        /// The output folder, created if missing
        #[arg(long)]
        out: PathBuf,

        /// Longest edge to infer at: the first image's, capped at this and floored to a multiple of 14
        #[arg(long, default_value_t = inference_jobs::reconstruction::DEFAULT_TARGET_SIZE)]
        target_size: usize,

        /// Frames a second sampled from a video input
        #[arg(long, default_value_t = inference_jobs::reconstruction::DEFAULT_VIDEO_FPS)]
        fps: f64,

        /// The most frames sampled from a video input
        #[arg(long, default_value_t = inference_jobs::reconstruction::DEFAULT_VIDEO_MAX_FRAMES)]
        max_frames: usize,

        /// Keep pixels at depth and normal discontinuities
        #[arg(long)]
        no_edge_mask: bool,

        /// Keep pixels the model marks as sky
        #[arg(long)]
        no_sky_mask: bool,

        /// Known cameras as JSON: `extrinsics` (4x4 camera-to-world, OpenCV) and `intrinsics` (3x3, original
        /// pixels), each a list of {camera_id, matrix} with camera_id an image stem or index; either list may be omitted
        #[arg(long)]
        prior_cameras: Option<PathBuf>,

        /// A folder of known z-depth maps named by image stem: .npy (float32), .png (16-bit millimetres) or .exr
        #[arg(long)]
        prior_depth: Option<PathBuf>,

        /// Run on the CPU (slow) instead of the first CUDA device
        #[arg(long)]
        cpu: bool,
    },

    /// A mesh painted from an image with TRELLIS.2's texturing pipeline: model.glb (the mesh fitted to the unit cube
    /// with baked base color and metallic-roughness textures, on its own texture coordinates or an unwrap), the
    /// cut-out image and a meta.json; an image without a transparent background has it removed with BiRefNet
    #[command(name = "texture-mesh")]
    TextureMesh {
        /// The mesh (glb, obj, ply)
        #[arg(long)]
        mesh: PathBuf,

        /// The image to paint it from (png, jpg, webp)
        #[arg(long)]
        image: PathBuf,

        /// The output folder, created if missing
        #[arg(long)]
        out: PathBuf,

        /// The grid the mesh is encoded at, 512 or 1024
        #[arg(long, default_value_t = 1024)]
        resolution: usize,

        #[arg(long, default_value_t = 0)]
        seed: u64,

        /// The baked textures' width and height
        #[arg(long, default_value_t = inference_jobs::image_to_3d::BakeOptions::default().texture_size)]
        texture_size: usize,

        /// Unwrap the mesh even when it has texture coordinates of its own
        #[arg(long)]
        unwrap: bool,

        /// The texture flow's sampling steps (pipeline.json's when unset)
        #[arg(long)]
        texture_steps: Option<usize>,

        /// The texture flow's guidance strength (1: none)
        #[arg(long)]
        texture_guidance: Option<f64>,

        /// The texture flow's guidance rescale, 0 to 1
        #[arg(long)]
        texture_guidance_rescale: Option<f64>,

        /// The texture flow's timestep shift (1: uniform)
        #[arg(long)]
        texture_rescale_t: Option<f64>,

        /// The TRELLIS.2-4B folder; its texturing files are fetched from microsoft/TRELLIS.2-4B when unset
        #[arg(long)]
        trellis2: Option<PathBuf>,

        /// The DINOv3 ViT-L/16 folder; fetched from facebook/dinov3-vitl16-pretrain-lvd1689m (gated) when unset
        #[arg(long)]
        dinov3: Option<PathBuf>,

        /// The BiRefNet folder; fetched from ZhengPeng7/BiRefNet when unset and the background needs removing
        #[arg(long)]
        birefnet: Option<PathBuf>,

        /// Remove the background even when the image has transparency of its own
        #[arg(long)]
        remove_background: bool,

        /// The mesh's up axis, y (glTF's) or z (TRELLIS.2's PLYs); unset, a PLY's recorded one (`comment up z`), else y
        #[arg(long, value_parser = parse_up_axis)]
        up: Option<inference_jobs::refine_mesh::UpAxis>,

        /// Run on the CPU (very slow) instead of the first CUDA device
        #[arg(long)]
        cpu: bool,
    },

    /// A coarse mesh refined under an image with Hi3D v1.0 (Sparc3D): model.glb (untextured, or painted by TRELLIS.2's
    /// texturing with --texture), mesh.ply (y up, centred, radius 1), the conditioning image and a meta.json. Without
    /// --mesh, TRELLIS.2 makes the coarse mesh from the image first. Hi3D is under the Hi3D Open License Agreement v1.0
    /// (its Acceptable Use Policy applies; a commercial product built on it shows "Powered by Hi3D 1.0")
    #[command(name = "refine-mesh")]
    RefineMesh {
        /// The image the refinement follows (png, jpg, webp)
        #[arg(long)]
        image: PathBuf,

        /// The coarse mesh (glb, obj, ply); made by TRELLIS.2 from the image when unset
        #[arg(long)]
        mesh: Option<PathBuf>,

        /// The output folder, created if missing
        #[arg(long)]
        out: PathBuf,

        /// The surface resolution: 512, 1024 or 1536 (one, two or three passes; 1536 takes ~18 GB)
        #[arg(long, default_value_t = 1024)]
        resolution: usize,

        #[arg(long, default_value_t = 0)]
        seed: u64,

        /// Sampling steps each pass takes
        #[arg(long, default_value_t = inference_jobs::refine_mesh::STEPS)]
        steps: usize,

        /// Paint the refined mesh with TRELLIS.2's texturing (baked textures)
        #[arg(long)]
        texture: bool,

        /// The Hi3D v1.0 folder; fetched from hi3d-official/Hi3Dv1.0 when unset
        #[arg(long)]
        hi3d: Option<PathBuf>,

        /// The DINOv2-large transformers folder; fetched from facebook/dinov2-large when unset
        #[arg(long)]
        dinov2: Option<PathBuf>,

        /// The CLIP ViT-L/14 transformers folder; fetched from openai/clip-vit-large-patch14 when unset
        #[arg(long)]
        clip: Option<PathBuf>,

        /// The TRELLIS.2-4B folder (coarse mesh, texturing); fetched from microsoft/TRELLIS.2-4B when unset
        #[arg(long)]
        trellis2: Option<PathBuf>,

        /// The TRELLIS-image-large folder (its structure decoder, for the coarse mesh); fetched when unset
        #[arg(long)]
        trellis_large: Option<PathBuf>,

        /// The DINOv3 ViT-L/16 folder (coarse mesh, texturing); fetched from facebook/dinov3-vitl16-pretrain-lvd1689m
        /// (gated) when unset
        #[arg(long)]
        dinov3: Option<PathBuf>,

        /// The BiRefNet folder; fetched from ZhengPeng7/BiRefNet when unset and the background needs removing
        #[arg(long)]
        birefnet: Option<PathBuf>,

        /// Remove the background even when the image has transparency of its own
        #[arg(long)]
        remove_background: bool,

        /// The mesh's up axis, y (glTF's) or z (TRELLIS.2's PLYs); unset, a PLY's recorded one (`comment up z`), else y
        #[arg(long, value_parser = parse_up_axis)]
        up: Option<inference_jobs::refine_mesh::UpAxis>,

        /// Run on the CPU (very slow) instead of the first CUDA device
        #[arg(long)]
        cpu: bool,
    },

    /// The 3D shape of the object in one image: JoVox's 64^3 voxel structure (voxels.ply, as cubes), meshed by
    /// TRELLIS.2's second stage (mesh.ply), beside the prepared image and a meta.json; an image without a transparent
    /// background has it removed with BiRefNet
    Voxels {
        /// The image (png, jpg, webp); an object on a transparent background is used as it is
        #[arg(long)]
        image: PathBuf,

        /// The output folder, created if missing
        #[arg(long)]
        out: PathBuf,

        /// The JoVox-64 folder; fetched from xiangjuntang/JoVox-64 when unset
        #[arg(long)]
        jovox: Option<PathBuf>,

        /// The DINOv3 ViT-L/16 folder; fetched from facebook/dinov3-vitl16-pretrain-lvd1689m (gated) when unset
        #[arg(long)]
        dinov3: Option<PathBuf>,

        /// The BiRefNet folder; fetched from ZhengPeng7/BiRefNet when unset and the background needs removing
        #[arg(long)]
        birefnet: Option<PathBuf>,

        /// The TRELLIS.2-4B folder; its shape stage is fetched from microsoft/TRELLIS.2-4B when unset
        #[arg(long)]
        trellis2: Option<PathBuf>,

        /// Stop at the voxel structure: no mesh
        #[arg(long)]
        no_mesh: bool,

        #[arg(long, default_value_t = 0)]
        seed: u64,

        /// Sampling steps, 36 to 108
        #[arg(long, default_value_t = inference_jobs::voxels::DEFAULT_STEPS)]
        steps: usize,

        /// Classifier-free guidance, at least 1
        #[arg(long, default_value_t = inference_jobs::voxels::DEFAULT_CFG)]
        cfg: f32,

        /// 0 takes each slot's most likely value
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,

        /// The share of the prepared image the object's longest side fills
        #[arg(long, default_value_t = inference_jobs::voxels::DEFAULT_FILL)]
        fill: f32,

        /// Remove the background even when the image has transparency of its own
        #[arg(long)]
        remove_background: bool,

        /// Run on the CPU (slow) instead of the first CUDA device
        #[arg(long)]
        cpu: bool,
    },

    /// Gaussian splats of the object in one image with Idol: splat.ply (standard 3DGS), splat.spz, the image the model
    /// saw and a meta.json with the input's predicted camera; an image without a transparent background has it removed
    /// with the BiRefNet Idol ships
    #[command(name = "image-to-splat")]
    ImageToSplat {
        /// The image (png, jpg, webp)
        #[arg(long)]
        image: PathBuf,

        /// The output folder, created if missing
        #[arg(long)]
        out: PathBuf,

        /// `synthetic` (renders and generated images of one object: a tight crop) or `real` (photos: a looser crop)
        #[arg(long, default_value = "synthetic")]
        mode: String,

        #[arg(long, default_value_t = inference_jobs::image_to_splat::IdolSettings::default().seed)]
        seed: u64,

        /// Gaussians to make, 32,768 to 1,048,576, rounded down to a multiple of 32
        #[arg(long, default_value_t = inference_jobs::image_to_splat::IdolSettings::default().gaussians)]
        gaussians: usize,

        /// Sampling steps
        #[arg(long, default_value_t = inference_jobs::image_to_splat::IdolSettings::default().steps)]
        steps: usize,

        /// Classifier-free guidance strength (0: none)
        #[arg(long, default_value_t = inference_jobs::image_to_splat::IdolSettings::default().guidance)]
        guidance: f64,

        /// The time grid's shift toward high noise (1: uniform)
        #[arg(long, default_value_t = inference_jobs::image_to_splat::IdolSettings::default().rescale_t)]
        rescale_t: f64,

        /// The printable STL's (print.stl) longest side, in millimetres
        #[arg(long, default_value_t = inference_jobs::print::DEFAULT_PRINT_SIZE_MM)]
        print_size: f64,

        /// The textured model's (model.glb) texture width and height: 1024, 2048 or 4096
        #[arg(long, default_value_t = inference_jobs::image_to_splat::DEFAULT_TEXTURE_SIZE)]
        texture_size: usize,

        /// Idol's folder; fetched from speridlabs/idol when unset
        #[arg(long)]
        idol: Option<PathBuf>,

        /// DINOv3 ViT-H+/16's model.safetensors; fetched from facebook/dinov3-vith16plus-pretrain-lvd1689m (gated) when
        /// unset
        #[arg(long)]
        dinov3: Option<PathBuf>,

        /// A FLUX.2 VAE's diffusion_pytorch_model.safetensors; fetched from black-forest-labs/FLUX.2-klein-4B when unset
        #[arg(long)]
        vae: Option<PathBuf>,

        /// Run on the CPU (slow)
        #[arg(long)]
        cpu: bool,
    },

    /// A textured 3D model of the object in one image with TRELLIS.2: model.glb (unwrapped mesh with baked PBR
    /// textures, or per-vertex color and material), mesh.ply, the cut-out image and a meta.json; an image without a
    /// transparent background has it removed with BiRefNet
    #[command(name = "image-to-3d")]
    ImageTo3d {
        /// The image (png, jpg, webp)
        #[arg(long)]
        image: PathBuf,

        /// The output folder, created if missing
        #[arg(long)]
        out: PathBuf,

        /// `1024-cascade` (shape at 512, then 1024; texture at 1024), `1536-cascade` (shape at 512, then 1536, lower
        /// when that is 49152 cells or more; texture at 1024), `1024` (everything at 1024 on a 64^3 structure) or `512`
        /// (faster, coarser)
        #[arg(long, default_value = "1024-cascade")]
        variant: String,

        #[arg(long, default_value_t = 0)]
        seed: u64,

        /// Per-vertex color and material instead of baked textures (no unwrapping or baking)
        #[arg(long)]
        vertex_colors: bool,

        /// The baked textures' width and height
        #[arg(long, default_value_t = inference_jobs::image_to_3d::BakeOptions::default().texture_size)]
        texture_size: usize,

        /// Rebuild the surface as a closed shell (narrow-band dual contouring) before baking
        #[arg(long, conflicts_with = "vertex_colors")]
        remesh: bool,

        /// Faces the exported mesh is simplified to
        #[arg(long, default_value_t = inference_jobs::image_to_3d::DECIMATION_TARGET)]
        faces: usize,

        /// Results to make (up to 8), the i-th seeded seed + i; more than one go in folders 1, 2, ... under --out
        #[arg(long, default_value_t = 1)]
        samples: usize,

        /// The printable STL's (print.stl) longest side, in millimetres
        #[arg(long, default_value_t = inference_jobs::print::DEFAULT_PRINT_SIZE_MM)]
        print_size: f64,

        /// The sparse structure flow's sampling steps (pipeline.json's when unset)
        #[arg(long)]
        structure_steps: Option<usize>,

        /// The sparse structure flow's guidance strength (1: none)
        #[arg(long)]
        structure_guidance: Option<f64>,

        /// The sparse structure flow's guidance rescale, 0 to 1
        #[arg(long)]
        structure_guidance_rescale: Option<f64>,

        /// The sparse structure flow's timestep shift (1: uniform)
        #[arg(long)]
        structure_rescale_t: Option<f64>,

        /// The shape flows' sampling steps (pipeline.json's when unset)
        #[arg(long)]
        shape_steps: Option<usize>,

        /// The shape flows' guidance strength (1: none)
        #[arg(long)]
        shape_guidance: Option<f64>,

        /// The shape flows' guidance rescale, 0 to 1
        #[arg(long)]
        shape_guidance_rescale: Option<f64>,

        /// The shape flows' timestep shift (1: uniform)
        #[arg(long)]
        shape_rescale_t: Option<f64>,

        /// The texture flow's sampling steps (pipeline.json's when unset)
        #[arg(long)]
        texture_steps: Option<usize>,

        /// The texture flow's guidance strength (1: none)
        #[arg(long)]
        texture_guidance: Option<f64>,

        /// The texture flow's guidance rescale, 0 to 1
        #[arg(long)]
        texture_guidance_rescale: Option<f64>,

        /// The texture flow's timestep shift (1: uniform)
        #[arg(long)]
        texture_rescale_t: Option<f64>,

        /// The TRELLIS.2-4B folder; fetched from microsoft/TRELLIS.2-4B when unset
        #[arg(long)]
        trellis2: Option<PathBuf>,

        /// The TRELLIS-image-large folder (its structure decoder); fetched when unset
        #[arg(long)]
        trellis_large: Option<PathBuf>,

        /// The DINOv3 ViT-L/16 folder; fetched from facebook/dinov3-vitl16-pretrain-lvd1689m (gated) when unset
        #[arg(long)]
        dinov3: Option<PathBuf>,

        /// The BiRefNet folder; fetched from ZhengPeng7/BiRefNet when unset and the background needs removing
        #[arg(long)]
        birefnet: Option<PathBuf>,

        /// Remove the background even when the image has transparency of its own
        #[arg(long)]
        remove_background: bool,

        /// Run on the CPU (very slow) instead of the first CUDA device
        #[arg(long)]
        cpu: bool,
    },

    /// Generate a synchronized audio-video clip with Lightricks LTX-2.5 (video.mp4, audio.wav, preview.png, meta.json)
    #[command(name = "generate-video")]
    GenerateVideo {
        /// Text prompt describing the video and synchronized audio
        #[arg(long)]
        prompt: String,

        /// The output folder, created if missing
        #[arg(long)]
        out: PathBuf,

        /// Optional conditioning image for image-to-video (png, jpg, webp)
        #[arg(long)]
        image: Option<PathBuf>,

        /// Output width in pixels (snapped to 64 for 2-stage, 32 for 1-stage)
        #[arg(long, default_value_t = 768)]
        width: usize,

        /// Output height in pixels (snapped to 64 for 2-stage, 32 for 1-stage)
        #[arg(long, default_value_t = 512)]
        height: usize,

        /// Number of frames (snapped to 8*k + 1)
        #[arg(long, default_value_t = 121)]
        frames: usize,

        /// Frame rate in fps
        #[arg(long, default_value_t = 24.0)]
        fps: f32,

        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Skip the Stage 2 x2 spatial latent upsampler
        #[arg(long)]
        single_stage: bool,

        /// Disable audio generation
        #[arg(long)]
        no_audio: bool,

        /// Prefer the official ComfyUI INT8-convrot checkpoints
        #[arg(long)]
        int8: bool,

        /// Optional on-the-fly ISQ quantization type (e.g. Q4K, Q8_0)
        #[arg(long)]
        isq: Option<String>,

        /// Local folder holding Lightricks/LTX-2.5 weights; fetched from Hugging Face when unset
        #[arg(long)]
        ltx2: Option<PathBuf>,

        /// Local folder holding MAGI-2 (BF16 or AtomicChat W3A8) sharded weights
        #[arg(long)]
        magi2: Option<PathBuf>,

        /// Local folder holding sand-ai/MAGI-2-TurboVAED video decoder weights (for --magi2)
        #[arg(long)]
        turbo_vae: Option<PathBuf>,

        /// Local path to EAR_VAE audio decoder .safetensors weights (for --magi2)
        #[arg(long)]
        audio_vae: Option<PathBuf>,

        /// Local path to precomputed Qwen3.5-27B prompt embeddings .safetensors (for --magi2)
        #[arg(long)]
        text_embeds: Option<PathBuf>,

        /// Keep full MAGI-2 transformer resident in VRAM/RAM instead of streaming layers/experts
        #[arg(long)]
        resident: bool,

        /// Run on CPU instead of CUDA
        #[arg(long)]
        cpu: bool,
    },

    /// A mesh with artist-like topology of the object in one image with LATO.2: about as many vertices as asked, joined
    /// by predicted edges, as model.glb and mesh.obj (untextured, y up), beside the crop the models see and a meta.json;
    /// an image without a transparent background has it removed with BiRefNet
    #[command(name = "image-to-mesh")]
    ImageToMesh {
        /// The image (png, jpg, webp)
        #[arg(long)]
        image: PathBuf,

        /// The output folder, created if missing
        #[arg(long)]
        out: PathBuf,

        /// The vertex count to aim for, 200 to 5000 (the result lands near it, not on it)
        #[arg(long, default_value_t = inference_jobs::image_to_mesh::DEFAULT_VERTICES)]
        vertices: usize,

        #[arg(long, default_value_t = 0)]
        seed: u64,

        /// The vertex flow's sampling steps
        #[arg(long, default_value_t = inference_jobs::image_to_mesh::VERTEX_SAMPLER.steps)]
        vertex_steps: usize,

        /// The vertex flow's guidance strength (0: none)
        #[arg(long, default_value_t = inference_jobs::image_to_mesh::VERTEX_SAMPLER.cfg_strength)]
        vertex_guidance: f64,

        /// The topology flow's sampling steps
        #[arg(long, default_value_t = inference_jobs::image_to_mesh::TOPO_STEPS)]
        topology_steps: usize,

        /// The scaffold flow's sampling steps
        #[arg(long, default_value_t = inference_jobs::image_to_mesh::STRUCTURE_SAMPLER.steps)]
        structure_steps: usize,

        /// Fill open rings of up to this many edges (below 4: leave the holes)
        #[arg(long, default_value_t = inference_jobs::image_to_mesh::MAX_RING)]
        max_ring: usize,

        /// Then close the boundary loops (holes and cracks) of up to this many edges, adding no vertices (below 3: none)
        #[arg(long, default_value_t = inference_jobs::image_to_mesh::MAX_LOOP)]
        close_loops: usize,

        /// The LATO.2 folder (its .pt checkpoints); fetched from 0x4c48/LATO.2 when unset
        #[arg(long)]
        lato2: Option<PathBuf>,

        /// The TRELLIS-image-large folder (its structure flow and decoder); fetched when unset
        #[arg(long)]
        trellis_large: Option<PathBuf>,

        /// The DINOv2 ViT-L/14-reg folder; fetched from facebook/dinov2-with-registers-large when unset
        #[arg(long)]
        dinov2: Option<PathBuf>,

        /// The BiRefNet folder; fetched from ZhengPeng7/BiRefNet when unset and the background needs removing
        #[arg(long)]
        birefnet: Option<PathBuf>,

        /// Remove the background even when the image has transparency of its own
        #[arg(long)]
        remove_background: bool,

        /// Run on the CPU (very slow) instead of the first CUDA device
        #[arg(long)]
        cpu: bool,
    },

    /// Generate a 3D world from an equirectangular panorama with WorldStereo-2: keyframes along camera trajectories,
    /// then WorldMirror 2.0 on them for cameras, depth, points and 3D Gaussian splats
    Worldgen {
        /// The panorama (2:1 equirectangular image)
        #[arg(long)]
        panorama: PathBuf,

        /// The output folder, created if missing
        #[arg(long)]
        out: PathBuf,

        /// The WorldStereo checkpoint folder (worldstereo-memory-dmd: config.json and model.safetensors)
        #[arg(long)]
        worldstereo: PathBuf,

        /// The Wan2.1-I2V-14B-480P diffusers folder (vae, image_encoder, text_encoder, tokenizer, transformer config)
        #[arg(long)]
        wan: PathBuf,

        /// The MoGe-2 ViT-L normal folder (config.json and model.safetensors)
        #[arg(long)]
        moge: PathBuf,

        /// The WorldMirror 2.0 checkpoint folder; without it the clips are written and the reconstruction skipped
        #[arg(long)]
        worldmirror: Option<PathBuf>,

        /// The caption every clip is generated with
        #[arg(
            long,
            default_value = "A photorealistic, detailed scene with natural lighting."
        )]
        prompt: String,

        /// Treat the scene as outdoor (far distances compressed) or indoor; decided by detected sky when unset
        #[arg(long, value_parser = ["outdoor", "indoor"])]
        scene: Option<String>,

        /// Seed of the first clip's noise (each later clip adds one)
        #[arg(long, default_value_t = 1024)]
        seed: u64,

        /// The longest edge WorldMirror reconstructs at (floored to a multiple of 14); memory grows with its square
        #[arg(long, default_value_t = 518)]
        reconstruct_size: usize,

        /// WorldStereo's self-attention: int8 (int8 Q.K^T, ~1.5x faster) or bf16 (exact flash attention)
        #[arg(long, default_value = "int8", value_parser = ["int8", "bf16"])]
        attention: String,

        /// WorldStereo's main-block linear weights: q8_0 (quantized at load, ~1.3x faster matmuls) or bf16
        #[arg(long, default_value = "q8_0", value_parser = ["q8_0", "bf16"])]
        weights: String,
    },

    /// Train 3D Gaussian splats on a HY-World 2.0 gs_data folder (images, depths, normals, cameras.json,
    /// points.ply, sky_points.ply): the 3DGS stage of world generation
    Splat {
        /// The gs_data folder
        #[arg(long)]
        data: PathBuf,

        /// The output folder for splats.ply and splats.json, created if missing
        #[arg(long)]
        out: PathBuf,

        /// Optimization steps; the densification schedule scales with it
        #[arg(long, default_value_t = 8000)]
        steps: usize,

        /// LPIPS-VGG weights as safetensors: torchvision vgg16's features.{i}.weight/bias and the LPIPS v0.1 heads
        /// lin{0..4}.model.1.weight
        #[arg(long)]
        lpips: PathBuf,
    },

    /// Run performance benchmarks for base or LoRA model generation.
    Bench {
        #[command(subcommand)]
        model_type: Option<ModelType>,

        /// Default model options (used when model type is not specified)
        #[command(flatten)]
        default_model: DefaultModelOptions,

        #[command(flatten)]
        runtime: BenchRuntimeOptions,

        /// LoRA adapter alias to benchmark. Omit to benchmark the base model.
        #[arg(long)]
        adapter: Option<String>,

        /// Input lengths used to measure time to first token. Zero skips TTFT. Accepts comma-separated values for sweeps.
        #[arg(long, value_delimiter = ',', default_value = "512")]
        prompt_len: Vec<usize>,

        /// Output tokens per decode request. Values below 2 skip decode metrics.
        #[arg(long, default_value = "128")]
        gen_len: usize,

        /// Input context lengths used to measure decode TPOT. Accepts comma-separated values for sweeps.
        #[arg(long, value_delimiter = ',', default_value = "4")]
        depth: Vec<usize>,

        /// Number of benchmark iterations
        #[arg(long, default_value = "3")]
        iterations: usize,

        /// Number of warmup runs per benchmark case (discarded)
        #[arg(long, default_value = "1")]
        warmup: usize,
    },

    /// Run from a full TOML configuration file
    #[command(name = "from-config")]
    FromConfig {
        /// Path to configuration file (.toml)
        #[arg(short, long)]
        file: PathBuf,
    },

    /// Update or migrate an install using the installer
    Update {
        /// Install a specific release tag instead of the latest (e.g. v0.9.2)
        #[arg(long)]
        tag: Option<String>,
    },

    /// Remove an installer-managed install
    Uninstall {
        /// Skip the confirmation prompt
        #[arg(short, long)]
        yes: bool,
    },
}

/// Cache management subcommands
#[derive(Subcommand, Clone)]
pub enum CacheCommand {
    /// List all cached models
    List,

    /// Delete a specific model from cache
    Delete {
        /// Model ID (e.g., "Qwen/Qwen3-4B")
        #[arg(short = 'm', long)]
        model_id: String,
    },
}

/// CUDA kernel library subcommands
#[derive(Subcommand, Clone)]
pub enum KernelsCommand {
    /// Download this GPU's kernel libraries that this install lacks: the base set, plus GGUF types' kernels
    Fetch {
        /// GGUF quantization types whose kernels to fetch too, comma separated (`q4_k,q6_k`)
        #[arg(long, value_delimiter = ',', conflicts_with = "all")]
        types: Vec<String>,

        /// Fetch every GGUF quantization type's kernels
        #[arg(long)]
        all: bool,
    },

    /// Remove other versions' downloaded kernels, dead partial downloads, and kernel build dirs unused for 30 days
    Prune {
        /// List what would be removed without removing it
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Subcommand, Clone)]
pub enum UqffCommand {
    /// Print or write a UQFF report
    Report {
        /// Hugging Face model ID or local path containing UQFF files
        #[arg(short = 'm', long)]
        model_id: String,

        /// Quant group to inspect, such as 3, q3k, afq3, or all
        #[arg(long)]
        quant: Option<String>,

        /// Hugging Face revision to use
        #[arg(long)]
        revision: Option<String>,

        /// Write uqff_report.json beside the artifacts
        #[arg(long)]
        write: bool,

        /// Print JSON instead of human-readable text
        #[arg(long)]
        json: bool,

        /// Base model ID to include in a written report
        #[arg(long)]
        base_model: Option<String>,

        /// Hugging Face repo ID to include in a written report
        #[arg(long)]
        repo_id: Option<String>,
    },

    /// Validate UQFF artifact structure
    Verify {
        /// Hugging Face model ID or local path containing UQFF files
        #[arg(short = 'm', long)]
        model_id: String,

        /// Quant group to inspect, such as 3, q3k, afq3, or all
        #[arg(long)]
        quant: Option<String>,

        /// Hugging Face revision to use
        #[arg(long)]
        revision: Option<String>,

        /// Print JSON instead of human-readable text
        #[arg(long)]
        json: bool,

        /// Fail on missing report/producer metadata or fallback layers
        #[arg(long)]
        strict: bool,

        /// Allow same-major UQFF files with a newer minor version
        #[arg(long)]
        allow_newer_minor: bool,
    },

    /// Open a UQFF-aware tensor explorer
    Inspect {
        /// Hugging Face model ID or local path containing UQFF files
        #[arg(short = 'm', long)]
        model_id: String,

        /// Quant group to inspect, such as 3, q3k, afq3, or all
        #[arg(long)]
        quant: Option<String>,

        /// Hugging Face revision to use
        #[arg(long)]
        revision: Option<String>,
    },
}

/// Default model options used when no model type subcommand is specified.
/// These mirror the Auto variant's options and are used to construct ModelType::Auto.
#[derive(clap::Args, Clone, Default)]
pub struct DefaultModelOptions {
    /// Hugging Face model ID or local model directory; optional when `-f` names local files
    #[arg(short = 'm', long)]
    pub model_id: Option<String>,

    /// Path to local tokenizer.json file
    #[arg(short = 't', long)]
    pub tokenizer: Option<PathBuf>,

    /// Model architecture (auto-detected if not specified)
    #[arg(short = 'a', long, value_parser = parse_arch)]
    pub arch: Option<inference_api::engine::NormalLoaderType>,

    /// Model data type
    #[arg(long, default_value = "auto", value_parser = parse_dtype)]
    pub dtype: inference_api::engine::ModelDType,

    /// Recursively merged JSON overrides for the Hugging Face model config
    #[arg(long)]
    pub hf_overrides: Option<inference_api::engine::HfConfigOverrides>,

    /// Runtime model context length
    #[arg(long, value_parser = crate::args::model::parse_positive_usize)]
    pub max_model_len: Option<usize>,

    /// Quantized matmuls also read each int8 activation block's residual [default: the model's choice, on for Gemma 4]
    #[arg(long, value_name = "true|false")]
    pub residual_activations: Option<bool>,

    #[command(flatten)]
    pub format: FormatOptions,

    #[command(flatten)]
    pub adapter: AdapterOptions,

    #[command(flatten)]
    pub quantization: QuantizationOptions,

    #[command(flatten)]
    pub device: DeviceOptions,

    #[command(flatten)]
    pub cache: CacheOptions,

    #[command(flatten)]
    pub multimodal: MultimodalOptions,
}

impl DefaultModelOptions {
    /// Convert default options into a ModelType::Auto variant.
    /// Returns an error if neither model_id nor a local quantized file is provided.
    pub fn into_model_type(mut self) -> anyhow::Result<ModelType> {
        self.format.normalize()?;
        let model_id = match self.model_id.take() {
            Some(model_id) => model_id,
            None => self.format.derive_local_model_root()?,
        };
        Ok(self.with_model_id(model_id))
    }

    /// Whether these options name a model, by id or by local files.
    pub fn names_model(&self) -> bool {
        self.model_id.is_some() || self.format.quantized_file.is_some()
    }

    /// The runtime settings without a model (device, cache, quantization), for a server that starts empty.
    pub fn into_settings_only(mut self) -> anyhow::Result<ModelType> {
        self.format.normalize()?;
        Ok(self.with_model_id(String::new()))
    }

    fn with_model_id(self, model_id: String) -> ModelType {
        ModelType::Auto {
            model: ModelSourceOptions {
                model_id,
                tokenizer: self.tokenizer,
                arch: self.arch,
                dtype: self.dtype,
                hf_overrides: self.hf_overrides,
                max_model_len: self.max_model_len,
                residual_activations: self.residual_activations,
            },
            format: self.format,
            adapter: self.adapter,
            quantization: self.quantization,
            device: self.device,
            cache: self.cache,
            multimodal: self.multimodal,
        }
    }
}

/// Get the effective ModelType, using default options if no subcommand was provided.
/// Returns an error if no subcommand is provided and model_id is missing.
pub fn resolve_model_type(
    model_type: Option<ModelType>,
    default_model: DefaultModelOptions,
) -> anyhow::Result<ModelType> {
    let mut model_type = match model_type {
        Some(model_type) => model_type,
        None => default_model.into_model_type()?,
    };
    if let Some(format) = model_type.format_mut() {
        format.normalize()?;
    }
    Ok(model_type)
}

impl ModelType {
    pub(crate) fn format_mut(&mut self) -> Option<&mut FormatOptions> {
        match self {
            Self::Auto { format, .. }
            | Self::Text { format, .. }
            | Self::Multimodal { format, .. }
            | Self::Embedding { format, .. } => Some(format),
            Self::Diffusion { .. } | Self::Speech { .. } => None,
        }
    }

    pub(crate) fn quantization(&self) -> Option<&QuantizationOptions> {
        match self {
            Self::Auto { quantization, .. }
            | Self::Text { quantization, .. }
            | Self::Multimodal { quantization, .. }
            | Self::Embedding { quantization, .. } => Some(quantization),
            Self::Diffusion { .. } | Self::Speech { .. } => None,
        }
    }
}

fn parse_up_axis(s: &str) -> Result<inference_jobs::refine_mesh::UpAxis, String> {
    inference_jobs::refine_mesh::UpAxis::parse(s)
        .ok_or_else(|| format!("`{s}`: the up axis is y or z"))
}

fn parse_arch(s: &str) -> Result<inference_api::engine::NormalLoaderType, String> {
    s.parse()
}

fn parse_diffusion_arch(s: &str) -> Result<inference_api::engine::DiffusionLoaderType, String> {
    s.parse()
}

fn parse_dtype(s: &str) -> Result<inference_api::engine::ModelDType, String> {
    s.parse()
}

/// Model type selection
#[derive(Subcommand, Clone)]
pub enum ModelType {
    /// Auto-detect model type (recommended)
    Auto {
        #[command(flatten)]
        model: ModelSourceOptions,

        #[command(flatten)]
        format: FormatOptions,

        #[command(flatten)]
        adapter: AdapterOptions,

        #[command(flatten)]
        quantization: QuantizationOptions,

        #[command(flatten)]
        device: DeviceOptions,

        #[command(flatten)]
        cache: CacheOptions,

        #[command(flatten)]
        multimodal: MultimodalOptions,
    },

    /// Text generation model with explicit configuration
    Text {
        #[command(flatten)]
        model: ModelSourceOptions,

        #[command(flatten)]
        format: FormatOptions,

        #[command(flatten)]
        adapter: AdapterOptions,

        #[command(flatten)]
        quantization: QuantizationOptions,

        #[command(flatten)]
        device: DeviceOptions,

        #[command(flatten)]
        cache: CacheOptions,
    },

    /// Multimodal model
    Multimodal {
        #[command(flatten)]
        model: ModelSourceOptions,

        #[command(flatten)]
        format: FormatOptions,

        #[command(flatten)]
        adapter: MultimodalAdapterOptions,

        #[command(flatten)]
        quantization: QuantizationOptions,

        #[command(flatten)]
        device: DeviceOptions,

        #[command(flatten)]
        cache: CacheOptions,

        #[command(flatten)]
        multimodal: MultimodalOptions,
    },

    /// Image generation model (diffusion)
    Diffusion {
        #[command(flatten)]
        model: ModelSourceOptions,

        /// Diffusion architecture: flux, flux-offloaded, hidream-o1, hidream-o1-dev, ideogram-4.6 or ideogram-4.6-int8
        #[arg(long, value_parser = parse_diffusion_arch, default_value = "flux")]
        diffusion_arch: inference_api::engine::DiffusionLoaderType,

        #[command(flatten)]
        device: DeviceOptions,
    },

    /// Speech synthesis model
    Speech {
        #[command(flatten)]
        model: ModelSourceOptions,

        #[command(flatten)]
        device: DeviceOptions,
    },

    /// Embedding model
    Embedding {
        #[command(flatten)]
        model: ModelSourceOptions,

        #[command(flatten)]
        format: FormatOptions,

        #[command(flatten)]
        quantization: QuantizationOptions,

        #[command(flatten)]
        device: DeviceOptions,

        #[command(flatten)]
        cache: CacheOptions,
    },
}

/// Global options that apply to all commands
#[derive(clap::Args, Clone, inference_json::FromJson)]
pub struct GlobalOptions {
    /// Random seed for reproducibility
    #[arg(long, global = true)]
    #[serde(default)]
    pub seed: Option<u64>,

    /// Log all requests and responses to this file
    #[arg(long, short, global = true)]
    #[serde(default)]
    pub log: Option<PathBuf>,

    /// Token source for Hugging Face authentication.
    /// Formats: `literal:<token>`, `env:<var>`, `path:<file>`, `cache`, `none`
    #[arg(long, default_value = "cache", global = true, value_parser = parse_token_source)]
    #[serde(default = "default_token_source")]
    pub token_source: TokenSource,

    /// Increase logging verbosity. Use -v for debug and -vv for trace-level internals.
    #[arg(short = 'v', long, global = true, action = clap::ArgAction::Count)]
    #[serde(default)]
    pub verbose: u8,
}

/// Runtime options for inference
#[derive(clap::Args, Clone, inference_json::FromJson)]
pub struct RuntimeOptions {
    /// Maximum concurrent sequences per model; each holds memory while it runs, so raise it for a busy shared server
    #[arg(long, default_value_t = DEFAULT_MAX_SEQS)]
    #[serde(default = "default_max_seqs")]
    pub max_seqs: usize,

    /// Maximum tokens processed in one paged-attention scheduler step [default: 4096, or the prompt chunk if longer]
    #[arg(long)]
    #[serde(default)]
    pub max_num_batched_tokens: Option<NonZeroUsize>,

    /// Keep the token embedding in VRAM; by default an untied one lives in pinned host memory the GPU reads over the bus
    #[arg(long)]
    #[serde(default)]
    pub no_embeddings_on_host: bool,

    /// Steer the model by a control vector file (llama.cpp's GGUF or a safetensors file, `direction.<layer>`):
    /// `FILE` or `FILE:SCALE` (scale 1 when none is given), repeatable, the scaled directions summed
    #[arg(long = "control-vector", value_name = "FILE[:SCALE]")]
    #[serde(default)]
    pub control_vectors: Vec<String>,

    /// Steer the model by a control vector derived on it from contrasting texts: `POSITIVE:NEGATIVE[:SCALE]`, two
    /// files of one text a line (`\n` for a newline in one), the lines pairing by number, as llama.cpp's
    /// `cvector-generator` reads them; derived once and cached. Repeatable
    #[arg(
        long = "control-vector-texts",
        value_name = "POSITIVE:NEGATIVE[:SCALE]"
    )]
    #[serde(default)]
    pub control_vector_texts: Vec<String>,

    /// Steer only layers START..=END (0-based) by the control vectors
    #[arg(long, num_args = 2, value_names = ["START", "END"])]
    #[serde(default)]
    pub control_vector_layer_range: Option<Vec<usize>>,

    /// A looped model's (Inkling 2's) loop guidance strength: the coda's input pushed away from the first pass's
    /// output by this much (LoopCD-Hidden; about 0.2 to 0.3 for generation), or with `--loop-guidance-logits` the
    /// adaptive strength's ceiling (0.5 is the authors' recipe)
    #[arg(long, value_name = "W")]
    #[serde(default)]
    pub loop_guidance: Option<f32>,

    /// Load a looped model for LoopCD-Logits: the coda also runs on the first pass's output (in KV slots of its own,
    /// about 11% slower decode) and loop guidance contrasts the two passes' logits
    #[arg(long)]
    #[serde(default)]
    pub loop_guidance_logits: bool,

    /// A looped model's (Inkling 2's) passes of its looped core, its trained count when unset: fewer decode faster and
    /// more think deeper; above the trained count only on a model trained over several (TML's varloop: 1 to 5)
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u64).range(1..))]
    #[serde(default)]
    pub loop_passes: Option<u64>,

    /// Keep MoE experts (GGUF or EXL3, on CUDA) in host memory and cache this many per layer on the GPU; the CPU runs
    /// a GGUF layer's other experts, and the GPU reads an EXL3 layer's over the bus
    #[arg(long, value_name = "EXPERTS")]
    #[serde(default)]
    pub moe_expert_cache: Option<usize>,

    /// CUDA prompt-token quantum used while decode is resident and for recurrent prefill batching [default: 512, or
    /// for MoE experts in host memory the longest chunk the expert cache leaves room for, up to 8192]
    #[arg(long)]
    #[serde(default)]
    pub max_prefill_chunk_tokens: Option<NonZeroUsize>,

    /// Maximum decode steps before a waiting prefill batch is admitted
    #[arg(long, default_value_t = default_max_decode_steps_before_prefill())]
    #[serde(default = "default_max_decode_steps_before_prefill")]
    pub max_decode_steps_before_prefill: NonZeroUsize,

    /// The longest a running decode should wait between tokens while prompts prefill, in milliseconds: prompt steps
    /// beside decodes are sized to it from the measured prefill rate, and decodes wait at most one of them (in place
    /// of the decode steps above). Unset: the fixed chunk and decode steps
    #[arg(long)]
    #[serde(default)]
    pub decode_latency_target_ms: Option<NonZeroU64>,

    /// Disable KV cache entirely
    #[arg(long)]
    #[serde(default)]
    pub no_kv_cache: bool,

    /// Number of prefix caches to hold (0 to disable)
    #[arg(long, default_value_t = 16)]
    #[serde(default = "default_prefix_cache_n")]
    pub prefix_cache_n: usize,

    /// Directory that keeps prefix cache entries on disk too, so long sessions (agent loops) survive eviction and
    /// restarts. Hybrid models on CUDA with paged attention.
    #[arg(long)]
    #[serde(default)]
    pub prefix_cache_dir: Option<PathBuf>,

    /// Most the prefix cache directory may hold, in GiB; the least recently used entries go first
    #[arg(long)]
    #[serde(default)]
    pub prefix_cache_disk_gib: Option<u64>,

    /// Host memory for prefix cache entries, in GiB: in front of `--prefix-cache-dir`, or on its own without one;
    /// default 8 (at most an eighth of the machine's memory), 0 keeps none in memory
    #[arg(long)]
    #[serde(default)]
    pub prefix_cache_ram_gib: Option<u64>,

    /// Tokens between a long prompt's recurrent checkpoints in the host prefix cache, so a request that diverges early
    /// in it (an edited earlier turn) redoes at most this many; default 16384, 0 keeps only the final ones
    #[arg(long)]
    #[serde(default)]
    pub prefix_cache_checkpoint_tokens: Option<usize>,

    /// Minutes a host prefix cache entry (in memory or on disk) outlives its last use, unless its request names a TTL (an Anthropic
    /// `cache_control` breakpoint: 5 minutes, or its `ttl`); default 60
    #[arg(long)]
    #[serde(default)]
    pub prefix_cache_disk_ttl_mins: Option<u64>,

    /// Custom chat template file (.json or .jinja)
    #[arg(long, short)]
    #[serde(default)]
    pub chat_template: Option<PathBuf>,

    /// Explicit JINJA template override
    #[arg(long, short)]
    #[serde(default)]
    pub jinja_explicit: Option<PathBuf>,

    /// Path to a MatFormer config (CSV/JSON describing available slices). See model card.
    #[arg(long)]
    #[serde(default)]
    pub matformer_config_path: Option<PathBuf>,

    /// MatFormer slice to load (must match a slice name in the config file).
    #[arg(long, requires = "matformer_config_path")]
    #[serde(default)]
    pub matformer_slice_name: Option<String>,

    /// Enable MTP speculative decoding with the head built into the model checkpoint.
    #[arg(long, conflicts_with = "mtp_model")]
    #[serde(default)]
    pub mtp: bool,

    /// MTP assistant model id or path.
    #[arg(long)]
    #[serde(default)]
    pub mtp_model: Option<String>,

    /// Number of MTP draft tokens to propose per target step; with `--mtp-auto-depth`, the most a step drafts.
    #[arg(long)]
    #[serde(default)]
    pub mtp_n_predict: Option<usize>,

    /// Draft the depth that has paid best so far each step, from acceptance and measured step time.
    #[arg(long)]
    #[serde(default)]
    pub mtp_auto_depth: bool,

    /// Draft a tree of --mtp-n-predict nodes, verified in one target forward, instead of a chain (drafters with a
    /// candidate selector, such as UBTree, on targets that verify trees).
    #[arg(long)]
    #[serde(default)]
    pub mtp_draft_tree: bool,

    /// Greedy verification also accepts an MTP draft whose logit is within this many nats of the target's top one
    /// (a near-tie), so output is no longer bit-exact greedy; off (0) by default.
    #[arg(long, value_name = "NATS")]
    #[serde(default)]
    pub mtp_greedy_tolerance: Option<f32>,

    /// MTP draft sampling policy. Auto uses probabilistic DFlash2 drafting when supported.
    #[arg(long, value_enum, default_value_t)]
    #[serde(default)]
    pub mtp_draft_sampling: MtpDraftSamplingArg,

    /// Weight type of the MTP assistant model, or of a built-in MTP head's draft-only lm_head copy, e.g. q5_0 or q8_0;
    /// unset, the model's ISQ (q8_0 for a GGUF's assistant model) and the built-in head drafts through the target's
    /// lm_head.
    #[arg(long)]
    #[serde(default)]
    pub mtp_draft_isq: Option<String>,

    /// A checkpoint directory (safetensors), or llama.cpp's GGUF of a DeepSeek V4 DSpark drafter, the built-in MTP
    /// head's weights load from in place of the model's own,
    /// e.g. an updated MTP module beside an older GGUF; implies --mtp.
    #[arg(long, conflicts_with = "mtp_model")]
    #[serde(default)]
    pub mtp_checkpoint: Option<PathBuf>,

    /// The draft head reads only this many of the target head's clusters a draft row (FlashHead): a smaller read for
    /// some acceptance, output unchanged; the clustering is made once per head (CUDA) and cached
    #[arg(long, value_name = "CLUSTERS")]
    #[serde(default)]
    pub mtp_draft_head_probes: Option<usize>,

    /// Path to an MCP client configuration JSON. Also reads `MCP_CONFIG_PATH` if unset.
    #[arg(long)]
    #[serde(default)]
    pub mcp_config: Option<PathBuf>,

    #[arg(skip)]
    #[serde(default)]
    pub agent: bool,

    #[arg(skip)]
    #[serde(default)]
    pub enable_search: bool,

    #[arg(skip)]
    #[serde(default)]
    pub search_embedding_model: Option<SearchEmbeddingModelArg>,

    #[cfg(feature = "code-execution")]
    #[arg(skip)]
    #[serde(default)]
    pub enable_code_execution: bool,

    #[cfg(feature = "code-execution")]
    #[arg(skip)]
    #[serde(default)]
    pub enable_shell: bool,

    #[cfg(feature = "code-execution")]
    #[arg(skip)]
    #[serde(default)]
    pub code_exec_python: Option<PathBuf>,

    #[cfg(feature = "code-execution")]
    #[arg(skip)]
    #[serde(default)]
    pub code_exec_timeout: Option<u64>,

    #[cfg(feature = "code-execution")]
    #[arg(skip)]
    #[serde(default)]
    pub code_exec_workdir: Option<PathBuf>,

    #[cfg(feature = "code-execution")]
    #[arg(skip)]
    #[serde(default)]
    pub shell_path: Option<PathBuf>,

    #[cfg(feature = "code-execution")]
    #[arg(skip)]
    #[serde(default)]
    pub shell_timeout: Option<u64>,

    #[cfg(feature = "code-execution")]
    #[arg(skip)]
    #[serde(default)]
    pub shell_workdir: Option<PathBuf>,

    #[cfg(feature = "code-execution")]
    #[arg(skip)]
    #[serde(default)]
    pub skills_dir: Option<PathBuf>,

    #[arg(skip)]
    #[serde(default, rename = "agent_permission", alias = "code_exec_permission")]
    pub code_exec_permission: CodeExecPermissionArg,
}

#[derive(clap::Args, Clone, Default)]
pub struct AgentCliOptions {
    /// Build a local agent: enables web search, Python code execution, and shell execution, runs the agentic
    /// tool loop with a per-session temp workdir. Equivalent to passing
    /// `--enable-search --enable-code-execution --enable-shell` together.
    #[arg(long, alias = "agentic")]
    pub agent: bool,

    /// Enable web search (requires embedding model)
    #[arg(long)]
    pub enable_search: bool,

    /// Search embedding model to use. Requires `--enable-search` or `--agent`.
    #[arg(long)]
    pub search_embedding_model: Option<SearchEmbeddingModelArg>,

    /// Enable Python code execution tool (WARNING: allows arbitrary code execution)
    #[cfg(feature = "code-execution")]
    #[arg(long)]
    pub enable_code_execution: bool,

    /// Enable shell execution tool (WARNING: allows arbitrary command execution)
    #[cfg(feature = "code-execution")]
    #[arg(long)]
    pub enable_shell: bool,

    /// Python interpreter path for code execution. Requires code execution to be on
    /// (via `--enable-code-execution` or `--agent`). Defaults to `python3`.
    #[cfg(feature = "code-execution")]
    #[arg(long)]
    pub code_exec_python: Option<PathBuf>,

    /// Code execution timeout in seconds (default: 60). Requires code execution to be on.
    #[cfg(feature = "code-execution")]
    #[arg(long)]
    pub code_exec_timeout: Option<u64>,

    /// Working directory for code execution. Defaults to a temp dir; use "." for cwd.
    /// Requires code execution to be on.
    #[cfg(feature = "code-execution")]
    #[arg(long)]
    pub code_exec_workdir: Option<PathBuf>,

    /// Shell executable path. Requires shell execution to be on. Defaults to /bin/sh.
    #[cfg(feature = "code-execution")]
    #[arg(long)]
    pub shell_path: Option<PathBuf>,

    /// Shell execution timeout in seconds (default: 600). Requires shell execution to be on.
    #[cfg(feature = "code-execution")]
    #[arg(long)]
    pub shell_timeout: Option<u64>,

    /// Root directory for per-session shell working directories. Defaults to temp dirs.
    #[cfg(feature = "code-execution")]
    #[arg(long)]
    pub shell_workdir: Option<PathBuf>,

    /// Directory for uploaded OpenAI-compatible Skills. Defaults to the system temp directory.
    #[cfg(feature = "code-execution")]
    #[arg(long)]
    pub skills_dir: Option<PathBuf>,

    /// Agent action permission mode.
    #[arg(long = "agent-permission", alias = "code-exec-permission", value_name = "PERMISSION", value_enum, default_value_t = CodeExecPermissionArg::Auto)]
    pub code_exec_permission: CodeExecPermissionArg,
}

impl AgentCliOptions {
    pub fn apply_to(self, runtime: &mut RuntimeOptions) {
        runtime.agent = self.agent;
        runtime.enable_search = self.enable_search;
        runtime.search_embedding_model = self.search_embedding_model;
        #[cfg(feature = "code-execution")]
        {
            runtime.enable_code_execution = self.enable_code_execution;
            runtime.enable_shell = self.enable_shell;
            runtime.code_exec_python = self.code_exec_python;
            runtime.code_exec_timeout = self.code_exec_timeout;
            runtime.code_exec_workdir = self.code_exec_workdir;
            runtime.shell_path = self.shell_path;
            runtime.shell_timeout = self.shell_timeout;
            runtime.shell_workdir = self.shell_workdir;
            runtime.skills_dir = self.skills_dir;
        }
        runtime.code_exec_permission = self.code_exec_permission;
    }
}

#[derive(clap::Args, Clone, Default)]
pub struct BenchRuntimeOptions {
    /// Disable KV cache entirely
    #[arg(long)]
    pub no_kv_cache: bool,

    /// Path to a MatFormer config (CSV/JSON describing available slices). See model card.
    #[arg(long)]
    pub matformer_config_path: Option<PathBuf>,

    /// MatFormer slice to load (must match a slice name in the config file).
    #[arg(long, requires = "matformer_config_path")]
    pub matformer_slice_name: Option<String>,

    /// Enable MTP speculative decoding with the head built into the model checkpoint.
    #[arg(long, conflicts_with = "mtp_model")]
    pub mtp: bool,

    /// MTP assistant model id or path.
    #[arg(long)]
    pub mtp_model: Option<String>,

    /// Number of MTP draft tokens to propose per target step; with `--mtp-auto-depth`, the most a step drafts.
    #[arg(long)]
    pub mtp_n_predict: Option<usize>,

    /// Draft the depth that has paid best so far each step, from acceptance and measured step time.
    #[arg(long)]
    pub mtp_auto_depth: bool,

    /// Draft a tree of --mtp-n-predict nodes, verified in one target forward, instead of a chain (drafters with a
    /// candidate selector, such as UBTree, on targets that verify trees).
    #[arg(long)]
    pub mtp_draft_tree: bool,

    /// Greedy verification also accepts an MTP draft whose logit is within this many nats of the target's top one
    /// (a near-tie), so output is no longer bit-exact greedy; off (0) by default.
    #[arg(long, value_name = "NATS")]
    pub mtp_greedy_tolerance: Option<f32>,

    /// MTP draft sampling policy. Auto uses probabilistic DFlash2 drafting when supported.
    #[arg(long, value_enum, default_value_t)]
    pub mtp_draft_sampling: MtpDraftSamplingArg,

    /// Weight type of the MTP assistant model, or of a built-in MTP head's draft-only lm_head copy, e.g. q5_0 or q8_0;
    /// unset, the model's ISQ (q8_0 for a GGUF's assistant model) and the built-in head drafts through the target's
    /// lm_head.
    #[arg(long)]
    pub mtp_draft_isq: Option<String>,

    /// A checkpoint directory (safetensors), or llama.cpp's GGUF of a DeepSeek V4 DSpark drafter, the built-in MTP
    /// head's weights load from in place of the model's own;
    /// implies --mtp.
    #[arg(long, conflicts_with = "mtp_model")]
    pub mtp_checkpoint: Option<PathBuf>,

    /// The draft head reads only this many of the target head's clusters a draft row (FlashHead)
    #[arg(long, value_name = "CLUSTERS")]
    pub mtp_draft_head_probes: Option<usize>,

    /// Keep MoE experts (GGUF or EXL3, on CUDA) in host memory and cache this many per layer on the GPU; the CPU runs
    /// a GGUF layer's other experts, and the GPU reads an EXL3 layer's over the bus
    #[arg(long, value_name = "EXPERTS")]
    pub moe_expert_cache: Option<usize>,

    /// Steer the model by a control vector file (llama.cpp's GGUF or a safetensors file, `direction.<layer>`):
    /// `FILE` or `FILE:SCALE` (scale 1 when none is given), repeatable, the scaled directions summed
    #[arg(long = "control-vector", value_name = "FILE[:SCALE]")]
    pub control_vectors: Vec<String>,

    /// Steer the model by a control vector derived on it from contrasting texts: `POSITIVE:NEGATIVE[:SCALE]`, two
    /// files of one text a line (`\n` for a newline in one), the lines pairing by number, as llama.cpp's
    /// `cvector-generator` reads them; derived once and cached. Repeatable
    #[arg(
        long = "control-vector-texts",
        value_name = "POSITIVE:NEGATIVE[:SCALE]"
    )]
    pub control_vector_texts: Vec<String>,

    /// Steer only layers START..=END (0-based) by the control vectors
    #[arg(long, num_args = 2, value_names = ["START", "END"])]
    pub control_vector_layer_range: Option<Vec<usize>>,

    /// A looped model's (Inkling 2's) loop guidance strength (LoopCD-Hidden; about 0.2 to 0.3 for generation), or
    /// with `--loop-guidance-logits` the adaptive strength's ceiling (0.5 is the authors' recipe)
    #[arg(long, value_name = "W")]
    pub loop_guidance: Option<f32>,

    /// Load a looped model for LoopCD-Logits (the coda also runs on the first pass's output; about 11% slower decode)
    #[arg(long)]
    pub loop_guidance_logits: bool,

    /// A looped model's (Inkling 2's) passes of its looped core, its trained count when unset (more than trained only
    /// on a varloop model)
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u64).range(1..))]
    pub loop_passes: Option<u64>,
}

/// The HF config overrides with `--loop-guidance-logits` and `--loop-passes` merged in.
pub fn loop_overrides(
    overrides: Option<inference_api::engine::HfConfigOverrides>,
    logits: bool,
    passes: Option<u64>,
) -> Option<inference_api::engine::HfConfigOverrides> {
    inference_api::engine::HfConfigOverrides::with_loop(overrides, logits, passes)
}

/// `--control-vector` values, the layer range and `--loop-guidance` as the engine's control vectors: `FILE:SCALE`
/// splits at the last colon only where what follows is a number, so a path with colons stays whole.
pub fn control_vectors(
    files: &[String],
    texts: &[String],
    range: Option<&[usize]>,
    loop_guidance: Option<f32>,
) -> anyhow::Result<Option<inference_api::operations::ControlVectors>> {
    if files.is_empty() && texts.is_empty() && loop_guidance.is_none() {
        return Ok(None);
    }
    let lines = |path: &str| -> anyhow::Result<Vec<String>> {
        Ok(std::fs::read_to_string(path)
            .map_err(|error| anyhow::anyhow!("reading `{path}`: {error}"))?
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| line.replace("\\n", "\n"))
            .collect())
    };
    let derived = texts
        .iter()
        .map(|spec| {
            let mut parts = spec.splitn(3, ':');
            let (Some(positive), Some(negative)) = (parts.next(), parts.next()) else {
                anyhow::bail!("`--control-vector-texts {spec}` is not POSITIVE:NEGATIVE[:SCALE]");
            };
            let scale = match parts.next() {
                Some(scale) => scale.parse().map_err(|_| {
                    anyhow::anyhow!("`--control-vector-texts {spec}`: `{scale}` is no scale")
                })?,
                None => 1.0,
            };
            Ok(inference_api::operations::DerivedControlVector {
                positive: lines(positive)?,
                negative: lines(negative)?,
                scale,
                method: None,
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let files = files
        .iter()
        .map(|file| match file.rsplit_once(':') {
            Some((path, scale)) if !path.is_empty() && scale.parse::<f32>().is_ok() => {
                inference_api::operations::ControlVectorFile {
                    path: path.to_string(),
                    scale: scale.parse().expect("checked above"),
                }
            }
            _ => inference_api::operations::ControlVectorFile {
                path: file.clone(),
                scale: 1.0,
            },
        })
        .collect();
    Ok(Some(inference_api::operations::ControlVectors {
        files,
        derived,
        layer_range: range.and_then(|r| Some([*r.first()?, *r.get(1)?])),
        loop_guidance,
    }))
}

impl BenchRuntimeOptions {
    pub fn matformer_selection(&self) -> MatformerSelection {
        MatformerSelection {
            config_path: self.matformer_config_path.clone(),
            slice_name: self.matformer_slice_name.clone(),
        }
    }
}

/// Search embedding model options
#[derive(Clone, Copy, ValueEnum, inference_json::FromJson)]
#[serde(rename_all = "kebab-case")]
pub enum SearchEmbeddingModelArg {
    EmbeddingGemma,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, inference_json::FromJson)]
#[serde(rename_all = "kebab-case")]
pub enum MtpDraftSamplingArg {
    #[default]
    Auto,
    Greedy,
    Probabilistic,
}

impl From<MtpDraftSamplingArg> for inference_api::engine::MtpDraftSampling {
    fn from(value: MtpDraftSamplingArg) -> Self {
        match value {
            MtpDraftSamplingArg::Auto => Self::Auto,
            MtpDraftSamplingArg::Greedy => Self::Greedy,
            MtpDraftSamplingArg::Probabilistic => Self::Probabilistic,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, inference_json::FromJson)]
#[serde(rename_all = "kebab-case")]
pub enum CodeExecPermissionArg {
    #[default]
    Auto,
    Ask,
    Deny,
}

/// Tuning profile options
#[derive(Clone, Copy, ValueEnum)]
pub enum TuneProfileArg {
    Quality,
    Balanced,
    Fast,
}

/// Selection of a MatFormer slice (config file + named slice). Used by loaders for
/// models like Gemma 3n that support elastic sizing.
#[derive(Clone, Default)]
pub struct MatformerSelection {
    pub config_path: Option<PathBuf>,
    pub slice_name: Option<String>,
}

impl RuntimeOptions {
    pub fn matformer_selection(&self) -> MatformerSelection {
        MatformerSelection {
            config_path: self.matformer_config_path.clone(),
            slice_name: self.matformer_slice_name.clone(),
        }
    }
}

impl From<TuneProfileArg> for inference_api::system::TuneProfile {
    fn from(value: TuneProfileArg) -> Self {
        match value {
            TuneProfileArg::Quality => inference_api::system::TuneProfile::Quality,
            TuneProfileArg::Balanced => inference_api::system::TuneProfile::Balanced,
            TuneProfileArg::Fast => inference_api::system::TuneProfile::Fast,
        }
    }
}

impl From<SearchEmbeddingModelArg> for inference_api::engine::SearchEmbeddingModel {
    fn from(value: SearchEmbeddingModelArg) -> Self {
        match value {
            SearchEmbeddingModelArg::EmbeddingGemma => {
                inference_api::engine::SearchEmbeddingModel::EmbeddingGemma300M
            }
        }
    }
}

impl From<CodeExecPermissionArg> for inference_api::engine::CodeExecutionPermission {
    fn from(value: CodeExecPermissionArg) -> Self {
        match value {
            CodeExecPermissionArg::Auto => inference_api::engine::CodeExecutionPermission::Auto,
            CodeExecPermissionArg::Ask => inference_api::engine::CodeExecutionPermission::Ask,
            CodeExecPermissionArg::Deny => inference_api::engine::CodeExecutionPermission::Deny,
        }
    }
}

impl From<CodeExecPermissionArg> for inference_api::engine::AgentPermission {
    fn from(value: CodeExecPermissionArg) -> Self {
        match value {
            CodeExecPermissionArg::Auto => inference_api::engine::AgentPermission::Auto,
            CodeExecPermissionArg::Ask => inference_api::engine::AgentPermission::Ask,
            CodeExecPermissionArg::Deny => inference_api::engine::AgentPermission::Deny,
        }
    }
}

impl Default for GlobalOptions {
    fn default() -> Self {
        Self {
            seed: None,
            log: None,
            token_source: TokenSource::CacheToken,
            verbose: 0,
        }
    }
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            max_seqs: DEFAULT_MAX_SEQS,
            max_num_batched_tokens: None,
            no_embeddings_on_host: false,
            control_vectors: Vec::new(),
            control_vector_texts: Vec::new(),
            control_vector_layer_range: None,
            loop_guidance: None,
            loop_guidance_logits: false,
            loop_passes: None,
            moe_expert_cache: None,
            max_prefill_chunk_tokens: None,
            max_decode_steps_before_prefill: default_max_decode_steps_before_prefill(),
            decode_latency_target_ms: None,
            no_kv_cache: false,
            prefix_cache_n: 16,
            prefix_cache_dir: None,
            prefix_cache_disk_gib: None,
            prefix_cache_ram_gib: None,
            prefix_cache_checkpoint_tokens: None,
            prefix_cache_disk_ttl_mins: None,
            chat_template: None,
            jinja_explicit: None,
            matformer_config_path: None,
            matformer_slice_name: None,
            mtp: false,
            mtp_checkpoint: None,
            mtp_draft_head_probes: None,
            mtp_model: None,
            mtp_n_predict: None,
            mtp_auto_depth: false,
            mtp_draft_tree: false,
            mtp_greedy_tolerance: None,
            mtp_draft_sampling: MtpDraftSamplingArg::default(),
            mtp_draft_isq: None,
            mcp_config: None,
            agent: false,
            enable_search: false,
            search_embedding_model: None,
            #[cfg(feature = "code-execution")]
            enable_code_execution: false,
            #[cfg(feature = "code-execution")]
            enable_shell: false,
            #[cfg(feature = "code-execution")]
            code_exec_python: None,
            #[cfg(feature = "code-execution")]
            code_exec_timeout: None,
            #[cfg(feature = "code-execution")]
            code_exec_workdir: None,
            #[cfg(feature = "code-execution")]
            shell_path: None,
            #[cfg(feature = "code-execution")]
            shell_timeout: None,
            #[cfg(feature = "code-execution")]
            shell_workdir: None,
            #[cfg(feature = "code-execution")]
            skills_dir: None,
            code_exec_permission: CodeExecPermissionArg::Auto,
        }
    }
}

fn parse_token_source(s: &str) -> Result<TokenSource, String> {
    s.parse()
}

fn default_token_source() -> TokenSource {
    TokenSource::CacheToken
}

fn default_max_seqs() -> usize {
    DEFAULT_MAX_SEQS
}

fn default_max_decode_steps_before_prefill() -> NonZeroUsize {
    NonZeroUsize::new(DEFAULT_MAX_DECODE_STEPS_BEFORE_PREFILL).unwrap()
}

fn default_prefix_cache_n() -> usize {
    16
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;
    use std::{fs, path::Path};

    use super::*;

    fn resolve_default_command(command: &str, args: &[&str]) -> anyhow::Result<ModelType> {
        let cli = Cli::try_parse_from(
            ["inference", command]
                .into_iter()
                .chain(args.iter().copied()),
        )?;
        let (model_type, default_model) = match cli.command {
            Command::Run {
                model_type,
                default_model,
                ..
            }
            | Command::Serve {
                model_type,
                default_model,
                ..
            }
            | Command::Bench {
                model_type,
                default_model,
                ..
            } => (model_type, default_model),
            _ => unreachable!(),
        };
        resolve_model_type(model_type, default_model)
    }

    #[test]
    fn every_command_parses_without_flag_clashes() {
        Cli::command().debug_assert();
    }

    #[test]
    fn agent_takes_run_model_options_or_a_server() {
        let cli = Cli::try_parse_from([
            "inference",
            "agent",
            "-m",
            "org/model",
            "--cpu",
            "-p",
            "fix it",
        ])
        .unwrap();
        let Command::Agent { coder, .. } = cli.command else {
            unreachable!()
        };
        assert_eq!(coder.prompt.as_deref(), Some("fix it"));
        let cli = Cli::try_parse_from([
            "inference",
            "agent",
            "--url",
            "http://host:1234",
            "--continue",
        ])
        .unwrap();
        let Command::Agent { coder, .. } = cli.command else {
            unreachable!()
        };
        assert!(coder.continue_session && coder.url.is_some());
    }

    fn resolve_run(args: &[&str]) -> anyhow::Result<ModelType> {
        resolve_default_command("run", args)
    }

    fn resolve_run_error(args: &[&str]) -> anyhow::Error {
        match resolve_run(args) {
            Ok(_) => panic!("expected model resolution to fail"),
            Err(error) => error,
        }
    }

    #[test]
    fn quantized_file_infers_gguf_and_local_root() {
        let filename = format!("inference-{}.GGUF", uuid::Uuid::new_v4());
        fs::write(&filename, []).unwrap();
        let resolved = resolve_run(&["-f", &filename]).unwrap();
        let ModelType::Auto { model, format, .. } = resolved else {
            panic!("expected auto model");
        };
        assert_eq!(model.model_id, ".");
        assert_eq!(format.format, Some(ModelFormat::Gguf));
        assert_eq!(format.quantized_file.as_deref(), Some(filename.as_str()));
        assert!(format.direct_file_only);
        fs::remove_file(filename).unwrap();
    }

    #[test]
    fn direct_gguf_shorthand_is_shared_by_run_serve_and_bench() {
        let root = std::env::temp_dir().join(format!("inference-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(root.join("weights")).unwrap();
        let model_path = root.join("weights/model.gguf");
        fs::write(&model_path, []).unwrap();
        let model_path = model_path.to_string_lossy();
        for command in ["run", "serve", "bench"] {
            let resolved = resolve_default_command(command, &["-f", &model_path]).unwrap();
            let ModelType::Auto { model, format, .. } = resolved else {
                panic!("expected auto model");
            };
            assert_eq!(Path::new(&model.model_id), root.join("weights"));
            assert_eq!(format.format, Some(ModelFormat::Gguf));
            assert_eq!(format.quantized_file.as_deref(), Some("model.gguf"));
            assert!(format.direct_file_only);
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn direct_gguf_shorthand_rebases_an_explicit_projector() {
        let root = std::env::temp_dir().join(format!("inference-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(root.join("weights")).unwrap();
        let model_path = root.join("weights/model.gguf");
        let projector_path = root.join("weights/mmproj-BF16.gguf");
        fs::write(&model_path, []).unwrap();
        fs::write(&projector_path, []).unwrap();
        let model_path = model_path.to_string_lossy();
        for command in ["run", "serve", "bench"] {
            let resolved = resolve_default_command(
                command,
                &["-f", &model_path, "--mmproj", "mmproj-BF16.gguf"],
            )
            .unwrap();
            let ModelType::Auto { model, format, .. } = resolved else {
                panic!("expected auto model");
            };
            assert_eq!(Path::new(&model.model_id), root.join("weights"));
            assert_eq!(format.quantized_file.as_deref(), Some("model.gguf"));
            assert_eq!(format.mmproj.as_deref(), Some("mmproj-BF16.gguf"));
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn direct_text_gguf_accepts_dynamic_lora_options() {
        let root = std::env::temp_dir().join(format!("inference-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let model_path = root.join("model.gguf");
        fs::write(&model_path, []).unwrap();

        let resolved = resolve_run(&[
            "-f",
            &model_path.to_string_lossy(),
            "--lora",
            "code=org/code-lora",
            "--lora-max-rank",
            "64",
        ])
        .unwrap();
        let ModelType::Auto {
            format, adapter, ..
        } = resolved
        else {
            panic!("expected auto model");
        };
        assert_eq!(format.format, Some(ModelFormat::Gguf));
        assert!(format.mmproj.is_none());
        assert_eq!(adapter.lora.len(), 1);
        assert_eq!(adapter.lora[0].alias, "code");
        assert_eq!(adapter.lora[0].source, "org/code-lora");
        assert_eq!(adapter.lora_max_rank, 64);

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn direct_gguf_shorthand_preserves_a_cross_directory_projector() {
        let root = PathBuf::from(format!(".inference-rs-test-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(root.join("weights")).unwrap();
        fs::create_dir_all(root.join("projectors")).unwrap();
        let model_path = root.join("weights/model.gguf");
        let projector_path = root.join("projectors/mmproj-BF16.gguf");
        fs::write(&model_path, []).unwrap();
        fs::write(&projector_path, []).unwrap();

        let resolved = resolve_run(&[
            "-f",
            &model_path.to_string_lossy(),
            "--mmproj",
            &projector_path.to_string_lossy(),
        ])
        .unwrap();
        let ModelType::Auto { format, .. } = resolved else {
            panic!("expected auto model");
        };
        let expected_projector = std::env::current_dir().unwrap().join(&projector_path);
        assert_eq!(
            format.mmproj.as_deref(),
            Some(expected_projector.to_string_lossy().as_ref())
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn quantized_shards_derive_common_parent() {
        let root = std::env::temp_dir().join(format!("inference-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let first = root.join("model-00001.gguf");
        let second = root.join("model-00002.GGUF");
        fs::write(&first, []).unwrap();
        fs::write(&second, []).unwrap();
        let files = format!("{}; {}", first.display(), second.display());
        let resolved = resolve_run(&["-f", &files]).unwrap();
        let ModelType::Auto { model, format, .. } = resolved else {
            panic!("expected auto model");
        };
        assert_eq!(Path::new(&model.model_id), root);
        assert_eq!(
            format.quantized_file.as_deref(),
            Some("model-00001.gguf;model-00002.GGUF")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn quantized_shards_without_model_require_common_parent() {
        let root = std::env::temp_dir().join(format!("inference-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(root.join("one")).unwrap();
        fs::create_dir_all(root.join("two")).unwrap();
        let first = root.join("one/model-1.gguf");
        let second = root.join("two/model-2.gguf");
        fs::write(&first, []).unwrap();
        fs::write(&second, []).unwrap();
        let files = format!("{};{}", first.display(), second.display());
        let error = resolve_run_error(&["-f", &files]);
        assert!(error.to_string().contains("one parent directory"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn direct_gguf_shorthand_rejects_a_missing_local_file() {
        let missing =
            std::env::temp_dir().join(format!("inference-{}/model.gguf", uuid::Uuid::new_v4()));
        let error = resolve_run_error(&["-f", &missing.to_string_lossy()]);
        assert!(
            error
                .to_string()
                .contains("does not exist or is not a file")
        );
    }

    #[test]
    fn remote_quantized_file_infers_ggml() {
        let resolved = resolve_run(&["-m", "org/model", "-f", "model.GGML"]).unwrap();
        let ModelType::Auto { model, format, .. } = resolved else {
            panic!("expected auto model");
        };
        assert_eq!(model.model_id, "org/model");
        assert_eq!(format.format, Some(ModelFormat::Ggml));
    }

    #[test]
    fn mmproj_implies_gguf_for_unknown_main_suffix() {
        let resolved = resolve_run(&[
            "-m",
            "org/model",
            "-f",
            "model.bin",
            "--mmproj",
            "mmproj.gguf",
        ])
        .unwrap();
        let ModelType::Auto { format, .. } = resolved else {
            panic!("expected auto model");
        };
        assert_eq!(format.format, Some(ModelFormat::Gguf));
    }

    #[test]
    fn mmproj_rejects_an_explicit_non_gguf_format() {
        let error = resolve_run_error(&[
            "-m",
            "org/model",
            "--format",
            "ggml",
            "-f",
            "model.ggml",
            "--mmproj",
            "mmproj.gguf",
        ]);
        assert!(error.to_string().contains("requires GGUF"));
    }

    #[test]
    fn format_inference_rejects_mixed_or_unknown_files() {
        let mixed = resolve_run_error(&["-m", "org/model", "-f", "a.gguf;b.ggml"]);
        assert!(mixed.to_string().contains("mixed GGUF and GGML"));

        let unknown = resolve_run_error(&["-m", "org/model", "-f", "model.bin"]);
        assert!(unknown.to_string().contains("Cannot infer model format"));
    }

    #[test]
    fn explicit_format_rejects_contradictory_suffix() {
        let error = resolve_run_error(&["-m", "org/model", "--format", "gguf", "-f", "model.ggml"]);
        assert!(error.to_string().contains("conflicts"));
    }

    #[test]
    fn explicit_ggml_preserves_legacy_bin_filenames() {
        let resolved =
            resolve_run(&["-m", "org/model", "--format", "ggml", "-f", "model.bin"]).unwrap();
        let ModelType::Auto { format, .. } = resolved else {
            panic!("expected auto model");
        };
        assert_eq!(format.format, Some(ModelFormat::Ggml));
        assert_eq!(format.quantized_file.as_deref(), Some("model.bin"));
    }

    #[test]
    fn explicit_model_type_also_infers_format() {
        let resolved = resolve_run(&["auto", "-m", "org/model", "-f", "model.gguf"]).unwrap();
        let ModelType::Auto { format, .. } = resolved else {
            panic!("expected auto model");
        };
        assert_eq!(format.format, Some(ModelFormat::Gguf));
    }

    #[test]
    fn model_id_is_still_required_without_a_quantized_file() {
        let error = resolve_run_error(&[]);
        assert!(error.to_string().contains("--model-id"));

        let resolved = resolve_run(&["-m", "org/plain"]).unwrap();
        let ModelType::Auto { model, format, .. } = resolved else {
            panic!("expected auto model");
        };
        assert_eq!(model.model_id, "org/plain");
        assert_eq!(format.format, None);
    }

    #[test]
    fn parses_hf_config_overrides_and_max_model_len() {
        let resolved = resolve_run(&[
            "-m",
            "org/model",
            "--hf-overrides",
            r#"{"text_config":{"rope_parameters":{"rope_type":"yarn","factor":4.0}}}"#,
            "--max-model-len",
            "131072",
        ])
        .unwrap();
        let ModelType::Auto { model, .. } = resolved else {
            panic!("expected auto model");
        };

        assert_eq!(model.max_model_len, Some(131072));
        let overrides = model.hf_overrides.unwrap();
        assert_eq!(
            overrides.as_value()["text_config"]["rope_parameters"]["rope_type"],
            "yarn"
        );
    }

    #[test]
    fn rejects_zero_max_model_len() {
        assert!(resolve_run(&["-m", "org/model", "--max-model-len", "0"]).is_err());
    }

    #[test]
    fn run_parses_explicit_lora_preloads_and_request_selection() {
        let cli = Cli::try_parse_from([
            "inference",
            "run",
            "-m",
            "org/base",
            "--enable-lora",
            "--lora",
            "code=org/code-lora",
            "--lora",
            "math=./math-lora",
            "--adapter",
            "code",
        ])
        .unwrap();

        let Command::Run {
            default_model,
            adapter,
            ..
        } = cli.command
        else {
            panic!("expected run command");
        };
        assert_eq!(adapter.as_deref(), Some("code"));
        assert!(default_model.adapter.enable_lora);
        assert_eq!(default_model.adapter.lora.len(), 2);
        assert_eq!(default_model.adapter.lora[1].alias, "math");
    }

    #[test]
    fn run_parses_reasoning_effort() {
        let cli = Cli::try_parse_from([
            "inference",
            "run",
            "-m",
            "org/base",
            "--reasoning-effort",
            "XHIGH",
        ])
        .unwrap();

        let Command::Run {
            reasoning_effort, ..
        } = cli.command
        else {
            panic!("expected run command");
        };
        assert_eq!(reasoning_effort, Some(ReasoningEffort::XHigh));
    }

    #[test]
    fn auto_lora_parses_multimodal_limits() {
        let cli = Cli::try_parse_from([
            "inference",
            "serve",
            "-m",
            "Qwen/Qwen3.6-35B-A3B",
            "--enable-lora",
            "--max-edge",
            "2048",
            "--max-num-images",
            "5",
            "--max-image-length",
            "1536",
        ])
        .unwrap();

        let Command::Serve { default_model, .. } = cli.command else {
            panic!("expected serve command");
        };
        assert!(default_model.adapter.enable_lora);
        assert_eq!(default_model.multimodal.max_edge, Some(2048));
        assert_eq!(default_model.multimodal.max_num_images, Some(5));
        assert_eq!(default_model.multimodal.max_image_length, Some(1536));
    }

    #[test]
    fn lora_preload_requires_an_explicit_alias() {
        let result = Cli::try_parse_from([
            "inference",
            "run",
            "-m",
            "org/base",
            "--lora",
            "org/code-lora",
        ]);
        let error = match result {
            Ok(_) => panic!("expected an invalid LoRA preload"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("expected ALIAS=SOURCE"));
    }

    #[test]
    fn explicit_multimodal_accepts_dynamic_lora_options() {
        let cli = Cli::try_parse_from([
            "inference",
            "serve",
            "multimodal",
            "-m",
            "org/vision-model",
            "--lora",
            "code=org/code-lora",
        ])
        .unwrap();

        let Command::Serve {
            model_type: Some(ModelType::Multimodal { adapter, .. }),
            ..
        } = cli.command
        else {
            panic!("expected explicit multimodal model");
        };
        assert_eq!(adapter.lora.len(), 1);
        assert_eq!(adapter.lora[0].alias, "code");
        assert_eq!(adapter.lora[0].source, "org/code-lora");
    }

    #[test]
    fn explicit_multimodal_help_lists_the_lora_options() {
        let help = match Cli::try_parse_from(["inference", "serve", "multimodal", "--help"]) {
            Ok(_) => panic!("expected help output"),
            Err(error) => error.to_string(),
        };

        assert!(help.contains("--lora"));
        assert!(help.contains("--enable-lora"));
    }

    #[test]
    fn mtp_draft_sampling_defaults_to_auto_and_accepts_explicit_modes() {
        let cli = Cli::try_parse_from([
            "inference",
            "serve",
            "-m",
            "org/target",
            "--mtp-model",
            "org/draft",
        ])
        .unwrap();
        let Command::Serve { runtime, .. } = cli.command else {
            panic!("expected serve command");
        };
        assert_eq!(
            crate::commands::serve::mtp_spec(crate::commands::serve::MtpFlags {
                builtin: runtime.mtp,
                model: runtime.mtp_model.clone(),
                n_predict: runtime.mtp_n_predict,
                auto_depth: runtime.mtp_auto_depth,
                draft_tree: runtime.mtp_draft_tree,
                draft_sampling: runtime.mtp_draft_sampling,
                draft_isq: runtime.mtp_draft_isq.clone(),
                greedy_tolerance: runtime.mtp_greedy_tolerance,
                checkpoint: runtime.mtp_checkpoint.clone(),
                draft_head_probes: runtime.mtp_draft_head_probes,
            })
            .expect("missing MTP spec")
            .draft_sampling,
            inference_api::engine::MtpDraftSampling::Auto
        );

        let cli = Cli::try_parse_from([
            "inference",
            "serve",
            "-m",
            "org/target",
            "--mtp-model",
            "org/draft",
            "--mtp-draft-sampling",
            "probabilistic",
        ])
        .unwrap();
        let Command::Serve { runtime, .. } = cli.command else {
            panic!("expected serve command");
        };
        assert_eq!(
            crate::commands::serve::mtp_spec(crate::commands::serve::MtpFlags {
                builtin: runtime.mtp,
                model: runtime.mtp_model.clone(),
                n_predict: runtime.mtp_n_predict,
                auto_depth: runtime.mtp_auto_depth,
                draft_tree: runtime.mtp_draft_tree,
                draft_sampling: runtime.mtp_draft_sampling,
                draft_isq: runtime.mtp_draft_isq.clone(),
                greedy_tolerance: runtime.mtp_greedy_tolerance,
                checkpoint: runtime.mtp_checkpoint.clone(),
                draft_head_probes: runtime.mtp_draft_head_probes,
            })
            .expect("missing MTP spec")
            .draft_sampling,
            inference_api::engine::MtpDraftSampling::Probabilistic
        );

        let cli = Cli::try_parse_from([
            "inference",
            "serve",
            "-m",
            "org/target",
            "--mtp-model",
            "org/draft",
            "--mtp-draft-sampling",
            "greedy",
        ])
        .unwrap();
        let Command::Serve { runtime, .. } = cli.command else {
            panic!("expected serve command");
        };
        assert_eq!(
            crate::commands::serve::mtp_spec(crate::commands::serve::MtpFlags {
                builtin: runtime.mtp,
                model: runtime.mtp_model.clone(),
                n_predict: runtime.mtp_n_predict,
                auto_depth: runtime.mtp_auto_depth,
                draft_tree: runtime.mtp_draft_tree,
                draft_sampling: runtime.mtp_draft_sampling,
                draft_isq: runtime.mtp_draft_isq.clone(),
                greedy_tolerance: runtime.mtp_greedy_tolerance,
                checkpoint: runtime.mtp_checkpoint.clone(),
                draft_head_probes: runtime.mtp_draft_head_probes,
            })
            .expect("missing MTP spec")
            .draft_sampling,
            inference_api::engine::MtpDraftSampling::Greedy
        );
        assert_eq!(
            RuntimeOptions::default().mtp_draft_sampling,
            MtpDraftSamplingArg::Auto
        );
    }
}
