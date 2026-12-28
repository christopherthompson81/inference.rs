//! The op matrix (`inference_tensor::op_matrix`) over tiny image/video diffusion models (HiDream-O1 generation,
//! HiDream-O1 edit, HiDream-O1 GGUF, FLUX AutoEncoder, Wan CLIP image encoder, and WorldStereo Wan transformer +
//! ControlNet) on CPU, CUDA, and Vulkan in F32, BF16, and F16.

use std::path::Path;
use std::sync::Arc;

use base64::Engine as _;
use inference::{
    ImageEditRequest, ImageGenerationRequest, ImageGenerationResponseFormat, ModelBuilder,
    ModelDType,
};
use inference_models_diffusion::flux::autoencoder::{AutoEncoder, Config as FluxAutoEncoderConfig};
use inference_models_diffusion::wan::clip::WanImageEncoder;
use inference_models_diffusion::wan::transformer::{
    StepInputs, WanConfig, WorldStereoConfig, WorldStereoTransformer,
};
use inference_nn::vision::clip::{Activation as ClipActivation, ClipConfig};
use inference_quant::ShardedSafeTensors;
use inference_tensor::op_matrix::{Case, Entry, Inputs};
use inference_tensor::{DType, Device, Module as _, Tensor};

#[path = "../../support/hidream_o1_tiny.rs"]
mod hidream;

use super::{
    BASELINE_FACTOR, SeededWeights, check_matrix, device_name, exact_cpu, model_dtype, runtime,
    seeded_input,
};

const PROMPT: &str = "a small red cube on a table";
const SEED: u64 = 7;
// a standard deviation of e^-30
const NARROW_LOG_VARIANCE: f32 = -60.0;
// HiDream returns 8-bit RGB images (1/255 ~= 3.9e-3 per pixel); tolerate 1-LSB rounding in F32/F16
const HIDREAM_MIN_F32_TOL: f32 = 8e-3;
const HIDREAM_MIN_F16_TOL: f32 = 1.5e-2;
const HIDREAM_MIN_BF16_TOL: f32 = 3e-2;
const MIN_F32_TOL: f32 = 2e-3;
const MIN_F16_TOL: f32 = 5e-3;
const MIN_BF16_TOL: f32 = 2e-2;

fn decode_rgb_tensor(choice: &inference_api::response::ImageChoice) -> anyhow::Result<Tensor> {
    let b64 = choice.b64_json.as_deref().expect("a base64 image");
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64)?;
    let img = image::load_from_memory(&bytes)?.to_rgb8();
    let (w, h) = img.dimensions();
    let data: Vec<f32> = img
        .into_raw()
        .into_iter()
        .map(|b| f32::from(b) / 255.0)
        .collect();
    Ok(Tensor::from_vec(
        data,
        (h as usize, w as usize * 3),
        &Device::Cpu,
    )?)
}

fn reference_image() -> image::DynamicImage {
    let img = image::RgbImage::from_fn(96, 64, |x, y| {
        image::Rgb([(x * 3 % 251) as u8, (y * 5 % 241) as u8, 128])
    });
    image::DynamicImage::ImageRgb8(img)
}

fn run_hidream(
    rt: &tokio::runtime::Runtime,
    path: &Path,
    edit: bool,
    i: &Inputs,
) -> inference_tensor::Result<Tensor> {
    let (device, dtype) = if i.is_reference() {
        ("cpu", ModelDType::F32)
    } else {
        (device_name(i.device()), model_dtype(i.dtype()))
    };
    rt.block_on(async {
        let model = ModelBuilder::new(path.to_string_lossy().to_string())
            .with_dtype(dtype)
            .with_device(device)
            .with_logging()
            .build()
            .await?;
        let choice = if edit {
            let req = ImageEditRequest {
                response_format: ImageGenerationResponseFormat::B64Json,
                steps: Some(1),
                seed: Some(SEED),
                ..ImageEditRequest::new("make it blue", [])
            };
            model
                .edit_image(req, vec![reference_image()])
                .await?
                .data
                .remove(0)
        } else {
            let req = ImageGenerationRequest {
                response_format: ImageGenerationResponseFormat::B64Json,
                width: 256,
                height: 192,
                steps: Some(2),
                seed: Some(SEED),
                ..ImageGenerationRequest::new(PROMPT)
            };
            model.generate_image(req).await?.data.remove(0)
        };
        decode_rgb_tensor(&choice)
    })
    .map_err(|e| inference_tensor::Error::msg(format!("{e:#}")))
}

// `SeededWeights` with a posterior too narrow for `encode`'s noise, which each device draws differently, to show
struct NarrowPosterior(usize);

impl inference_tensor::nn::var_builder::SimpleBackend for NarrowPosterior {
    fn get(
        &self,
        shape: inference_tensor::Shape,
        name: &str,
        _: inference_tensor::nn::Init,
        dtype: DType,
        dev: &Device,
    ) -> inference_tensor::Result<Tensor> {
        if name != "encoder.conv_out.bias" {
            return SeededWeights::tensor(&shape, name, dtype, dev);
        }
        let mut bias = vec![0f32; shape.elem_count()];
        bias[self.0..].fill(NARROW_LOG_VARIANCE);
        Tensor::from_vec(bias, shape, dev)?.to_dtype(dtype)
    }

    fn get_unchecked(&self, name: &str, _: DType, _: &Device) -> inference_tensor::Result<Tensor> {
        inference_tensor::bail!("no unchecked shape registered for {name}")
    }

    fn contains_tensor(&self, _: &str) -> bool {
        true
    }
}

impl inference_quant::TensorShapes for NarrowPosterior {
    fn tensor_shapes(&self) -> std::collections::HashMap<String, Vec<usize>> {
        Default::default()
    }
}

fn run_flux_autoencoder(i: &Inputs) -> inference_tensor::Result<Tensor> {
    let (dev, dtype) = if i.is_reference() {
        (Device::Cpu, DType::F32)
    } else {
        (i.device().clone(), i.dtype())
    };
    let cfg = FluxAutoEncoderConfig {
        in_channels: 3,
        out_channels: 3,
        block_out_channels: vec![8, 16],
        layers_per_block: 1,
        latent_channels: 4,
        scaling_factor: 0.3611,
        shift_factor: 0.1159,
        norm_num_groups: 4,
    };
    let vb = ShardedSafeTensors::wrap(NarrowPosterior(cfg.latent_channels), dtype, dev.clone());
    let ae = AutoEncoder::new(&cfg, vb)?;
    let x = seeded_input(&[1, 3, 16, 16], 0xF101, dtype, &dev)?;
    ae.forward(&x)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .reshape((3, 256))
}

fn run_wan_image_encoder(i: &Inputs) -> inference_tensor::Result<Tensor> {
    let (dev, dtype) = if i.is_reference() {
        (Device::Cpu, DType::F32)
    } else {
        (i.device().clone(), i.dtype())
    };
    let cfg = ClipConfig {
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_channels: 3,
        image_size: 16,
        patch_size: 4,
        hidden_act: ClipActivation::Gelu,
        fused_qkv: false,
    };
    let vb = ShardedSafeTensors::wrap(SeededWeights::default(), dtype, dev.clone());
    let enc = WanImageEncoder::new(vb, &cfg, dtype)?;
    let px = seeded_input(&[1, 3, 16, 16], 0xF102, DType::F32, &dev)?;
    let out = enc.forward(&px)?.to_device(&Device::Cpu)?;
    let (_, tokens, hidden) = out.dims3()?;
    out.reshape((tokens, hidden))
}

fn run_wan_transformer(i: &Inputs) -> inference_tensor::Result<Tensor> {
    let dev = if i.is_reference() {
        Device::Cpu
    } else {
        i.device().clone()
    };
    // WorldStereoTransformer hardcodes ACT_DTYPE = BF16 for its matmuls and residual stream
    let act_dtype = DType::BF16;
    let wan_cfg = WanConfig {
        num_attention_heads: 2,
        attention_head_dim: 24,
        num_layers: 1,
        ffn_dim: 64,
        in_channels: 36,
        out_channels: 16,
        text_dim: 32,
        freq_dim: 32,
        image_dim: 32,
        eps: 1e-6,
    };
    let dim = wan_cfg.num_attention_heads * wan_cfg.attention_head_dim;
    let ws_cfg: WorldStereoConfig = serde_json::from_value(serde_json::json!({
        "controlnet_cfg": {
            "conv_out_dim": 32,
            "dim": 48,
            "ffn_dim": 64,
            "num_heads": 2,
            "num_layers": 1,
            "add_channels": 36,
            "mid_channels": 16,
            "camera_embedding_dim": 7
        }
    }))
    .expect("worldstereo config");
    let unchecked = [
        ("patch_embedding.weight".to_string(), vec![dim, 36, 1, 2, 2]),
        ("patch_embedding.bias".to_string(), vec![dim]),
        (
            "controlnet.controlnet_patch_embedding.weight".to_string(),
            vec![32, 36, 1, 2, 2],
        ),
        (
            "controlnet.controlnet_patch_embedding.bias".to_string(),
            vec![32],
        ),
        (
            "controlnet.controlnet_mask_embedding.mask_proj.0.weight".to_string(),
            vec![16, 7, 1, 8, 8],
        ),
        (
            "controlnet.controlnet_mask_embedding.mask_proj.0.bias".to_string(),
            vec![16],
        ),
        (
            "controlnet.controlnet_mask_embedding.mask_zero_proj.weight".to_string(),
            vec![32, 16, 1, 2, 2],
        ),
        (
            "controlnet.controlnet_mask_embedding.mask_zero_proj.bias".to_string(),
            vec![32],
        ),
    ];
    let vb = ShardedSafeTensors::wrap(
        SeededWeights::with_unchecked(unchecked),
        act_dtype,
        dev.clone(),
    );
    let model = WorldStereoTransformer::new(&wan_cfg, &ws_cfg, vb)?;
    let (f, h, w) = (2, 4, 4);
    let latents = seeded_input(&[36, f, h, w], 0xF103, DType::BF16, &dev)?;
    let render_latent = seeded_input(&[16, f, h, w], 0xF104, DType::BF16, &dev)?;
    let render_conditions = seeded_input(&[7, f, 8 * h, 8 * w], 0xF105, DType::BF16, &dev)?;
    let camera_qt = seeded_input(&[f, 7], 0xF106, DType::BF16, &dev)?;
    let ref_latent = seeded_input(&[36, 1, h, w], 0xF107, DType::BF16, &dev)?;
    let ref_qt = seeded_input(&[1, 7], 0xF108, DType::BF16, &dev)?;
    let text = seeded_input(&[1, 4, 32], 0xF109, DType::BF16, &dev)?;
    let image = seeded_input(&[1, 4, 32], 0xF10A, DType::BF16, &dev)?;
    let cond = model.conditions(500.0, &text, &image)?;
    let inputs = StepInputs {
        latents: &latents,
        render_latent: &render_latent,
        render_conditions: &render_conditions,
        camera_qt: &camera_qt,
        camera_qt_ref: Some(&ref_qt),
        reference_latent: Some(&ref_latent),
        ref_index: &[0],
    };
    model
        .forward(&inputs, &cond)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .reshape((16, f * h * w))
}

fn cases(rt: &Arc<tokio::runtime::Runtime>) -> Vec<Case> {
    let hidream_ckpt = Arc::new(
        hidream::tiny_hidream_o1("tiny-hidream-o1")
            .unwrap_or_else(|e| panic!("building tiny hidream_o1: {e:#}")),
    );
    let gguf_dir = Arc::new(tempfile::tempdir().expect("tempdir for hidream gguf"));
    let gguf_path = Arc::new(gguf_dir.path().join("tiny-hidream-o1.gguf"));
    hidream::tiny_hidream_o1_f32_gguf(&hidream_ckpt.1, &gguf_path)
        .unwrap_or_else(|e| panic!("writing tiny hidream gguf: {e:#}"));

    let (rt1, h1) = (Arc::clone(rt), Arc::clone(&hidream_ckpt));
    let (rt2, h2) = (Arc::clone(rt), Arc::clone(&hidream_ckpt));
    let (rt3, g_dir, g_path) = (
        Arc::clone(rt),
        Arc::clone(&gguf_dir),
        Arc::clone(&gguf_path),
    );
    vec![
        Case::new("hidream_o1_gen", move |i| {
            run_hidream(&rt1, &h1.1, false, i)
        })
        .fixed_reference(),
        Case::new("hidream_o1_edit", move |i| {
            run_hidream(&rt2, &h2.1, true, i)
        })
        .fixed_reference(),
        Case::new("hidream_o1_gguf", move |i| {
            let _keep = &g_dir;
            run_hidream(&rt3, &g_path, false, i)
        })
        .fixed_reference(),
        Case::new("flux_autoencoder", run_flux_autoencoder).fixed_reference(),
        Case::new("wan_image_encoder", run_wan_image_encoder).fixed_reference(),
        Case::new("wan_transformer", run_wan_transformer).fixed_reference(),
    ]
}

fn with_baseline(cases: Vec<Case>, baseline: &[Entry]) -> Vec<Case> {
    let cpu = |case: &str, dtype: DType| {
        baseline
            .iter()
            .find(|e| e.case == case && e.dtype == Some(dtype))
            .and_then(|e| e.measured)
    };
    cases
        .into_iter()
        .map(|mut case| {
            let is_hidream = case.name.starts_with("hidream_");
            let floors = if is_hidream {
                [
                    (DType::F32, HIDREAM_MIN_F32_TOL),
                    (DType::BF16, HIDREAM_MIN_BF16_TOL),
                    (DType::F16, HIDREAM_MIN_F16_TOL),
                ]
            } else {
                [
                    (DType::F32, MIN_F32_TOL),
                    (DType::BF16, MIN_BF16_TOL),
                    (DType::F16, MIN_F16_TOL),
                ]
            };
            for (dtype, floor) in floors {
                let from = if dtype == DType::F32 {
                    DType::F16
                } else {
                    dtype
                };
                let tol =
                    cpu(&case.name, from).map_or(floor, |err| (BASELINE_FACTOR * err).max(floor));
                case = case.with_dtype_tolerance(dtype, tol);
            }
            case
        })
        .collect()
}

fn check(device: &Device, backend: &str) {
    let rt = runtime();
    check_matrix(
        device,
        cases(&rt),
        with_baseline,
        "diffusion",
        &format!("{backend}-diffusion"),
    );
}

#[test]
fn cpu_diffusion_matrix_matches_its_gap_list() {
    check(&Device::Cpu, "cpu");
}

#[test]
fn exact_cpu_diffusion_matrix_matches_its_gap_list() {
    exact_cpu();
    check(&Device::Cpu, "cpu-exact");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_diffusion_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    check(&device, "cuda");
}

#[cfg(feature = "metal")]
#[test]
fn metal_diffusion_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_metal(0) else {
        eprintln!("skipping: no Metal device");
        return;
    };
    check(&device, "metal");
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_diffusion_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_vulkan(0) else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let vendor = inference_tensor::op_matrix::vendor(&device);
    check(&device, &format!("vulkan-{vendor}"));
}
