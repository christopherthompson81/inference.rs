//! The op matrix (`inference_tensor::op_matrix`) over tiny document layout detection models (DocLayout-YOLO,
//! PP-DocLayoutV3 with MSDA deformable attention and masks, and PP-DocLayoutV4 with quadrilateral regression and
//! reading order) on CPU, CUDA, and Vulkan in F32, BF16, and F16.

use std::collections::HashMap;
use std::sync::Arc;

use inference_layout::doclayout_yolo::DocLayoutYolo;
use inference_layout::pp_doclayout_v3::{
    PPDocLayoutV3, PPDocLayoutV3Config, ms_deform_attn_for_device,
};
use inference_layout::pp_doclayout_v4::{PPDocLayoutV4, PPDocLayoutV4Config};
use inference_tensor::nn::VarBuilder;
use inference_tensor::op_matrix::{Case, Entry, Inputs};
use inference_tensor::{DType, Device, Result, Shape, Tensor};

use super::{
    BASELINE_FACTOR, SeededWeights, check_matrix, exact_cpu, seeded_input, seeded_unit_input,
};

const YOLO_CLASSES: usize = 3;
const YOLO_REG_MAX: usize = 16;
const LAYOUT_INPUT: usize = 96;
const MIN_F32_TOL: f32 = 2e-3;
// the models whose products run exact: rounding to f16 puts them ~6e-4 off, or on some inputs a whole box
const EXACT_F32_TOL: f32 = 1e-4;
const MIN_F16_TOL: f32 = 5e-3;
const MIN_BF16_TOL: f32 = 2e-2;

struct YoloCkpt(HashMap<String, Tensor>);

impl YoloCkpt {
    fn insert(&mut self, name: String, shape: impl Into<Shape>) -> Result<()> {
        let shape = shape.into();
        let t = SeededWeights::tensor(&shape, &name, DType::F32, &Device::Cpu)?;
        self.0.insert(name, t);
        Ok(())
    }

    fn conv(&mut self, p: &str, out_c: usize, in_c: usize, k: usize) -> Result<()> {
        self.insert(format!("{p}.conv.weight"), (out_c, in_c, k, k))?;
        self.insert(format!("{p}.bn.weight"), out_c)?;
        self.insert(format!("{p}.bn.bias"), out_c)?;
        self.insert(format!("{p}.bn.running_mean"), out_c)?;
        self.insert(format!("{p}.bn.running_var"), out_c)
    }

    fn plain(&mut self, p: &str, out_c: usize, in_c: usize) -> Result<()> {
        self.insert(format!("{p}.weight"), (out_c, in_c, 1, 1))?;
        self.insert(format!("{p}.bias"), out_c)
    }

    fn scdown(&mut self, p: &str, in_c: usize, out_c: usize) -> Result<()> {
        self.conv(&format!("{p}.cv1"), out_c, in_c, 1)?;
        self.conv(&format!("{p}.cv2"), out_c, 1, 3)
    }

    fn c2f(&mut self, p: &str, in_c: usize, out_c: usize, kind: &str) -> Result<()> {
        let c = out_c / 2;
        self.conv(&format!("{p}.cv1"), 2 * c, in_c, 1)?;
        self.conv(&format!("{p}.cv2"), out_c, 3 * c, 1)?;
        let m = format!("{p}.m.0");
        match kind {
            "bottleneck" => {
                self.conv(&format!("{m}.cv1"), c, c, 3)?;
                self.conv(&format!("{m}.cv2"), c, c, 3)
            }
            "dilated" => {
                self.conv(&format!("{m}.cv1"), c, c, 3)?;
                self.conv(&format!("{m}.cv2"), c, c, 3)?;
                let d = format!("{m}.dilated_block");
                self.conv(&format!("{d}.dcv"), c, c, 3)?;
                self.conv(&format!("{d}.cv2"), c, c, 1)?;
                self.conv(&format!("{d}.conv_gating"), 3 * c, 1, 1)?;
                self.conv(&format!("{d}.conv1x1"), c, 3, 1)
            }
            "cib" => {
                self.conv(&format!("{m}.cv1.0"), c, 1, 3)?;
                self.conv(&format!("{m}.cv1.1"), 2 * c, c, 1)?;
                self.conv(&format!("{m}.cv1.2"), 2 * c, 1, 3)?;
                self.conv(&format!("{m}.cv1.3"), c, 2 * c, 1)?;
                self.conv(&format!("{m}.cv1.4"), c, 1, 3)
            }
            _ => unreachable!(),
        }
    }
}

fn tiny_yolo_checkpoint() -> Result<HashMap<String, Tensor>> {
    let mut c = YoloCkpt(HashMap::new());
    let m = |i: usize| format!("model.{i}");
    c.conv(&m(0), 8, 3, 3)?;
    c.conv(&m(1), 16, 8, 3)?;
    c.c2f(&m(2), 16, 16, "bottleneck")?;
    c.conv(&m(3), 32, 16, 3)?;
    c.c2f(&m(4), 32, 32, "dilated")?;
    c.scdown(&m(5), 32, 64)?;
    c.c2f(&m(6), 64, 64, "dilated")?;
    c.scdown(&m(7), 64, 128)?;
    c.c2f(&m(8), 128, 128, "cib")?;
    c.conv(&format!("{}.cv1", m(9)), 64, 128, 1)?;
    c.conv(&format!("{}.cv2", m(9)), 128, 256, 1)?;
    let psa = m(10);
    c.conv(&format!("{psa}.cv1"), 128, 128, 1)?;
    c.conv(&format!("{psa}.cv2"), 128, 128, 1)?;
    c.conv(&format!("{psa}.attn.qkv"), 128, 64, 1)?;
    c.conv(&format!("{psa}.attn.proj"), 64, 64, 1)?;
    c.conv(&format!("{psa}.attn.pe"), 64, 1, 3)?;
    c.conv(&format!("{psa}.ffn.0"), 128, 64, 1)?;
    c.conv(&format!("{psa}.ffn.1"), 64, 128, 1)?;
    c.c2f(&m(13), 128 + 64, 64, "bottleneck")?;
    c.c2f(&m(16), 64 + 32, 32, "bottleneck")?;
    c.conv(&m(17), 32, 32, 3)?;
    c.c2f(&m(19), 32 + 64, 64, "cib")?;
    c.scdown(&m(20), 64, 64)?;
    c.c2f(&m(22), 64 + 128, 128, "cib")?;
    for (level, inp) in [32, 64, 128].into_iter().enumerate() {
        let reg = format!("model.23.one2one_cv2.{level}");
        c.conv(&format!("{reg}.0"), 16, inp, 3)?;
        c.conv(&format!("{reg}.1"), 16, 16, 3)?;
        c.plain(&format!("{reg}.2"), 4 * YOLO_REG_MAX, 16)?;
        let cls = format!("model.23.one2one_cv3.{level}");
        c.conv(&format!("{cls}.0.0"), inp, 1, 3)?;
        c.conv(&format!("{cls}.0.1"), 16, inp, 1)?;
        c.conv(&format!("{cls}.1.0"), 16, 1, 3)?;
        c.conv(&format!("{cls}.1.1"), 16, 16, 1)?;
        c.plain(&format!("{cls}.2"), YOLO_CLASSES, 16)?;
    }
    Ok(c.0)
}

fn run_doclayout_yolo(ckpt: &HashMap<String, Tensor>, i: &Inputs) -> Result<Tensor> {
    let (dev, dtype) = if i.is_reference() {
        (Device::Cpu, DType::F32)
    } else {
        (i.device().clone(), i.dtype())
    };
    let tensors: HashMap<String, Tensor> = ckpt
        .iter()
        .map(|(k, v)| Ok((k.clone(), v.to_dtype(dtype)?.to_device(&dev)?)))
        .collect::<Result<_>>()?;
    let vb = VarBuilder::from_tensors(tensors, dtype, &dev);
    let model = DocLayoutYolo::new(vb)?;
    let input = seeded_unit_input(&[1, 3, 96, 64], 0xD101, dtype, &dev)?;
    let out = i.forward(|| model.forward(&input))?;
    let boxes = out.boxes.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let scores = out.scores.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    Tensor::cat(&[&boxes, &scores], 1)?.squeeze(0)
}

fn tiny_v3_config() -> PPDocLayoutV3Config {
    serde_json::from_value(serde_json::json!({
        "backbone_config": { "arch": "L" },
        "d_model": 64,
        "encoder_hidden_dim": 64,
        "encoder_in_channels": [512, 1024, 2048],
        "feature_strides": [8, 16, 32],
        "encoder_layers": 1,
        "encoder_ffn_dim": 128,
        "encoder_attention_heads": 4,
        "encode_proj_layers": [2],
        "positional_encoding_temperature": 10000,
        "encoder_activation_function": "gelu",
        "activation_function": "silu",
        "hidden_expansion": 1.0,
        "decoder_layers": 2,
        "decoder_ffn_dim": 128,
        "decoder_attention_heads": 4,
        "decoder_n_points": 4,
        "decoder_activation_function": "relu",
        "decoder_in_channels": [64, 64, 64],
        "num_feature_levels": 3,
        "num_queries": 32,
        "layer_norm_eps": 1e-5,
        "batch_norm_eps": 1e-5,
        "mask_feature_channels": [64, 64],
        "x4_feat_dim": 128,
        "global_pointer_head_size": 16,
        "id2label": { "0": "a", "1": "b", "2": "c" }
    }))
    .expect("tiny v3 config")
}

fn align_by_source(query_sources: &Tensor, q: usize) -> Result<Tensor> {
    let sources = query_sources.narrow(0, 0, q)?.to_vec1::<u32>()?;
    let mut order: Vec<u32> = (0..q as u32).collect();
    order.sort_by_key(|&i| sources[i as usize]);
    Tensor::new(order, &Device::Cpu)
}

fn run_pp_doclayout_v3(i: &Inputs) -> Result<Tensor> {
    let (dev, dtype) = if i.is_reference() {
        (Device::Cpu, DType::F32)
    } else {
        (i.device().clone(), i.dtype())
    };
    let vb = VarBuilder::from_backend(Box::new(SeededWeights::default()), dtype, dev.clone());
    let model = PPDocLayoutV3::new(tiny_v3_config(), (LAYOUT_INPUT, LAYOUT_INPUT), vb)?;
    let px = seeded_unit_input(&[1, 3, LAYOUT_INPUT, LAYOUT_INPUT], 0xD102, dtype, &dev)?;
    let (out, inter) = i.forward(|| model.forward_with_intermediates(&px))?;
    let q = out.logits.dim(1)?;
    let perm = align_by_source(&inter.query_sources.to_device(&Device::Cpu)?, q)?;
    let logits = out
        .logits
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .squeeze(0)?
        .index_select(&perm, 0)?;
    let boxes = out
        .pred_boxes
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .squeeze(0)?
        .index_select(&perm, 0)?;
    Tensor::cat(&[&logits, &boxes], 1)
}

fn tiny_v4_config() -> PPDocLayoutV4Config {
    PPDocLayoutV4Config::from_json(
        &serde_json::json!({
            "model_type": "pp_doclayout_v4",
            "hidden_size": 64,
            "encoder_hidden_dim": 64,
            "encoder_in_channels": [512, 1024, 2048],
            "feat_strides": [8, 16, 32],
            "encoder_layers": 1,
            "encoder_ffn_dim": 128,
            "encoder_attention_heads": 4,
            "encode_proj_layers": [2],
            "positional_encoding_temperature": 10000,
            "encoder_activation_function": "gelu",
            "activation_function": "silu",
            "hidden_expansion": 1.0,
            "decoder_layers": 2,
            "decoder_ffn_dim": 128,
            "decoder_attention_heads": 4,
            "decoder_n_points": 4,
            "decoder_activation_function": "relu",
            "decoder_in_channels": [64, 64, 64],
            "num_feature_levels": 3,
            "num_queries": 32,
            "layer_norm_eps": 1e-5,
            "batch_norm_eps": 1e-5,
            "global_pointer_head_size": 16,
            "num_coords": 10,
            "deform_pred": true,
            "deform_kbins": 41,
            "id2label": { "0": "a", "1": "b", "2": "c" }
        })
        .to_string(),
    )
    .expect("tiny v4 config")
}

fn run_pp_doclayout_v4(i: &Inputs) -> Result<Tensor> {
    let (dev, dtype) = if i.is_reference() {
        (Device::Cpu, DType::F32)
    } else {
        (i.device().clone(), i.dtype())
    };
    let vb = VarBuilder::from_backend(Box::new(SeededWeights::default()), dtype, dev.clone());
    let model = PPDocLayoutV4::new(tiny_v4_config(), (LAYOUT_INPUT, LAYOUT_INPUT), vb)?;
    let px = seeded_unit_input(&[1, 3, LAYOUT_INPUT, LAYOUT_INPUT], 0xD103, dtype, &dev)?;
    let (out, inter) = i.forward(|| model.forward_with_intermediates(&px))?;
    let q = out.logits.dim(1)?;
    let perm = align_by_source(&inter.query_sources.to_device(&Device::Cpu)?, q)?;
    let logits = out
        .logits
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .squeeze(0)?
        .index_select(&perm, 0)?;
    let quads = out
        .pred_quads
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .squeeze(0)?
        .index_select(&perm, 0)?;
    Tensor::cat(&[&logits, &quads], 1)
}

fn run_msda(i: &Inputs) -> Result<Tensor> {
    let (dev, dtype) = if i.is_reference() {
        (Device::Cpu, DType::F32)
    } else {
        (i.device().clone(), i.dtype())
    };
    let shapes = [(4, 4), (2, 2)];
    let total = 4 * 4 + 2 * 2;
    let value = seeded_input(&[1, total, 4, 16], 0xD104, dtype, &dev)?;
    let loc = seeded_unit_input(&[1, 8, 4, 2, 4, 2], 0xD105, dtype, &dev)?;
    let raw_attn = seeded_input(&[1, 8, 4, 8], 0xD106, dtype, &dev)?;
    let attn = inference_tensor::nn::ops::softmax_last_dim(&raw_attn)?.reshape((1, 8, 4, 2, 4))?;
    i.forward(|| ms_deform_attn_for_device(&value, &loc, &attn, &shapes))?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .squeeze(0)
}

fn cases() -> Vec<Case> {
    let yolo_ckpt = Arc::new(
        tiny_yolo_checkpoint().unwrap_or_else(|e| panic!("building tiny doclayout_yolo: {e:#}")),
    );
    vec![
        Case::new("msda", run_msda).fixed_reference(),
        Case::new("doclayout_yolo", move |i| run_doclayout_yolo(&yolo_ckpt, i)).fixed_reference(),
        Case::new("pp_doclayout_v3", run_pp_doclayout_v3)
            .fixed_reference()
            .with_dtype_tolerance(DType::F32, EXACT_F32_TOL),
        Case::new("pp_doclayout_v4", run_pp_doclayout_v4)
            .fixed_reference()
            .with_dtype_tolerance(DType::F32, EXACT_F32_TOL),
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
            for (dtype, floor) in [
                (DType::F32, MIN_F32_TOL),
                (DType::BF16, MIN_BF16_TOL),
                (DType::F16, MIN_F16_TOL),
            ] {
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
    check_matrix(
        device,
        cases(),
        with_baseline,
        "layout",
        &format!("{backend}-layout"),
    );
}

#[test]
fn cpu_layout_matrix_matches_its_gap_list() {
    check(&Device::Cpu, "cpu");
}

#[test]
fn exact_cpu_layout_matrix_matches_its_gap_list() {
    exact_cpu();
    check(&Device::Cpu, "cpu-exact");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_layout_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    check(&device, "cuda");
}

#[cfg(feature = "metal")]
#[test]
fn metal_layout_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_metal(0) else {
        eprintln!("skipping: no Metal device");
        return;
    };
    check(&device, "metal");
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_layout_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_vulkan(0) else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let vendor = inference_tensor::op_matrix::vendor(&device);
    check(&device, &format!("vulkan-{vendor}"));
}
