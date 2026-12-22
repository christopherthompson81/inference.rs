use std::path::PathBuf;
use std::sync::Arc;

use inference_models_llama::loaders::{ApertusLoader, ArceeLoader};
use inference_models_other::loaders::{BitNetLoader, Jais2Loader};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::NormalModelLoader;
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};

fn loading_meta(device: &Device) -> NormalLoadingMetadata {
    NormalLoadingMetadata {
        paged_kv: None,
        mapper: Box::new(DummyDeviceMapper {
            nm_device: device.clone(),
        }),
        loading_isq: false,
        real_device: device.clone(),
        multi_progress: Arc::new(indicatif::MultiProgress::new()),
        matformer_slicing_config: None,
        rope_pairing: None,
    }
}

fn fixture_root() -> PathBuf {
    if let Ok(dir) = std::env::var("PARITY_FIXTURES_DIR") {
        PathBuf::from(dir)
    } else {
        PathBuf::from(
            "/home/chris/.gemini/antigravity-cli/brain/fd0ce8a2-6017-4a64-9513-bae6fb7c5a0f/scratch/parity",
        )
    }
}

fn check_model(name: &str, loader: &dyn NormalModelLoader, tol: f32) {
    let dir = fixture_root().join(name);
    let config = std::fs::read_to_string(dir.join("config.json")).expect("read config.json");
    let expected_raw =
        std::fs::read_to_string(dir.join("expected.json")).expect("read expected.json");
    let expected: serde_json::Value =
        serde_json::from_str(&expected_raw).expect("parse expected.json");

    let ids: Vec<u32> = expected["input_ids"][0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
        .collect();
    let seq_len = ids.len();

    let ref_logits: Vec<f32> = expected["logits"][0]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
        })
        .collect();

    let device = Device::Cpu;
    let st_path = dir.join("model.safetensors");
    let vb = unsafe {
        ShardedSafeTensors::sharded(&[st_path], DType::F32, &device, None, Arc::new(|_| true))
    }
    .expect("load safetensors");
    let model = loader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .unwrap_or_else(|e| panic!("load {name}: {e}"));

    let input_ids = Tensor::from_vec(ids, (1, seq_len), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, seq_len)];
    let position_ids = [seq_len];
    let flash = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, &mut ctx)
        .unwrap_or_else(|e| panic!("forward {name}: {e}"))
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();

    assert_eq!(
        logits.len(),
        ref_logits.len(),
        "{name}: logit length mismatch"
    );
    let mut max_err = 0.0f32;
    let mut sum_err = 0.0f64;
    for (a, b) in logits.iter().zip(ref_logits.iter()) {
        let d = (a - b).abs();
        if d > max_err {
            max_err = d;
        }
        sum_err += f64::from(d);
    }
    let mean_err = sum_err / ref_logits.len() as f64;
    eprintln!("{name}: max_abs_err={max_err:.6e}, mean_abs_err={mean_err:.6e}");
    assert!(
        max_err <= tol,
        "{name}: max_abs_err={max_err:.6e} exceeded tolerance {tol:.6e}"
    );
}

#[test]
#[ignore]
fn parity_vs_transformers_arcee() {
    check_model("arcee", &ArceeLoader, 1e-4);
}

#[test]
#[ignore]
fn parity_vs_transformers_apertus() {
    check_model("apertus", &ApertusLoader, 1e-4);
}

#[test]
#[ignore]
fn parity_vs_transformers_jais2() {
    check_model("jais2", &Jais2Loader, 1e-4);
}

#[test]
#[ignore]
fn parity_vs_transformers_bitnet() {
    check_model("bitnet", &BitNetLoader, 1e-4);
}
