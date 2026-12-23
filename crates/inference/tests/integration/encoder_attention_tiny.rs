//! Encoders attend both ways on CUDA: each tower over synthetic weights, at a head size the flash kernels take,
//! matches its CPU output, which causal attention does not.
#![cfg(feature = "cuda")]

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use inference_models_gemma::embedding_gemma2::EmbeddingGemma2Model;
use inference_models_llama::internvl::vision::InternVitModel;
use inference_models_other::hunyuan_vl::vision::HunYuanVLVisionModel;
use inference_models_other::mimo_v2::{audio::MimoAudioEncoder, vision::MimoVlVisionModel};
use inference_models_other::step3p5::vision::StepVisionModel;
use inference_models_phi::phi4_vision::vision::Siglip2NaflexVisionModel;
use inference_models_qwen::dots::ocr::DotsOcrVisionModel;
use inference_models_qwen::minicpm_v::vision::MiniCpmV4VisionModel;
use inference_models_ssm::lfm2_audio::Lfm2AudioModel;
use inference_models_ssm::lfm2_bidirectional::Lfm2BidirectionalModel;
use inference_nn::attention::{FlashParams, flash_backend_supports_dense_sdpa};
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::{ShardedSafeTensors, ShardedVarBuilder, TensorShapes};
use inference_tensor::nn::{Init, var_builder::SimpleBackend};
use inference_tensor::{DType, Device, Result, Shape, Tensor};
use rand::{SeedableRng, rngs::StdRng};
use serde_json::{Value, json};

use crate::tiny_harness::{near_one, rand_tensor};

const HIDDEN: usize = 128;
const HEADS: usize = 2;
const HEAD_DIM: usize = HIDDEN / HEADS;
const INTERMEDIATE: usize = 192;
const TEXT_HIDDEN: usize = 32;
const PATCH: usize = 14;
const IMAGE: usize = 56;
const MELS: usize = 8;
const FRAMES: usize = 32;
const VOCAB: usize = 64;
const AUDIO_TOKEN: u32 = 60;
const WEIGHT_STD: f32 = 0.1;
// the f16 kernels are within 2e-3 of the largest value; causal attention is off by at least ten times this
const REL_TOL: f32 = 5e-3;

// weights drawn from the tensor's name, so a tower loads without listing them
struct SyntheticWeights;

impl SimpleBackend for SyntheticWeights {
    fn get(&self, s: Shape, name: &str, _: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        let mut hasher = DefaultHasher::new();
        name.hash(&mut hasher);
        let mut rng = StdRng::seed_from_u64(hasher.finish());
        let tensor = if s.rank() == 1 && !name.ends_with("bias") {
            near_one(&mut rng, s.dims(), WEIGHT_STD)
        } else {
            rand_tensor(&mut rng, s.dims(), WEIGHT_STD)
        };
        tensor
            .map_err(|err| inference_tensor::Error::Msg(err.to_string()))?
            .to_device(dev)?
            .to_dtype(dtype)
    }

    fn get_unchecked(&self, name: &str, _: DType, _: &Device) -> Result<Tensor> {
        inference_tensor::bail!("{name} is read without a shape")
    }

    fn contains_tensor(&self, _: &str) -> bool {
        true
    }
}

impl TensorShapes for SyntheticWeights {
    fn tensor_shapes(&self) -> HashMap<String, Vec<usize>> {
        HashMap::new()
    }
}

fn config<T: serde::de::DeserializeOwned>(value: Value) -> anyhow::Result<T> {
    Ok(serde_json::from_str(&value.to_string())?)
}

fn vision_config(extra: Value) -> Value {
    let mut config = json!({
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 2,
        "num_attention_heads": HEADS,
        "patch_size": PATCH,
        "image_size": IMAGE,
    });
    let extra = extra.as_object().cloned().unwrap_or_default();
    config.as_object_mut().expect("an object").extend(extra);
    config
}

fn random_input(shape: &[usize], device: &Device) -> anyhow::Result<Tensor> {
    Ok(rand_tensor(&mut StdRng::seed_from_u64(1), shape, 1.0)?.to_device(device)?)
}

fn image(device: &Device) -> anyhow::Result<Tensor> {
    random_input(&[1, 3, IMAGE, IMAGE], device)
}

fn token_ids(device: &Device) -> anyhow::Result<Tensor> {
    let ids: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % 50).collect();
    Ok(Tensor::from_vec(ids, (1, 12), device)?)
}

fn loading_metadata(device: &Device) -> NormalLoadingMetadata {
    NormalLoadingMetadata {
        paged_kv: None,
        mapper: Box::new(DummyDeviceMapper {
            nm_device: device.clone(),
        }),
        loading_isq: false,
        real_device: device.clone(),
        multi_progress: Arc::new(inference_nn::utils::progress::new_multi_progress()),
        matformer_slicing_config: None,
        rope_pairing: None,
    }
}

fn internvl(vb: ShardedVarBuilder, dev: &Device) -> anyhow::Result<Tensor> {
    let cfg = config(vision_config(json!({})))?;
    Ok(
        InternVitModel::new(&cfg, TEXT_HIDDEN, vb.pp("vit"), vb.pp("mlp"))?
            .forward(&image(dev)?)?,
    )
}

fn hunyuan_vl(vb: ShardedVarBuilder, dev: &Device) -> anyhow::Result<Tensor> {
    let cfg = config(vision_config(json!({})))?;
    Ok(HunYuanVLVisionModel::new(&cfg, TEXT_HIDDEN, vb)?.forward(&image(dev)?)?)
}

fn mimo_vision(vb: ShardedVarBuilder, dev: &Device) -> anyhow::Result<Tensor> {
    let cfg = config(vision_config(json!({"num_key_value_heads": 1})))?;
    Ok(MimoVlVisionModel::new(&cfg, TEXT_HIDDEN, vb)?.forward(&image(dev)?)?)
}

fn mimo_audio(vb: ShardedVarBuilder, dev: &Device) -> anyhow::Result<Tensor> {
    let cfg = config(json!({
        "n_mels": MELS,
        "d_model": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 2,
        "num_attention_heads": HEADS,
    }))?;
    let mel = random_input(&[1, MELS, FRAMES], dev)?;
    Ok(MimoAudioEncoder::new(&cfg, TEXT_HIDDEN, vb)?.forward(&mel)?)
}

fn step3p7(vb: ShardedVarBuilder, dev: &Device) -> anyhow::Result<Tensor> {
    let cfg = config(vision_config(json!({})))?;
    Ok(StepVisionModel::new(&cfg, vb)?.forward(&image(dev)?)?.0)
}

fn phi4_vision(vb: ShardedVarBuilder, dev: &Device) -> anyhow::Result<Tensor> {
    let side = IMAGE / PATCH;
    let cfg = config(vision_config(
        json!({"num_hidden_layers": 3, "base_grid_side": side}),
    ))?;
    let patches = random_input(&[1, side * side, 3 * PATCH * PATCH], dev)?;
    Ok(Siglip2NaflexVisionModel::new(&cfg, vb)?.forward(&patches, side, side)?)
}

fn dots_ocr(vb: ShardedVarBuilder, dev: &Device) -> anyhow::Result<Tensor> {
    let cfg = config(vision_config(json!({})))?;
    Ok(DotsOcrVisionModel::new(&cfg, TEXT_HIDDEN, vb)?.forward(&image(dev)?)?)
}

fn minicpm_v(vb: ShardedVarBuilder, dev: &Device) -> anyhow::Result<Tensor> {
    let cfg = config(vision_config(json!({})))?;
    Ok(MiniCpmV4VisionModel::new(&cfg, TEXT_HIDDEN, vb)?.forward(&image(dev)?)?)
}

fn lfm2_bidirectional(vb: ShardedVarBuilder, dev: &Device) -> anyhow::Result<Tensor> {
    let cfg = config(json!({
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 2,
        "num_attention_heads": HEADS,
        "num_key_value_heads": 1,
        "layer_types": ["conv", "full_attention"],
        "max_position_embeddings": 64,
    }))?;
    let model = Lfm2BidirectionalModel::new(
        &cfg,
        vb,
        loading_metadata(dev),
        AttentionImplementation::Eager,
    )?;
    Ok(model.forward(&token_ids(dev)?)?)
}

fn embedding_gemma2(vb: ShardedVarBuilder, dev: &Device) -> anyhow::Result<Tensor> {
    let cfg = config(json!({
        "text_config": {
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": 2,
            "num_attention_heads": HEADS,
            "num_key_value_heads": 1,
            "head_dim": HEAD_DIM,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 2,
            "max_position_embeddings": 64,
        }
    }))?;
    let model = EmbeddingGemma2Model::new(
        &cfg,
        vb,
        loading_metadata(dev),
        AttentionImplementation::Eager,
    )?;
    Ok(model.forward(&token_ids(dev)?)?)
}

fn lfm2_audio(vb: ShardedVarBuilder, dev: &Device) -> anyhow::Result<Tensor> {
    let cfg = config(json!({
        "audio_token_id": AUDIO_TOKEN,
        "audio_config": {
            "n_mels": MELS,
            "d_model": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": 2,
            "num_attention_heads": HEADS,
        },
        "text_config": {
            "vocab_size": VOCAB,
            "hidden_size": TEXT_HIDDEN,
            "intermediate_size": TEXT_HIDDEN,
            "num_hidden_layers": 1,
            "num_attention_heads": HEADS,
            "layer_types": ["conv"],
            "max_position_embeddings": 64,
        }
    }))?;
    let model = Lfm2AudioModel::new(
        &cfg,
        vb,
        loading_metadata(dev),
        AttentionImplementation::Eager,
    )?;
    // two stride-2 convs leave a token for every four frames; the first is read so later ones must reach it
    let ids = vec![AUDIO_TOKEN; FRAMES / 4];
    let ids = Tensor::from_vec(ids, (1, FRAMES / 4), dev)?;
    let flash_params = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&[0], &[(0, 1)], &[0], None, &flash_params);
    let mel = random_input(&[1, MELS, FRAMES], dev)?;
    Ok(model.forward(&ids, Some(mel), &mut ctx)?)
}

type Encoder = fn(ShardedVarBuilder, &Device) -> anyhow::Result<Tensor>;

const ENCODERS: [(&str, Encoder); 11] = [
    ("internvl", internvl),
    ("hunyuan_vl", hunyuan_vl),
    ("mimo_vision", mimo_vision),
    ("mimo_audio", mimo_audio),
    ("step3p7", step3p7),
    ("phi4_vision", phi4_vision),
    ("dots_ocr", dots_ocr),
    ("minicpm_v", minicpm_v),
    ("lfm2_bidirectional", lfm2_bidirectional),
    ("embedding_gemma2", embedding_gemma2),
    ("lfm2_audio", lfm2_audio),
];

fn encode(encoder: Encoder, device: &Device) -> anyhow::Result<Vec<f32>> {
    let vb = ShardedSafeTensors::wrap(SyntheticWeights, DType::F32, device.clone());
    Ok(encoder(vb, device)?.flatten_all()?.to_vec1::<f32>()?)
}

#[test]
fn encoders_attend_both_ways_on_cuda() -> anyhow::Result<()> {
    let Ok(cuda) = Device::new_cuda(0) else {
        return Ok(());
    };
    assert!(flash_backend_supports_dense_sdpa(HEAD_DIM, false, false));
    let mut failed = Vec::new();
    for (name, encoder) in ENCODERS {
        let cpu = encode(encoder, &Device::Cpu)?;
        let gpu = encode(encoder, &cuda)?;
        assert_eq!(cpu.len(), gpu.len(), "{name}");
        let largest = cpu.iter().fold(0f32, |m, v| m.max(v.abs()));
        let diff = cpu
            .iter()
            .zip(&gpu)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let relative = diff / largest;
        eprintln!("{name}: {relative:.2e} of the largest value");
        if relative.is_nan() || relative > REL_TOL {
            failed.push(name);
        }
    }
    anyhow::ensure!(failed.is_empty(), "CUDA differs from the CPU: {failed:?}");
    Ok(())
}
