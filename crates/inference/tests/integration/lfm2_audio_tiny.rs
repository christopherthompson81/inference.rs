//! Tiny random-weight LiquidAI LFM2-Audio (`Lfm2AudioForConditionalGeneration`):
//! verifies FastConformer-style audio encoder (`dw_striding` subsampling + conformer blocks) +
//! adapter feeding the causal hybrid LFM2 backbone (`lfm.*`), plus the optional `depthformer`
//! codebook head.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_ssm::lfm2_audio::{Lfm2AudioConfig, Lfm2AudioModel};
use inference_models_ssm::loaders::Lfm2AudioLoader;
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, MultimodalLoaderType};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2; // layer 0: causal conv, layer 1: causal GQA
const VOCAB: usize = 128;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const CONV_K: usize = 3;
const N_MELS: usize = 8;
const A_DIM: usize = 16;
const A_INTER: usize = 32;
const A_HEADS: usize = 2;
const A_FRAMES: usize = 8; // two stride-2 convs -> 2 audio tokens
const AUDIO_TOK: u32 = 120;
const CB_COUNT: usize = 2;
const CB_SIZE: usize = 16;
const DF_DIM: usize = 16;
const WEIGHT_SEED: u64 = 0x1F2A_0D10;
const WEIGHT_STD: f32 = 0.06;

#[test]
fn lfm2_audio_tiny_forward_and_depthformer() -> anyhow::Result<()> {
    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("Lfm2AudioForConditionalGeneration")?,
        MultimodalLoaderType::Lfm2Audio
    );

    let cfg_json = serde_json::json!({
        "architectures": ["Lfm2AudioForConditionalGeneration"],
        "audio_token_id": AUDIO_TOK,
        "audio_config": {
            "n_mels": N_MELS,
            "d_model": A_DIM,
            "intermediate_size": A_INTER,
            "num_hidden_layers": 2,
            "num_attention_heads": A_HEADS,
            "layer_norm_eps": 1e-5
        },
        "text_config": {
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": Q_HEADS,
            "num_key_value_heads": KV_HEADS,
            "conv_L_cache": CONV_K,
            "layer_types": ["conv", "full_attention"],
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1000000.0
        },
        "depthformer_config": {
            "hidden_size": DF_DIM,
            "intermediate_size": DF_DIM * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_codebooks": CB_COUNT,
            "codebook_size": CB_SIZE,
            "rms_norm_eps": 1e-5
        }
    })
    .to_string();

    let loader = Lfm2AudioLoader;
    let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert!(sizes[0] > 0 && sizes[1] > 0);

    let cfg: Lfm2AudioConfig = serde_json::from_str(&cfg_json)?;
    let device = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();

    // Audio encoder + adapter
    tensors.insert(
        "audio_encoder.sub1.weight".to_string(),
        rand_tensor(&mut rng, &[A_DIM, N_MELS, 3], WEIGHT_STD)?,
    );
    tensors.insert(
        "audio_encoder.sub1.bias".to_string(),
        Tensor::zeros(A_DIM, DType::F32, &device)?,
    );
    tensors.insert(
        "audio_encoder.sub2.weight".to_string(),
        rand_tensor(&mut rng, &[A_DIM, A_DIM, 3], WEIGHT_STD)?,
    );
    tensors.insert(
        "audio_encoder.sub2.bias".to_string(),
        Tensor::zeros(A_DIM, DType::F32, &device)?,
    );
    for l in 0..2 {
        let ep = format!("audio_encoder.layers.{l}");
        for ln in ["norm_attn", "norm_conv", "norm_ffn"] {
            tensors.insert(
                format!("{ep}.{ln}.weight"),
                Tensor::ones(A_DIM, DType::F32, &device)?,
            );
            tensors.insert(
                format!("{ep}.{ln}.bias"),
                Tensor::zeros(A_DIM, DType::F32, &device)?,
            );
        }
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors.insert(
                format!("{ep}.{name}.weight"),
                rand_tensor(&mut rng, &[A_DIM, A_DIM], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{ep}.{name}.bias"),
                Tensor::zeros(A_DIM, DType::F32, &device)?,
            );
        }
        tensors.insert(
            format!("{ep}.dw_conv.weight"),
            rand_tensor(&mut rng, &[A_DIM, 1, 3], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{ep}.dw_conv.bias"),
            Tensor::zeros(A_DIM, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{ep}.fc1.weight"),
            rand_tensor(&mut rng, &[A_INTER, A_DIM], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{ep}.fc1.bias"),
            Tensor::zeros(A_INTER, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{ep}.fc2.weight"),
            rand_tensor(&mut rng, &[A_DIM, A_INTER], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{ep}.fc2.bias"),
            Tensor::zeros(A_DIM, DType::F32, &device)?,
        );
    }
    tensors.insert(
        "audio_adapter.fc1.weight".to_string(),
        rand_tensor(&mut rng, &[HIDDEN, A_DIM], WEIGHT_STD)?,
    );
    tensors.insert(
        "audio_adapter.fc1.bias".to_string(),
        Tensor::zeros(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        "audio_adapter.fc2.weight".to_string(),
        rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "audio_adapter.fc2.bias".to_string(),
        Tensor::zeros(HIDDEN, DType::F32, &device)?,
    );

    // Depthformer
    tensors.insert(
        "depthformer.in_proj.weight".to_string(),
        rand_tensor(&mut rng, &[DF_DIM, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "depthformer.in_proj.bias".to_string(),
        Tensor::zeros(DF_DIM, DType::F32, &device)?,
    );
    tensors.insert(
        "depthformer.norm.weight".to_string(),
        Tensor::ones(DF_DIM, DType::F32, &device)?,
    );
    for cb in 0..CB_COUNT {
        tensors.insert(
            format!("depthformer.heads.{cb}.weight"),
            rand_tensor(&mut rng, &[CB_SIZE, DF_DIM], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("depthformer.heads.{cb}.bias"),
            Tensor::zeros(CB_SIZE, DType::F32, &device)?,
        );
    }

    // LFM2 text backbone under lfm.*
    tensors.insert(
        "lfm.embed_tokens.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "lfm.embedding_norm.weight".to_string(),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    let l0 = "lfm.layers.0";
    tensors.insert(
        format!("{l0}.operator_norm.weight"),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        format!("{l0}.ffn_norm.weight"),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        format!("{l0}.conv.in_proj.weight"),
        rand_tensor(&mut rng, &[3 * HIDDEN, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{l0}.conv.conv.weight"),
        rand_tensor(&mut rng, &[HIDDEN, CONV_K], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{l0}.conv.out_proj.weight"),
        rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
    );
    for (name, out_d, in_d) in [
        ("w1", INTERMEDIATE, HIDDEN),
        ("w2", HIDDEN, INTERMEDIATE),
        ("w3", INTERMEDIATE, HIDDEN),
    ] {
        tensors.insert(
            format!("{l0}.feed_forward.{name}.weight"),
            rand_tensor(&mut rng, &[out_d, in_d], WEIGHT_STD)?,
        );
    }

    let l1 = "lfm.layers.1";
    let head_dim = HIDDEN / Q_HEADS;
    tensors.insert(
        format!("{l1}.operator_norm.weight"),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        format!("{l1}.ffn_norm.weight"),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        format!("{l1}.self_attn.q_proj.weight"),
        rand_tensor(&mut rng, &[Q_HEADS * head_dim, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{l1}.self_attn.k_proj.weight"),
        rand_tensor(&mut rng, &[KV_HEADS * head_dim, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{l1}.self_attn.v_proj.weight"),
        rand_tensor(&mut rng, &[KV_HEADS * head_dim, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{l1}.self_attn.out_proj.weight"),
        rand_tensor(&mut rng, &[HIDDEN, Q_HEADS * head_dim], WEIGHT_STD)?,
    );
    for (name, out_d, in_d) in [
        ("w1", INTERMEDIATE, HIDDEN),
        ("w2", HIDDEN, INTERMEDIATE),
        ("w3", INTERMEDIATE, HIDDEN),
    ] {
        tensors.insert(
            format!("{l1}.feed_forward.{name}.weight"),
            rand_tensor(&mut rng, &[out_d, in_d], WEIGHT_STD)?,
        );
    }

    let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = Lfm2AudioModel::new(
        &cfg,
        vb,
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
        },
        AttentionImplementation::Eager,
    )?;

    // Check depthformer codebook head.
    let df = model.depthformer().expect("depthformer loaded");
    assert_eq!(df.num_codebooks(), CB_COUNT);
    let df_in = rand_tensor(&mut rng, &[1, HIDDEN], 0.1)?;
    let cb_logits = df.forward_codebook(&df_in, 0)?;
    assert_eq!(cb_logits.dims2()?, (1, CB_SIZE));

    // 2 audio tokens + 2 text tokens = 4 tokens
    let mel = rand_tensor(&mut rng, &[1, N_MELS, A_FRAMES], 0.1)?;
    let input_ids = Tensor::from_slice(&[1u32, AUDIO_TOK, AUDIO_TOK, 7], (1, 4), &device)?;
    let seqlen_offsets = [0usize];
    let context_lens = [(3usize, 1)];
    let position_ids = [0usize];
    let flash_params = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(
        &seqlen_offsets,
        &context_lens,
        &position_ids,
        None,
        &flash_params,
    );
    let logits = model.forward(&input_ids, Some(mel), &mut ctx)?;
    assert_eq!(logits.dims3()?, (1, 1, VOCAB));
    assert!(
        logits
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|v| v.is_finite())
    );
    Ok(())
}
