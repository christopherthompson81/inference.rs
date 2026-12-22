//! Tiny random-weight T5 / FLAN-T5 / mT5 / UMT5 (`T5ForConditionalGeneration`,
//! `MT5ForConditionalGeneration`, `UMT5ForConditionalGeneration`, `T5EncoderModel`):
//! verifies shared block-0 relative bias (T5/FLAN-T5) vs per-layer relative bias (UMT5),
//! dense (`relu`) and gated (`gated-gelu`) FFNs, tied vs untied LM head, encoder-decoder
//! cross-attention, and standalone `T5EncoderModel` bidirectionality.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_other::loaders::{T5EncoderLoader, T5Loader};
use inference_models_other::t5::{T5Config, T5EncoderModel, T5ForConditionalGeneration};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, EmbeddingModelLoader, NormalLoaderType};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2;
const VOCAB: usize = 128;
const D_MODEL: usize = 32;
const D_FF: usize = 64;
const HEADS: usize = 4;
const D_KV: usize = 8;
const BUCKETS: usize = 16;
const WEIGHT_SEED: u64 = 0x5435_0000;
const WEIGHT_STD: f32 = 0.06;

fn loading_meta(device: &Device) -> NormalLoadingMetadata {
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

fn insert_attn(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    prefix: &str,
    has_rel_bias: bool,
) -> anyhow::Result<()> {
    let inner = HEADS * D_KV;
    for (name, out_d, in_d) in [
        ("q", inner, D_MODEL),
        ("k", inner, D_MODEL),
        ("v", inner, D_MODEL),
        ("o", D_MODEL, inner),
    ] {
        tensors.insert(
            format!("{prefix}.{name}.weight"),
            rand_tensor(rng, &[out_d, in_d], WEIGHT_STD)?,
        );
    }
    if has_rel_bias {
        tensors.insert(
            format!("{prefix}.relative_attention_bias.weight"),
            rand_tensor(rng, &[BUCKETS, HEADS], WEIGHT_STD)?,
        );
    }
    Ok(())
}

fn insert_ffn(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    prefix: &str,
    gated: bool,
) -> anyhow::Result<()> {
    if gated {
        tensors.insert(
            format!("{prefix}.DenseReluDense.wi_0.weight"),
            rand_tensor(rng, &[D_FF, D_MODEL], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{prefix}.DenseReluDense.wi_1.weight"),
            rand_tensor(rng, &[D_FF, D_MODEL], WEIGHT_STD)?,
        );
    } else {
        tensors.insert(
            format!("{prefix}.DenseReluDense.wi.weight"),
            rand_tensor(rng, &[D_FF, D_MODEL], WEIGHT_STD)?,
        );
    }
    tensors.insert(
        format!("{prefix}.DenseReluDense.wo.weight"),
        rand_tensor(rng, &[D_MODEL, D_FF], WEIGHT_STD)?,
    );
    Ok(())
}

fn synthetic_vb(
    device: &Device,
    per_layer_bias: bool,
    gated: bool,
    tied: bool,
    include_decoder: bool,
) -> anyhow::Result<inference_quant::ShardedVarBuilder> {
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED ^ u64::from(per_layer_bias));
    let mut tensors = HashMap::new();
    tensors.insert(
        "shared.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, D_MODEL], WEIGHT_STD)?,
    );
    for l in 0..LAYERS {
        let ep = format!("encoder.block.{l}.layer");
        tensors.insert(
            format!("{ep}.0.layer_norm.weight"),
            Tensor::ones(D_MODEL, DType::F32, device)?,
        );
        insert_attn(
            &mut tensors,
            &mut rng,
            &format!("{ep}.0.SelfAttention"),
            per_layer_bias || l == 0,
        )?;
        tensors.insert(
            format!("{ep}.1.layer_norm.weight"),
            Tensor::ones(D_MODEL, DType::F32, device)?,
        );
        insert_ffn(&mut tensors, &mut rng, &format!("{ep}.1"), gated)?;
    }
    tensors.insert(
        "encoder.final_layer_norm.weight".to_string(),
        Tensor::ones(D_MODEL, DType::F32, device)?,
    );

    if include_decoder {
        for l in 0..LAYERS {
            let dp = format!("decoder.block.{l}.layer");
            tensors.insert(
                format!("{dp}.0.layer_norm.weight"),
                Tensor::ones(D_MODEL, DType::F32, device)?,
            );
            insert_attn(
                &mut tensors,
                &mut rng,
                &format!("{dp}.0.SelfAttention"),
                per_layer_bias || l == 0,
            )?;
            tensors.insert(
                format!("{dp}.1.layer_norm.weight"),
                Tensor::ones(D_MODEL, DType::F32, device)?,
            );
            insert_attn(
                &mut tensors,
                &mut rng,
                &format!("{dp}.1.EncDecAttention"),
                false,
            )?;
            tensors.insert(
                format!("{dp}.2.layer_norm.weight"),
                Tensor::ones(D_MODEL, DType::F32, device)?,
            );
            insert_ffn(&mut tensors, &mut rng, &format!("{dp}.2"), gated)?;
        }
        tensors.insert(
            "decoder.final_layer_norm.weight".to_string(),
            Tensor::ones(D_MODEL, DType::F32, device)?,
        );
        if !tied {
            tensors.insert(
                "lm_head.weight".to_string(),
                rand_tensor(&mut rng, &[VOCAB, D_MODEL], WEIGHT_STD)?,
            );
        }
    }

    Ok(inference_quant::ShardedSafeTensors::wrap(
        tensors,
        DType::F32,
        device.clone(),
    ))
}

#[test]
fn t5_umt5_seq2seq_and_encoder_tiny() -> anyhow::Result<()> {
    for arch in [
        "T5ForConditionalGeneration",
        "T5WithLMHeadModel",
        "MT5ForConditionalGeneration",
        "UMT5ForConditionalGeneration",
        "UMT5Model",
    ] {
        assert_eq!(
            NormalLoaderType::from_causal_lm_name(arch)?,
            NormalLoaderType::T5
        );
    }

    let device = Device::Cpu;
    let t5_loader = T5Loader;
    let enc_loader = T5EncoderLoader;

    // Case 1: T5 (shared block-0 rel bias, relu FFN, tied head)
    // Case 2: UMT5 (per-layer rel bias, gated-gelu FFN, untied head)
    for (per_layer_bias, ff_proj, gated, tied) in [
        (false, "relu", false, true),
        (true, "gated-gelu", true, false),
    ] {
        let cfg_json = serde_json::json!({
            "vocab_size": VOCAB,
            "d_model": D_MODEL,
            "d_ff": D_FF,
            "d_kv": D_KV,
            "num_layers": LAYERS,
            "num_decoder_layers": LAYERS,
            "num_heads": HEADS,
            "relative_attention_num_buckets": BUCKETS,
            "relative_attention_max_distance": 64,
            "layer_norm_epsilon": 1e-6,
            "feed_forward_proj": ff_proj,
            "tie_word_embeddings": tied,
            "decoder_start_token_id": 0,
            "per_layer_rel_bias": per_layer_bias
        })
        .to_string();

        let sizes = t5_loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
        assert_eq!(sizes.len(), LAYERS);
        assert!(sizes[0] > 0);
        assert!(!enc_loader.has_causal_attention(&cfg_json)?);

        let cfg: T5Config = serde_json::from_str(&cfg_json)?;

        // Encoder-decoder forward
        let vb = synthetic_vb(&device, per_layer_bias, gated, tied, true)?;
        let model = T5ForConditionalGeneration::new(
            &cfg,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )?;
        let src = Tensor::from_slice(&[1u32, 5, 12, 7], (1, 4), &device)?;
        let enc_hidden = model.encode(&src)?;
        assert_eq!(enc_hidden.dims3()?, (1, 4, D_MODEL));
        let dec_ids = Tensor::from_slice(&[0u32, 3], (1, 2), &device)?;
        let seqlen_offsets = [0usize];
        let context_lens = [(1usize, 1)];
        let position_ids = [0usize];
        let flash_params = FlashParams::empty(false);
        let mut ctx = ModelForwardContext::new(
            &seqlen_offsets,
            &context_lens,
            &position_ids,
            None,
            &flash_params,
        );
        let logits = model.decode(&dec_ids, &enc_hidden, &mut ctx)?;
        assert_eq!(logits.dims3()?, (1, 1, VOCAB));
        assert!(
            logits
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .all(|v| v.is_finite())
        );

        // Standalone T5EncoderModel bidirectionality check
        let enc_vb = synthetic_vb(&device, per_layer_bias, gated, tied, false)?;
        let encoder = T5EncoderModel::new(
            &cfg,
            enc_vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )?;
        let src_b = Tensor::from_slice(&[1u32, 5, 12, 9], (1, 4), &device)?;
        let e_a = encoder.forward(&src)?;
        let e_b = encoder.forward(&src_b)?;
        assert_eq!(e_a.dims3()?, (1, 4, D_MODEL));
        let f_a = e_a.narrow(1, 0, 1)?.flatten_all()?.to_vec1::<f32>()?;
        let f_b = e_b.narrow(1, 0, 1)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(f_a.iter().all(|v| v.is_finite()));
        assert_ne!(f_a, f_b);
    }
    Ok(())
}
