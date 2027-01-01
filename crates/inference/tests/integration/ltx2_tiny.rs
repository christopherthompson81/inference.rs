//! Synthetic tiny integration tests for Lightricks LTX-2.5: dual-stream AV DiT (CPU/CUDA parity),
//! Gemma 4 text encoder + V2 feature extractor + 1D connectors, Conv Video VAE, Latent Upsampler,
//! Audio VAE + BigVGAN Vocoder, WAV export, and `VideoJob` JSON round-trip.

use std::collections::HashMap;
use std::path::Path;

use inference_models_diffusion::ltx2::audio_vae::Ltx2AudioPipeline;
use inference_models_diffusion::ltx2::pipeline::{
    DISTILLED_SIGMAS, video_tensor_to_rgb24, write_stereo_wav,
};
use inference_models_diffusion::ltx2::rope::{
    SpatioTemporalScaleFactors, audio_time_coords, patchify_audio, patchify_video,
    unpatchify_audio, unpatchify_video, video_pixel_coords,
};
use inference_models_diffusion::ltx2::text_encoder::Ltx2TextEncoder;
use inference_models_diffusion::ltx2::transformer::{
    Ltx2ModalityInput, Ltx2Transformer, euler_ancestral_step,
};
use inference_models_diffusion::ltx2::upsampler::LatentUpsampler;
use inference_models_diffusion::ltx2::video_vae::ConvVideoDecoder;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};
use serde_json::json;

const GPU_TOL: f32 = 1e-3;

fn put(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    name: &str,
    shape: &[usize],
    std: f32,
) {
    let n: usize = shape.iter().product();
    let dist = Normal::new(0.0f32, std.max(1e-6)).unwrap();
    let vals: Vec<f32> = if std == 0.0 {
        vec![0.0; n]
    } else {
        (0..n).map(|_| dist.sample(rng)).collect()
    };
    tensors.insert(
        name.to_string(),
        Tensor::from_vec(vals, shape, &Device::Cpu).unwrap(),
    );
}

fn put_ones(tensors: &mut HashMap<String, Tensor>, name: &str, shape: &[usize]) {
    tensors.insert(
        name.to_string(),
        Tensor::ones(shape, DType::F32, &Device::Cpu).unwrap(),
    );
}

fn put_linear(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    prefix: &str,
    out_d: usize,
    in_d: usize,
    bias: bool,
) {
    put(
        tensors,
        rng,
        &format!("{prefix}.weight"),
        &[out_d, in_d],
        0.04,
    );
    if bias {
        put(tensors, rng, &format!("{prefix}.bias"), &[out_d], 0.01);
    }
}

fn put_adaln(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    prefix: &str,
    dim: usize,
    coeff: usize,
) {
    put_linear(
        tensors,
        rng,
        &format!("{prefix}.emb.timestep_embedder.linear_1"),
        dim,
        256,
        true,
    );
    put_linear(
        tensors,
        rng,
        &format!("{prefix}.emb.timestep_embedder.linear_2"),
        dim,
        dim,
        true,
    );
    put_linear(
        tensors,
        rng,
        &format!("{prefix}.linear"),
        coeff * dim,
        dim,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
fn put_attn(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    prefix: &str,
    q_dim: usize,
    ctx_dim: usize,
    inner: usize,
    heads: usize,
    gated: bool,
) {
    put_ones(tensors, &format!("{prefix}.q_norm.weight"), &[inner]);
    put_ones(tensors, &format!("{prefix}.k_norm.weight"), &[inner]);
    put_linear(tensors, rng, &format!("{prefix}.to_q"), inner, q_dim, true);
    put_linear(
        tensors,
        rng,
        &format!("{prefix}.to_k"),
        inner,
        ctx_dim,
        true,
    );
    put_linear(
        tensors,
        rng,
        &format!("{prefix}.to_v"),
        inner,
        ctx_dim,
        true,
    );
    if gated {
        put_linear(
            tensors,
            rng,
            &format!("{prefix}.to_gate_logits"),
            heads,
            q_dim,
            true,
        );
    }
    put_linear(
        tensors,
        rng,
        &format!("{prefix}.to_out.0"),
        q_dim,
        inner,
        true,
    );
}

fn save_with_config(
    path: &Path,
    tensors: &HashMap<String, Tensor>,
    config: &serde_json::Value,
) -> anyhow::Result<()> {
    let mut header = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert(
        "config".to_string(),
        serde_json::Value::String(config.to_string()),
    );
    header.insert("__metadata__".to_string(), serde_json::Value::Object(meta));

    let mut data = Vec::new();
    let mut keys: Vec<&String> = tensors.keys().collect();
    keys.sort();
    for key in keys {
        let t = &tensors[key];
        let vals = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let start = data.len();
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        header.insert(
            key.clone(),
            json!({
                "dtype": "F32",
                "shape": t.dims(),
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    std::fs::write(path, out)?;
    Ok(())
}

#[test]
fn ltx2_transformer_tiny_av_and_cuda_parity() -> anyhow::Result<()> {
    let mut rng = StdRng::seed_from_u64(42);
    let (v_heads, v_dhead, v_in, v_ctx) = (2usize, 12usize, 8usize, 24usize);
    let v_dim = v_heads * v_dhead; // 24
    let (a_heads, a_dhead, a_in, a_ctx) = (2usize, 8usize, 8usize, 16usize);
    let a_dim = a_heads * a_dhead; // 16
    let n_layers = 2usize;
    let coeff = 9usize; // cross_attention_adaln = true

    let mut t = HashMap::new();
    let p = "model.diffusion_model";
    put_linear(
        &mut t,
        &mut rng,
        &format!("{p}.patchify_proj"),
        v_dim,
        v_in,
        true,
    );
    put_adaln(&mut t, &mut rng, &format!("{p}.adaln_single"), v_dim, coeff);
    put(
        &mut t,
        &mut rng,
        &format!("{p}.scale_shift_table"),
        &[2, v_dim],
        0.02,
    );
    put_linear(
        &mut t,
        &mut rng,
        &format!("{p}.proj_out"),
        v_in,
        v_dim,
        true,
    );

    put_linear(
        &mut t,
        &mut rng,
        &format!("{p}.audio_patchify_proj"),
        a_dim,
        a_in,
        true,
    );
    put_adaln(
        &mut t,
        &mut rng,
        &format!("{p}.audio_adaln_single"),
        a_dim,
        coeff,
    );
    put(
        &mut t,
        &mut rng,
        &format!("{p}.audio_scale_shift_table"),
        &[2, a_dim],
        0.02,
    );
    put_linear(
        &mut t,
        &mut rng,
        &format!("{p}.audio_proj_out"),
        a_in,
        a_dim,
        true,
    );

    put_adaln(
        &mut t,
        &mut rng,
        &format!("{p}.av_ca_video_scale_shift_adaln_single"),
        v_dim,
        4,
    );
    put_adaln(
        &mut t,
        &mut rng,
        &format!("{p}.av_ca_audio_scale_shift_adaln_single"),
        a_dim,
        4,
    );
    put_adaln(
        &mut t,
        &mut rng,
        &format!("{p}.av_ca_a2v_gate_adaln_single"),
        v_dim,
        1,
    );
    put_adaln(
        &mut t,
        &mut rng,
        &format!("{p}.av_ca_v2a_gate_adaln_single"),
        a_dim,
        1,
    );

    for i in 0..n_layers {
        let b = format!("{p}.transformer_blocks.{i}");
        put_attn(
            &mut t,
            &mut rng,
            &format!("{b}.attn1"),
            v_dim,
            v_dim,
            v_dim,
            v_heads,
            true,
        );
        put_attn(
            &mut t,
            &mut rng,
            &format!("{b}.attn2"),
            v_dim,
            v_ctx,
            v_dim,
            v_heads,
            true,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{b}.ff.net.0.proj"),
            v_dim * 4,
            v_dim,
            false,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{b}.ff.net.2"),
            v_dim,
            v_dim * 4,
            false,
        );
        put(
            &mut t,
            &mut rng,
            &format!("{b}.scale_shift_table"),
            &[coeff, v_dim],
            0.02,
        );
        put(
            &mut t,
            &mut rng,
            &format!("{b}.prompt_scale_shift_table"),
            &[2, v_dim],
            0.02,
        );

        put_attn(
            &mut t,
            &mut rng,
            &format!("{b}.audio_attn1"),
            a_dim,
            a_dim,
            a_dim,
            a_heads,
            true,
        );
        put_attn(
            &mut t,
            &mut rng,
            &format!("{b}.audio_attn2"),
            a_dim,
            a_ctx,
            a_dim,
            a_heads,
            true,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{b}.audio_ff.net.0.proj"),
            a_dim * 4,
            a_dim,
            false,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{b}.audio_ff.net.2"),
            a_dim,
            a_dim * 4,
            false,
        );
        put(
            &mut t,
            &mut rng,
            &format!("{b}.audio_scale_shift_table"),
            &[coeff, a_dim],
            0.02,
        );
        put(
            &mut t,
            &mut rng,
            &format!("{b}.audio_prompt_scale_shift_table"),
            &[2, a_dim],
            0.02,
        );

        put_attn(
            &mut t,
            &mut rng,
            &format!("{b}.audio_to_video_attn"),
            v_dim,
            a_dim,
            a_dim,
            a_heads,
            true,
        );
        put_attn(
            &mut t,
            &mut rng,
            &format!("{b}.video_to_audio_attn"),
            a_dim,
            v_dim,
            a_dim,
            a_heads,
            true,
        );
        put(
            &mut t,
            &mut rng,
            &format!("{b}.scale_shift_table_a2v_ca_video"),
            &[5, v_dim],
            0.02,
        );
        put(
            &mut t,
            &mut rng,
            &format!("{b}.scale_shift_table_a2v_ca_audio"),
            &[5, a_dim],
            0.02,
        );
    }

    let cfg = json!({
        "transformer": {
            "num_attention_heads": v_heads,
            "attention_head_dim": v_dhead,
            "in_channels": v_in,
            "out_channels": v_in,
            "num_layers": n_layers,
            "cross_attention_dim": v_ctx,
            "audio_num_attention_heads": a_heads,
            "audio_attention_head_dim": a_dhead,
            "audio_in_channels": a_in,
            "audio_out_channels": a_in,
            "audio_cross_attention_dim": a_ctx,
            "rope_type": "split",
            "apply_gated_attention": true,
            "cross_attention_adaln": true,
            "use_prompt_adaln_single": false,
            "ff_bias": false,
            "audio_ff_bias": false
        }
    });

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("transformer.safetensors");
    save_with_config(&path, &t, &cfg)?;

    let v_lat = Tensor::randn(0.0f32, 1.0, (1, v_in, 2, 2, 2), &Device::Cpu)?;
    let a_lat = Tensor::randn(0.0f32, 1.0, (1, 2, 3, 4), &Device::Cpu)?;
    let v_ctx_t = Tensor::randn(0.0f32, 1.0, (1, 4, v_ctx), &Device::Cpu)?;
    let a_ctx_t = Tensor::randn(0.0f32, 1.0, (1, 4, a_ctx), &Device::Cpu)?;

    let run = |dev: &Device| -> anyhow::Result<(Tensor, Tensor)> {
        let model = Ltx2Transformer::load_safetensors(&path, DType::F32, None, dev)?;
        let vp = patchify_video(&v_lat.to_device(dev)?)?;
        let ap = patchify_audio(&a_lat.to_device(dev)?)?;
        let v_in_m = Ltx2ModalityInput {
            latent: vp.clone(),
            timesteps: Tensor::full(DISTILLED_SIGMAS[0], (1, vp.dim(1)?), dev)?,
            positions: video_pixel_coords(
                1,
                2,
                2,
                2,
                SpatioTemporalScaleFactors::default(),
                24.0,
                true,
                dev,
            )?,
            context: v_ctx_t.to_device(dev)?,
            context_mask: None,
            sigma: DISTILLED_SIGMAS[0],
        };
        let a_in_m = Ltx2ModalityInput {
            latent: ap.clone(),
            timesteps: Tensor::full(DISTILLED_SIGMAS[0], (1, ap.dim(1)?), dev)?,
            positions: audio_time_coords(1, 3, 16_000, 160, 4, true, dev)?,
            context: a_ctx_t.to_device(dev)?,
            context_mask: None,
            sigma: DISTILLED_SIGMAS[0],
        };
        let (vx0, ax0) = model.forward_x0(&v_in_m, Some(&a_in_m))?;
        let ax0 = ax0.expect("audio output");
        let v_step = euler_ancestral_step(
            &vp,
            &vx0,
            DISTILLED_SIGMAS[0],
            DISTILLED_SIGMAS[1],
            0.0,
            1.0,
            None,
        )?;
        let v_un = unpatchify_video(&v_step, 2, 2, 2)?;
        let a_un = unpatchify_audio(&ax0, 2, 4)?;
        Ok((v_un.to_device(&Device::Cpu)?, a_un.to_device(&Device::Cpu)?))
    };

    let (v_cpu, a_cpu) = run(&Device::Cpu)?;
    assert_eq!(v_cpu.dims(), &[1, v_in, 2, 2, 2]);
    assert_eq!(a_cpu.dims(), &[1, 2, 3, 4]);

    if cfg!(feature = "cuda")
        && let Ok(cuda) = Device::new_cuda(0)
    {
        let (v_gpu, a_gpu) = run(&cuda)?;
        let v_diff = (&v_cpu - &v_gpu)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        let a_diff = (&a_cpu - &a_gpu)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        anyhow::ensure!(v_diff < GPU_TOL, "LTX-2.5 video CPU vs CUDA diff {v_diff}");
        anyhow::ensure!(a_diff < GPU_TOL, "LTX-2.5 audio CPU vs CUDA diff {a_diff}");
    }
    Ok(())
}

#[test]
fn ltx2_text_encoder_tiny_gemma4_and_connectors() -> anyhow::Result<()> {
    let mut rng = StdRng::seed_from_u64(77);
    let (vocab, h_dim, inter, n_layers) = (64usize, 16usize, 32usize, 2usize);
    let (heads, kv_heads, hd) = (2usize, 1usize, 8usize);
    let (c_heads, c_dhead) = (2usize, 8usize);
    let c_dim = c_heads * c_dhead; // 16
    let flat_dim = h_dim * (n_layers + 1);

    let mut t = HashMap::new();
    put(
        &mut t,
        &mut rng,
        "model.language_model.embed_tokens.weight",
        &[vocab, h_dim],
        0.05,
    );
    put_ones(&mut t, "model.language_model.norm.weight", &[h_dim]);
    for i in 0..n_layers {
        let l = format!("model.language_model.layers.{i}");
        put_ones(&mut t, &format!("{l}.input_layernorm.weight"), &[h_dim]);
        put_ones(
            &mut t,
            &format!("{l}.post_attention_layernorm.weight"),
            &[h_dim],
        );
        put_ones(
            &mut t,
            &format!("{l}.pre_feedforward_layernorm.weight"),
            &[h_dim],
        );
        put_ones(
            &mut t,
            &format!("{l}.post_feedforward_layernorm.weight"),
            &[h_dim],
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{l}.self_attn.q_proj"),
            heads * hd,
            h_dim,
            false,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{l}.self_attn.k_proj"),
            kv_heads * hd,
            h_dim,
            false,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{l}.self_attn.v_proj"),
            kv_heads * hd,
            h_dim,
            false,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{l}.self_attn.o_proj"),
            h_dim,
            heads * hd,
            false,
        );
        put_ones(&mut t, &format!("{l}.self_attn.q_norm.weight"), &[hd]);
        put_ones(&mut t, &format!("{l}.self_attn.k_norm.weight"), &[hd]);
        put_linear(
            &mut t,
            &mut rng,
            &format!("{l}.mlp.gate_proj"),
            inter,
            h_dim,
            false,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{l}.mlp.up_proj"),
            inter,
            h_dim,
            false,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{l}.mlp.down_proj"),
            h_dim,
            inter,
            false,
        );
    }

    put_linear(
        &mut t,
        &mut rng,
        "text_embedding_projection.video_aggregate_embed",
        c_dim,
        flat_dim,
        true,
    );
    put_linear(
        &mut t,
        &mut rng,
        "text_embedding_projection.audio_aggregate_embed",
        c_dim,
        flat_dim,
        true,
    );

    for conn in ["video_embeddings_connector", "audio_embeddings_connector"] {
        put(
            &mut t,
            &mut rng,
            &format!("{conn}.learnable_registers"),
            &[128, c_dim],
            0.05,
        );
        put_attn(
            &mut t,
            &mut rng,
            &format!("{conn}.transformer_1d_blocks.0.attn1"),
            c_dim,
            c_dim,
            c_dim,
            c_heads,
            false,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{conn}.transformer_1d_blocks.0.ff.net.0.proj"),
            c_dim * 4,
            c_dim,
            true,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{conn}.transformer_1d_blocks.0.ff.net.2"),
            c_dim,
            c_dim * 4,
            true,
        );
    }

    let te_meta = json!({
        "text_config": {
            "vocab_size": vocab,
            "hidden_size": h_dim,
            "intermediate_size": inter,
            "num_hidden_layers": n_layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": hd,
            "global_head_dim": hd,
            "sliding_window": 16,
            "sliding_window_pattern": 2
        }
    });
    let tx_meta = json!({
        "transformer": {
            "connector_num_attention_heads": c_heads,
            "connector_attention_head_dim": c_dhead,
            "connector_num_layers": 1,
            "audio_connector_num_attention_heads": c_heads,
            "audio_connector_attention_head_dim": c_dhead,
            "audio_connector_num_layers": 1
        }
    });

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("text_encoder.safetensors");
    save_with_config(&path, &t, &te_meta)?;

    let enc = Ltx2TextEncoder::load_safetensors(&path, &tx_meta, DType::F32, None, &Device::Cpu)?;
    let ids = Tensor::from_vec(vec![1u32, 5, 9, 0], (1, 4), &Device::Cpu)?;
    let mask = Tensor::from_vec(vec![1u32, 1, 1, 0], (1, 4), &Device::Cpu)?;
    let out = enc.encode_tokens(&ids, &mask)?;
    assert_eq!(out.video_context.dims(), &[1, 4, c_dim]);
    assert_eq!(out.audio_context.expect("audio ctx").dims(), &[1, 4, c_dim]);
    Ok(())
}

#[test]
fn ltx2_video_vae_upsampler_and_audio_pipeline_tiny() -> anyhow::Result<()> {
    let mut rng = StdRng::seed_from_u64(123);
    let dir = tempfile::tempdir()?;

    // 1. Tiny ConvVideoDecoder: latent_c=8, base_c=4, 1 compress_all (x2 t/h/w, mult=2) + patch_size=2.
    let mut vt = HashMap::new();
    put(
        &mut vt,
        &mut rng,
        "per_channel_statistics.mean-of-means",
        &[8],
        0.0,
    );
    put_ones(&mut vt, "per_channel_statistics.std-of-means", &[8]);
    put(
        &mut vt,
        &mut rng,
        "decoder.conv_in.conv.weight",
        &[8, 8, 3, 3, 3],
        0.04,
    );
    put(&mut vt, &mut rng, "decoder.conv_in.conv.bias", &[8], 0.01);
    // up_blocks.0 = compress_all (in=8, stride=2x2x2, reduction=2 -> out_conv=32 -> out_c=4)
    put(
        &mut vt,
        &mut rng,
        "decoder.up_blocks.0.conv.conv.weight",
        &[32, 8, 3, 3, 3],
        0.04,
    );
    put(
        &mut vt,
        &mut rng,
        "decoder.up_blocks.0.conv.conv.bias",
        &[32],
        0.01,
    );
    // up_blocks.1 = res_x (1 layer, c=4)
    put(
        &mut vt,
        &mut rng,
        "decoder.up_blocks.1.res_blocks.0.conv1.conv.weight",
        &[4, 4, 3, 3, 3],
        0.04,
    );
    put(
        &mut vt,
        &mut rng,
        "decoder.up_blocks.1.res_blocks.0.conv1.conv.bias",
        &[4],
        0.01,
    );
    put(
        &mut vt,
        &mut rng,
        "decoder.up_blocks.1.res_blocks.0.conv2.conv.weight",
        &[4, 4, 3, 3, 3],
        0.04,
    );
    put(
        &mut vt,
        &mut rng,
        "decoder.up_blocks.1.res_blocks.0.conv2.conv.bias",
        &[4],
        0.01,
    );
    // conv_out: 4 -> 3 * 2^2 = 12
    put(
        &mut vt,
        &mut rng,
        "decoder.conv_out.conv.weight",
        &[12, 4, 3, 3, 3],
        0.04,
    );
    put(&mut vt, &mut rng, "decoder.conv_out.conv.bias", &[12], 0.01);

    let vae_cfg = json!({
        "vae": {
            "latent_channels": 8,
            "out_channels": 3,
            "patch_size": 2,
            "decoder_base_channels": 4,
            "norm_layer": "pixel_norm",
            "causal_decoder": false,
            "timestep_conditioning": false,
            "decoder_blocks": [
                ["res_x", {"num_layers": 1}],
                ["compress_all", {"multiplier": 2, "residual": true}]
            ]
        }
    });
    let vae_path = dir.path().join("video_vae.safetensors");
    save_with_config(&vae_path, &vt, &vae_cfg)?;

    let vae = ConvVideoDecoder::load_safetensors(&vae_path, DType::F32, &Device::Cpu)?;
    let lat = Tensor::randn(0.0f32, 1.0, (1, 8, 2, 2, 2), &Device::Cpu)?;
    let video = vae.decode(&lat, None)?;
    // F = 2*2 - 1 = 3, H = 2*2*2 = 8, W = 2*2*2 = 8
    assert_eq!(video.dims(), &[1, 3, 3, 8, 8]);
    let (rgb, f, h, w) = video_tensor_to_rgb24(&video)?;
    assert_eq!((f, h, w, rgb.len()), (3, 8, 8, 3 * 8 * 8 * 3));

    // 2. Tiny LatentUpsampler (x2 spatial, dims=3, in_c=8, mid_c=32, 1 block/stage).
    let mut ut = HashMap::new();
    put(
        &mut ut,
        &mut rng,
        "initial_conv.weight",
        &[32, 8, 3, 3, 3],
        0.04,
    );
    put(&mut ut, &mut rng, "initial_conv.bias", &[32], 0.01);
    put_ones(&mut ut, "initial_norm.weight", &[32]);
    put(&mut ut, &mut rng, "initial_norm.bias", &[32], 0.0);
    for blk in ["res_blocks.0", "post_upsample_res_blocks.0"] {
        put(
            &mut ut,
            &mut rng,
            &format!("{blk}.conv1.weight"),
            &[32, 32, 3, 3, 3],
            0.04,
        );
        put(&mut ut, &mut rng, &format!("{blk}.conv1.bias"), &[32], 0.01);
        put_ones(&mut ut, &format!("{blk}.norm1.weight"), &[32]);
        put(&mut ut, &mut rng, &format!("{blk}.norm1.bias"), &[32], 0.0);
        put(
            &mut ut,
            &mut rng,
            &format!("{blk}.conv2.weight"),
            &[32, 32, 3, 3, 3],
            0.04,
        );
        put(&mut ut, &mut rng, &format!("{blk}.conv2.bias"), &[32], 0.01);
        put_ones(&mut ut, &format!("{blk}.norm2.weight"), &[32]);
        put(&mut ut, &mut rng, &format!("{blk}.norm2.bias"), &[32], 0.0);
    }
    put(
        &mut ut,
        &mut rng,
        "upsampler.0.weight",
        &[128, 32, 3, 3],
        0.04,
    );
    put(&mut ut, &mut rng, "upsampler.0.bias", &[128], 0.01);
    put(
        &mut ut,
        &mut rng,
        "final_conv.weight",
        &[8, 32, 3, 3, 3],
        0.04,
    );
    put(&mut ut, &mut rng, "final_conv.bias", &[8], 0.01);

    let up_cfg = json!({
        "upsampler": {
            "in_channels": 8,
            "mid_channels": 32,
            "num_blocks_per_stage": 1,
            "dims": 3,
            "spatial_upsample": true,
            "temporal_upsample": false
        }
    });
    let up_path = dir.path().join("upsampler.safetensors");
    save_with_config(&up_path, &ut, &up_cfg)?;
    let upsampler = LatentUpsampler::load_safetensors(&up_path, DType::F32, &Device::Cpu)?;
    let up_lat = upsampler.upsample_normalized(&lat, &vae.per_channel_statistics)?;
    assert_eq!(up_lat.dims(), &[1, 8, 2, 4, 4]);

    // 3. Tiny AudioVaeDecoder + Vocoder + WAV write.
    let mut at = HashMap::new();
    // ch=8, ch_mult=[1], num_res_blocks=0 (1 block/level), z_channels=2, mel_bins=4, out_ch=2 -> vocoder in_c = 2*4 = 8
    put(
        &mut at,
        &mut rng,
        "per_channel_statistics.mean-of-means",
        &[8],
        0.0,
    );
    put_ones(&mut at, "per_channel_statistics.std-of-means", &[8]);
    put(
        &mut at,
        &mut rng,
        "decoder.conv_in.weight",
        &[8, 2, 3, 3],
        0.04,
    );
    put(&mut at, &mut rng, "decoder.conv_in.bias", &[8], 0.01);
    for blk in [
        "decoder.mid.block_1",
        "decoder.mid.block_2",
        "decoder.up.0.block.0",
    ] {
        put_ones(&mut at, &format!("{blk}.norm1.weight"), &[8]);
        put(&mut at, &mut rng, &format!("{blk}.norm1.bias"), &[8], 0.0);
        put(
            &mut at,
            &mut rng,
            &format!("{blk}.conv1.weight"),
            &[8, 8, 3, 3],
            0.04,
        );
        put(&mut at, &mut rng, &format!("{blk}.conv1.bias"), &[8], 0.01);
        put_ones(&mut at, &format!("{blk}.norm2.weight"), &[8]);
        put(&mut at, &mut rng, &format!("{blk}.norm2.bias"), &[8], 0.0);
        put(
            &mut at,
            &mut rng,
            &format!("{blk}.conv2.weight"),
            &[8, 8, 3, 3],
            0.04,
        );
        put(&mut at, &mut rng, &format!("{blk}.conv2.bias"), &[8], 0.01);
    }
    put_ones(&mut at, "decoder.norm_out.weight", &[8]);
    put(&mut at, &mut rng, "decoder.norm_out.bias", &[8], 0.0);
    put(
        &mut at,
        &mut rng,
        "decoder.conv_out.weight",
        &[2, 8, 3, 3],
        0.04,
    );
    put(&mut at, &mut rng, "decoder.conv_out.bias", &[2], 0.01);

    // Vocoder: in=8, init_ch=8, upsample_rates=[2], kernel=[4], resblock_k=[3]
    put(
        &mut at,
        &mut rng,
        "vocoder.conv_pre.weight",
        &[8, 8, 7],
        0.04,
    );
    put(&mut at, &mut rng, "vocoder.conv_pre.bias", &[8], 0.01);
    put(&mut at, &mut rng, "vocoder.ups.0.weight", &[8, 4, 4], 0.04);
    put(&mut at, &mut rng, "vocoder.ups.0.bias", &[4], 0.01);
    for i in 0..3 {
        put(
            &mut at,
            &mut rng,
            &format!("vocoder.resblocks.0.convs1.{i}.weight"),
            &[4, 4, 3],
            0.04,
        );
        put(
            &mut at,
            &mut rng,
            &format!("vocoder.resblocks.0.convs1.{i}.bias"),
            &[4],
            0.01,
        );
        put(
            &mut at,
            &mut rng,
            &format!("vocoder.resblocks.0.convs2.{i}.weight"),
            &[4, 4, 3],
            0.04,
        );
        put(
            &mut at,
            &mut rng,
            &format!("vocoder.resblocks.0.convs2.{i}.bias"),
            &[4],
            0.01,
        );
        put(
            &mut at,
            &mut rng,
            &format!("vocoder.resblocks.0.acts.{}.alpha", i * 2),
            &[4],
            0.0,
        );
        put(
            &mut at,
            &mut rng,
            &format!("vocoder.resblocks.0.acts.{}.beta", i * 2),
            &[4],
            0.0,
        );
        put(
            &mut at,
            &mut rng,
            &format!("vocoder.resblocks.0.acts.{}.alpha", i * 2 + 1),
            &[4],
            0.0,
        );
        put(
            &mut at,
            &mut rng,
            &format!("vocoder.resblocks.0.acts.{}.beta", i * 2 + 1),
            &[4],
            0.0,
        );
    }
    put(&mut at, &mut rng, "vocoder.act_post.alpha", &[4], 0.0);
    put(&mut at, &mut rng, "vocoder.act_post.beta", &[4], 0.0);
    put(
        &mut at,
        &mut rng,
        "vocoder.conv_post.weight",
        &[2, 4, 7],
        0.04,
    );
    put(&mut at, &mut rng, "vocoder.conv_post.bias", &[2], 0.01);

    let avae_cfg = json!({
        "audio_vae": {
            "ch": 8,
            "out_ch": 2,
            "ch_mult": [1],
            "num_res_blocks": 0,
            "z_channels": 2,
            "causality_axis": "height",
            "mel_bins": 4
        },
        "vocoder": {
            "in_channels": 8,
            "upsample_initial_channel": 8,
            "upsample_rates": [2],
            "upsample_kernel_sizes": [4],
            "resblock_kernel_sizes": [3],
            "activation": "snakebeta",
            "output_sampling_rate": 24000
        }
    });
    let avae_path = dir.path().join("audio_vae.safetensors");
    save_with_config(&avae_path, &at, &avae_cfg)?;

    let mut audio_pipe = Ltx2AudioPipeline::load_safetensors(&avae_path, DType::F32, &Device::Cpu)?;
    audio_pipe.vocoder.config.in_channels = 8;
    let a_lat = Tensor::randn(0.0f32, 1.0, (1, 2, 2, 4), &Device::Cpu)?;
    let (wav, sr) = audio_pipe.decode_waveform(&a_lat)?;
    assert_eq!(sr, 24_000);
    assert_eq!(wav.dim(0)?, 2);
    let wav_path = dir.path().join("out.wav");
    write_stereo_wav(&wav_path, &wav, sr)?;
    assert!(std::fs::metadata(&wav_path)?.len() > 44);
    Ok(())
}
