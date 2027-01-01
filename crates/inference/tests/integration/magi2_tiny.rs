//! Synthetic tiny integration tests for SandAI MAGI-2 (BF16 & AtomicChat W3A8):
//! - W3A8 / W4A8 / W5A8 / W6A8 bit-plane codec + signed Hadamard H_4^p rotation equivalence
//! - FourierRoPE, sequence assembly, shifted Euler schedule, and prompt formatting
//! - Multi-shard BF16 DiT (mHC + Multi-Head MoE + MM layers): Resident vs Streaming parity (CPU & CUDA)
//! - Multi-shard W3A8 (`comfy_quant`) DiT with per-expert mmap slicing: Resident vs Streaming parity
//! - TurboVAED 3D video decoder (sliding-window chunking) and EAR_VAE stereo audio decoder

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use inference_models_diffusion::magi2::ear_vae::{AudioVae, EarVaeConfig};
use inference_models_diffusion::magi2::pipeline::{
    NoMagi2Progress, denoise, shift_timestep, write_stereo_wav,
};
use inference_models_diffusion::magi2::rope::{Magi2References, Magi2Sequence};
use inference_models_diffusion::magi2::streaming::Magi2ShardStore;
use inference_models_diffusion::magi2::text_encoder::{
    AUDIO_PLACEHOLDER, ReferenceSlot, format_joint_prompt,
};
use inference_models_diffusion::magi2::transformer::{
    Magi2ExecutionMode, Magi2Transformer, attention_with_sinks, rms_norm, swiglu7,
};
use inference_models_diffusion::magi2::turbo_vaed::{TurboVaed, TurboVaedConfig};
use inference_models_diffusion::magi2::w3a8::{
    FIXED_LUT8, FIXED_LUT16, Magi2Linear, pack_codes_cpu, rotate_groups, unpack_codes_cpu,
};
use inference_models_diffusion::magi2::{
    Magi2Config, Magi2DataProxyConfig, Magi2MhcConfig, Magi2MoEConfig, latent_lengths,
    preset_dimensions, sample_noise, tail_frames,
};
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use serde_json::json;

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    let af = a
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let bf = b
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(af.len(), bf.len());
    af.iter()
        .zip(bf.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn rand_f32(rng: &mut StdRng, n: usize, std: f32) -> Vec<f32> {
    let dist = Normal::new(0.0f32, std.max(1e-6)).unwrap();
    (0..n).map(|_| dist.sample(rng)).collect()
}

/// Raw owned tensor entry for writing synthetic `.safetensors` shards (including I8, U8, F8_E4M3, F32).
struct RawTensor {
    dtype: StDtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl RawTensor {
    fn f32(shape: Vec<usize>, data: &[f32]) -> Self {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            dtype: StDtype::F32,
            shape,
            bytes,
        }
    }

    fn i8_raw(shape: Vec<usize>, bytes: Vec<u8>) -> Self {
        Self {
            dtype: StDtype::I8,
            shape,
            bytes,
        }
    }

    fn u8(shape: Vec<usize>, data: &[u8]) -> Self {
        Self {
            dtype: StDtype::U8,
            shape,
            bytes: data.to_vec(),
        }
    }

    /// Valid positive F8_E4M3 scale bytes (`0x28` = 0.25, `0x30` = 0.5, `0x34` = 0.75, `0x38` = 1.0, `0x3c` = 1.5).
    fn f8_e4m3_scales(shape: Vec<usize>, count: usize) -> Self {
        const PALETTE: [u8; 5] = [0x28, 0x30, 0x34, 0x38, 0x3c];
        let bytes: Vec<u8> = (0..count).map(|i| PALETTE[i % PALETTE.len()]).collect();
        Self {
            dtype: StDtype::F8_E4M3,
            shape,
            bytes,
        }
    }
}

fn save_raw_safetensors(path: &Path, tensors: &HashMap<String, RawTensor>) {
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, v)| {
            (
                k.as_str(),
                TensorView::new(v.dtype, v.shape.clone(), &v.bytes).unwrap(),
            )
        })
        .collect();
    let bytes = safetensors::serialize(views, None).unwrap();
    std::fs::write(path, bytes).unwrap();
}

/// Quantizes a 2D `[out, in]` or 3D `[experts, out, in]` weight matrix into `comfy_quant` W3A8 tensors.
fn insert_w3a8_tensors(
    shard: &mut HashMap<String, RawTensor>,
    prefix: &str,
    shape: &[usize],
    rng: &mut StdRng,
    group_size: usize,
    convrot_groupsize: usize,
) {
    let in_dim = *shape.last().unwrap();
    let rows: usize = shape[..shape.len() - 1].iter().product();
    let num_groups = in_dim / group_size;

    let codes: Vec<u8> = (0..(rows * in_dim))
        .map(|i| ((i * 5 + 3) % 8) as u8)
        .collect();
    let packed = pack_codes_cpu(&codes, rows, in_dim, 3).unwrap();
    let mut w_shape = shape.to_vec();
    *w_shape.last_mut().unwrap() = (in_dim * 3) / 8;
    shard.insert(
        format!("{prefix}.weight"),
        RawTensor::i8_raw(w_shape, packed),
    );

    let mut s_rel_shape = shape.to_vec();
    *s_rel_shape.last_mut().unwrap() = num_groups;
    shard.insert(
        format!("{prefix}.weight_s_rel"),
        RawTensor::f8_e4m3_scales(s_rel_shape, rows * num_groups),
    );

    let s_ch: Vec<f32> = rand_f32(rng, rows, 0.005)
        .into_iter()
        .map(|x| x.abs().clamp(0.001, 0.02))
        .collect();
    let s_ch_shape = shape[..shape.len() - 1].to_vec();
    shard.insert(
        format!("{prefix}.weight_s_channel"),
        RawTensor::f32(s_ch_shape, &s_ch),
    );
    shard.insert(
        format!("{prefix}.weight_codebook"),
        RawTensor::f32(vec![8], &FIXED_LUT8),
    );

    let meta = json!({
        "format": "w3a8_int8",
        "group_size": group_size,
        "convrot_groupsize": convrot_groupsize,
    })
    .to_string();
    shard.insert(
        format!("{prefix}.comfy_quant"),
        RawTensor::u8(vec![meta.len()], meta.as_bytes()),
    );
}

fn tiny_magi2_config() -> Magi2Config {
    Magi2Config {
        num_layers: 4,
        hidden_size: 32,
        head_dim: 8,
        num_heads_q: 4,
        num_heads_kv: 2,
        video_in_channels: 8,
        audio_in_channels: 16,
        text_in_channels: 16,
        intermediate_size: 32,
        mm_layers: vec![0, 3],
        use_multimodal_rope: true,
        mhc_config: Magi2MhcConfig { num_stream: 4 },
        moe_config: Magi2MoEConfig {
            num_heads: 2,
            num_experts: 4,
            top_k: 2,
            route_scale: 2.5,
            expert_intermediate_size: 16,
            shared_expert_intermediate_size: 16,
            modality_specific_expert_intermediate_size: 16,
            split_merge_intermediate_size: Some(32),
            moe_layers: vec![1, 2],
        },
    }
}

/// Builds a synthetic 5-shard MAGI-2 checkpoint directory (shard 1 = pre/post, shards 2..5 = layers 0..3).
fn build_synthetic_magi2_dir(dir: &Path, cfg: &Magi2Config, quantize_w3a8: bool) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(cfg).unwrap(),
    )
    .unwrap();

    let mut rng = StdRng::seed_from_u64(if quantize_w3a8 { 2027 } else { 2026 });
    let mut weight_map: HashMap<String, String> = HashMap::new();

    let add_linear = |shard: &mut HashMap<String, RawTensor>,
                      rng: &mut StdRng,
                      prefix: &str,
                      out_d: usize,
                      in_d: usize,
                      has_bias: bool,
                      allow_quant: bool| {
        if allow_quant && quantize_w3a8 && in_d.is_multiple_of(16) {
            insert_w3a8_tensors(shard, prefix, &[out_d, in_d], rng, 16, 16);
        } else {
            shard.insert(
                format!("{prefix}.weight"),
                RawTensor::f32(vec![out_d, in_d], &rand_f32(rng, out_d * in_d, 0.05)),
            );
        }
        if has_bias {
            shard.insert(
                format!("{prefix}.bias"),
                RawTensor::f32(vec![out_d], &rand_f32(rng, out_d, 0.01)),
            );
        }
    };

    // Shard 1: pre/post adapters
    let mut shard1: HashMap<String, RawTensor> = HashMap::new();
    let h = cfg.hidden_size;
    let n_s = cfg.mhc_config.num_stream;
    let width = cfg.residual_width();

    add_linear(
        &mut shard1,
        &mut rng,
        "pre_adapter.video_embedder",
        width,
        cfg.video_in_channels,
        true,
        false,
    );
    add_linear(
        &mut shard1,
        &mut rng,
        "pre_adapter.audio_embedder",
        width,
        cfg.audio_in_channels,
        true,
        false,
    );
    add_linear(
        &mut shard1,
        &mut rng,
        "pre_adapter.text_embedder",
        width,
        cfg.text_in_channels,
        true,
        false,
    );
    add_linear(
        &mut shard1,
        &mut rng,
        "post_adapter.final_linear_video",
        cfg.video_in_channels,
        width,
        false,
        false,
    );
    add_linear(
        &mut shard1,
        &mut rng,
        "post_adapter.final_linear_audio",
        cfg.audio_in_channels,
        width,
        false,
        false,
    );

    let s1_name = "model-00001-of-00005.safetensors".to_string();
    for k in shard1.keys() {
        weight_map.insert(k.clone(), s1_name.clone());
    }
    save_raw_safetensors(&dir.join(&s1_name), &shard1);

    // Shards 2..5: layers 0..3
    let q_dim = cfg.num_heads_q * cfg.head_dim;
    let kv_dim = cfg.num_heads_kv * cfg.head_dim;
    let hc_out = 2 * n_s + n_s * n_s;

    for layer_idx in 0..cfg.num_layers {
        let mut shard: HashMap<String, RawTensor> = HashMap::new();
        let lp = format!("block.layers.{layer_idx}");
        let is_mm = cfg.is_mm_layer(layer_idx);
        let is_moe = cfg.is_moe_layer(layer_idx);
        let num_mod = if is_mm { 3 } else { 1 };

        // mHC blocks
        for sub in ["mhc_attn", "mhc_mlp"] {
            let hc = format!("{lp}.{sub}");
            add_linear(
                &mut shard,
                &mut rng,
                &format!("{hc}.proj"),
                num_mod * hc_out,
                width,
                false,
                false,
            );
            shard.insert(
                format!("{hc}.bias"),
                RawTensor::f32(vec![hc_out], &rand_f32(&mut rng, hc_out, 0.05)),
            );
        }

        // Attention
        let ap = format!("{lp}.attention");
        shard.insert(
            format!("{ap}.pre_norm.weight"),
            RawTensor::f32(vec![num_mod * h], &vec![1.0; num_mod * h]),
        );
        add_linear(
            &mut shard,
            &mut rng,
            &format!("{ap}.linear_g"),
            num_mod * cfg.num_heads_q,
            h,
            false,
            false,
        );
        add_linear(
            &mut shard,
            &mut rng,
            &format!("{ap}.linear_qkv"),
            num_mod * (q_dim + 2 * kv_dim),
            h,
            false,
            true,
        );
        add_linear(
            &mut shard,
            &mut rng,
            &format!("{ap}.linear_proj"),
            num_mod * h,
            q_dim,
            false,
            true,
        );
        shard.insert(
            format!("{ap}.sinks"),
            RawTensor::f32(
                vec![cfg.num_heads_q],
                &rand_f32(&mut rng, cfg.num_heads_q, 0.1),
            ),
        );
        shard.insert(
            format!("{ap}.q_norm.weight"),
            RawTensor::f32(
                vec![num_mod * cfg.head_dim],
                &vec![1.0; num_mod * cfg.head_dim],
            ),
        );
        shard.insert(
            format!("{ap}.k_norm.weight"),
            RawTensor::f32(
                vec![num_mod * cfg.head_dim],
                &vec![1.0; num_mod * cfg.head_dim],
            ),
        );

        // MLP (Dense or Multi-Head MoE)
        let mp = format!("{lp}.mlp");
        if is_moe {
            let mc = &cfg.moe_config;
            let total_e = mc.num_heads * mc.num_experts;
            let mid = mc.split_merge_intermediate_size.unwrap_or(h);
            let d_head = mid / mc.num_heads;

            shard.insert(
                format!("{mp}.pre_norm.weight"),
                RawTensor::f32(vec![h], &vec![1.0; h]),
            );
            add_linear(
                &mut shard,
                &mut rng,
                &format!("{mp}.split_linear"),
                mid,
                h,
                false,
                true,
            );
            add_linear(
                &mut shard,
                &mut rng,
                &format!("{mp}.merge_linear"),
                h,
                mid,
                false,
                true,
            );

            let moe_p = format!("{mp}.moe_mlp");
            shard.insert(
                format!("{moe_p}.router.weight"),
                RawTensor::f32(
                    vec![total_e, d_head],
                    &rand_f32(&mut rng, total_e * d_head, 0.05),
                ),
            );
            shard.insert(
                format!("{moe_p}.router.expert_bias"),
                RawTensor::f32(vec![total_e], &rand_f32(&mut rng, total_e, 0.05)),
            );

            if quantize_w3a8
                && d_head.is_multiple_of(16)
                && mc.expert_intermediate_size.is_multiple_of(16)
            {
                insert_w3a8_tensors(
                    &mut shard,
                    &format!("{moe_p}.W_gate_up"),
                    &[total_e, mc.expert_intermediate_size * 2, d_head],
                    &mut rng,
                    16,
                    16,
                );
                insert_w3a8_tensors(
                    &mut shard,
                    &format!("{moe_p}.W_down"),
                    &[total_e, d_head, mc.expert_intermediate_size],
                    &mut rng,
                    16,
                    16,
                );
            } else {
                shard.insert(
                    format!("{moe_p}.W_gate_up.weight"),
                    RawTensor::f32(
                        vec![total_e, mc.expert_intermediate_size * 2, d_head],
                        &rand_f32(
                            &mut rng,
                            total_e * mc.expert_intermediate_size * 2 * d_head,
                            0.05,
                        ),
                    ),
                );
                shard.insert(
                    format!("{moe_p}.W_down.weight"),
                    RawTensor::f32(
                        vec![total_e, d_head, mc.expert_intermediate_size],
                        &rand_f32(
                            &mut rng,
                            total_e * d_head * mc.expert_intermediate_size,
                            0.05,
                        ),
                    ),
                );
            }

            add_linear(
                &mut shard,
                &mut rng,
                &format!("{mp}.shared_gate_up_proj"),
                mc.shared_expert_intermediate_size * 2,
                h,
                false,
                true,
            );
            add_linear(
                &mut shard,
                &mut rng,
                &format!("{mp}.shared_down_proj"),
                h,
                mc.shared_expert_intermediate_size,
                false,
                true,
            );
            add_linear(
                &mut shard,
                &mut rng,
                &format!("{mp}.modality_gate_up_proj"),
                3 * mc.modality_specific_expert_intermediate_size * 2,
                h,
                false,
                true,
            );
            add_linear(
                &mut shard,
                &mut rng,
                &format!("{mp}.modality_down_proj"),
                3 * h,
                mc.modality_specific_expert_intermediate_size,
                false,
                true,
            );
        } else {
            shard.insert(
                format!("{mp}.pre_norm.weight"),
                RawTensor::f32(vec![num_mod * h], &vec![1.0; num_mod * h]),
            );
            add_linear(
                &mut shard,
                &mut rng,
                &format!("{mp}.gate_up_proj"),
                num_mod * cfg.intermediate_size * 2,
                h,
                false,
                true,
            );
            add_linear(
                &mut shard,
                &mut rng,
                &format!("{mp}.down_proj"),
                num_mod * h,
                cfg.intermediate_size,
                false,
                true,
            );
        }

        let s_name = format!("model-{:05}-of-00005.safetensors", layer_idx + 2);
        for k in shard.keys() {
            weight_map.insert(k.clone(), s_name.clone());
        }
        save_raw_safetensors(&dir.join(&s_name), &shard);
    }

    let index = json!({
        "metadata": { "total_size": 0 },
        "weight_map": weight_map,
    });
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&index).unwrap(),
    )
    .unwrap();
}

#[test]
fn magi2_w3a8_pack_unpack_and_hadamard() {
    // 1. Test bit-plane pack/unpack round-trip across 3, 4, 5, 6 bits.
    for bits in [3usize, 4, 5, 6] {
        let rows = 5;
        let in_dim = 32;
        let max_code = (1usize << bits) - 1;
        let codes: Vec<u8> = (0..(rows * in_dim))
            .map(|i| ((i * 7 + 3) % (max_code + 1)) as u8)
            .collect();
        let packed = pack_codes_cpu(&codes, rows, in_dim, bits).unwrap();
        let unpacked = unpack_codes_cpu(&packed, rows, in_dim, bits).unwrap();
        assert_eq!(codes, unpacked, "pack/unpack mismatch for {bits}-bit");
    }
    assert_eq!(FIXED_LUT8.len(), 8);
    assert_eq!(FIXED_LUT16.len(), 16);

    // 2. Test signed Hadamard H_4^p orthogonality (g = 16 and g = 256) and activation vs weight rotation.
    let mut rng = StdRng::seed_from_u64(42);
    for g in [16usize, 256] {
        let x = Tensor::from_vec(rand_f32(&mut rng, 3 * g, 1.0), (3, g), &Device::Cpu).unwrap();
        let rx = rotate_groups(&x, g).unwrap();
        let rrx = rotate_groups(&rx, g).unwrap();
        assert!(
            max_abs_diff(&x, &rrx) < 1e-4,
            "H_{g} must be symmetric orthogonal (H^2 = I)"
        );

        let w = Tensor::from_vec(rand_f32(&mut rng, 7 * g, 0.2), (7, g), &Device::Cpu).unwrap();
        let rw = rotate_groups(&w, g).unwrap();
        let direct = x.matmul(&w.transpose(0, 1).unwrap()).unwrap();
        let rotated = rx.matmul(&rw.transpose(0, 1).unwrap()).unwrap();
        assert!(
            max_abs_diff(&direct, &rotated) < 1e-3,
            "H_{g} activation-side vs weight-side inner product mismatch"
        );

        // Magi2Linear with convrot_groupsize = g applies H_g to x before matmul with w_rot.
        let lin = Magi2Linear::from_weight(rw, 1, g).unwrap();
        let lin_out = lin.forward(&x, &[3]).unwrap();
        assert!(max_abs_diff(&direct, &lin_out) < 1e-3);
    }
}

#[test]
fn magi2_math_and_sequence_primitives() {
    assert_eq!(preset_dimensions("720p", "16:9"), Some((1280, 720)));
    assert_eq!(preset_dimensions("540p", "21:9"), Some((1120, 480)));
    assert_eq!(preset_dimensions("1080p", "16:9"), None);
    assert_eq!(tail_frames(25.0), 1);
    assert_eq!(tail_frames(12.5), 0);
    assert_eq!(latent_lengths(10.0, 25.0, 4).unwrap(), (63, 431));
    assert_eq!(latent_lengths(10.0, 12.5, 4).unwrap(), (32, 431));

    // Shifted schedule boundaries
    assert!((shift_timestep(1.0, 7.0) - 1.0).abs() < 1e-6);
    assert!((shift_timestep(0.0, 7.0) - 0.0).abs() < 1e-6);
    assert!(shift_timestep(0.5, 7.0) > 0.5);

    // Deterministic SHA-256 noise
    let n1 = sample_noise(&[4, 2, 2, 2], 42, "base_video", &Device::Cpu).unwrap();
    let n2 = sample_noise(&[4, 2, 2, 2], 42, "base_video", &Device::Cpu).unwrap();
    let n3 = sample_noise(&[4, 2, 2, 2], 42, "base_audio", &Device::Cpu).unwrap();
    assert_eq!(max_abs_diff(&n1, &n2), 0.0);
    assert!(max_abs_diff(&n1, &n3) > 0.1);

    // Prompt formatting
    let msg = format_joint_prompt(
        "A cinematic sunset",
        &[
            ReferenceSlot::Image("a.png".into()),
            ReferenceSlot::Audio("b.wav".into()),
        ],
    );
    assert!(msg.contains("ref_1 / figure_1: <image>"));
    assert!(msg.contains(&format!("ref_2 / audio_1: {AUDIO_PLACEHOLDER}")));
    assert!(msg.ends_with("User Prompt:\nA cinematic sunset"));

    // swiglu7, rms_norm, attention_with_sinks
    let x = Tensor::from_vec(vec![0.5f32, 10.0, -10.0, 1.0], (1, 4), &Device::Cpu).unwrap();
    let y = swiglu7(&x).unwrap();
    assert_eq!(y.dims(), &[1, 2]);
    let w = Tensor::ones(4, DType::F32, &Device::Cpu).unwrap();
    let rn = rms_norm(&x, Some(&w), &[1], 1e-6, DType::F32).unwrap();
    assert_eq!(rn.dims(), &[1, 4]);

    let q = Tensor::ones((3, 2, 4), DType::F32, &Device::Cpu).unwrap();
    let k = Tensor::ones((3, 2, 4), DType::F32, &Device::Cpu).unwrap();
    let v = Tensor::ones((3, 2, 4), DType::F32, &Device::Cpu).unwrap();
    let sinks = Tensor::from_vec(vec![0.0f32, 100.0], 2, &Device::Cpu).unwrap();
    let out = attention_with_sinks(&q, &k, &v, &sinks, 3).unwrap();
    // out shape: [S=3, H=2, D=4]; head 1 has sink=100 so its outputs should be nearly 0.
    let head1 = out
        .narrow(1, 1, 1)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert!(head1.iter().all(|&v| v.abs() < 1e-4));
}

fn verify_magi2_checkpoint(quantize_w3a8: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = tiny_magi2_config();
    build_synthetic_magi2_dir(tmp.path(), &cfg, quantize_w3a8);

    let store = Arc::new(Magi2ShardStore::open(tmp.path()).unwrap());
    let grid = (2usize, 2usize, 2usize);
    let audio_len = 3usize;
    let text_len = 4usize;

    let text_cpu =
        Tensor::ones((text_len, cfg.text_in_channels), DType::F32, &Device::Cpu).unwrap();
    let v_noise_cpu = sample_noise(
        &[cfg.video_in_channels, grid.0, grid.1, grid.2],
        7,
        "base_video",
        &Device::Cpu,
    )
    .unwrap();
    let a_noise_cpu = sample_noise(
        &[audio_len, cfg.audio_in_channels],
        7,
        "base_audio",
        &Device::Cpu,
    )
    .unwrap();
    let first_frame_cpu = Tensor::zeros(
        (cfg.video_in_channels, 1, grid.1, grid.2),
        DType::F32,
        &Device::Cpu,
    )
    .unwrap();

    // CPU: Resident vs Streaming equivalence
    let res_cpu = Magi2Transformer::load(
        cfg.clone(),
        store.clone(),
        Magi2ExecutionMode::Resident,
        &Device::Cpu,
        DType::F32,
    )
    .unwrap();
    let str_cpu = Magi2Transformer::load(
        cfg.clone(),
        store.clone(),
        Magi2ExecutionMode::Streaming,
        &Device::Cpu,
        DType::F32,
    )
    .unwrap();

    let seq_cpu = Magi2Sequence::new(
        Magi2DataProxyConfig::default(),
        grid,
        25.0,
        4,
        audio_len,
        text_cpu.clone(),
        &Magi2References::default(),
        &Device::Cpu,
    )
    .unwrap();

    let (v_res, a_res) = denoise(
        &res_cpu,
        &seq_cpu,
        v_noise_cpu.clone(),
        a_noise_cpu.clone(),
        Some(&first_frame_cpu),
        2,
        7.0,
        3.0,
        &NoMagi2Progress,
    )
    .unwrap();
    let (v_str, a_str) = denoise(
        &str_cpu,
        &seq_cpu,
        v_noise_cpu.clone(),
        a_noise_cpu.clone(),
        Some(&first_frame_cpu),
        2,
        7.0,
        3.0,
        &NoMagi2Progress,
    )
    .unwrap();

    assert_eq!(
        v_res.dims(),
        &[cfg.video_in_channels, grid.0, grid.1, grid.2]
    );
    assert_eq!(a_res.dims(), &[audio_len, cfg.audio_in_channels]);
    let frame0_diff = max_abs_diff(&v_res.narrow(1, 0, 1).unwrap(), &first_frame_cpu);
    assert_eq!(frame0_diff, 0.0, "I2V first_frame must be held clean");
    assert!(
        max_abs_diff(&v_res, &v_str) < 1e-5,
        "CPU Resident vs Streaming video mismatch (w3a8={quantize_w3a8})"
    );
    assert!(
        max_abs_diff(&a_res, &a_str) < 1e-5,
        "CPU Resident vs Streaming audio mismatch (w3a8={quantize_w3a8})"
    );

    // CUDA: Resident vs Streaming and CPU parity (when CUDA is available)
    if let Ok(cuda) = Device::new_cuda(0) {
        let res_gpu = Magi2Transformer::load(
            cfg.clone(),
            store.clone(),
            Magi2ExecutionMode::Resident,
            &cuda,
            DType::F32,
        )
        .unwrap();
        let str_gpu = Magi2Transformer::load(
            cfg.clone(),
            store.clone(),
            Magi2ExecutionMode::Streaming,
            &cuda,
            DType::F32,
        )
        .unwrap();
        let seq_gpu = Magi2Sequence::new(
            Magi2DataProxyConfig::default(),
            grid,
            25.0,
            4,
            audio_len,
            text_cpu.to_device(&cuda).unwrap(),
            &Magi2References::default(),
            &cuda,
        )
        .unwrap();

        let (vg_res, ag_res) = denoise(
            &res_gpu,
            &seq_gpu,
            v_noise_cpu.to_device(&cuda).unwrap(),
            a_noise_cpu.to_device(&cuda).unwrap(),
            Some(&first_frame_cpu.to_device(&cuda).unwrap()),
            2,
            7.0,
            3.0,
            &NoMagi2Progress,
        )
        .unwrap();
        let (vg_str, ag_str) = denoise(
            &str_gpu,
            &seq_gpu,
            v_noise_cpu.to_device(&cuda).unwrap(),
            a_noise_cpu.to_device(&cuda).unwrap(),
            Some(&first_frame_cpu.to_device(&cuda).unwrap()),
            2,
            7.0,
            3.0,
            &NoMagi2Progress,
        )
        .unwrap();

        assert!(
            max_abs_diff(&vg_res, &vg_str) < 1e-4,
            "CUDA Resident vs Streaming video mismatch (w3a8={quantize_w3a8})"
        );
        assert!(
            max_abs_diff(&ag_res, &ag_str) < 1e-4,
            "CUDA Resident vs Streaming audio mismatch (w3a8={quantize_w3a8})"
        );
        assert!(
            max_abs_diff(&v_res, &vg_res) < 1e-3,
            "CPU vs CUDA video mismatch (w3a8={quantize_w3a8})"
        );
        assert!(
            max_abs_diff(&a_res, &ag_res) < 1e-3,
            "CPU vs CUDA audio mismatch (w3a8={quantize_w3a8})"
        );
    }
}

#[test]
fn magi2_transformer_bf16_resident_vs_streaming() {
    verify_magi2_checkpoint(false);
}

#[test]
fn magi2_transformer_w3a8_resident_vs_streaming() {
    verify_magi2_checkpoint(true);
}

#[test]
fn magi2_turbo_vaed_and_ear_vae_decode() {
    let tmp = tempfile::tempdir().unwrap();
    let mut rng = StdRng::seed_from_u64(99);

    // 1. Synthetic tiny TurboVAED (1 up_block with 3D upsample -> 2x temporal, 4x spatial with patch_size=2).
    let vae_dir = tmp.path().join("turbo_vaed");
    std::fs::create_dir_all(&vae_dir).unwrap();
    let vcfg = TurboVaedConfig {
        out_channels: 3,
        latent_channels: 8,
        decoder_block_out_channels: vec![8, 16],
        decoder_layers_per_block: vec![1, 1, 1],
        decoder_spatio_temporal_scaling: vec![true, false],
        patch_size: 2,
        patch_size_t: 1,
        resnet_norm_eps: 1e-6,
        decoder_causal: false,
        decoder_spatio_only: vec![false, false],
        first_chunk_size: 2,
        step_size: 2,
        spatial_compression_ratio: 4,
        temporal_compression_ratio: 2,
        use_unpatchify: true,
    };
    std::fs::write(
        vae_dir.join("config.json"),
        serde_json::to_string_pretty(&vcfg).unwrap(),
    )
    .unwrap();

    let mut vt: HashMap<String, RawTensor> = HashMap::new();
    let add_conv3d = |map: &mut HashMap<String, RawTensor>,
                      rng: &mut StdRng,
                      prefix: &str,
                      in_c: usize,
                      out_c: usize,
                      k: (usize, usize, usize)| {
        let n = out_c * in_c * k.0 * k.1 * k.2;
        map.insert(
            format!("{prefix}.conv.weight"),
            RawTensor::f32(vec![out_c, in_c, k.0, k.1, k.2], &rand_f32(rng, n, 0.05)),
        );
        map.insert(
            format!("{prefix}.conv.bias"),
            RawTensor::f32(vec![out_c], &rand_f32(rng, out_c, 0.01)),
        );
    };
    let add_resnet = |map: &mut HashMap<String, RawTensor>,
                      rng: &mut StdRng,
                      prefix: &str,
                      in_c: usize,
                      out_c: usize| {
        add_conv3d(map, rng, &format!("{prefix}.conv1"), in_c, out_c, (3, 3, 3));
        add_conv3d(
            map,
            rng,
            &format!("{prefix}.conv2"),
            out_c,
            out_c,
            (3, 3, 3),
        );
        if in_c != out_c {
            add_conv3d(
                map,
                rng,
                &format!("{prefix}.conv_shortcut"),
                in_c,
                out_c,
                (1, 1, 1),
            );
        }
    };

    // Reversed channels: [16, 8], reversed scaling: [false, true]
    add_conv3d(&mut vt, &mut rng, "decoder.conv_in", 8, 16, (3, 3, 3));
    add_resnet(&mut vt, &mut rng, "decoder.mid_block.resnets.0", 16, 16);
    add_resnet(&mut vt, &mut rng, "decoder.up_blocks.0.resnets.0", 16, 16);
    add_resnet(&mut vt, &mut rng, "decoder.up_blocks.1.conv_in", 16, 8);
    add_conv3d(
        &mut vt,
        &mut rng,
        "decoder.up_blocks.1.upsamplers.0.time_conv",
        8,
        16,
        (3, 1, 1),
    );
    vt.insert(
        "decoder.up_blocks.1.upsamplers.0.resample.1.weight".into(),
        RawTensor::f32(vec![8, 8, 3, 3], &rand_f32(&mut rng, 8 * 8 * 9, 0.05)),
    );
    vt.insert(
        "decoder.up_blocks.1.upsamplers.0.resample.1.bias".into(),
        RawTensor::f32(vec![8], &rand_f32(&mut rng, 8, 0.01)),
    );
    add_resnet(&mut vt, &mut rng, "decoder.up_blocks.1.resnets.0", 8, 8);
    add_conv3d(&mut vt, &mut rng, "decoder.conv_out", 8, 12, (3, 3, 3)); // 3 * 2^2 = 12
    save_raw_safetensors(&vae_dir.join("model.safetensors"), &vt);

    let turbo_cpu = TurboVaed::load_dir(&vae_dir, DType::F32, &Device::Cpu).unwrap();
    // Multi-chunk decode (T = 4 = first_chunk_size(2) + step_size(2) -> 1 + 2*(4-1) = 7 frames)
    let z_vid = Tensor::from_vec(
        rand_f32(&mut rng, 8 * 4 * 2 * 2, 0.5),
        (1, 8, 4, 2, 2),
        &Device::Cpu,
    )
    .unwrap();
    let vid_cpu = turbo_cpu.decode(&z_vid).unwrap();
    assert_eq!(vid_cpu.dims(), &[1, 3, 7, 8, 8]);

    if let Ok(cuda) = Device::new_cuda(0) {
        let turbo_gpu = TurboVaed::load_dir(&vae_dir, DType::F32, &cuda).unwrap();
        let vid_gpu = turbo_gpu.decode(&z_vid.to_device(&cuda).unwrap()).unwrap();
        assert_eq!(vid_gpu.dims(), &[1, 3, 7, 8, 8]);
        assert!(max_abs_diff(&vid_cpu, &vid_gpu) < 1e-3);
    }

    // 2. Synthetic tiny EAR_VAE with weight_norm (weight_g / weight_v) + audio_latent_stats.
    let ecfg = EarVaeConfig {
        channels: 8,
        latent_dim: 16,
        out_channels: 2,
        c_mults: vec![2],
        strides: vec![4],
        transformer_depth: 1,
        transformer_dim_heads: 8,
        sample_rate: 44_100,
    };
    let mut et: HashMap<String, RawTensor> = HashMap::new();
    et.insert(
        "transformers.layers.0.pre_norm.gamma".into(),
        RawTensor::f32(vec![16], &[1.0; 16]),
    );
    et.insert(
        "transformers.layers.0.self_attn.to_qkv.weight".into(),
        RawTensor::f32(vec![48, 16], &rand_f32(&mut rng, 48 * 16, 0.05)),
    );
    et.insert(
        "transformers.layers.0.self_attn.to_out.weight".into(),
        RawTensor::f32(vec![16, 16], &rand_f32(&mut rng, 16 * 16, 0.05)),
    );
    et.insert(
        "transformers.layers.0.ff_norm.gamma".into(),
        RawTensor::f32(vec![16], &[1.0; 16]),
    );
    et.insert(
        "transformers.layers.0.ff.ff.0.proj.weight".into(),
        RawTensor::f32(vec![128, 16], &rand_f32(&mut rng, 128 * 16, 0.05)),
    );
    et.insert(
        "transformers.layers.0.ff.ff.0.proj.bias".into(),
        RawTensor::f32(vec![128], &rand_f32(&mut rng, 128, 0.01)),
    );
    et.insert(
        "transformers.layers.0.ff.ff.2.weight".into(),
        RawTensor::f32(vec![16, 64], &rand_f32(&mut rng, 16 * 64, 0.05)),
    );
    et.insert(
        "transformers.layers.0.ff.ff.2.bias".into(),
        RawTensor::f32(vec![16], &rand_f32(&mut rng, 16, 0.01)),
    );

    let add_wn_conv1d = |map: &mut HashMap<String, RawTensor>,
                         rng: &mut StdRng,
                         prefix: &str,
                         d0: usize,
                         d1: usize,
                         k: usize,
                         bias_dim: Option<usize>| {
        map.insert(
            format!("{prefix}.weight_g"),
            RawTensor::f32(vec![d0, 1, 1], &vec![0.5; d0]),
        );
        map.insert(
            format!("{prefix}.weight_v"),
            RawTensor::f32(vec![d0, d1, k], &rand_f32(rng, d0 * d1 * k, 0.1)),
        );
        if let Some(bd) = bias_dim {
            map.insert(
                format!("{prefix}.bias"),
                RawTensor::f32(vec![bd], &rand_f32(rng, bd, 0.01)),
            );
        }
    };
    let add_snake = |map: &mut HashMap<String, RawTensor>, prefix: &str, c: usize| {
        map.insert(
            format!("{prefix}.alpha"),
            RawTensor::f32(vec![c], &vec![0.0; c]),
        );
        map.insert(
            format!("{prefix}.beta"),
            RawTensor::f32(vec![c], &vec![0.0; c]),
        );
    };

    // OobleckDecoder: widths = [8, 16]
    add_wn_conv1d(&mut et, &mut rng, "decoder.layers.0", 16, 16, 7, Some(16));
    add_snake(&mut et, "decoder.layers.1.layers.0", 16);
    add_wn_conv1d(
        &mut et,
        &mut rng,
        "decoder.layers.1.layers.1",
        16,
        8,
        8,
        Some(8),
    );
    for r in 2..=4 {
        let rp = format!("decoder.layers.1.layers.{r}.layers");
        add_snake(&mut et, &format!("{rp}.0"), 8);
        add_wn_conv1d(&mut et, &mut rng, &format!("{rp}.1"), 8, 8, 7, Some(8));
        add_snake(&mut et, &format!("{rp}.2"), 8);
        add_wn_conv1d(&mut et, &mut rng, &format!("{rp}.3"), 8, 8, 1, Some(8));
    }
    add_snake(&mut et, "decoder.layers.2", 8);
    add_wn_conv1d(&mut et, &mut rng, "decoder.layers.3", 2, 8, 7, None);

    let ear_path = tmp.path().join("ear_vae.safetensors");
    save_raw_safetensors(&ear_path, &et);
    let stats_path = tmp.path().join("audio_latent_stats.safetensors");
    let mut stats = HashMap::new();
    stats.insert("mean".into(), RawTensor::f32(vec![16], &[0.1; 16]));
    stats.insert("std".into(), RawTensor::f32(vec![16], &[0.8; 16]));
    save_raw_safetensors(&stats_path, &stats);

    let avae_cpu = AudioVae::load_safetensors(
        &ecfg,
        &ear_path,
        Some(&stats_path),
        DType::F32,
        &Device::Cpu,
    )
    .unwrap();
    let z_aud = Tensor::from_vec(rand_f32(&mut rng, 5 * 16, 0.5), (5, 16), &Device::Cpu).unwrap();
    let wav_cpu = avae_cpu.decode(&z_aud).unwrap();
    assert_eq!(wav_cpu.dims(), &[2, 20]);

    let wav_file = tmp.path().join("out.wav");
    write_stereo_wav(&wav_file, &wav_cpu, avae_cpu.sample_rate()).unwrap();
    assert_eq!(std::fs::metadata(&wav_file).unwrap().len(), 44 + 20 * 4);

    if let Ok(cuda) = Device::new_cuda(0) {
        let avae_gpu =
            AudioVae::load_safetensors(&ecfg, &ear_path, Some(&stats_path), DType::F32, &cuda)
                .unwrap();
        let wav_gpu = avae_gpu.decode(&z_aud.to_device(&cuda).unwrap()).unwrap();
        assert_eq!(wav_gpu.dims(), &[2, 20]);
        assert!(max_abs_diff(&wav_cpu, &wav_gpu) < 1e-3);
    }
}
