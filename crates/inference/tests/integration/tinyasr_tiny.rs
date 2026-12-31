//! Synthetic tiny Zipformer2 (`TZF3`) and Zapformer (`TZF7`) tests for `TelegramMessenger/TinyASR`:
//! safetensors + `.tzf.gz` loading, CPU/CUDA encoder parity, greedy + beam TDT decoding, streaming,
//! and engine auto-detection via `TranscriptionModelBuilder`.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use inference::{
    TranscriptionLoaderType, TranscriptionModelBuilder, TranscriptionRequest,
    TranscriptionResponseFormat, VerboseTranscriptionResponse,
};
use inference_models_speech::TranscriptionOptions;
use inference_models_speech::tinyasr::{
    LidMode, TinyAsr, TinyAsrFiles, TinyLid, TinyPar, is_tinyasr_config, is_tinyasr_file,
    is_tinylid_file, is_tinypar_file,
};
use inference_tensor::{DType, Device, Tensor, safetensors};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};
use serde_json::json;

const SAMPLE_RATE: u32 = 16_000;
const GPU_TOL: f32 = 1e-3;

fn rand_vec(rng: &mut StdRng, n: usize, std: f32) -> Vec<f32> {
    let dist = Normal::new(0.0f32, std).unwrap();
    (0..n).map(|_| dist.sample(rng)).collect()
}

fn put(
    tensors: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
    rng: &mut StdRng,
    name: &str,
    shape: &[usize],
    std: f32,
) {
    let n: usize = shape.iter().product();
    let vals = if std == 0.0 {
        vec![0.0f32; n]
    } else {
        rand_vec(rng, n, std)
    };
    tensors.insert(name.to_string(), (shape.to_vec(), vals));
}

fn put_const(
    tensors: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
    name: &str,
    shape: &[usize],
    val: f32,
) {
    let n: usize = shape.iter().product();
    tensors.insert(name.to_string(), (shape.to_vec(), vec![val; n]));
}

fn put_linear(
    tensors: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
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
        0.08,
    );
    if bias {
        put(tensors, rng, &format!("{prefix}.bias"), &[out_d], 0.02);
    }
}

fn synth_audio(secs: f32) -> Vec<f32> {
    let n = (secs * SAMPLE_RATE as f32) as usize;
    (0..n)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            0.3 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.2 * (2.0 * std::f32::consts::PI * 440.0 * t).cos()
        })
        .collect()
}

fn tiny_pieces(vocab: usize) -> Vec<String> {
    let mut pieces = vec![
        "<blk>".to_string(),
        "<sos/eos>".to_string(),
        "<unk>".to_string(),
        "▁hello".to_string(),
        "▁world".to_string(),
        ".".to_string(),
    ];
    while pieces.len() < vocab {
        pieces.push(format!("▁tok{}", pieces.len()));
    }
    pieces
}

/// Writes a `.tzf` file from cfg, text, tensors (F32), and pieces.
fn write_tzf(
    path: &Path,
    magic: &[u8; 4],
    cfg: &BTreeMap<String, i32>,
    text: &BTreeMap<String, String>,
    tensors: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    pieces: &[String],
) -> anyhow::Result<()> {
    let mut buf = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u16).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    let align4 = |b: &mut Vec<u8>| {
        while !b.len().is_multiple_of(4) {
            b.push(0);
        }
    };
    buf.extend_from_slice(magic);
    buf.extend_from_slice(&(cfg.len() as u32).to_le_bytes());
    for (k, &v) in cfg {
        push_str(&mut buf, k);
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&(text.len() as u32).to_le_bytes());
    for (k, v) in text {
        push_str(&mut buf, k);
        push_str(&mut buf, v);
    }
    let mut keys: Vec<&String> = tensors.keys().collect();
    keys.sort();
    buf.extend_from_slice(&(keys.len() as u32).to_le_bytes());
    for k in keys {
        let (dims, vals) = &tensors[k];
        push_str(&mut buf, k);
        buf.push(0); // F32
        buf.push(dims.len() as u8);
        for &d in dims {
            buf.extend_from_slice(&(d as u32).to_le_bytes());
        }
        align4(&mut buf);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    buf.extend_from_slice(&(pieces.len() as u32).to_le_bytes());
    for p in pieces {
        push_str(&mut buf, p);
    }
    std::fs::write(path, &buf)?;
    Ok(())
}

fn pcm_to_wav(pcm: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn write_safetensors_dir(
    dir: &Path,
    format: &str,
    arch: &str,
    cfg: &BTreeMap<String, i32>,
    text: &BTreeMap<String, String>,
    tensors: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    pieces: &[String],
) -> anyhow::Result<TinyAsrFiles> {
    let config_json = json!({
        "format": format,
        "architecture": arch,
        "runtime_config": cfg,
        "text_config": text,
    });
    let config = dir.join("config.json");
    let tokens = dir.join("tokens.json");
    let weights = dir.join("model.safetensors");
    std::fs::write(&config, serde_json::to_string_pretty(&config_json)?)?;
    std::fs::write(&tokens, serde_json::to_string(pieces)?)?;
    let mut sf = HashMap::with_capacity(tensors.len());
    for (name, (dims, vals)) in tensors {
        let t = if dims.is_empty() {
            Tensor::new(vals[0], &Device::Cpu)?
        } else {
            Tensor::from_vec(vals.clone(), dims.as_slice(), &Device::Cpu)?
        };
        sf.insert(name.clone(), t);
    }
    safetensors::save(&sf, &weights)?;
    Ok(TinyAsrFiles {
        config,
        tokens,
        weights,
    })
}

/// Builds a tiny 2-stack Zipformer2 (`TZF3`) with LSTM + TDT decoder/joiner.
#[allow(clippy::type_complexity)]
fn build_tiny_zipformer() -> (
    BTreeMap<String, i32>,
    BTreeMap<String, String>,
    HashMap<String, (Vec<usize>, Vec<f32>)>,
    Vec<String>,
) {
    let mut rng = StdRng::seed_from_u64(42);
    let (d0, d1) = (16usize, 24usize);
    let (heads, qd, pd, pos_dim) = (2usize, 4usize, 2usize, 8usize);
    let (dec_dim, jdim, lstm_h) = (16usize, 16usize, 16usize);
    let (shared, lang_size, n_langs) = (8usize, 8usize, 2usize);
    let vocab = shared + n_langs * lang_size;

    let mut cfg = BTreeMap::new();
    for (k, v) in [
        ("shared", shared as i32),
        ("lang_size", lang_size as i32),
        ("n_langs", n_langs as i32),
        ("vocab", vocab as i32),
        ("pos_dim", pos_dim as i32),
        ("decoder_dim", dec_dim as i32),
        ("joiner_dim", jdim as i32),
        ("context", 2),
        ("blank", 0),
        ("left_context", 8),
        ("chunk", 4),
        ("n_stacks", 2),
        ("num_encoder_layers.0", 1),
        ("num_encoder_layers.1", 1),
        ("downsampling_factor.0", 1),
        ("downsampling_factor.1", 2),
        ("num_heads.0", heads as i32),
        ("num_heads.1", heads as i32),
        ("encoder_dim.0", d0 as i32),
        ("encoder_dim.1", d1 as i32),
        ("query_head_dim.0", qd as i32),
        ("query_head_dim.1", qd as i32),
        ("value_head_dim.0", 4),
        ("value_head_dim.1", 4),
        ("pos_head_dim.0", pd as i32),
        ("pos_head_dim.1", pd as i32),
        ("cnn_module_kernel.0", 5),
        ("cnn_module_kernel.1", 5),
    ] {
        cfg.insert(k.to_string(), v);
    }
    let mut text = BTreeMap::new();
    text.insert("lang.0".into(), "en".into());
    text.insert("lang.1".into(), "ru".into());

    let mut t = HashMap::new();
    // Embed
    put(
        &mut t,
        &mut rng,
        "encoder_embed.conv.0.weight",
        &[8, 1, 3, 3],
        0.08,
    );
    put(&mut t, &mut rng, "encoder_embed.conv.0.bias", &[8], 0.01);
    put(
        &mut t,
        &mut rng,
        "encoder_embed.conv.4.weight",
        &[32, 8, 3, 3],
        0.05,
    );
    put(&mut t, &mut rng, "encoder_embed.conv.4.bias", &[32], 0.01);
    put(
        &mut t,
        &mut rng,
        "encoder_embed.conv.7.weight",
        &[128, 32, 3, 3],
        0.04,
    );
    put(&mut t, &mut rng, "encoder_embed.conv.7.bias", &[128], 0.01);
    put(
        &mut t,
        &mut rng,
        "encoder_embed.convnext.depthwise_conv.weight",
        &[128, 1, 7, 7],
        0.04,
    );
    put(
        &mut t,
        &mut rng,
        "encoder_embed.convnext.depthwise_conv.bias",
        &[128],
        0.01,
    );
    put_linear(
        &mut t,
        &mut rng,
        "encoder_embed.convnext.pointwise_conv1",
        64,
        128,
        true,
    );
    put_linear(
        &mut t,
        &mut rng,
        "encoder_embed.convnext.pointwise_conv2",
        128,
        64,
        true,
    );
    put_linear(&mut t, &mut rng, "encoder_embed.out", d0, 128 * 19, true);
    put_const(&mut t, "encoder_embed.out_norm.bias", &[d0], 0.0);
    put_const(&mut t, "encoder_embed.out_norm.log_scale", &[], 0.0);

    for (s, (dim, ds)) in [(d0, 1usize), (d1, 2usize)].into_iter().enumerate() {
        let base = if ds == 1 {
            format!("encoder.encoders.{s}")
        } else {
            format!("encoder.encoders.{s}.encoder")
        };
        let p = format!("{base}.layers.0");
        let hid = 3 * dim / 4;
        let k = 5usize;
        let half = k / 2 + 1;
        put_linear(
            &mut t,
            &mut rng,
            &format!("{p}.self_attn_weights.in_proj"),
            2 * heads * qd + heads * pd,
            dim,
            true,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{p}.self_attn_weights.linear_pos"),
            heads * pd,
            pos_dim,
            false,
        );
        for ff in ["feed_forward1", "feed_forward2", "feed_forward3"] {
            put_linear(
                &mut t,
                &mut rng,
                &format!("{p}.{ff}.in_proj"),
                2 * dim,
                dim,
                true,
            );
            put_linear(
                &mut t,
                &mut rng,
                &format!("{p}.{ff}.out_proj"),
                dim,
                2 * dim,
                true,
            );
        }
        put_linear(
            &mut t,
            &mut rng,
            &format!("{p}.nonlin_attention.in_proj"),
            3 * hid,
            dim,
            true,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{p}.nonlin_attention.out_proj"),
            dim,
            hid,
            true,
        );
        for sa in ["self_attn1", "self_attn2"] {
            put_linear(
                &mut t,
                &mut rng,
                &format!("{p}.{sa}.in_proj"),
                heads * 4,
                dim,
                true,
            );
            put_linear(
                &mut t,
                &mut rng,
                &format!("{p}.{sa}.out_proj"),
                dim,
                heads * 4,
                true,
            );
        }
        for cm in ["conv_module1", "conv_module2"] {
            let q = format!("{p}.{cm}");
            put_linear(
                &mut t,
                &mut rng,
                &format!("{q}.in_proj"),
                2 * dim,
                dim,
                true,
            );
            put(
                &mut t,
                &mut rng,
                &format!("{q}.depthwise_conv.causal_conv.weight"),
                &[dim, 1, half],
                0.08,
            );
            put(
                &mut t,
                &mut rng,
                &format!("{q}.depthwise_conv.causal_conv.bias"),
                &[dim],
                0.01,
            );
            put(
                &mut t,
                &mut rng,
                &format!("{q}.depthwise_conv.chunkwise_conv.weight"),
                &[dim, 1, k],
                0.08,
            );
            put(
                &mut t,
                &mut rng,
                &format!("{q}.depthwise_conv.chunkwise_conv.bias"),
                &[dim],
                0.01,
            );
            put(
                &mut t,
                &mut rng,
                &format!("{q}.depthwise_conv.chunkwise_conv_scale"),
                &[2, dim, k],
                0.05,
            );
            put_linear(&mut t, &mut rng, &format!("{q}.out_proj"), dim, dim, true);
        }
        put_const(&mut t, &format!("{p}.norm.bias"), &[dim], 0.0);
        put_const(&mut t, &format!("{p}.norm.log_scale"), &[], 0.0);
        put_const(&mut t, &format!("{p}.bypass.bypass_scale"), &[dim], 0.5);
        put_const(&mut t, &format!("{p}.bypass_mid.bypass_scale"), &[dim], 0.5);
        if ds > 1 {
            put_const(
                &mut t,
                &format!("encoder.encoders.{s}.downsample.bias"),
                &[ds],
                0.0,
            );
            put_const(
                &mut t,
                &format!("encoder.encoders.{s}.out_combiner.bypass_scale"),
                &[dim],
                0.5,
            );
        }
    }
    put_const(&mut t, "encoder.downsample_output.bias", &[2], 0.0);
    put(&mut t, &mut rng, "lang_embed.weight", &[n_langs, d0], 0.05);

    // Decoder + LSTM + Joiner + TDT duration head
    put(
        &mut t,
        &mut rng,
        "decoder.embedding.weight",
        &[vocab, dec_dim],
        0.1,
    );
    put(
        &mut t,
        &mut rng,
        "decoder.conv.weight",
        &[dec_dim, 4, 2],
        0.1,
    );
    put(
        &mut t,
        &mut rng,
        "decoder.lstm.weight_ih_l0",
        &[4 * lstm_h, dec_dim],
        0.08,
    );
    put(
        &mut t,
        &mut rng,
        "decoder.lstm.weight_hh_l0",
        &[4 * lstm_h, lstm_h],
        0.08,
    );
    put(
        &mut t,
        &mut rng,
        "decoder.lstm.bias_ih_l0",
        &[4 * lstm_h],
        0.01,
    );
    put(
        &mut t,
        &mut rng,
        "decoder.lstm.bias_hh_l0",
        &[4 * lstm_h],
        0.01,
    );
    put(
        &mut t,
        &mut rng,
        "decoder.lstm_proj.weight",
        &[dec_dim, lstm_h],
        0.08,
    );
    put_const(&mut t, "decoder.lstm_gate_m.g", &[], 0.5);
    put_linear(&mut t, &mut rng, "joiner.encoder_proj", jdim, d1, true);
    put_linear(&mut t, &mut rng, "joiner.decoder_proj", jdim, dec_dim, true);
    put_linear(&mut t, &mut rng, "joiner.output_linear", vocab, jdim, true);
    put_linear(&mut t, &mut rng, "joiner.duration_linear", 5, jdim, true);

    (cfg, text, t, tiny_pieces(vocab))
}

/// Builds a tiny 2-stack Zapformer (`TZF7`) with Conv2 + TDT decoder/joiner.
#[allow(clippy::type_complexity)]
fn build_tiny_zapformer() -> (
    BTreeMap<String, i32>,
    BTreeMap<String, String>,
    HashMap<String, (Vec<usize>, Vec<f32>)>,
    Vec<String>,
) {
    let mut rng = StdRng::seed_from_u64(99);
    let (d0, d1, out_ds) = (16usize, 24usize, 2usize);
    let enc_dim = d0 * out_ds;
    let (heads, qd, vd, pd) = (2usize, 4usize, 4usize, 2usize);
    let (dec_dim, jdim) = (16usize, 16usize);
    let vocab = 16usize;

    let mut cfg = BTreeMap::new();
    for (k, v) in [
        ("arch", 1),
        ("n_stacks", 2),
        ("output_downsampling_factor", out_ds as i32),
        ("left_context", 8),
        ("chunk", 4),
        ("context", 4),
        ("dec_conv2_k", 3),
        ("n_langs", 1),
        ("shared", vocab as i32),
        ("lang_size", 0),
        ("first_block_all", 1),
        ("encoder_dim.0", d0 as i32),
        ("num_encoder_layers.0", 1),
        ("downsampling_factor.0", 1),
        ("num_heads.0", heads as i32),
        ("query_head_dim.0", qd as i32),
        ("value_head_dim.0", vd as i32),
        ("pos_head_dim.0", pd as i32),
        ("cnn_module_kernel.0", 5),
        ("encoder_dim.1", d1 as i32),
        ("num_encoder_layers.1", 1),
        ("downsampling_factor.1", 2),
        ("num_heads.1", heads as i32),
        ("query_head_dim.1", qd as i32),
        ("value_head_dim.1", vd as i32),
        ("pos_head_dim.1", pd as i32),
        ("cnn_module_kernel.1", 0),
    ] {
        cfg.insert(k.to_string(), v);
    }
    let mut text = BTreeMap::new();
    text.insert("arch".into(), "zapformer".into());
    text.insert("lang.0".into(), "en".into());

    let mut t = HashMap::new();
    put(
        &mut t,
        &mut rng,
        "encoder_embed.conv.0.weight",
        &[16, 1, 3, 3],
        0.08,
    );
    put(&mut t, &mut rng, "encoder_embed.conv.0.bias", &[16], 0.01);
    put(
        &mut t,
        &mut rng,
        "encoder_embed.conv.3.weight",
        &[64, 16, 3, 3],
        0.05,
    );
    put(&mut t, &mut rng, "encoder_embed.conv.3.bias", &[64], 0.01);
    put(
        &mut t,
        &mut rng,
        "encoder_embed.conv.5.weight",
        &[128, 64, 3, 3],
        0.04,
    );
    put(&mut t, &mut rng, "encoder_embed.conv.5.bias", &[128], 0.01);
    put(
        &mut t,
        &mut rng,
        "encoder_embed.convnext.depthwise_conv.weight",
        &[128, 1, 7, 7],
        0.04,
    );
    put(
        &mut t,
        &mut rng,
        "encoder_embed.convnext.depthwise_conv.bias",
        &[128],
        0.01,
    );
    put_linear(
        &mut t,
        &mut rng,
        "encoder_embed.convnext.pointwise_conv1",
        64,
        128,
        true,
    );
    put_linear(
        &mut t,
        &mut rng,
        "encoder_embed.convnext.pointwise_conv2",
        128,
        64,
        true,
    );
    put_linear(&mut t, &mut rng, "encoder_embed.out", d0, 128 * 19, true);

    for (s, (dim, ds, kernel)) in [(d0, 1usize, 5usize), (d1, 2usize, 0usize)]
        .into_iter()
        .enumerate()
    {
        let base = format!("encoder.encoders.{s}");
        put(
            &mut t,
            &mut rng,
            &format!("{base}.proj.weight"),
            &[dim, d0 * ds],
            0.08,
        );
        put_const(&mut t, &format!("{base}.input_scale"), &[1], 1.0);
        put_const(&mut t, &format!("{base}.residual_scales"), &[2], 0.5);

        let p = format!("{base}.layers.0");
        put_linear(
            &mut t,
            &mut rng,
            &format!("{p}.feed_forward1.in_proj"),
            2 * dim,
            dim,
            true,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{p}.feed_forward1.out_proj"),
            dim,
            2 * dim,
            true,
        );
        put_const(&mut t, &format!("{p}.self_attn.in_norm.scale"), &[], 1.0);
        put_const(&mut t, &format!("{p}.self_attn.in_norm.eps"), &[], 1e-4);
        put_linear(
            &mut t,
            &mut rng,
            &format!("{p}.self_attn.qkp_in_proj"),
            heads * (2 * qd + pd),
            dim,
            true,
        );
        put(
            &mut t,
            &mut rng,
            &format!("{p}.self_attn.rel_pos.weight"),
            &[heads, pd, 128],
            0.05,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{p}.self_attn.vg_in_proj"),
            3 * heads * vd,
            dim,
            true,
        );
        put(
            &mut t,
            &mut rng,
            &format!("{p}.self_attn.weighted_mean.weights"),
            &[heads * vd],
            0.05,
        );
        put_linear(
            &mut t,
            &mut rng,
            &format!("{p}.self_attn.out_proj"),
            dim,
            heads * vd,
            true,
        );
        if kernel > 0 {
            put_linear(
                &mut t,
                &mut rng,
                &format!("{p}.conv_module.in_proj"),
                2 * dim,
                dim,
                true,
            );
            put(
                &mut t,
                &mut rng,
                &format!("{p}.conv_module.depthwise_conv.weight"),
                &[dim, 1, kernel],
                0.08,
            );
            put(
                &mut t,
                &mut rng,
                &format!("{p}.conv_module.weighted_mean.weights"),
                &[dim],
                0.05,
            );
            put_linear(
                &mut t,
                &mut rng,
                &format!("{p}.conv_module.out_proj"),
                dim,
                dim,
                true,
            );
            put_linear(
                &mut t,
                &mut rng,
                &format!("{p}.feed_forward2.in_proj"),
                2 * dim,
                dim,
                true,
            );
            put_linear(
                &mut t,
                &mut rng,
                &format!("{p}.feed_forward2.out_proj"),
                dim,
                2 * dim,
                true,
            );
        }
        put_const(&mut t, &format!("{p}.norm.scale"), &[], 1.0);
        put_const(&mut t, &format!("{p}.norm.offset"), &[], 0.0);
        put_const(&mut t, &format!("{p}.norm.ballast_rms"), &[], 1.0);
        put_const(&mut t, &format!("{p}.norm.ballast_frames"), &[], 0.1);
    }
    put_const(&mut t, "encoder.out_norm.scale", &[], 1.0);
    put_const(&mut t, "encoder.out_norm.eps", &[], 1e-4);
    put(&mut t, &mut rng, "lang_embed.weight", &[1, d0], 0.05);
    put(&mut t, &mut rng, "lang_dec.weight", &[1, dec_dim], 0.05);

    // Conv2 decoder: context=4, dec_conv2_k=3 => k1 = 4 - 2 = 2
    put(
        &mut t,
        &mut rng,
        "decoder.embedding.weight",
        &[vocab, dec_dim],
        0.1,
    );
    put(
        &mut t,
        &mut rng,
        "decoder.conv.weight",
        &[dec_dim, 4, 2],
        0.1,
    );
    put(
        &mut t,
        &mut rng,
        "decoder.conv2_dw.weight",
        &[dec_dim, 1, 3],
        0.1,
    );
    put(&mut t, &mut rng, "decoder.conv2_dw.bias", &[dec_dim], 0.01);
    put_linear(&mut t, &mut rng, "decoder.conv2_in", dec_dim, dec_dim, true);
    put_linear(
        &mut t,
        &mut rng,
        "decoder.conv2_out",
        dec_dim,
        dec_dim / 2,
        false,
    );
    put_const(&mut t, "decoder.conv2_gate.g", &[], 0.5);
    put_linear(&mut t, &mut rng, "joiner.encoder_proj", jdim, enc_dim, true);
    put_linear(&mut t, &mut rng, "joiner.decoder_proj", jdim, dec_dim, true);
    put_linear(&mut t, &mut rng, "joiner.output_linear", vocab, jdim, true);
    put_linear(&mut t, &mut rng, "joiner.duration_linear", 5, jdim, true);

    (cfg, text, t, tiny_pieces(vocab))
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> anyhow::Result<f32> {
    let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    anyhow::ensure!(
        av.len() == bv.len(),
        "len mismatch {} vs {}",
        av.len(),
        bv.len()
    );
    Ok(av
        .iter()
        .zip(&bv)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max))
}

#[test]
fn tinyasr_zipformer_safetensors_and_tzf_match_and_stream() -> anyhow::Result<()> {
    let (cfg, text, tensors, pieces) = build_tiny_zipformer();
    let dir = tempfile::tempdir()?;
    let files = write_safetensors_dir(
        dir.path(),
        "TZF3",
        "zipformer",
        &cfg,
        &text,
        &tensors,
        &pieces,
    )?;
    let tzf_path = dir.path().join("en-ru.tzf");
    write_tzf(&tzf_path, b"TZF3", &cfg, &text, &tensors, &pieces)?;

    assert!(is_tinyasr_config(&std::fs::read_to_string(&files.config)?));
    assert!(is_tinyasr_file(&tzf_path));

    let audio = synth_audio(1.2);
    let sf_cpu = TinyAsr::load_safetensors(&files, &Device::Cpu)?;
    let tzf_cpu = TinyAsr::load_tzf(&tzf_path, &Device::Cpu)?;

    let enc_sf = sf_cpu.encode_full(&audio, Some("en"))?;
    let enc_tzf = tzf_cpu.encode_full(&audio, Some("en"))?;
    let diff = max_abs_diff(&enc_sf, &enc_tzf)?;
    anyhow::ensure!(diff < 1e-6, "safetensors vs tzf.gz diff {diff}");

    let opts = TranscriptionOptions {
        language: Some("en".into()),
        beam_size: Some(4),
        ..Default::default()
    };
    let tr_sf = sf_cpu.transcribe(&audio, SAMPLE_RATE, &opts)?;
    let tr_tzf = tzf_cpu.transcribe(&audio, SAMPLE_RATE, &opts)?;
    assert_eq!(tr_sf.text, tr_tzf.text);
    assert_eq!(tr_sf.language.as_deref(), Some("en"));
    assert!(
        sf_cpu
            .transcribe(
                &audio,
                SAMPLE_RATE,
                &TranscriptionOptions {
                    language: Some("fr".into()),
                    ..Default::default()
                }
            )
            .is_err()
    );

    // Streaming
    let mut st = sf_cpu.stream(&TranscriptionOptions::default())?;
    for chunk in audio.chunks(4000) {
        let _ = sf_cpu.stream_push(&mut st, chunk)?;
    }
    let (_, streamed) = sf_cpu.stream_finish(st)?;
    assert_eq!(streamed.language.as_deref(), Some("en"));

    // CUDA parity
    if cfg!(feature = "cuda")
        && let Ok(cuda) = Device::new_cuda(0)
    {
        let sf_gpu = TinyAsr::load_safetensors(&files, &cuda)?;
        let enc_gpu = sf_gpu
            .encode_full(&audio, Some("en"))?
            .to_device(&Device::Cpu)?;
        let gpu_diff = max_abs_diff(&enc_sf, &enc_gpu)?;
        anyhow::ensure!(gpu_diff < GPU_TOL, "Zipformer CPU vs CUDA diff {gpu_diff}");
    }
    Ok(())
}

#[test]
fn tinyasr_zapformer_safetensors_and_tzf_match_and_stream() -> anyhow::Result<()> {
    let (cfg, text, tensors, pieces) = build_tiny_zapformer();
    let dir = tempfile::tempdir()?;
    let files = write_safetensors_dir(
        dir.path(),
        "TZF7",
        "zapformer",
        &cfg,
        &text,
        &tensors,
        &pieces,
    )?;
    let tzf_path = dir.path().join("en.tzf");
    write_tzf(&tzf_path, b"TZF7", &cfg, &text, &tensors, &pieces)?;

    let audio = synth_audio(1.2);
    let sf_cpu = TinyAsr::load_safetensors(&files, &Device::Cpu)?;
    let tzf_cpu = TinyAsr::load_tzf(&tzf_path, &Device::Cpu)?;
    assert!(sf_cpu.is_zapformer());

    let enc_sf = sf_cpu.encode_full(&audio, Some("en"))?;
    let enc_tzf = tzf_cpu.encode_full(&audio, Some("en"))?;
    let diff = max_abs_diff(&enc_sf, &enc_tzf)?;
    anyhow::ensure!(diff < 1e-6, "Zapformer safetensors vs tzf.gz diff {diff}");

    let opts = TranscriptionOptions {
        beam_size: Some(4),
        ..Default::default()
    };
    let tr_sf = sf_cpu.transcribe(&audio, SAMPLE_RATE, &opts)?;
    let tr_tzf = tzf_cpu.transcribe(&audio, SAMPLE_RATE, &opts)?;
    assert_eq!(tr_sf.text, tr_tzf.text);

    // Streaming
    let mut st = sf_cpu.stream(&TranscriptionOptions::default())?;
    for chunk in audio.chunks(4000) {
        let _ = sf_cpu.stream_push(&mut st, chunk)?;
    }
    let (_, streamed) = sf_cpu.stream_finish(st)?;
    assert_eq!(streamed.language.as_deref(), Some("en"));

    if cfg!(feature = "cuda")
        && let Ok(cuda) = Device::new_cuda(0)
    {
        let sf_gpu = TinyAsr::load_safetensors(&files, &cuda)?;
        let enc_gpu = sf_gpu
            .encode_full(&audio, Some("en"))?
            .to_device(&Device::Cpu)?;
        let gpu_diff = max_abs_diff(&enc_sf, &enc_gpu)?;
        anyhow::ensure!(gpu_diff < GPU_TOL, "Zapformer CPU vs CUDA diff {gpu_diff}");
    }
    Ok(())
}

#[tokio::test]
async fn tinyasr_loads_through_engine_from_dir_and_tzf() -> anyhow::Result<()> {
    let (cfg, text, tensors, pieces) = build_tiny_zipformer();
    let sf_dir = tempfile::tempdir()?;
    let _files = write_safetensors_dir(
        sf_dir.path(),
        "TZF3",
        "zipformer",
        &cfg,
        &text,
        &tensors,
        &pieces,
    )?;
    let tzf_dir = tempfile::tempdir()?;
    let tzf_path = tzf_dir.path().join("en-ru.tzf");
    write_tzf(&tzf_path, b"TZF3", &cfg, &text, &tensors, &pieces)?;

    let wav = pcm_to_wav(&synth_audio(1.0), SAMPLE_RATE);
    for path in [sf_dir.path().to_path_buf(), tzf_path] {
        let model = TranscriptionModelBuilder::new(path.to_string_lossy())
            .with_loader_type(TranscriptionLoaderType::TinyAsr)
            .with_force_cpu()
            .build()
            .await?;
        let req = TranscriptionRequest::new(TranscriptionResponseFormat::VerboseJson);
        let out = model
            .transcription(req, &wav)
            .await
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let parsed: VerboseTranscriptionResponse = serde_json::from_str(&out.body)?;
        assert_eq!(parsed.language.as_deref(), Some("en"));
    }
    Ok(())
}

/// Optional real-checkpoint parity check: set `INFERENCE_TEST_TINYASR_TZF` to a `.tzf`/`.tzf.gz`
/// file (and optionally `INFERENCE_TEST_TINYASR_WAV` to a WAV clip, `INFERENCE_TEST_TINYASR_LANG`
/// to a language code). Verifies loading, full-context greedy/beam transcription, streaming, and
/// CPU vs CUDA encoder parity on real `TelegramMessenger/TinyASR` weights.
#[test]
fn tinyasr_real_checkpoint_parity() -> anyhow::Result<()> {
    let Ok(tzf) = std::env::var("INFERENCE_TEST_TINYASR_TZF") else {
        return Ok(());
    };
    let wav_path = std::env::var("INFERENCE_TEST_TINYASR_WAV")
        .unwrap_or_else(|_| "tests/fixtures/lfm2_audio_tiny/clip.wav".to_string());
    let lang = std::env::var("INFERENCE_TEST_TINYASR_LANG").ok();
    let audio = inference::AudioInput::read_wav(&wav_path)?;
    let pcm = audio.mono();

    let cpu = TinyAsr::load_tzf(Path::new(&tzf), &Device::Cpu)?;
    let enc_cpu = cpu.encode_full(&pcm, lang.as_deref())?;
    let opts = TranscriptionOptions {
        language: lang.clone(),
        beam_size: Some(4),
        ..Default::default()
    };
    let tr_cpu = cpu.transcribe(&pcm, audio.sample_rate, &opts)?;
    eprintln!(
        "TinyASR ({}, zap={}) CPU transcript: {:?}",
        tzf,
        cpu.is_zapformer(),
        tr_cpu.text
    );

    let mut st = cpu.stream(&TranscriptionOptions {
        language: lang.clone(),
        ..Default::default()
    })?;
    for chunk in pcm.chunks(4000) {
        let _ = cpu.stream_push(&mut st, chunk)?;
    }
    let (_, streamed) = cpu.stream_finish(st)?;
    eprintln!("TinyASR streamed transcript: {:?}", streamed.text);

    if cfg!(feature = "cuda")
        && let Ok(cuda) = Device::new_cuda(0)
    {
        let gpu = TinyAsr::load_tzf(Path::new(&tzf), &cuda)?;
        let enc_gpu = gpu
            .encode_full(&pcm, lang.as_deref())?
            .to_device(&Device::Cpu)?;
        let diff = max_abs_diff(&enc_cpu, &enc_gpu)?;
        eprintln!("TinyASR real checkpoint CPU vs CUDA max_abs_diff = {diff:.6}");
        anyhow::ensure!(diff < 5e-3, "CPU vs CUDA encoder diff too large: {diff}");
        let tr_gpu = gpu.transcribe(&pcm, audio.sample_rate, &opts)?;
        assert_eq!(tr_cpu.text, tr_gpu.text);
    }
    Ok(())
}

/// Builds a tiny valid `TLID` v1 binary in memory (1-layer Whisper-tiny LID, d=16, 2 heads, 4 langs).
fn build_tiny_tlid_bytes() -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(123);
    let (n_mels, d, heads, n_layers, ffn) = (8usize, 16usize, 2usize, 1usize, 32usize);
    let langs = ["en", "ru", "uk\0ru", "other"];
    let mut b = Vec::new();
    let push_u32 = |b: &mut Vec<u8>, v: usize| b.extend_from_slice(&(v as u32).to_le_bytes());
    b.extend_from_slice(b"TLID");
    push_u32(&mut b, 1);
    push_u32(&mut b, n_mels);
    push_u32(&mut b, d);
    push_u32(&mut b, heads);
    push_u32(&mut b, n_layers);
    push_u32(&mut b, langs.len());
    push_u32(&mut b, ffn);
    for l in langs {
        b.push(l.len() as u8);
        b.extend_from_slice(l.as_bytes());
    }
    // mel_filters: n_mels x 201
    for v in rand_vec(&mut rng, n_mels * 201, 0.05) {
        b.extend_from_slice(&v.abs().to_le_bytes());
    }
    let mut push_mat = |b: &mut Vec<u8>, rows: usize, cols: usize, std: f32| {
        b.push(0); // F32
        push_u32(b, rows);
        push_u32(b, cols);
        for v in rand_vec(&mut rng, rows * cols, std) {
            b.extend_from_slice(&v.to_le_bytes());
        }
    };
    push_mat(&mut b, d, n_mels * 3, 0.08);
    push_mat(&mut b, d, 1, 0.01);
    push_mat(&mut b, d, d * 3, 0.08);
    push_mat(&mut b, d, 1, 0.01);
    // 1 layer: ln1 (w, b), q, q_b, k, v, v_b, o, o_b, ln2 (w, b), fc1, fc1_b, fc2, fc2_b
    push_mat(&mut b, d, 1, 0.01);
    push_mat(&mut b, d, 1, 0.01);
    push_mat(&mut b, d, d, 0.08);
    push_mat(&mut b, d, 1, 0.01);
    push_mat(&mut b, d, d, 0.08);
    push_mat(&mut b, d, d, 0.08);
    push_mat(&mut b, d, 1, 0.01);
    push_mat(&mut b, d, d, 0.08);
    push_mat(&mut b, d, 1, 0.01);
    push_mat(&mut b, d, 1, 0.01);
    push_mat(&mut b, d, 1, 0.01);
    push_mat(&mut b, ffn, d, 0.08);
    push_mat(&mut b, ffn, 1, 0.01);
    push_mat(&mut b, d, ffn, 0.08);
    push_mat(&mut b, d, 1, 0.01);
    // ln_out, pool, pool_b, norm, head, head_b
    push_mat(&mut b, d, 1, 0.01);
    push_mat(&mut b, d, 1, 0.01);
    push_mat(&mut b, 1, d, 0.08);
    push_mat(&mut b, 1, 1, 0.01);
    push_mat(&mut b, d, 1, 0.01);
    push_mat(&mut b, d, 1, 0.01);
    push_mat(&mut b, langs.len(), d, 0.08);
    push_mat(&mut b, langs.len(), 1, 0.01);
    b
}

#[test]
fn tinylid_synthetic_predict_restrict_and_cuda_parity() -> anyhow::Result<()> {
    let bytes = build_tiny_tlid_bytes();
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("tinylid.bin");
    std::fs::write(&path, &bytes)?;
    assert!(is_tinylid_file(&path));

    let audio = synth_audio(1.0);
    let cpu = TinyLid::load_file(&path, &Device::Cpu)?;
    let probs = cpu.predict(&audio, SAMPLE_RATE, LidMode::Fast)?;
    assert_eq!(probs.len(), 4);
    let sum: f32 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-4, "probs sum {sum}");

    let id = cpu.identify(&audio, SAMPLE_RATE)?;
    assert_eq!(id.languages.len(), 4);
    assert_eq!(id.embedding.len(), 16);

    // Sister-language transfer: uk -> ru when only [en, ru] allowed
    let restricted = cpu.restrict(&[0.1, 0.2, 0.6, 0.1], &["en", "ru"]);
    assert!((restricted[1] - 0.8).abs() < 1e-5 && restricted[2] == 0.0);

    if cfg!(feature = "cuda")
        && let Ok(cuda) = Device::new_cuda(0)
    {
        let gpu = TinyLid::load_file(&path, &cuda)?;
        let gpu_probs = gpu.predict(&audio, SAMPLE_RATE, LidMode::Fast)?;
        let diff = probs
            .iter()
            .zip(&gpu_probs)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        anyhow::ensure!(diff < GPU_TOL, "TinyLID CPU vs CUDA diff {diff}");
    }
    Ok(())
}

/// Optional real-checkpoint parity checks for `tinylid.bin.gz` and `tinypar.tpar.gz`.
#[test]
fn tinylid_and_tinypar_real_checkpoint_parity() -> anyhow::Result<()> {
    if let Ok(lid_path) = std::env::var("INFERENCE_TEST_TINYLID_BIN") {
        assert!(is_tinylid_file(Path::new(&lid_path)));
        let wav_path = std::env::var("INFERENCE_TEST_TINYASR_WAV")
            .unwrap_or_else(|_| "tests/fixtures/lfm2_audio_tiny/clip.wav".to_string());
        let audio = inference::AudioInput::read_wav(&wav_path)?;
        let pcm = audio.mono();
        let cpu = TinyLid::load_file(Path::new(&lid_path), &Device::Cpu)?;
        let id_cpu = cpu.identify(&pcm, audio.sample_rate)?;
        let top3: Vec<_> = id_cpu
            .languages
            .iter()
            .take(3)
            .map(|l| format!("{}={:.3}", l.language.code, l.probability))
            .collect();
        eprintln!("TinyLID top3 (CPU): {}", top3.join(", "));
        if cfg!(feature = "cuda")
            && let Ok(cuda) = Device::new_cuda(0)
        {
            let gpu = TinyLid::load_file(Path::new(&lid_path), &cuda)?;
            let id_gpu = gpu.identify(&pcm, audio.sample_rate)?;
            assert_eq!(
                id_cpu.languages[0].language.code,
                id_gpu.languages[0].language.code
            );
            let diff = (id_cpu.languages[0].probability - id_gpu.languages[0].probability).abs();
            eprintln!("TinyLID top1 CPU vs CUDA diff = {diff:.6}");
            anyhow::ensure!(diff < 1e-3, "TinyLID CPU vs CUDA diff {diff}");
        }
    }
    if let Ok(par_path) = std::env::var("INFERENCE_TEST_TINYPAR_TPAR") {
        assert!(is_tinypar_file(Path::new(&par_path)));
        let par = TinyPar::load_file(Path::new(&par_path))?;
        let text = "Good morning everyone, thank you for joining the quarterly engineering review. \
            Our build times dropped by thirty percent over the last month after we cleaned up unused dependencies. \
            Test execution also improved substantially once we partitioned the GPU suite across both cards. \
            Now let us switch topics to the upcoming mobile release schedule. \
            We are targeting a beta cut next Friday with offline speech recognition enabled by default. \
            Please make sure all remaining localization strings are merged before Wednesday afternoon.";
        let formatted = par.format_text(text, "en")?;
        eprintln!("TinyPar format_text:\n{formatted}");
        assert!(formatted.contains("Good morning"));
        assert!(formatted.contains("Wednesday afternoon."));

        // Exercise timestamped words with a 1.5s pause before the topic shift.
        let mut t = 0.0f64;
        let words: Vec<inference_models_speech::TimedText> = text
            .split_whitespace()
            .map(|w| {
                if w == "Now" {
                    t += 1.5;
                }
                let start = t;
                t += 0.25;
                inference_models_speech::TimedText {
                    text: w.to_string(),
                    start,
                    end: t,
                }
            })
            .collect();
        let (with_times, _) = par.format_words(words, "en")?;
        eprintln!("TinyPar format_words (1.5s pause):\n{with_times}");
        assert!(with_times.contains("Good morning"));
        assert!(with_times.contains("Wednesday afternoon."));
    }
    Ok(())
}

/// Builds a synthetic `TPAR4` binary with valid shapes and a positive `\n\n` head bias.
fn build_synthetic_tpar4_bytes() -> Vec<u8> {
    let mut specs = Vec::new();
    let mut payload = Vec::new();

    // emb.weight: q4g64 [8192, 64]
    specs.push(json!({
        "name": "emb.weight",
        "dtype": "q4g64",
        "shape": [8192, 64],
        "n_packed": 8192 * 32,
        "n_scales": 8192 * 2,
    }));
    payload.extend(std::iter::repeat_n(0x88u8, 8192 * 32));
    payload.extend(std::iter::repeat_n(0u8, 8192 * 2));

    let mut push_f16 = |name: &str, shape: &[usize], fill: &[u16]| {
        let numel: usize = shape.iter().product();
        specs.push(json!({
            "name": name,
            "dtype": "f16",
            "shape": shape,
            "n_bytes": numel * 2,
        }));
        if fill.is_empty() {
            payload.extend(std::iter::repeat_n(0u8, numel * 2));
        } else {
            assert_eq!(fill.len(), numel);
            for &bits in fill {
                payload.extend_from_slice(&bits.to_le_bytes());
            }
        }
    };

    push_f16("lang_emb.weight", &[2, 16], &[]);
    push_f16("in_proj.0.weight", &[160, 223], &[]);
    push_f16("in_proj.0.bias", &[160], &[]);
    push_f16("in_proj.1.weight", &[160], &[]);
    push_f16("in_proj.1.bias", &[160], &[]);
    push_f16("pos_emb.weight", &[64, 160], &[]);
    for l in 0..4 {
        let p = format!("encoder.layers.{l}");
        push_f16(&format!("{p}.self_attn.in_proj_weight"), &[480, 160], &[]);
        push_f16(&format!("{p}.self_attn.in_proj_bias"), &[480], &[]);
        push_f16(&format!("{p}.self_attn.out_proj.weight"), &[160, 160], &[]);
        push_f16(&format!("{p}.self_attn.out_proj.bias"), &[160], &[]);
        push_f16(&format!("{p}.linear1.weight"), &[320, 160], &[]);
        push_f16(&format!("{p}.linear1.bias"), &[320], &[]);
        push_f16(&format!("{p}.linear2.weight"), &[160, 320], &[]);
        push_f16(&format!("{p}.linear2.bias"), &[160], &[]);
        push_f16(&format!("{p}.norm1.weight"), &[160], &[]);
        push_f16(&format!("{p}.norm1.bias"), &[160], &[]);
        push_f16(&format!("{p}.norm2.weight"), &[160], &[]);
        push_f16(&format!("{p}.norm2.bias"), &[160], &[]);
    }
    push_f16("head.0.weight", &[320], &[]);
    push_f16("head.0.bias", &[320], &[]);
    push_f16("head.1.weight", &[160, 320], &[]);
    push_f16("head.1.bias", &[160], &[]);
    push_f16("head.3.weight", &[3, 160], &[]);
    // f16 bits: 0.0 = 0x0000, 4.0 = 0x4400 -> class 2 (\n\n) gets prob ~0.96.
    push_f16("head.3.bias", &[3], &[0x0000, 0x0000, 0x4400]);

    let hdr = serde_json::to_vec(&json!({
        "magic": "TPAR4",
        "version": 5,
        "group_size": 64,
        "meta": {
            "lang_list": ["unk", "en"],
            "tau_pp": 0.34,
            "tau_nl": 0.45,
        },
        "tensors": specs,
    }))
    .unwrap();

    let mut out = Vec::with_capacity(12 + hdr.len() + payload.len());
    out.extend_from_slice(b"TPAR4\0\0\0");
    out.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&payload);
    out
}

#[test]
fn tinypar_synthetic_format_text_and_words() -> anyhow::Result<()> {
    let bytes = build_synthetic_tpar4_bytes();
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("tinypar.tpar");
    std::fs::write(&path, &bytes)?;
    assert!(is_tinypar_file(&path));

    let par = TinyPar::load_file(&path)?;
    // Short text (< MIN_PARA_CHARS) is returned unchanged.
    assert_eq!(par.format_text("Hello world.", "en")?, "Hello world.");

    // Longer multi-sentence text triggers paragraph insertion from class-2 bias.
    let long_text = "First sentence with enough words to build a realistic paragraph block for testing. \
        Second sentence continuing the opening thought with additional descriptive context. \
        Third sentence pushing the first block past the minimum character threshold. \
        Fourth sentence introducing a new topic after the paragraph boundary. \
        Fifth sentence concluding the second paragraph cleanly.";
    let formatted = par.format_text(long_text, "en")?;
    assert!(
        formatted.contains("\n\n"),
        "expected paragraph break, got: {formatted}"
    );
    Ok(())
}
