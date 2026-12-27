//! What an LFM3 projector GGUF has beside its vision tower: the encoder LFM3-Audio and LFM3-Omni hear with (`lfm3a`), and
//! the depth decoder and codec they speak with (`lfm3a_gen`), here under LFM3-Omni's names.

use std::collections::HashMap;

use anyhow::{Result, bail};
use inference_nn::loaders::AUDIO_DETOKENIZER_KEY;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::{Value as Json, json};

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_required, bind_required_linear, bind_required_linears,
        bind_required_with, map_usize, metadata_string,
    },
    nemotron_omni_bindings::map_f64,
};

pub const PROJECTOR: &str = "lfm3a";
pub const SPEECH_PROJECTOR: &str = "lfm3a_gen";
pub(super) const AUDIO_PROJECTOR_KEY: &str = "clip.audio.projector_type";
const SPEECH_PROJECTOR_KEY: &str = "clip.gen.audio.projector_type";
const FAMILY: &str = "LFM3-Audio";
const ENCODER: &str = "model.audio_encoder";
const PROJECTION: &str = "model.audio_projector";
const DECODER: &str = "model.depth_decoder";
const FIRST_CONV: &str = "a.conv1d.0.weight";
const CODES: &str = "a.gen.code.embd.weight";
const CODE_NORMS: &str = "a.gen.code.head_norm.weight";
// the encoder's halvings by their place in llama.cpp's list, which counts the activations
pub(super) const DOWNSAMPLER: [(&str, usize); 5] = [
    ("conv_in", 0),
    ("conv_mid", 2),
    ("lin_mid", 3),
    ("conv_end", 5),
    ("lin_end", 6),
];
pub(super) const FEED_FORWARD: [(&str, &str); 5] = [
    ("operator_norm", "ln1"),
    ("ffn_norm", "ln2"),
    ("feed_forward.w1", "ffn_gate"),
    ("feed_forward.w2", "ffn_down"),
    ("feed_forward.w3", "ffn_up"),
];
pub(super) const POST_NORMS: [(&str, &str); 2] = [
    ("post_operator_norm", "attn_post_norm"),
    ("post_ffn_norm", "ffn_post_norm"),
];
pub(super) const ENCODER_ATTENTION: [(&str, &str); 6] = [
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.out_proj", "attn_out"),
    ("self_attn.q_layernorm", "attn_q_norm"),
    ("self_attn.k_layernorm", "attn_k_norm"),
];
pub(super) const ATTENTION: [(&str, &str); 7] = [
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_out"),
    ("self_attn.gate_proj", "attn_gate"),
    ("self_attn.q_norm", "attn_q_norm"),
    ("self_attn.k_norm", "attn_k_norm"),
];
pub(super) const POINTWISE: [(&str, &str); 2] =
    [("conv.in_proj", "conv_pw1"), ("conv.out_proj", "conv_pw2")];
// what llama.cpp's graph and features assume and no key records
const ROPE_THETA: f64 = 1e6;
const CONTEXT: usize = 128_000;
const INTERLEAVED_TEXT: usize = 6;
const INTERLEAVED_AUDIO: usize = 12;
const PASSES: usize = 3;
/// The one codec llama.cpp's graph runs, as its `config.json` has it.
pub(super) fn codec_config() -> Json {
    json!({
        "model_type": "liquid_codec",
        "fsq_levels": [8, 7, 6, 6],
        "n_q": 12,
        "quantizer_dim": 256,
        "encoder_dim": 512,
        "stft_n_fft": 1280,
        "stft_hop_length": 320,
        "stft_win_length": 1280,
        "stft_frame_stack": 6,
        "decoder_window": 30,
        "sampling_rate": 24000,
    })
}

/// Whether the projector has an LFM3 audio encoder.
pub(super) fn hears(archive: &GgufArchive) -> Result<bool> {
    is(archive, AUDIO_PROJECTOR_KEY, PROJECTOR)
}

fn speaks(archive: &GgufArchive) -> Result<bool> {
    is(archive, SPEECH_PROJECTOR_KEY, SPEECH_PROJECTOR)
}

fn is(archive: &GgufArchive, key: &str, expected: &str) -> Result<bool> {
    match metadata_string(archive, key)? {
        None => Ok(false),
        Some(found) if found == expected => Ok(true),
        Some(found) => bail!("expected `{expected}` in `{key}` beside LFM3, found `{found}`"),
    }
}

fn is_conv(inventory: &TensorInventory<'_>, prefix: &str, layer: usize) -> bool {
    inventory.contains(&format!("{prefix}{layer}.conv_dw.weight"))
}

fn bind_conv(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    native: &str,
    source: &str,
) -> Result<()> {
    bind_required_linears(inventory, bindings, native, source, &POINTWISE)?;
    bind_required_with(
        inventory,
        bindings,
        format!("{native}.conv.conv.weight"),
        format!("{source}.conv_dw.weight"),
        |name, shape| Ok(GgufTensorBinding::tensor(name).reshape(vec![shape[0], 1, shape[1]])),
    )
}

pub(super) fn bind_lfm3_audio(archive: &GgufArchive, bindings: &mut GgufBindingMap) -> Result<()> {
    let inventory = TensorInventory::from_archive(archive);
    if hears(archive)? {
        bind_encoder(&inventory, bindings)?;
    }
    if speaks(archive)? {
        bind_depth_decoder(&inventory, bindings)?;
        bind_codec(&inventory, bindings)?;
    }
    Ok(())
}

fn bind_encoder(inventory: &TensorInventory<'_>, bindings: &mut GgufBindingMap) -> Result<()> {
    for (native, place) in DOWNSAMPLER {
        let (native, source) = (
            format!("{ENCODER}.downsample.{native}"),
            format!("a.conv1d.{place}"),
        );
        bind_required(
            inventory,
            bindings,
            format!("{native}.weight"),
            format!("{source}.weight"),
        )?;
        bind_required_with(
            inventory,
            bindings,
            format!("{native}.bias"),
            format!("{source}.bias"),
            |name, shape| Ok(GgufTensorBinding::tensor(name).reshape(vec![shape[0]])),
        )?;
    }
    let out = format!("{ENCODER}.downsample.lin_out");
    bind_required_with(
        inventory,
        bindings,
        format!("{out}.weight"),
        "a.pre_encode.out.weight",
        |name, shape| Ok(GgufTensorBinding::tensor(name).reshape(vec![shape[0], shape[1], 1])),
    )?;
    bind_required(
        inventory,
        bindings,
        format!("{out}.bias"),
        "a.pre_encode.out.bias",
    )?;
    let prefix = "a.blk.";
    for layer in inventory.require_layers(prefix, FAMILY)? {
        let (native, source) = (
            format!("{ENCODER}.lfm.layers.{layer}"),
            format!("{prefix}{layer}"),
        );
        match is_conv(inventory, prefix, layer) {
            true => bind_conv(inventory, bindings, &native, &source)?,
            false => {
                bind_required_linears(inventory, bindings, &native, &source, &ENCODER_ATTENTION)?;
            }
        }
        bind_required_linears(inventory, bindings, &native, &source, &FEED_FORWARD)?;
    }
    let norm = format!("{ENCODER}.lfm.embedding_norm");
    bind_required_linear(inventory, bindings, &norm, "a.post_ln")?;
    let projection = [
        ("layer_norm", "mlp.0"),
        ("linear_1", "mlp.1"),
        ("linear_2", "mlp.3"),
    ];
    bind_required_linears(inventory, bindings, PROJECTION, "mm.a", &projection)
}

fn bind_depth_decoder(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let prefix = "a.gen.code.blk.";
    for layer in inventory.require_layers(prefix, FAMILY)? {
        let (native, source) = (
            format!("{DECODER}.model.layers.{layer}"),
            format!("{prefix}{layer}"),
        );
        bind_required_linears(inventory, bindings, &native, &source, &ATTENTION)?;
        bind_required_linears(inventory, bindings, &native, &source, &FEED_FORWARD)?;
    }
    for (native, source) in [
        ("model.embedding_norm.weight", "output_norm.weight"),
        ("depth_linear.weight", "proj_in.weight"),
        ("depth_linear.bias", "proj_in.bias"),
        ("mask_embedding", "mask_embd"),
    ] {
        let source = format!("a.gen.code.{source}");
        bind_required(inventory, bindings, format!("{DECODER}.{native}"), source)?;
    }
    bind_required(
        inventory,
        bindings,
        "model.codebook_embedding.weight",
        "a.gen.code.out_embd.weight",
    )?;
    let (codes, norms) = (inventory.shape(CODES)?, inventory.shape(CODE_NORMS)?);
    for i in 0..codes[0] {
        let own = format!("{DECODER}.depth_embeddings.{i}");
        let one = |name: &str, shape: &[usize]| {
            GgufTensorBinding::tensor(name)
                .slice(0, i, 1)
                .reshape(shape[1..].to_vec())
        };
        bindings.insert(format!("{own}.embedding.weight"), one(CODES, codes));
        bindings.insert(
            format!("{own}.embedding_norm.weight"),
            one(CODE_NORMS, norms),
        );
    }
    Ok(())
}

fn bind_codec(inventory: &TensorInventory<'_>, bindings: &mut GgufBindingMap) -> Result<()> {
    let codec = |name: &str| format!("{AUDIO_DETOKENIZER_KEY}.{name}");
    for (native, source) in [
        ("quantizer.project_out", "quant.first.out_proj"),
        ("from_quantizer", "tfm.in_proj"),
        ("decoder.lin", "tfm.out_proj"),
        ("decoder.lfm.embedding_norm", "tfm.output_norm"),
    ] {
        let source = format!("a.gen.wav.{source}");
        bind_required_linear(inventory, bindings, &codec(native), &source)?;
    }
    let prefix = "a.gen.wav.tfm.blk.";
    for layer in inventory.require_layers(prefix, FAMILY)? {
        let (native, source) = (
            codec(&format!("decoder.lfm.layers.{layer}")),
            format!("{prefix}{layer}"),
        );
        match is_conv(inventory, prefix, layer) {
            true => bind_conv(inventory, bindings, &native, &source)?,
            false => bind_required_linears(inventory, bindings, &native, &source, &ATTENTION)?,
        }
        bind_required_linears(inventory, bindings, &native, &source, &FEED_FORWARD)?;
        bind_required_linears(inventory, bindings, &native, &source, &POST_NORMS)?;
    }
    Ok(())
}

fn stack_config(
    metadata: &HashMap<String, Value>,
    prefix: &str,
    layer_types: Vec<&str>,
) -> Result<Json> {
    let count = |key: &str| map_usize(metadata, &format!("{prefix}.{key}"));
    Ok(json!({
        "vocab_size": 1,
        "hidden_size": count("embedding_length")?,
        "intermediate_size": count("feed_forward_length")?,
        "num_hidden_layers": layer_types.len(),
        "num_attention_heads": count("attention.head_count")?,
        "num_key_value_heads": count("attention.head_count_kv")?,
        "norm_eps": map_f64(metadata, &format!("{prefix}.attention.layer_norm_epsilon"))?,
        "layer_types": layer_types,
    }))
}

fn with(mut stack: Json, fields: Json) -> Json {
    if let (Json::Object(stack), Json::Object(fields)) = (&mut stack, fields) {
        stack.extend(fields);
    }
    stack
}

/// The sections of LFM3-Omni's config that describe its hearing and speech; empty for a projector without them.
pub(super) fn lfm3_audio_config(archive: &GgufArchive) -> Result<serde_json::Map<String, Json>> {
    let mut config = serde_json::Map::new();
    if !hears(archive)? {
        return Ok(config);
    }
    let (metadata, inventory) = (archive.metadata(), TensorInventory::from_archive(archive));
    let layers = inventory.require_layers("a.blk.", FAMILY)?.into_iter();
    let layers = layers.map(|layer| match is_conv(&inventory, "a.blk.", layer) {
        true => "conv",
        false => "full_attention",
    });
    let layers = layers.collect::<Vec<_>>();
    let conv = layers.iter().position(|kind| *kind == "conv").unwrap_or(0);
    let taps = inventory.shape(&format!("a.blk.{conv}.conv_dw.weight"))?[1];
    let encoder = with(
        stack_config(metadata, "clip.audio", layers)?,
        json!({
            "model_type": "lfm2",
            "conv_L_cache": taps,
            // `feed_forward_length` has it applied
            "block_auto_adjust_ff_dim": false,
            "max_position_embeddings": CONTEXT,
            "rope_parameters": { "rope_theta": ROPE_THETA, "rope_type": "default" },
        }),
    );
    config.insert(
        "audio_encoder_config".into(),
        json!({
            "num_mel_bins": map_usize(metadata, "clip.audio.num_mel_bins")?,
            "conv_channels": inventory.shape(FIRST_CONV)?[0],
            "sliding_window": map_usize(metadata, "clip.audio.window_size")?,
            "text_config": encoder,
        }),
    );
    if !speaks(archive)? {
        return Ok(config);
    }
    let layers = inventory.require_layers("a.gen.code.blk.", FAMILY)?.len();
    let depth = stack_config(metadata, "clip.gen.audio", vec!["full_attention"; layers])?;
    let heads = inventory.shape("a.gen.code.blk.0.attn_q.weight")?[0];
    let head_dim = heads / map_usize(metadata, "clip.gen.audio.attention.head_count")?;
    let codes = inventory.shape(CODES)?;
    let (codebooks, rows) = (codes[0], codes[1]);
    let depth = with(
        depth,
        json!({
            "model_type": "lfm3",
            "head_dim": head_dim,
            "max_position_embeddings": codebooks,
            "use_sandwich_norm": false,
            "rope_parameters": {
                "full_attention": { "rope_theta": ROPE_THETA, "rope_type": "default" },
            },
        }),
    );
    let mut sampling = serde_json::Map::new();
    for (name, key) in [
        ("audio_temperature", "temp"),
        ("audio_repetition_penalty", "penalty_repeat"),
        ("audio_top_k", "top_k"),
        ("audio_repetition_window", "penalty_last_n"),
    ] {
        let key = format!("clip.gen.audio.sampling.{key}");
        let value = match metadata.get(&key) {
            None => continue,
            Some(Value::F32(_) | Value::F64(_)) => json!(map_f64(metadata, &key)?),
            Some(_) => json!(map_usize(metadata, &key)?),
        };
        sampling.insert(name.into(), value);
    }
    let speech = json!({
        "num_codebooks": codebooks,
        "codebook_size": rows,
        "maskgit_schedule": vec![codebooks / PASSES; PASSES],
        "interleaved_n_text": INTERLEAVED_TEXT,
        "interleaved_n_audio": INTERLEAVED_AUDIO,
        "depth_config": depth,
        "audio_sampling": sampling,
        AUDIO_DETOKENIZER_KEY: codec_config(),
    });
    if let Json::Object(speech) = speech {
        config.extend(speech);
    }
    Ok(config)
}
