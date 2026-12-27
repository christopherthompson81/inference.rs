//! LFM3-Audio and LFM3-Omni mmproj specs: the encoder they hear with, and, where the checkpoint ships its codec, the depth
//! decoder and codec they speak with.

use anyhow::{Context, Result, bail};
use inference_nn::loaders::{AUDIO_CODEC_CONFIG_FILE, AUDIO_CODEC_WEIGHTS_FILE};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::{Value as Json, json};

use super::{
    AudioHeader, Checkpoint, MmprojSpec, MmprojTensor, Role, Source, opt_f64, push_audio_header,
    push_linear, read_json, req_usize, text_hidden_size, unwritten,
};
use crate::hf_convert::lfm2_feed_forward_width;
use crate::lfm3_audio_bindings::{
    ATTENTION, DOWNSAMPLER, ENCODER_ATTENTION, FEED_FORWARD, POINTWISE, POST_NORMS, PROJECTOR,
    SPEECH_PROJECTOR, codec_config,
};

const FAMILY: &str = "LFM3-Audio";
const ROPE_THETA: f64 = 1e6;
const CODEBOOKS: usize = 12;
const INTERLEAVED_TEXT: usize = 6;
const INTERLEAVED_AUDIO: usize = 12;
const OMNI_VIDEO_FRAMES: usize = 384;
const CODEC_LAYERS: &str = "decoder.lfm.layers";

/// Where a class keeps its parts, and how it speaks by default.
struct Names {
    encoder: &'static str,
    stack: &'static str,
    projection: [&'static str; 3],
    codebooks: &'static str,
    decoder: &'static str,
    depth: &'static str,
    // temperature, top k, repetition penalty and window, where `generation_config.json` gives none
    sampling: [Option<f64>; 4],
}

const AUDIO: Names = Names {
    encoder: "encoder",
    stack: "encoder.lfm.lfm",
    projection: ["mlp.model.0", "mlp.model.1", "mlp.model.3"],
    codebooks: "codebook_embedding",
    decoder: "",
    depth: "depthformer.model",
    sampling: [Some(1.0), Some(128.0), Some(1.1), Some(4096.0)],
};
const OMNI: Names = Names {
    encoder: "model.audio_encoder",
    stack: "model.audio_encoder.lfm",
    projection: [
        "model.audio_projector.layer_norm",
        "model.audio_projector.linear_1",
        "model.audio_projector.linear_2",
    ],
    codebooks: "model.codebook_embedding",
    decoder: "model.depth_decoder.",
    depth: "model.depth_decoder.model",
    sampling: [Some(0.4), None, Some(1.2), Some(64.0)],
};
// the keys of `Names::sampling`, whether each is a count, and what `generation_config.json` calls it
const SAMPLING: [(&str, bool, &str); 4] = [
    ("temp", false, "audio_temperature"),
    ("top_k", true, "audio_top_k"),
    ("penalty_repeat", false, "audio_repetition_penalty"),
    ("penalty_last_n", true, "audio_repetition_window"),
];

/// The sections of either class's config that the projector takes.
struct Sections<'a> {
    encoder: &'a Json,
    mels: &'a Json,
    window: &'a Json,
    depth: &'a Json,
    codebooks: &'a Json,
    passes: usize,
}

fn sections(config: &Json, omni: bool) -> Sections<'_> {
    if omni {
        let heard = &config["audio_encoder_config"];
        return Sections {
            encoder: &heard["text_config"],
            mels: &heard["num_mel_bins"],
            window: &heard["sliding_window"],
            depth: &config["depth_config"],
            codebooks: &config["num_codebooks"],
            passes: config["maskgit_schedule"].as_array().map_or(0, Vec::len),
        };
    }
    let heard = &config["encoder"];
    Sections {
        encoder: &heard["lfm"],
        mels: &heard["dim_in"],
        window: &heard["sliding_window"],
        depth: &config["depthformer"],
        codebooks: &config["codebooks"],
        passes: config["maskgit_steps"].as_u64().unwrap_or(0) as usize,
    }
}

pub fn lfm3_audio_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let mut spec = MmprojSpec::default();
    push_lfm3_audio(checkpoint, &mut spec, false)?;
    Ok(spec)
}

pub(super) fn lfm3_omni_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let mut spec = super::lfm3_vl::spec(checkpoint, OMNI_VIDEO_FRAMES)?;
    // the audio's keys go between the image header and the rest of what an image needs
    let rest = spec.metadata.split_off(super::VISION_HEADER_KEYS);
    push_lfm3_audio(checkpoint, &mut spec, true)?;
    spec.metadata.extend(rest);
    Ok(spec)
}

fn require(found: &Json, expected: &Json, what: &str) -> Result<()> {
    let same = match (found.as_f64(), expected.as_f64()) {
        (Some(found), Some(expected)) => found == expected,
        _ => found == expected,
    };
    if !same {
        bail!("{FAMILY}: the projector layout has {what} = {expected}, not {found}");
    }
    Ok(())
}

fn number(value: usize) -> Result<Value> {
    Ok(Value::U32(u32::try_from(value)?))
}

fn push_lfm3_audio(checkpoint: &Checkpoint, spec: &mut MmprojSpec, omni: bool) -> Result<()> {
    let names = if omni { &OMNI } else { &AUDIO };
    let config = &checkpoint.config;
    let parts = sections(config, omni);
    let width = text_hidden_size(if omni { config } else { &config["lfm"] }, FAMILY)?;
    push_hearing(checkpoint, spec, names, &parts, width)?;
    let mut towers = vec![names.encoder, "mlp.", "model.audio_projector"];
    if let Some(codec) = read_json(checkpoint.dir(), AUDIO_CODEC_CONFIG_FILE)? {
        push_speech(checkpoint, spec, names, &parts, width)?;
        push_codec(checkpoint, spec, &codec)?;
        towers.extend([
            "depth",
            "mask_embedding",
            "codebook_embedding",
            "model.depth_decoder",
            "model.codebook_embedding",
        ]);
    }
    for name in unwritten(checkpoint, spec, &towers) {
        // a codebook's head is stored again beside the table it is tied to
        let table = name
            .strip_suffix(".to_logits.weight")
            .map(|codebook| format!("{codebook}.embedding.weight"));
        match table {
            Some(table) if checkpoint.same(name, &table)? => {}
            Some(table) => bail!("{FAMILY}: `{name}` is not tied to `{table}`"),
            None => bail!("no projector tensor for the checkpoint's `{name}`"),
        }
    }
    Ok(())
}

fn stack_entries(prefix: &str, stack: &Json) -> Result<Vec<(String, Value)>> {
    let eps = opt_f64(stack, &["norm_eps"]).with_context(|| format!("{FAMILY}: no `norm_eps`"))?;
    let heads = req_usize(stack, &["num_key_value_heads"], FAMILY)?;
    Ok(vec![
        (format!("{prefix}.attention.head_count_kv"), number(heads)?),
        (
            format!("{prefix}.attention.layer_norm_epsilon"),
            Value::F32(eps as f32),
        ),
    ])
}

fn push_hearing(
    checkpoint: &Checkpoint,
    spec: &mut MmprojSpec,
    names: &Names,
    parts: &Sections<'_>,
    width: usize,
) -> Result<()> {
    let pre = checkpoint.preprocessor.as_ref();
    let pre = pre.with_context(|| format!("{FAMILY}: no processor config"))?;
    for (key, built_in) in [
        ("sampling_rate", json!(16_000)),
        ("feature_size", json!(128)),
        ("n_fft", json!(400)),
        ("win_length", json!(400)),
        ("hop_length", json!(160)),
        ("log_floor", json!(-12.0)),
        ("normalization_offset", json!(4.0)),
        ("normalization_divisor", json!(4.0)),
        ("encoder_stride", json!(8)),
    ] {
        require(&pre["feature_extractor"][key], &built_in, key)?;
    }
    let encoder = parts.encoder;
    let theta = &encoder["rope_parameters"]["rope_theta"];
    require(theta, &json!(ROPE_THETA), "the encoder's `rope_theta`")?;
    let count = |key: &str| req_usize(encoder, &[key], FAMILY);
    let layers = count("num_hidden_layers")?;
    push_audio_header(
        &mut spec.metadata,
        &AudioHeader {
            projection_dim: width,
            embedding_length: count("hidden_size")?,
            feed_forward_length: lfm2_feed_forward_width(encoder)?,
            block_count: layers,
            head_count: count("num_attention_heads")?,
        },
    );
    let whole = |value: &Json, what: &str| {
        let value = value.as_u64();
        number(value.with_context(|| format!("{FAMILY}: no {what}"))? as usize)
    };
    spec.metadata.push((
        "clip.audio.projector_type".into(),
        Value::String(PROJECTOR.into()),
    ));
    spec.metadata.extend(stack_entries("clip.audio", encoder)?);
    spec.metadata.extend([
        (
            "clip.audio.num_mel_bins".into(),
            whole(parts.mels, "mel bins")?,
        ),
        (
            "clip.audio.window_size".into(),
            whole(parts.window, "window")?,
        ),
    ]);

    let tensors = &mut spec.tensors;
    let mut push = |name: String, source, role| tensors.push(MmprojTensor::new(name, source, role));
    for (native, place) in DOWNSAMPLER {
        let native = format!("{}.downsample.{native}", names.encoder);
        let channels = checkpoint.shape(&format!("{native}.bias"))?[0];
        let bias = Source::tensor(format!("{native}.bias")).reshape(vec![channels, 1, 1]);
        let weight = Source::tensor(format!("{native}.weight"));
        push(format!("a.conv1d.{place}.weight"), weight, Role::Float);
        push(format!("a.conv1d.{place}.bias"), bias, Role::Float);
    }
    let out = format!("{}.downsample.lin_out", names.encoder);
    let shape = checkpoint.shape(&format!("{out}.weight"))?;
    let weight = Source::tensor(format!("{out}.weight")).reshape(shape[..2].to_vec());
    push("a.pre_encode.out.weight".into(), weight, Role::Matrix);
    let bias = Source::tensor(format!("{out}.bias"));
    push("a.pre_encode.out.bias".into(), bias, Role::Float);
    for layer in 0..layers {
        let native = format!("{}.layers.{layer}", names.stack);
        let source = |name: String| Source::tensor(name);
        let conv = checkpoint.shape(&format!("{native}.conv.conv.weight")).ok();
        push_layer(
            tensors,
            &format!("a.blk.{layer}"),
            &native,
            conv,
            &source,
            &ENCODER_ATTENTION,
        );
    }
    let [norm, first, second] = names.projection;
    let stack_norm = format!("{}.embedding_norm", names.stack);
    for (gguf, native, role) in [
        ("a.post_ln", stack_norm.as_str(), Role::Float),
        ("mm.a.mlp.0", norm, Role::Float),
        ("mm.a.mlp.1", first, Role::Matrix),
        ("mm.a.mlp.3", second, Role::Matrix),
    ] {
        push_linear(checkpoint, tensors, gguf, native, role);
    }
    Ok(())
}

/// One layer of an LFM2 or LFM3 stack: a short convolution of the shape `conv`, or attention over `attention`'s tensors.
fn push_layer(
    tensors: &mut Vec<MmprojTensor>,
    gguf: &str,
    native: &str,
    conv: Option<Vec<usize>>,
    source: &dyn Fn(String) -> Source,
    attention: &[(&str, &str)],
) {
    let operator = match conv {
        Some(shape) => {
            let taps = source(format!("{native}.conv.conv.weight"));
            let taps = taps.reshape(vec![shape[0], shape[2]]);
            tensors.push(MmprojTensor::new(
                format!("{gguf}.conv_dw.weight"),
                taps,
                Role::Float,
            ));
            &POINTWISE[..]
        }
        None => attention,
    };
    for (part, name) in operator.iter().chain(&FEED_FORWARD) {
        let role = match part.ends_with("norm") {
            true => Role::Float,
            false => Role::Matrix,
        };
        let source = source(format!("{native}.{part}.weight"));
        tensors.push(MmprojTensor::new(
            format!("{gguf}.{name}.weight"),
            source,
            role,
        ));
    }
}

fn push_speech(
    checkpoint: &Checkpoint,
    spec: &mut MmprojSpec,
    names: &Names,
    parts: &Sections<'_>,
    width: usize,
) -> Result<()> {
    let (config, depth) = (&checkpoint.config, parts.depth);
    let theta = &depth["rope_parameters"]["full_attention"]["rope_theta"];
    let attends = |kind: &Json| kind == "full_attention";
    let layer_types = depth["layer_types"].as_array();
    let attends = layer_types.is_some_and(|types| types.iter().all(attends));
    for (what, found, expected) in [
        ("the number of codebooks", parts.codebooks, json!(CODEBOOKS)),
        ("the passes over a frame", &json!(parts.passes), json!(3)),
        (
            "`interleaved_n_text`",
            &config["interleaved_n_text"],
            json!(INTERLEAVED_TEXT),
        ),
        (
            "`interleaved_n_audio`",
            &config["interleaved_n_audio"],
            json!(INTERLEAVED_AUDIO),
        ),
        ("the depth decoder's `rope_theta`", theta, json!(ROPE_THETA)),
        (
            "its `use_sandwich_norm`",
            &depth["use_sandwich_norm"],
            json!(false),
        ),
        ("only full attention", &json!(attends), json!(true)),
    ] {
        require(found, &expected, what)?;
    }
    let count = |key: &str| req_usize(depth, &[key], FAMILY);
    let layers = count("num_hidden_layers")?;
    let gen_audio = |key: &str| format!("clip.gen.audio.{key}");
    spec.metadata.extend([
        ("clip.has_gen_audio_encoder".into(), Value::Bool(true)),
        (
            gen_audio("projector_type"),
            Value::String(SPEECH_PROJECTOR.into()),
        ),
        (gen_audio("projection_dim"), number(width)?),
        (
            gen_audio("embedding_length"),
            number(count("hidden_size")?)?,
        ),
        (
            gen_audio("feed_forward_length"),
            number(count("intermediate_size")?)?,
        ),
        (gen_audio("block_count"), number(layers)?),
        (
            gen_audio("attention.head_count"),
            number(count("num_attention_heads")?)?,
        ),
    ]);
    spec.metadata
        .extend(stack_entries("clip.gen.audio", depth)?);
    let own = read_json(checkpoint.dir(), "generation_config.json")?.unwrap_or_default();
    for ((key, whole, name), built_in) in SAMPLING.into_iter().zip(names.sampling) {
        let Some(value) = (match own.get(name) {
            Some(own) => own.as_f64(),
            None => built_in,
        }) else {
            continue;
        };
        let value = match whole {
            true => Value::I32(value as i32),
            false => Value::F32(value as f32),
        };
        spec.metadata
            .push((gen_audio(&format!("sampling.{key}")), value));
    }

    let tensors = &mut spec.tensors;
    for layer in 0..layers {
        let native = format!("{}.layers.{layer}", names.depth);
        let source = |name: String| Source::tensor(name);
        push_layer(
            tensors,
            &format!("a.gen.code.blk.{layer}"),
            &native,
            None,
            &source,
            &ATTENTION,
        );
    }
    let decoder = names.decoder;
    let stacked = |part: &str| {
        let table = |i| Source::tensor(format!("{decoder}depth_embeddings.{i}.{part}.weight"));
        Source::Stack((0..CODEBOOKS).map(table).collect())
    };
    for (name, source, role) in [
        (
            "output_norm.weight",
            Source::tensor(format!("{}.embedding_norm.weight", names.depth)),
            Role::Float,
        ),
        (
            "proj_in.weight",
            Source::tensor(format!("{decoder}depth_linear.weight")),
            Role::Matrix,
        ),
        (
            "proj_in.bias",
            Source::tensor(format!("{decoder}depth_linear.bias")),
            Role::Float,
        ),
        (
            "mask_embd",
            Source::tensor(format!("{decoder}mask_embedding")),
            Role::Float,
        ),
        (
            "out_embd.weight",
            Source::tensor(format!("{}.weight", names.codebooks)),
            Role::Matrix,
        ),
        ("embd.weight", stacked("embedding"), Role::Matrix),
        ("head_norm.weight", stacked("embedding_norm"), Role::Float),
    ] {
        let name = format!("a.gen.code.{name}");
        tensors.push(MmprojTensor::new(name, source, role));
    }
    Ok(())
}

/// The value each index of a codebook stands for, a row per index: its digits in the mixed radix of `levels`, about zero.
fn code_table(levels: &[usize]) -> Source {
    let codes = levels.iter().product::<usize>();
    let mut values = Vec::with_capacity(codes * levels.len());
    for index in 0..codes {
        let mut rest = index;
        for &level in levels {
            let half = (level / 2) as f32;
            values.push(((rest % level) as f32 - half) / half);
            rest /= level;
        }
    }
    Source::Values(values, vec![codes, levels.len()])
}

fn push_codec(checkpoint: &Checkpoint, spec: &mut MmprojSpec, config: &Json) -> Result<()> {
    let built_in = codec_config();
    for (key, built_in) in built_in.as_object().expect("an object") {
        require(&config[key], built_in, &format!("the codec's `{key}`"))?;
    }
    let file = checkpoint.dir().join(AUDIO_CODEC_WEIGHTS_FILE);
    // SAFETY: the file is only read, and not expected to change while it is mapped
    let weights = unsafe { inference_tensor::safetensors::MmapedSafetensors::new(&file)? };
    let source = |name: String| Source::Beside(file.clone(), name);
    let levels = config["fsq_levels"].as_array().into_iter().flatten();
    let levels = levels.filter_map(|level| level.as_u64().map(|level| level as usize));
    let tensors = &mut spec.tensors;
    tensors.push(MmprojTensor::new(
        "a.gen.wav.quant.first.codebook.weight",
        code_table(&levels.collect::<Vec<_>>()),
        Role::Float,
    ));
    let quantizer = ["quantizer.fsq.project_out", "quantizer.project_out"];
    let quantizer = quantizer
        .into_iter()
        .find(|name| weights.get(&format!("{name}.weight")).is_ok())
        .with_context(|| format!("{FAMILY}: the codec has no `project_out`"))?;
    for suffix in ["weight", "bias"] {
        for (name, native, role) in [
            ("quant.first.out_proj", quantizer, Role::Float),
            ("tfm.in_proj", "from_quantizer", Role::Matrix),
            ("tfm.out_proj", "decoder.lin", Role::Matrix),
        ] {
            let name = format!("a.gen.wav.{name}.{suffix}");
            let source = source(format!("{native}.{suffix}"));
            tensors.push(MmprojTensor::new(name, source, role));
        }
    }
    tensors.push(MmprojTensor::new(
        "a.gen.wav.tfm.output_norm.weight",
        source("decoder.lfm.embedding_norm.weight".into()),
        Role::Float,
    ));
    for layer in 0.. {
        let native = format!("{CODEC_LAYERS}.{layer}");
        if weights
            .get(&format!("{native}.operator_norm.weight"))
            .is_err()
        {
            break;
        }
        let gguf = format!("a.gen.wav.tfm.blk.{layer}");
        let conv = weights.get(&format!("{native}.conv.conv.weight"));
        let conv = conv.ok().map(|taps| taps.shape().to_vec());
        push_layer(tensors, &gguf, &native, conv, &source, &ATTENTION);
        for (part, name) in POST_NORMS {
            let source = source(format!("{native}.{part}.weight"));
            tensors.push(MmprojTensor::new(
                format!("{gguf}.{name}.weight"),
                source,
                Role::Float,
            ));
        }
    }
    Ok(())
}
