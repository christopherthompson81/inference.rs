//! Builds a tiny random-weight Kokoro checkpoint (safetensors, config, raw voice packs) at test time.
#![allow(dead_code)]

use std::path::Path;

use inference_models_speech::kokoro::{KokoroConfig, KokoroModel};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};

#[path = "llama_cpp_speech.rs"]
mod llama_cpp;
#[path = "recording.rs"]
mod recording;

const CONFIG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/kokoro_tiny/config.json"
);
// invented voice names; the first sorts first, so it is the default when the reference's default is absent. Their
// prefixes pick the language text is read in: American and British English, Japanese, and q for none
pub const VOICES: [&str; 4] = [
    "af_tiny_one",
    "bm_tiny_two",
    "jf_tiny_three",
    "qf_tiny_four",
];
const VOICE_ROWS: usize = 510;
const VOICE_DIM: usize = 256;
const VOICE_STD: f32 = 0.3;
const VOICE_SEED: u64 = 0x0C0C_0A1D;
// past the reader's inline limit (1 << 20 values), as audio.cpp's G2P resources are, and not a file the model reads
const FILLER_LEN: usize = (1 << 20) + 1;
const FILLER_BYTE: u8 = 0x5a;

/// The committed tiny config, random weights for every tensor the model loads, and two raw voice packs.
pub fn tiny_kokoro_checkpoint() -> anyhow::Result<tempfile::TempDir> {
    let cfg: KokoroConfig = serde_json::from_str(&std::fs::read_to_string(CONFIG)?)?;
    let dir = recording::record_plain_checkpoint(&[Path::new(CONFIG)], |vb| {
        KokoroModel::new(&cfg, vb).map(|_| ())
    })?;
    let voices = dir.path().join("voices");
    std::fs::create_dir(&voices)?;
    let normal = Normal::new(0f32, VOICE_STD)?;
    for (i, name) in VOICES.iter().enumerate() {
        let mut rng = StdRng::seed_from_u64(VOICE_SEED + i as u64);
        let bytes = (0..VOICE_ROWS * VOICE_DIM)
            .flat_map(|_| normal.sample(&mut rng).to_le_bytes())
            .collect::<Vec<_>>();
        std::fs::write(voices.join(format!("{name}.bin")), bytes)?;
    }
    Ok(dir)
}

/// The checkpoint as an audio.cpp-layout F32 GGUF, with a filler file large enough that the embedded data is skipped.
pub fn tiny_kokoro_gguf(checkpoint: &Path, out_dir: &Path) -> anyhow::Result<std::path::PathBuf> {
    use inference_tensor::quantized::{GgmlDType, QTensor, gguf_file::Value};

    let mut tensors = inference_tensor::safetensors::load(
        checkpoint.join("model.safetensors"),
        &inference_tensor::Device::Cpu,
    )?
    .into_iter()
    .collect::<Vec<_>>();
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    let mut metadata = vec![
        (
            "general.architecture".to_string(),
            Value::String("kokoro_tts".into()),
        ),
        (
            "kokoro.tensor_names".to_string(),
            Value::Array(
                tensors
                    .iter()
                    .map(|(n, _)| Value::String(n.clone()))
                    .collect(),
            ),
        ),
    ];
    for (name, t) in &tensors {
        let dims = t.dims().iter().map(|&d| Value::I64(d as i64)).collect();
        metadata.push((format!("kokoro.tensor_shape.{name}"), Value::Array(dims)));
    }
    let mut files = vec![
        (
            "config.json".to_string(),
            std::fs::read(checkpoint.join("config.json"))?,
        ),
        ("g2p/filler.bin".to_string(), vec![FILLER_BYTE; FILLER_LEN]),
    ];
    for name in VOICES {
        files.push((
            format!("voices/{name}.bin"),
            std::fs::read(checkpoint.join("voices").join(format!("{name}.bin")))?,
        ));
    }
    let mut offsets = vec![Value::U64(0)];
    let mut data = Vec::new();
    for (_, bytes) in &files {
        data.extend(bytes.iter().map(|&b| Value::U8(b)));
        offsets.push(Value::U64(data.len() as u64));
    }
    metadata.push((
        "audiocpp.embedded_files.names".to_string(),
        Value::Array(
            files
                .iter()
                .map(|(n, _)| Value::String(n.clone()))
                .collect(),
        ),
    ));
    metadata.push((
        "audiocpp.embedded_files.offsets".to_string(),
        Value::Array(offsets),
    ));
    metadata.push((
        "audiocpp.embedded_files.data".to_string(),
        Value::Array(data),
    ));

    let quantized = tensors
        .iter()
        .enumerate()
        .map(|(i, (_, t))| Ok((format!("kokoro.{i}"), QTensor::quantize(t, GgmlDType::F32)?)))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let path = out_dir.join("kokoro-tiny-f32.gguf");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&path)?);
    let metadata = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect::<Vec<_>>();
    let quantized = quantized
        .iter()
        .map(|(k, q)| (k.as_str(), q))
        .collect::<Vec<_>>();
    inference_tensor::quantized::gguf_file::write(&mut out, &metadata, &quantized)?;
    Ok(path)
}

/// The checkpoint as llama.cpp's converter writes it: PL-BERT, and the mmproj of the rest with the voices.
pub fn tiny_kokoro_llama_cpp(
    checkpoint: &Path,
    dir: &Path,
) -> anyhow::Result<[std::path::PathBuf; 2]> {
    use inference_tensor::{Device, Tensor};
    use llama_cpp::{NORMAL, Tensors, UNUSED, number, renamed, text};

    const LAYER: &str = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
    const LAYER_NAMES: [(&str, &str); 8] = [
        ("attention.query.", "blk.0.attn_q."),
        ("attention.key.", "blk.0.attn_k."),
        ("attention.value.", "blk.0.attn_v."),
        ("attention.dense.", "blk.0.attn_output."),
        ("attention.LayerNorm.", "blk.0.attn_output_norm."),
        ("ffn.", "blk.0.ffn_up."),
        ("ffn_output.", "blk.0.ffn_down."),
        ("full_layer_layer_norm.", "blk.0.layer_output_norm."),
    ];
    const TEXT_NAMES: [(&str, &str); 2] = [
        ("bert.embeddings.LayerNorm.", "token_embd_norm."),
        (
            "bert.encoder.embedding_hidden_mapping_in.",
            "token_embd_proj.",
        ),
    ];
    const REST_NAMES: [(&str, &str); 4] = [
        ("bert_encoder.", "a.gen.bert_enc."),
        ("predictor.", "a.gen.pred."),
        ("text_encoder.", "a.gen.text."),
        ("decoder.", "a.gen.dec."),
    ];
    let cfg: KokoroConfig = serde_json::from_str(&std::fs::read_to_string(CONFIG)?)?;
    let tensors = llama_cpp::folded(llama_cpp::read(&checkpoint.join("model.safetensors"))?)?;
    let (mut language, mut rest) = (Tensors::new(), Tensors::new());
    for (name, tensor) in &tensors {
        if let Some(name) = name.strip_prefix(LAYER) {
            language.insert(
                renamed(name, &LAYER_NAMES).expect("a layer's"),
                tensor.clone(),
            );
        } else if let Some(name) = renamed(name, &TEXT_NAMES) {
            language.insert(name, tensor.clone());
        } else if let Some(name) = renamed(name, &REST_NAMES) {
            if name.contains("bias_hh_") {
                continue;
            }
            let (name, tensor) = if name.contains("bias_ih_") {
                let recurrent = &tensors[&renamed(&name, &REST_NAMES.map(|(a, b)| (b, a)))
                    .expect("ours")
                    .replace("bias_ih_", "bias_hh_")];
                (name.replace("bias_ih_", "bias_"), (tensor + recurrent)?)
            } else if name.contains(".pool.") && name.ends_with(".weight") {
                (name, tensor.squeeze(1)?.t()?)
            } else if name.contains(".alpha") {
                (name, tensor.flatten_all()?)
            } else {
                (name, tensor.clone())
            };
            rest.insert(name, tensor);
        }
    }
    let words = &tensors["bert.embeddings.word_embeddings.weight"];
    let (tokens, width) = words.dims2()?;
    let wide = cfg.plbert.hidden_size.max(width);
    language.insert(
        "token_embd.weight".into(),
        words.pad_with_zeros(1, 0, wide - width)?,
    );
    let types = &tensors["bert.embeddings.token_type_embeddings.weight"];
    let positions = &tensors["bert.embeddings.position_embeddings.weight"];
    language.insert(
        "position_embd.weight".into(),
        positions.broadcast_add(&types.narrow(0, 0, 1)?)?,
    );
    for name in VOICES {
        let bytes = std::fs::read(checkpoint.join("voices").join(format!("{name}.bin")))?;
        let values = bytes.chunks_exact(4);
        let values = values.map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let rows = Tensor::from_vec(values.collect(), (VOICE_ROWS, VOICE_DIM), &Device::Cpu)?;
        rest.insert(format!("voice.{name}"), rows);
    }

    let mut vocabulary = (0..tokens)
        .map(|i| (format!("[UNUSED_{i}]"), UNUSED))
        .collect::<Vec<_>>();
    vocabulary[0] = ("[PAD]".into(), llama_cpp::CONTROL);
    for (token, &id) in &cfg.vocab {
        vocabulary[id as usize] = (token.clone(), NORMAL);
    }
    let mut metadata = vec![
        text("general.architecture", "kokoro"),
        text("general.type", "model"),
    ];
    for (key, value) in [
        ("embedding_length", cfg.plbert.hidden_size),
        ("attention.head_count", cfg.plbert.num_attention_heads),
        ("feed_forward_length", cfg.plbert.intermediate_size),
        ("context_length", cfg.plbert.max_position_embeddings),
        ("block_count", cfg.plbert.num_hidden_layers),
    ] {
        metadata.push(number(&format!("kokoro.{key}"), value));
    }
    metadata.extend(llama_cpp::vocabulary(vocabulary, Vec::new()));
    let clip = vec![
        text("general.architecture", "clip"),
        text("general.type", "mmproj"),
        text("clip.gen.audio.projector_type", "kokoro"),
        number("clip.gen.audio.embedding_length", cfg.hidden_dim),
        number("clip.gen.audio.block_count", cfg.n_layer),
    ];
    Ok([
        llama_cpp::write(&dir.join("tiny-F32.gguf"), &metadata, &language)?,
        llama_cpp::write(&dir.join("mmproj-tiny-F32.gguf"), &clip, &rest)?,
    ])
}
