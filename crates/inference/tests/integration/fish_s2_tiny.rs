//! A tiny Fish Audio S2 Pro in the published layout with the weights the script drew, and the GGUF pair llama.cpp's
//! converter makes of it, against llama.cpp: each part alone and whole utterances with its random numbers
//! (scripts/fish_s2_reference.py regenerates the fixture).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference::{
    AudioResponseFormat, SpeechGenerationRequest, SpeechLoaderType, SpeechModelBuilder,
};
use inference_models_speech::SpeechReference;
use inference_models_speech::fish_s2::{
    CODEC, CONFIG, Decoded, FishS2, FishS2Sampling, Frame, INDEX, Part, TOKENIZER,
};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::quantized::gguf_file::Value as GgufValue;
use inference_tensor::{DType, Result, Tensor, pickle, safetensors};
use serde_json::{Value, json};

use crate::{
    fish_ggufs::{
        Clip, Converter, Gguf, Mersenne, SEMANTIC_TOKENS, encoded, halved, heard, tokenizer,
        unlike, write_gguf,
    },
    lfm2_bidirectional_tiny::devices,
    speech_drawn::{Checks, Weight, drawn, samples_off_by, values},
    speech_report::keeps_its_word,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/fish_s2_tiny");
const SHARDS: [&str; 2] = [
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
];
const TEXT_GGUF: &str = "tiny-F32.gguf";
const MMPROJ_GGUF: &str = "mmproj-tiny-F32.gguf";
// of the largest value
const CPU_TOL: f32 = 2e-5;
// llama.cpp rounds the decoder's convolutions and what goes into them to F16
const SPEECH_TOL: f32 = 3e-3;
const GPU_TOL: f32 = 1e-2;
// at frame 35 of the longest speech two codes are 2e-5 apart, and change places on CUDA
const GPU_FRAMES: usize = 24;

#[derive(serde::Deserialize)]
pub struct Strides {
    rows: usize,
    logits: usize,
    speech: usize,
}

/// A row for each frame llama.cpp drew and one more: what the backbone left, and the frame it would begin there with the
/// likeliest code.
#[derive(serde::Deserialize)]
pub struct Said {
    text: String,
    seed: u32,
    frames: usize,
    clip: bool,
    len: usize,
    states: Vec<f32>,
    logits: Vec<f32>,
    codes: Vec<u32>,
    rows: Vec<f32>,
    speech: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Golden {
    config: Value,
    weights: Vec<Weight>,
    /// Rows of the embedding and what they are multiplied by.
    loud: Vec<(usize, f32)>,
    codec_weights: Vec<Weight>,
    clip: Clip,
    strides: Strides,
    said: Vec<Said>,
    gguf: [Gguf; 2],
}

fn golden() -> anyhow::Result<Golden> {
    let json = std::fs::read_to_string(Path::new(FIXTURES).join("golden.json"))?;
    Ok(serde_json::from_str(&json)?)
}

struct Checkpoint {
    model: HashMap<String, Tensor>,
    codec: HashMap<String, Tensor>,
}

fn checkpoint(golden: &Golden) -> anyhow::Result<Checkpoint> {
    let mut model = drawn(&golden.weights)?;
    let table = "text_model.model.embeddings.weight";
    let rows = model[table].dim(0)?;
    let mut louder = vec![1f32; rows];
    for &(row, by) in &golden.loud {
        louder[row] = by;
    }
    let louder = Tensor::from_vec(louder, (rows, 1), model[table].device())?;
    let louder = model[table].broadcast_mul(&louder)?;
    model.insert(table.to_string(), louder);
    Ok(Checkpoint {
        model,
        codec: drawn(&golden.codec_weights)?,
    })
}

fn write(dir: &Path, golden: &Golden) -> anyhow::Result<()> {
    let Checkpoint { model, codec } = checkpoint(golden)?;
    std::fs::write(dir.join(CONFIG), golden.config.to_string())?;
    std::fs::write(dir.join(TOKENIZER), tokenizer(FIXTURES)?.to_string())?;
    let mut map = serde_json::Map::new();
    let mut shards = SHARDS.map(|_| HashMap::new());
    for (name, tensor) in model {
        let shard = usize::from(name.starts_with("audio_decoder"));
        map.insert(name.clone(), SHARDS[shard].into());
        shards[shard].insert(name, tensor);
    }
    for (shard, tensors) in SHARDS.iter().zip(&shards) {
        safetensors::save(tensors, dir.join(shard))?;
    }
    std::fs::write(dir.join(INDEX), json!({"weight_map": map}).to_string())?;
    // what the published file holds beside its weights
    let flags = Tensor::zeros((4, 4), DType::F32, &inference_tensor::Device::Cpu)?;
    let mut entries = codec
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect::<Vec<(&str, &Tensor)>>();
    entries.push(("quantizer.pre_module.causal_mask", &flags));
    entries.push(("quantizer.pre_module.freqs_cis", &flags));
    pickle::write_pth(std::fs::File::create(dir.join(CODEC))?, None, &entries)?;
    Ok(())
}

fn language_model(
    golden: &Golden,
    model: &HashMap<String, Tensor>,
    part: usize,
) -> Result<Vec<(String, Tensor)>> {
    let (config, native, gguf, [attention_norm, output, ffn_norm]) = [
        (
            &golden.config["text_config"],
            "text_model.model",
            "blk",
            ["attn_norm", "attn_output", "ffn_norm"],
        ),
        (
            &golden.config["audio_decoder_config"],
            "audio_decoder",
            "a.gen.code.blk",
            ["ln1", "attn_out", "ln2"],
        ),
    ][part];
    let of = |name: &str| config[name].as_u64().unwrap_or_default() as usize;
    let (head, kv) = (of("head_dim"), of("n_local_heads"));
    let mut out = Vec::new();
    for i in 0..of("n_layer") {
        let get = |name: &str| model.get(&format!("{native}.layers.{i}.{name}.weight"));
        let mut put = |name: &str, tensor| out.push((format!("{gguf}.{i}.{name}.weight"), tensor));
        let fused = &model[&format!("{native}.layers.{i}.attention.wqkv.weight")];
        let q = of("n_head") * head;
        put("attn_q", halved(&fused.narrow(0, 0, q)?, head)?);
        put("attn_k", halved(&fused.narrow(0, q, kv * head)?, head)?);
        put("attn_v", fused.narrow(0, q + kv * head, kv * head)?);
        for (stored, name) in [("attn_q_norm", "q_norm"), ("attn_k_norm", "k_norm")] {
            if let Some(norm) = get(&format!("attention.{name}")) {
                put(stored, halved(norm, head)?);
            }
        }
        for (stored, name) in [
            (output, "attention.wo"),
            (attention_norm, "attention_norm"),
            (ffn_norm, "ffn_norm"),
            ("ffn_gate", "feed_forward.w1"),
            ("ffn_up", "feed_forward.w3"),
            ("ffn_down", "feed_forward.w2"),
        ] {
            put(
                stored,
                model[&format!("{native}.layers.{i}.{name}.weight")].clone(),
            );
        }
    }
    Ok(out)
}

/// The tokenizer's arrays, with the names llama.cpp gives the rows past it.
fn tokens(golden: &Golden) -> anyhow::Result<Vec<(String, GgufValue)>> {
    const NORMAL: i32 = 1;
    const CONTROL: i32 = 3;
    const UNUSED: i32 = 5;
    let tokenizer = tokenizer(FIXTURES)?;
    let len = golden.gguf[0].tensors["token_embd.weight"].0[0];
    let mut tokens = (0..len)
        .map(|i| (format!("[PAD{i}]"), UNUSED))
        .collect::<Vec<_>>();
    for (token, id) in tokenizer["model"]["vocab"]
        .as_object()
        .into_iter()
        .flatten()
    {
        tokens[id.as_u64().unwrap_or_default() as usize] = (token.clone(), NORMAL);
    }
    for token in tokenizer["added_tokens"].as_array().into_iter().flatten() {
        let content = token["content"].as_str().unwrap_or_default().to_string();
        tokens[token["id"].as_u64().unwrap_or_default() as usize] = (content, CONTROL);
    }
    let merges = tokenizer["model"]["merges"]
        .as_array()
        .into_iter()
        .flatten();
    let strings =
        |all: Vec<String>| GgufValue::Array(all.into_iter().map(GgufValue::String).collect());
    let types = tokens
        .iter()
        .map(|(_, kind)| GgufValue::I32(*kind))
        .collect();
    Ok(vec![
        ("tokenizer.ggml.token_type".into(), GgufValue::Array(types)),
        (
            "tokenizer.ggml.tokens".into(),
            strings(tokens.into_iter().map(|(token, _)| token).collect()),
        ),
        (
            "tokenizer.ggml.merges".into(),
            strings(
                merges
                    .map(|m| m.as_str().unwrap_or_default().to_string())
                    .collect(),
            ),
        ),
    ])
}

/// Writes the pair, each tensor held to the shape and checksum of llama.cpp's.
fn write_ggufs(dir: &Path, golden: &Golden) -> anyhow::Result<[PathBuf; 2]> {
    let Checkpoint { model, codec } = checkpoint(golden)?;
    let mut text = language_model(golden, &model, 0)?;
    let embeddings = &model["text_model.model.embeddings.weight"];
    text.push(("token_embd.weight".into(), embeddings.clone()));
    text.push((
        "output_norm.weight".into(),
        model["text_model.model.norm.weight"].clone(),
    ));

    let mut converter = Converter::new(codec, language_model(golden, &model, 1)?);
    converter.codec()?;
    let first = golden.config["semantic_start_token_id"]
        .as_u64()
        .unwrap_or_default() as usize;
    let audio = |name: &str| model[&format!("audio_decoder.{name}.weight")].clone();
    let width = embeddings.dim(1)?;
    for (name, tensor) in [
        ("out_embd", embeddings.narrow(0, first, SEMANTIC_TOKENS)?),
        (
            "embd",
            audio("codebook_embeddings").reshape((10, SEMANTIC_TOKENS, width))?,
        ),
        ("tok_embd", audio("embeddings")),
        ("head", audio("output").narrow(0, 0, 1024)?),
        ("output_norm", audio("norm")),
    ] {
        converter.put(format!("a.gen.code.{name}.weight"), tensor);
    }

    let paths = [dir.join(TEXT_GGUF), dir.join(MMPROJ_GGUF)];
    write_gguf(&paths[0], &golden.gguf[0], text, tokens(golden)?)?;
    write_gguf(&paths[1], &golden.gguf[1], converter.out, Vec::new())?;
    Ok(paths)
}

/// What every text llama.cpp spoke shares.
pub struct Setting<'a> {
    pub clip: Arc<SpeechReference>,
    pub codes: &'a [u32],
    pub strides: &'a Strides,
}

/// Speaks as llama.cpp did with its random numbers, then compares what each frame was drawn from; returns the frames.
/// A GPU is given the CPU's `frames` to follow, since its rounding ends up choosing another code in a long speech.
pub fn say(
    model: &FishS2,
    said: &Said,
    setting: &Setting,
    frames: Option<&[Frame]>,
    checks: &mut Checks,
) -> anyhow::Result<Vec<Frame>> {
    let strides = setting.strides;
    let part = |name: &str| format!("{:.20} {name}", said.text);
    let codes = said.clip.then(|| model.heard(&setting.clip)).transpose()?;
    if let Some(codes) = &codes {
        checks.off(
            "codes of the clip",
            unlike(&codes.concat(), setting.codes),
            0.0,
        );
    }
    let clip = codes.map(|codes| (setting.clip.text.as_deref().unwrap_or_default(), codes));
    let parts = model.prompt(&said.text, clip)?;
    let mut twister = Mersenne::new(said.seed);
    let sampling = FishS2Sampling::default();
    let drawn = model.spoken(&parts, said.frames, &sampling, &mut || twister.uniform())?;
    if let Some(frames) = frames {
        let begun = |frames: &[Frame]| frames[..frames.len().min(GPU_FRAMES)].concat();
        let off = unlike(&begun(&drawn), &begun(frames));
        checks.off(&part("own frames"), off, 0.0);
    }
    let frames = frames.map_or(drawn, <[Frame]>::to_vec);
    let samples = model.decoder().decode(&frames)?;
    let off = if samples.len() == said.len {
        samples_off_by(&samples, strides.speech, &said.speech)?
    } else {
        f32::INFINITY
    };
    checks.off(&part("speech"), off, checks.tol.max(SPEECH_TOL));

    let speaker = model.speaker();
    let mut cache = speaker.cache();
    let mut thought = speaker.read(&parts, &mut cache)?;
    let (mut states, mut logits, mut rows, mut rest) = (vec![], vec![], vec![], vec![]);
    let codebooks = frames[0].len();
    let theirs = said.codes.chunks(codebooks).map(<[u32]>::to_vec);
    let theirs = theirs.collect::<Vec<Frame>>();
    for (i, theirs) in theirs.iter().enumerate() {
        states.extend(values(&thought.hidden)?);
        logits.extend_from_slice(&thought.logits);
        let drawn = speaker.draw(&thought.hidden, theirs[0])?;
        rest.push(theirs[0]);
        rest.extend(drawn.rest.to_vec1::<u32>()?);
        rows.extend(values(&drawn.row)?);
        if let Some(frame) = frames.get(i) {
            let spoken = Part::Speech(vec![frame.clone()]);
            thought = speaker.read(&[spoken], &mut cache)?;
        }
    }
    checks.off(&part("frames"), unlike(&rest, &said.codes), 0.0);
    checks.values(&part("states"), &states, strides.rows, &said.states)?;
    checks.values(&part("logits"), &logits, strides.logits, &said.logits)?;
    checks.values(&part("rows"), &rows, strides.rows, &said.rows)?;
    Ok(frames)
}

fn hears_in_pieces(model: &FishS2, clip: &[f32]) -> anyhow::Result<()> {
    const PIECE: usize = 64 * 2048;
    let encoder = model.encoder()?;
    let clip = clip.iter().copied().cycle();
    // less than a piece, whole ones, and part of a frame past the second
    for len in [PIECE / 3 + 5, 2 * PIECE, 2 * PIECE + 3000] {
        let clip = clip.clone().take(len).collect::<Vec<_>>();
        let whole = encoder.latents(&clip, clip.len())?;
        for piece in [64, 7] {
            let latents = encoder.latents(&clip, piece)?;
            let off = samples_off_by(&values(&latents)?, 1, &values(&whole)?)?;
            assert!(off < CPU_TOL, "{len} samples by {piece} frames: {off}");
            assert_eq!(encoder.quantize(&latents)?, encoder.quantize(&whole)?);
        }
        assert_eq!(encoder.encode(&clip)?, encoder.quantize(&whole)?);
    }
    Ok(())
}

#[test]
fn each_part_and_the_whole_match_llama_cpp() -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden()?;
    let dir = tempfile::tempdir()?;
    write(dir.path(), &golden)?;
    let [text, mmproj] = write_ggufs(dir.path(), &golden)?;
    let shards = SHARDS.map(|shard| dir.path().join(shard));
    let setting = Setting {
        clip: heard(&golden.clip),
        codes: &golden.clip.codes,
        strides: &golden.strides,
    };
    let mut failures = Vec::new();
    let mut spoken: Vec<Vec<Frame>> = Vec::new();
    for device in devices() {
        let published = FishS2::load(dir.path(), &shards, DType::F32, &device)?;
        let converted = FishS2::load_gguf(&text, &mmproj, DType::F32, &device)?;
        for (form, model) in [("published", published), ("GGUF", converted)] {
            let mut checks = Checks {
                device: format!("{device:?} {form}"),
                tol: if device.is_cpu() { CPU_TOL } else { GPU_TOL },
                failures: Vec::new(),
            };
            for (i, said) in golden.said.iter().enumerate() {
                let followed = (!device.is_cpu()).then(|| &*spoken[i]);
                let frames = say(&model, said, &setting, followed, &mut checks)?;
                if spoken.len() == i {
                    spoken.push(frames);
                }
            }
            failures.extend(checks.failures);

            // pieces carry on where the ones before them stopped
            let codes = (0..70u32).map(|i| (0..10).map(|g| (i * 37 + g * 101) % 1024).collect());
            let codes = codes.collect::<Vec<Frame>>();
            let whole = model.decoder().step(&codes, &mut Decoded::default())?;
            let mut past = Decoded::default();
            let mut pieces = Vec::new();
            for some in [&codes[..1], &codes[1..4], &codes[4..]] {
                pieces.extend(model.decoder().step(some, &mut past)?);
            }
            let off = samples_off_by(&pieces, 1, &whole)?;
            assert!(off < GPU_TOL, "{device:?} {form}: pieces off by {off}");
            // GGUF already checked the clip's codes above; piece-boundary streaming only needs one load per device
            if form == "published" {
                hears_in_pieces(&model, &setting.clip.pcm)?;
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[tokio::test]
async fn it_is_detected_and_speaks_through_the_engine() -> anyhow::Result<()> {
    let golden = golden()?;
    let (dir, ggufs) = (tempfile::tempdir()?, tempfile::tempdir()?);
    write(dir.path(), &golden)?;
    write_ggufs(ggufs.path(), &golden)?;
    let detected = SpeechLoaderType::auto_detect_from_config(&golden.config.to_string());
    assert_eq!(detected, Some(SpeechLoaderType::FishS2));
    let request = || SpeechGenerationRequest {
        seed: Some(1),
        ..SpeechGenerationRequest::new("The tide.", AudioResponseFormat::Pcm)
    };
    let clip = heard(&golden.clip);
    let (audio, text) = (Some(encoded(&clip)), Some(golden.clip.text.clone()));
    let mut spoken = Vec::new();
    for (i, dir) in [dir.path(), ggufs.path()].into_iter().enumerate() {
        let model = SpeechModelBuilder::new(dir.to_string_lossy(), SpeechLoaderType::FishS2)
            .with_force_cpu()
            .build()
            .await?;
        let plain = model.generate_speech(request()).await?;
        if i == 0 {
            assert_eq!(plain.bytes, model.generate_speech(request()).await?.bytes);
            keeps_its_word(&model, request()).await?;
        }
        let cloned = SpeechGenerationRequest {
            reference_audio: audio.clone(),
            ..request()
        };
        let told = SpeechGenerationRequest {
            reference_text: text.clone(),
            ..cloned.clone()
        };
        let cloned = model.generate_speech(cloned).await?;
        let told = model.generate_speech(told).await?;
        assert_ne!(plain.bytes, cloned.bytes);
        assert_ne!(cloned.bytes, told.bytes);
        spoken.push([plain.bytes.len(), cloned.bytes.len(), told.bytes.len()]);
        if i == 0 {
            for (request, message) in [
                (
                    SpeechGenerationRequest {
                        language: Some("en".into()),
                        ..request()
                    },
                    "`language`",
                ),
                (
                    SpeechGenerationRequest {
                        speed: Some(2.0),
                        ..request()
                    },
                    "`speed`",
                ),
                (
                    SpeechGenerationRequest {
                        instructions: Some("slowly".into()),
                        ..request()
                    },
                    "takes no `instructions`",
                ),
            ] {
                let refused = model.generate_speech(request).await;
                let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
                assert!(refused.contains(message), "{refused}");
            }
        }
    }
    assert_eq!(spoken[0], spoken[1]);
    Ok(())
}
