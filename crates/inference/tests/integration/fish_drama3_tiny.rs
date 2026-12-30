//! A tiny Drama 3 as the GGUF pair llama.cpp's converter makes of the weights the script drew, against llama.cpp: what each
//! part leaves and whole utterances with its random numbers (scripts/fish_drama3_reference.py regenerates the fixture).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference::{
    AudioResponseFormat, ModelDType, SpeechGenerationRequest, SpeechLoaderType, SpeechModelBuilder,
};
use inference_gguf::convert_gguf_metadata_to_hf_tokenizer;
use inference_gguf::hf_convert::{ConvertOptions, FloatType, HfGgufSource};
use inference_gguf::normal_config::synthesize_normal_config;
use inference_gguf::qwen_multimodal_bindings::build_qwen35_text_bindings;
use inference_models_qwen::loaders::Qwen3_5MoeTextLoader;
use inference_models_speech::SpeechReference;
use inference_models_speech::drama3::{self, Drama3, Drama3Sampling, Draws, Part};
use inference_models_speech::fish_s2::{CONFIG, Frame, TOKENIZER};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_nn::loaders::{NormalLoaderType, NormalModelLoader};
use inference_nn::model::{BackboneReader, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::{GgufArchive, GgufWeightSource};
use inference_tensor::quantized::{CPU_EXACT_ENV, cpu_exact};
use inference_tensor::{DType, Device, Result, Tensor, safetensors};
use serde_json::{Value, json};

use crate::{
    fish_ggufs::{
        Clip, Converter, Gguf, Mersenne, SEMANTIC_TOKENS, encoded, heard, tokenizer, unlike,
        write_gguf,
    },
    lfm2_bidirectional_tiny::devices,
    speech_drawn::{Checks, Weight, drawn, samples_off_by, values},
    speech_report::keeps_its_word,
};

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/fish_drama3_tiny"
);
const TEXT_GGUF: &str = "tiny-F32.gguf";
const MMPROJ_GGUF: &str = "mmproj-tiny-F32.gguf";
const LOUD: &str = "lm_head.weight";
const CODEBOOKS: usize = 10;
const SHARED: usize = 4;
// of the largest value
const CPU_TOL: f32 = 2e-5;
// what rounding grows to over the tower's thirteen layers
const TOWER_TOL: f32 = 1e-4;
// llama.cpp rounds the decoder's convolutions and what goes into them to F16
const SPEECH_TOL: f32 = 3e-3;
const GPU_TOL: f32 = 1e-2;
// the part of the draws that the rounding of any path but the CPU-exact one may tip to the code next to llama.cpp's
const TIPPED_DRAWS: f32 = 0.02;

#[derive(serde::Deserialize)]
struct Strides {
    rows: usize,
    logits: usize,
    tower: usize,
    speech: usize,
}

/// What the backbone left before each frame and after the last, what two layers of the tower left of every row, and the
/// frames drawn, with how the backbone reads them.
#[derive(serde::Deserialize)]
struct Said {
    text: String,
    seed: u32,
    frames: usize,
    clip: bool,
    len: usize,
    states: Vec<f32>,
    logits: Vec<f32>,
    codes: Vec<u32>,
    shared: Vec<f32>,
    tower: Vec<f32>,
    rows: Vec<f32>,
    speech: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Golden {
    config: Value,
    weights: Vec<Weight>,
    /// Rows of the head and what they are multiplied by.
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

fn weights(golden: &Golden) -> anyhow::Result<HashMap<String, Tensor>> {
    let mut model = drawn(&golden.weights)?;
    let mut louder = vec![1f32; model[LOUD].dim(0)?];
    for &(row, by) in &golden.loud {
        louder[row] = by;
    }
    let louder = Tensor::from_vec(louder, ((), 1), &Device::Cpu)?;
    let louder = model[LOUD].broadcast_mul(&louder)?;
    model.insert(LOUD.to_string(), louder);
    Ok(model)
}

/// The tower as the converter stores it.
fn tower(golden: &Golden, model: &HashMap<String, Tensor>) -> Result<Vec<(String, Tensor)>> {
    let cfg = &golden.config["audio_decoder_config"];
    let of = |name: &str| cfg[name].as_u64().unwrap_or_default() as usize;
    let (dim, head) = (of("dim"), of("head_dim"));
    let (q, kv) = (of("n_head") * head, of("n_local_heads") * head);
    let first = golden.config["semantic_start_token_id"].as_u64();
    let first = first.unwrap_or_default() as usize;
    let semantic = &model["model.language_model.embed_tokens.weight"];
    let heads = (0..CODEBOOKS - 1)
        .map(|i| model[&format!("audio_decoder_mtp.heads.{i}.weight")].clone())
        .collect::<Vec<_>>();
    let mut out = vec![
        (
            "a.gen.code.out_embd.weight".to_string(),
            semantic.narrow(0, first, SEMANTIC_TOKENS)?,
        ),
        (
            "a.gen.code.embd.weight".to_string(),
            model["audio_decoder.codebook_embeddings.weight"].reshape((
                CODEBOOKS,
                SEMANTIC_TOKENS,
                dim,
            ))?,
        ),
        (
            "a.gen.code.head.weight".to_string(),
            Tensor::stack(&heads, 0)?,
        ),
    ];
    for i in 0..SHARED + CODEBOOKS - 1 {
        let (native, table) = match i.checked_sub(SHARED) {
            None => (
                format!("audio_decoder_mtp_shared.layers.{i}"),
                "semantic_embedding",
            ),
            Some(i) => (
                format!("audio_decoder_mtp.layers.{i}"),
                "codebook_embedding",
            ),
        };
        let get = |name: &str| model[&format!("{native}.{name}.weight")].clone();
        let mut put =
            |name: &str, tensor| out.push((format!("a.gen.code.blk.{i}.{name}.weight"), tensor));
        put("embd", get(table));
        put("eh_proj", get("eh_proj"));
        let block = |name: &str| get(&format!("transformer_layer.{name}"));
        let fused = block("attention.wqkv");
        for (part, start, len) in [
            ("attn_q", 0, q),
            ("attn_gate", q, q),
            ("attn_k", 2 * q, kv),
            ("attn_v", 2 * q + kv, kv),
        ] {
            put(part, fused.narrow(0, start, len)?);
        }
        put("attn_out", block("attention.wo"));
        for (part, name) in [("ffn_gate", "w1"), ("ffn_up", "w3"), ("ffn_down", "w2")] {
            put(part, block(&format!("feed_forward.{name}")));
        }
        for (part, norm) in [
            ("enorm", get("enorm")),
            ("hnorm", get("hnorm")),
            ("out_norm", get("final_layernorm")),
            ("ln1", block("attention_norm")),
            ("ln2", block("ffn_norm")),
            ("attn_q_norm", block("attention.q_norm")),
            ("attn_k_norm", block("attention.k_norm")),
        ] {
            put(part, (norm + 1.0)?);
        }
    }
    Ok(out)
}

/// Writes the pair: the text model with our own converter, the rest by hand, both held to llama.cpp's.
fn write_ggufs(dir: &Path, golden: &Golden) -> anyhow::Result<[PathBuf; 2]> {
    let model = weights(golden)?;
    let paths = [dir.join(TEXT_GGUF), dir.join(MMPROJ_GGUF)];
    let mut converter = Converter::new(drawn(&golden.codec_weights)?, tower(golden, &model)?);
    converter.codec()?;
    write_gguf(&paths[1], &golden.gguf[1], converter.out, Vec::new())?;

    let checkpoint = tempfile::tempdir()?;
    let mut text = golden.config["text_config"].clone();
    text["model_type"] = json!("qwen3_5_moe_text");
    let config = json!({
        "architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe", "text_config": text,
        "eos_token_id": golden.config["eos_token_id"], "pad_token_id": golden.config["pad_token_id"],
    });
    std::fs::write(checkpoint.path().join(CONFIG), config.to_string())?;
    std::fs::write(
        checkpoint.path().join(TOKENIZER),
        tokenizer(FIXTURES)?.to_string(),
    )?;
    let kept = model
        .into_iter()
        .filter(|(name, _)| !name.starts_with("audio_decoder"))
        .collect::<HashMap<_, _>>();
    safetensors::save(&kept, checkpoint.path().join("model.safetensors"))?;
    let options = ConvertOptions {
        outtype: Some(FloatType::F32),
        tokenizer_pre: Some("qwen35".to_string()),
    };
    let source = HfGgufSource::open(checkpoint.path(), &options)?;
    inference_quant::requantize::requantize_source(
        &source,
        &paths[0],
        &crate::nemotron_h_tiny::float_plan(),
        |_, _, _| {},
    )?;
    let archive = GgufArchive::open_file(&paths[0])?;
    assert_eq!(archive.tensors().len(), golden.gguf[0].tensors.len());
    for name in archive.tensors().keys() {
        let tensor = archive.load_qtensor(name, &Device::Cpu)?;
        golden.gguf[0].check(name, &tensor.dequantize(&Device::Cpu)?)?;
    }
    Ok(paths)
}

/// Speaks as llama.cpp did with its random numbers, then compares what each frame was drawn from.
fn say(
    model: &Drama3,
    said: &Said,
    golden: &Golden,
    clip: &Arc<SpeechReference>,
    checks: &mut Checks,
) -> anyhow::Result<()> {
    let strides = &golden.strides;
    let part = |name: &str| format!("{:.24} {name}", said.text);
    let codes = said.clip.then(|| model.heard(clip)).transpose()?;
    if let Some(codes) = &codes {
        let off = unlike(&codes.concat(), &golden.clip.codes);
        checks.off("codes of the clip", off, 0.0);
    }
    let clip = codes.map(|codes| (clip.text.as_deref().unwrap_or_default(), codes));
    let parts = model.prompt(&said.text, clip)?;
    let theirs = said.codes.chunks(CODEBOOKS).map(<[u32]>::to_vec);
    let theirs = theirs.collect::<Vec<Frame>>();

    // llama.cpp draws codes for the prompt's rows too, but for those a frame of the clip follows
    let speech = |part: &Part| matches!(part, Part::Speech(_));
    let frames = parts.iter().filter(|part| speech(part)).map(Part::len);
    let unforced = parts.iter().map(Part::len).sum::<usize>() - 1 - frames.sum::<usize>();
    let rest_of = |seed| {
        let mut rest = Mersenne::new(seed);
        for _ in 0..unforced * (CODEBOOKS - 1) {
            rest.uniform_f32();
        }
        rest
    };
    let (mut first, mut rest) = (Mersenne::new(said.seed), rest_of(said.seed));
    let sampling = Drama3Sampling::default();
    let mut draws = Draws {
        first: &mut || first.uniform(),
        rest: &mut || rest.uniform_f32(),
    };
    let ours = model.spoken(&parts, said.frames, &sampling, &mut draws)?;
    let samples = model.sound(&theirs)?;
    anyhow::ensure!(samples.len() == said.len, "{} samples", samples.len());
    let off = samples_off_by(&samples, strides.speech, &said.speech)?;
    checks.off(&part("speech"), off, checks.tol.max(SPEECH_TOL));

    // llama.cpp leaves the last layer out where the next row's codes are given
    let mut given = Vec::new();
    for part in &parts {
        given.extend(vec![speech(part); part.len()]);
    }
    let drawn = (0u32..).zip(&given[1..]).filter(|(_, given)| !**given);
    let drawn = drawn.map(|(row, _)| row).collect::<Vec<_>>();
    let [mut shared, mut tower] = [Vec::new(), Vec::new()];
    let mut look = |i: usize, left: &Tensor| {
        let mut left = left.clone();
        let into = match i {
            _ if i == SHARED - 1 => &mut shared,
            _ if i == SHARED + CODEBOOKS - 2 => {
                if left.dim(1)? > 1 {
                    left = left.index_select(&Tensor::new(drawn.as_slice(), left.device())?, 1)?;
                }
                &mut tower
            }
            _ => return Ok(()),
        };
        into.extend(values(&left).map_err(inference_tensor::Error::wrap)?);
        Ok(())
    };
    let speaker = model.speaker();
    let (mut states, mut logits) = (Vec::new(), Vec::new());
    let (mut again, mut others, mut untied) = (rest_of(said.seed), Vec::new(), 0);
    let mut talk = speaker.start_watched(&parts, &mut look)?;
    for frame in &theirs {
        states.extend(values(&talk.thought().hidden)?);
        logits.extend_from_slice(&talk.thought().logits);
        let mut codes = frame[1..].iter();
        let mut given = |logits: &[f32]| {
            let got = sampling.rest(logits, &mut || again.uniform_f32());
            let want = *codes.next().expect("a code for each layer that says one");
            others.push(got);
            // two codes as likely as each other have no order to agree on
            let [got, want_logit] = [got, want].map(|code| logits[code as usize]);
            untied += usize::from((got - want_logit).abs() > CPU_TOL * want_logit.abs());
            want
        };
        talk.tell_watched(frame[0], &mut given, &mut look)?;
        talk.follow()?;
    }
    states.extend(values(&talk.thought().hidden)?);
    logits.extend_from_slice(&talk.thought().logits);
    let rows = values(&speaker.speech(&theirs)?)?;
    let kept = theirs.iter().flat_map(|frame| frame[1..].to_vec());
    let kept = kept.collect::<Vec<_>>();
    let off = unlike(&others, &kept) / others.len() as f32;
    checks.off(&part("draws"), off, TIPPED_DRAWS);
    if cpu_exact() {
        checks.off(&part("draws that are no tie"), untied as f32, 0.0);
    }
    // a tipped draw makes every frame from its own on another
    let tipped = others.iter().zip(&kept).position(|(a, b)| a != b);
    let same = tipped.map_or(theirs.len(), |draw| draw / (CODEBOOKS - 1));
    let off = unlike(&ours[..same].concat(), &theirs[..same].concat());
    checks.off(&part("frames"), off, 0.0);
    checks.values(&part("states"), &states, strides.rows, &said.states)?;
    checks.values(&part("logits"), &logits, strides.logits, &said.logits)?;
    checks.values(&part("shared"), &shared, strides.tower, &said.shared)?;
    checks.values(&part("rows"), &rows, strides.rows, &said.rows)?;
    let tol = checks.tol;
    checks.tol = tol.max(TOWER_TOL);
    checks.values(&part("tower"), &tower, strides.tower, &said.tower)?;
    checks.tol = tol;
    Ok(())
}

fn load(
    [text, mmproj]: &[PathBuf; 2],
    device: &Device,
    cached: Option<usize>,
) -> anyhow::Result<Drama3> {
    let archive = Arc::new(GgufArchive::open_file(text)?);
    let names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let kind = NormalLoaderType::Qwen3_5Moe;
    let config = synthesize_normal_config(&kind, archive.metadata(), &names)?;
    let bindings = build_qwen35_text_bindings(&archive)?;
    let weights = GgufWeightSource::new(archive.clone(), &bindings, DType::F32)?;
    let backbone = Qwen3_5MoeTextLoader.load(
        &config,
        Arc::new(weights)
            .sharded_var_builder(device.clone())
            .with_moe_expert_cache(cached),
        NormalLoadingMetadata::single_device(device),
        AttentionImplementation::Eager,
    )?;
    let tokenizer = convert_gguf_metadata_to_hf_tokenizer(archive.metadata())?.tokenizer;
    let backbone = BackboneReader::new(backbone)?;
    let parts = drama3::gguf::read(mmproj, DType::F32, device)?;
    Drama3::new(backbone, tokenizer, parts, device)
}

fn samples(bytes: &[u8]) -> Vec<f32> {
    let (samples, _) = bytes.as_chunks();
    samples
        .iter()
        .map(|&two| f32::from(i16::from_le_bytes(two)) / 32768.0)
        .collect()
}

#[test]
fn each_part_and_the_whole_match_llama_cpp() -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    match_llama_cpp(devices())
}

#[test]
fn every_code_is_llama_cpps_on_the_cpu_exact_path() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_EXACT_ENV, "1") };
    match_llama_cpp(vec![Device::Cpu])
}

fn match_llama_cpp(devices: Vec<Device>) -> anyhow::Result<()> {
    let golden = golden()?;
    let dir = tempfile::tempdir()?;
    let pair = write_ggufs(dir.path(), &golden)?;
    let clip = heard(&golden.clip);
    let mut failures = Vec::new();
    for device in devices {
        let model = load(&pair, &device, None)?;
        let mut checks = Checks {
            device: format!("{device:?}"),
            tol: if device.is_cpu() { CPU_TOL } else { GPU_TOL },
            failures: Vec::new(),
        };
        for said in &golden.said {
            say(&model, said, &golden, &clip, &mut checks)?;
        }
        failures.extend(checks.failures);
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[tokio::test]
async fn it_is_detected_and_speaks_through_the_engine() -> anyhow::Result<()> {
    let golden = golden()?;
    let detected = SpeechLoaderType::auto_detect_from_config(&golden.config.to_string());
    assert_eq!(detected, Some(SpeechLoaderType::Drama3));
    // Fish Audio Realtime, of the same class
    let hears = json!({"model_type": "fish_omni", "audio_encoder_config": {}, "audio_decoder_config": null});
    let detected = SpeechLoaderType::auto_detect_from_config(&hears.to_string());
    assert_eq!(detected, None);

    let dir = tempfile::tempdir()?;
    let pair = write_ggufs(dir.path(), &golden)?;
    let model = SpeechModelBuilder::new(dir.path().to_string_lossy(), SpeechLoaderType::Drama3)
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let request = || SpeechGenerationRequest {
        seed: Some(1),
        ..SpeechGenerationRequest::new("The tide.", AudioResponseFormat::Pcm)
    };
    let plain = model.generate_speech(request()).await?;
    assert_eq!(plain.bytes, model.generate_speech(request()).await?.bytes);
    // the engine's loading gives the model the other test holds to llama.cpp
    let sampling = Drama3Sampling::default();
    let alone = load(&pair, &Device::Cpu, None)?.generate(
        "The tide.",
        &Default::default(),
        &sampling,
        1,
    )?;
    let engine = samples(&plain.bytes);
    assert_eq!(engine.len(), alone.pcm.len());
    let apart = engine.iter().zip(alone.pcm.iter());
    let apart = apart.map(|(a, b)| (a - b.clamp(-1.0, 1.0)).abs());
    assert!(apart.fold(0f32, f32::max) < 1e-3);
    keeps_its_word(&model, request()).await?;

    let clip = heard(&golden.clip);
    let cloned = SpeechGenerationRequest {
        reference_audio: Some(encoded(&clip)),
        ..request()
    };
    let told = SpeechGenerationRequest {
        reference_text: Some(golden.clip.text.clone()),
        ..cloned.clone()
    };
    let cloned = model.generate_speech(cloned).await?;
    let told = model.generate_speech(told).await?;
    assert_ne!(plain.bytes, cloned.bytes);
    assert_ne!(cloned.bytes, told.bytes);
    let refused = SpeechGenerationRequest {
        language: Some("en".into()),
        ..request()
    };
    let refused = model.generate_speech(refused).await;
    let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
    assert!(refused.contains("`language`"), "{refused}");
    Ok(())
}

// the experts out of the model's cache run on the CPU
#[cfg(feature = "cuda")]
#[tokio::test]
async fn it_speaks_with_its_experts_in_host_memory() -> anyhow::Result<()> {
    const FRAMES: usize = 12;
    const OFFLOADED_TOL: f32 = 5e-2;
    let Ok(device) = Device::new_cuda(0) else {
        return Ok(());
    };
    let golden = golden()?;
    let (whole, dir) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let [text, mmproj] = write_ggufs(whole.path(), &golden)?;
    let mut plan = crate::nemotron_h_tiny::float_plan();
    plan.rules = vec![(regex::Regex::new("_exps")?, inference_quant::GgufType::Q8_0)];
    let quantized = dir.path().join(TEXT_GGUF);
    inference_quant::requantize::requantize_gguf(&text, &quantized, &plan, |_, _, _| {})?;
    let pair = [quantized, dir.path().join(MMPROJ_GGUF)];
    std::fs::copy(&mmproj, &pair[1])?;
    let said = &golden.said[0];
    let theirs = said.codes.chunks(CODEBOOKS).map(<[u32]>::to_vec);
    let theirs = theirs.collect::<Vec<_>>();
    let (mut spoken, mut thought) = (Vec::new(), Vec::new());
    for cached in [None, Some(1)] {
        let model = load(&pair, &device, cached)?;
        let mut talk = model.speaker().start(&model.prompt(&said.text, None)?)?;
        let mut logits = Vec::new();
        for frame in &theirs {
            logits.extend_from_slice(&talk.thought().logits);
            let mut codes = frame[1..].iter();
            talk.tell(frame[0], &mut |_| *codes.next().expect("a code"))?;
            talk.follow()?;
        }
        thought.push(logits);

        let mut builder =
            SpeechModelBuilder::new(dir.path().to_string_lossy(), SpeechLoaderType::Drama3)
                .with_dtype(ModelDType::F32)
                .with_device("cuda:0")
                .with_generation(inference::SpeechGenerationSpec {
                    max_tokens: Some(FRAMES),
                    ..Default::default()
                });
        if let Some(experts) = cached {
            builder = builder.with_moe_expert_cache(experts);
        }
        let request = SpeechGenerationRequest {
            seed: Some(1),
            ..SpeechGenerationRequest::new("The tide.", AudioResponseFormat::Pcm)
        };
        let model = builder.build().await?;
        spoken.push(model.generate_speech(request).await?.bytes);
    }
    // the CPU's kernels round otherwise
    assert_ne!(spoken[0], spoken[1]);
    let off = samples_off_by(&thought[1], 1, &thought[0])?;
    assert!(off > 0.0 && off < OFFLOADED_TOL, "{off}");
    Ok(())
}
