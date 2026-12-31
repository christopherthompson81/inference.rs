//! The tiny LFM3-Omni and LFM3-Audio of `small_vlm_tiny` with a codec of drawn weights, reading aloud and answering chats
//! in text and audio as LiquidAI's `generate` does (scripts/lfm3_speech_tiny_reference.py regenerates the fixture).

use std::collections::BTreeMap;
use std::path::Path;

use inference::{
    AudioResponseFormat, ModelDType, SpeechGenerationRequest, SpeechGenerationSpec,
    SpeechLoaderType, SpeechModelBuilder,
};
use inference_gguf::mmproj_writer::write_mmproj;
use inference_models_speech::{Lfm2AudioSampling, SpeechOptions};
use inference_models_ssm::{
    lfm2_audio::speech::{Frames, Lfm2AudioSpeaker},
    lfm3_audio::maskgit::spelling_order,
};
use inference_nn::loaders::LIQUID_CODEC_FILES;
use inference_tensor::{DType, Device, Tensor, quantized::gguf_file, safetensors};
use rand::SeedableRng;
use rand_isaac::Isaac64Rng;

use crate::{
    lfm2_audio_reply_tiny::{Reply, Row, assert_a_uqff_speaks, assert_replies, with_rows},
    lfm2_audio_tiny::{CPU_SPEECH_TOL, CUDA_SPEECH_TOL, LongRun, PCM_PEAK, SPEECH_VISIBLE},
    lfm2_bidirectional_tiny::devices,
    small_vlm_tiny::copied,
    speech_drawn::{Weight, drawn, samples_off_by},
    speech_report::keeps_its_word,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const OMNI_SPEECH: [&str; 2] = ["model.codebook_embedding.", "model.depth_decoder."];
const AUDIO_SPEECH: [&str; 4] = [
    "codebook_embedding.",
    "depth_",
    "depthformer.",
    "mask_embedding",
];

#[derive(serde::Deserialize)]
struct Spoken {
    voice: String,
    language: String,
    text: String,
    seed: u64,
    prompt_tokens: usize,
    /// of tokens and frames, one more than the limit asked for
    steps: usize,
    frames: Frames,
    stride: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Golden {
    codec: serde_json::Value,
    codec_weights: Vec<Weight>,
    rows: Vec<Row>,
    /// the order each frame's codebooks were spelled in, which the engine must draw from the seed
    orders: Vec<Vec<usize>>,
    penalty: f32,
    window: usize,
    replies: Vec<Reply>,
    speech: Spoken,
    /// a prompt whose turn `<|text_end|>` ends before it speaks
    silent: Vec<u32>,
    long: LongRun,
    wrong: BTreeMap<String, f32>,
}

fn golden(name: &str) -> anyhow::Result<Golden> {
    let path = Path::new(FIXTURES).join(format!("lfm3_speech_tiny/{name}.json"));
    let golden: Golden = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    for (mistake, by) in &golden.wrong {
        anyhow::ensure!(*by > SPEECH_VISIBLE, "the fixture hides {mistake}: {by}");
    }
    Ok(golden)
}

fn checkpoint(name: &str, golden: &Golden) -> anyhow::Result<tempfile::TempDir> {
    let fixture = Path::new(FIXTURES).join(format!("small_vlm_tiny/lfm3_{name}"));
    let dir = copied(&fixture, false)?;
    let config = dir.path().join("config.json");
    let mut json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&config)?)?;
    json["audio_sampling"] = serde_json::json!({
        "audio_repetition_penalty": golden.penalty,
        "audio_repetition_window": golden.window,
    });
    std::fs::write(&config, json.to_string())?;
    with_rows(&dir.path().join("model.safetensors"), &golden.rows)?;
    let [config, weights] = LIQUID_CODEC_FILES.map(|file| dir.path().join(file));
    std::fs::create_dir(config.parent().expect("a folder"))?;
    std::fs::write(&config, golden.codec.to_string())?;
    safetensors::save(&drawn(&golden.codec_weights)?, &weights)?;
    Ok(dir)
}

#[test]
fn a_seed_spells_the_codebooks_in_the_fixtures_order() -> anyhow::Result<()> {
    for name in ["omni", "audio"] {
        let golden = golden(name)?;
        let mut rng = Isaac64Rng::seed_from_u64(golden.speech.seed);
        let codebooks = golden.speech.frames[0].len();
        let orders = golden
            .orders
            .iter()
            .map(|_| spelling_order(codebooks, &mut rng));
        let orders = orders.collect::<Vec<_>>();
        // what `--orders` takes, where the engine's draws have changed
        assert_eq!(golden.orders, orders, "{}", serde_json::to_string(&orders)?);
    }
    Ok(())
}

async fn assert_reads_aloud(name: &str) -> anyhow::Result<()> {
    let golden = golden(name)?;
    let checkpoint = checkpoint(name, &golden)?;
    let speech = &golden.speech;
    let options = SpeechOptions {
        voice: Some(speech.voice.clone()),
        language: Some(speech.language.clone()),
        ..SpeechOptions::default()
    };
    for device in devices() {
        let tol = match device.is_cpu() {
            true => CPU_SPEECH_TOL,
            false => CUDA_SPEECH_TOL,
        };
        let speaker = Lfm2AudioSpeaker::load(checkpoint.path(), DType::F32, &device)?;
        let prompt = speaker.prompt_ids(&speech.text, &options)?;
        assert_eq!(prompt.len(), speech.prompt_tokens);
        let sampling = Lfm2AudioSampling {
            temperature: 0.0,
            max_frames: speech.steps - 1,
            ..speaker.sampling()
        };
        let frames = speaker.frames(&prompt, &sampling, speech.seed)?;
        assert_eq!(frames[..speech.frames.len()], speech.frames, "{device:?}");
        let past_the_end = speaker.frames(&golden.silent, &sampling, speech.seed)?;
        assert!(past_the_end.is_empty(), "{device:?}: {past_the_end:?}");
        for (frames, stride, expected) in [
            (&speech.frames, speech.stride, &speech.samples),
            (
                &golden.long.frames,
                golden.long.stride,
                &golden.long.samples,
            ),
        ] {
            let off = samples_off_by(&speaker.samples(frames)?, stride, expected)?;
            eprintln!("{name} {device:?}: {} frames off by {off}", frames.len());
            assert!(off < tol, "{} frames off by {off}", frames.len());
        }
    }

    let model = SpeechModelBuilder::new(
        checkpoint.path().to_string_lossy(),
        SpeechLoaderType::Lfm2Audio,
    )
    .with_dtype(ModelDType::F32)
    .with_force_cpu()
    .with_generation(SpeechGenerationSpec {
        temperature: Some(0.0),
        max_tokens: Some(speech.steps - 1),
        ..SpeechGenerationSpec::default()
    })
    .build()
    .await?;
    let request = |voice: &str| SpeechGenerationRequest {
        voice: Some(voice.to_string()),
        language: Some(speech.language.clone()),
        seed: Some(speech.seed),
        ..SpeechGenerationRequest::new(&speech.text, AudioResponseFormat::Pcm)
    };
    let said = model.generate_speech(request(&speech.voice)).await?;
    let said = said.bytes.as_chunks::<2>().0.iter();
    let said = said.map(|sample| f32::from(i16::from_le_bytes(*sample)) / PCM_PEAK);
    let largest = speech.samples.iter().fold(0f32, |max, x| max.max(x.abs()));
    let off = samples_off_by(&said.collect::<Vec<_>>(), speech.stride, &speech.samples)?;
    // 16 bits round a sample by up to one part in 32768
    assert!(
        off < CPU_SPEECH_TOL + 2.0 / PCM_PEAK / largest,
        "off by {off}"
    );
    keeps_its_word(&model, request(&speech.voice)).await?;
    let refused = model.generate_speech(request("nobody")).await;
    let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
    assert!(refused.contains("female, male"), "{refused}");
    Ok(())
}

#[tokio::test]
async fn omni_reads_aloud_as_the_published_code() -> anyhow::Result<()> {
    assert_reads_aloud("omni").await
}

#[tokio::test]
async fn audio_reads_aloud_as_the_published_code() -> anyhow::Result<()> {
    assert_reads_aloud("audio").await
}

#[tokio::test]
async fn omni_replies_are_what_the_published_code_says() -> anyhow::Result<()> {
    let golden = golden("omni")?;
    let mut devs = vec![inference_tensor::Device::Cpu];
    if cfg!(feature = "vulkan") {
        devs.extend(inference_tensor::Device::new_vulkan(0).ok());
    }
    assert_replies(
        checkpoint("omni", &golden)?.path(),
        &golden.replies,
        None,
        &devs,
    )
    .await
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn omni_replies_are_what_the_published_code_says_on_cuda() -> anyhow::Result<()> {
    let Ok(cuda) = inference_tensor::Device::new_cuda(0) else {
        return Ok(());
    };
    let golden = golden("omni")?;
    assert_replies(
        checkpoint("omni", &golden)?.path(),
        &golden.replies,
        None,
        &[cuda],
    )
    .await
}

#[tokio::test]
async fn audio_replies_are_what_the_published_code_says() -> anyhow::Result<()> {
    let golden = golden("audio")?;
    let mut devs = vec![inference_tensor::Device::Cpu];
    if cfg!(feature = "vulkan") {
        devs.extend(inference_tensor::Device::new_vulkan(0).ok());
    }
    assert_replies(
        checkpoint("audio", &golden)?.path(),
        &golden.replies,
        None,
        &devs,
    )
    .await
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn audio_replies_are_what_the_published_code_says_on_cuda() -> anyhow::Result<()> {
    let Ok(cuda) = inference_tensor::Device::new_cuda(0) else {
        return Ok(());
    };
    let golden = golden("audio")?;
    assert_replies(
        checkpoint("audio", &golden)?.path(),
        &golden.replies,
        None,
        &[cuda],
    )
    .await
}

#[tokio::test]
async fn a_uqff_keeps_what_speaks() -> anyhow::Result<()> {
    for (name, tensors) in [("omni", &OMNI_SPEECH[..]), ("audio", &AUDIO_SPEECH)] {
        let golden = golden(name)?;
        let checkpoint = checkpoint(name, &golden)?;
        let (reply, codec) = (&golden.replies[0], &LIQUID_CODEC_FILES);
        assert_a_uqff_speaks(checkpoint.path(), reply, codec, tensors).await?;
    }
    Ok(())
}

/// The writer takes the published codec's sizes alone, so the config claims them over the tiny weights.
#[test]
fn a_projector_takes_a_repeated_head_only_where_it_is_tied() -> anyhow::Result<()> {
    let mut golden = golden("audio")?;
    for (size, published) in [
        ("fsq_levels", serde_json::json!([8, 7, 6, 6])),
        ("quantizer_dim", serde_json::json!(256)),
        ("encoder_dim", serde_json::json!(512)),
    ] {
        golden.codec[size] = published;
    }
    // they would untie the tables they are written to
    golden.rows.clear();
    let checkpoint = checkpoint("audio", &golden)?;
    let projector = checkpoint.path().join("mmproj.gguf");
    write_mmproj(checkpoint.path(), &projector, Some("f32"))?;

    let mut file = std::fs::File::open(&projector)?;
    let written = gguf_file::Content::read(&mut file)?;
    let weights = checkpoint.path().join("model.safetensors");
    let mut tensors = safetensors::load(&weights, &Device::Cpu)?;
    let tables = (0..golden.speech.frames[0].len())
        .map(|codebook| tensors[&format!("depth_embeddings.{codebook}.embedding.weight")].clone())
        .collect::<Vec<_>>();
    let values = |t: &Tensor| t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
    let stacked = written
        .tensor(&mut file, "a.gen.code.embd.weight", &Device::Cpu)?
        .dequantize(&Device::Cpu)?;
    assert_eq!(values(&stacked)?, values(&Tensor::stack(&tables, 0)?)?);

    let head = "depth_embeddings.3.to_logits.weight";
    let moved = (&tensors[head] + 1.0)?;
    tensors.insert(head.to_string(), moved);
    safetensors::save(&tensors, &weights)?;
    let refused = write_mmproj(checkpoint.path(), &projector, Some("f32"));
    let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
    assert!(refused.contains(head), "{refused}");
    Ok(())
}
