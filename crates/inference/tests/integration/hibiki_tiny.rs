//! Hibiki through the engine, from a tiny pair of GGUFs with random weights laid out as llama.cpp's converter does.

use std::path::Path;

use inference::{
    ModelDType, TimestampGranularity, TranscriptionModelBuilder, TranscriptionOutput,
    TranscriptionRequest, TranscriptionResponseFormat, TranscriptionTask,
    VerboseTranscriptionResponse,
};
use inference_models_speech::{gguf_layout, hibiki, mimi};
use inference_tensor::quantized::gguf_file::Value;
use inference_tensor::{DType, Device, Tensor};
use rand::{Rng, SeedableRng, rngs::StdRng};

#[path = "../support/llama_cpp_speech.rs"]
#[allow(clippy::duplicate_mod)]
mod llama_cpp;
use llama_cpp::{CONTROL, NORMAL, Tensors, number, text, write};

const WIDTH: usize = 16;
const FFN: usize = 24;
const WRITER: usize = 8;
const WRITER_FFN: usize = 12;
const CODEBOOKS: usize = 3;
// the last two codes of a frame share their matrices
const MATRICES: usize = 2;
const CODES: usize = 2048;
const BOOK: usize = 4;
const FILTERS: usize = 2;
const RATIOS: [usize; 4] = [8, 6, 5, 4];
const RATE: u32 = 24_000;
// near enough to zero that every token is about as likely, the end among them
const FLAT: f32 = 0.01;

const PIECES: [(&str, i32); 10] = [
    ("<unk>", CONTROL),
    ("<s>", CONTROL),
    ("</s>", CONTROL),
    ("<pad>", CONTROL),
    ("\u{2581}one", NORMAL),
    ("\u{2581}two", NORMAL),
    ("s", NORMAL),
    ("\u{2581}", NORMAL),
    ("\u{2581}three.", NORMAL),
    ("<|text_start|>", CONTROL),
];

struct Weights {
    rng: StdRng,
    tensors: Tensors,
}

impl Weights {
    fn put(&mut self, name: &str, shape: &[usize], size: f32) {
        let len = shape.iter().product::<usize>();
        let values = (0..len).map(|_| self.rng.random_range(-size..size));
        let values = values.collect::<Vec<_>>();
        let tensor = Tensor::from_vec(values, shape.to_vec(), &Device::Cpu).unwrap();
        self.tensors.insert(name.to_string(), tensor);
    }

    fn ones(&mut self, name: &str, len: usize) {
        let ones = Tensor::ones(len, DType::F32, &Device::Cpu).unwrap();
        self.tensors.insert(name.to_string(), ones);
    }

    fn conv(&mut self, name: &str, shape: [usize; 3], out: usize) {
        self.put(&format!("{name}.weight"), &shape, 0.5);
        self.put(&format!("{name}.bias"), &[out], 0.1);
    }

    fn codec_layer(&mut self, prefix: &str) {
        for norm in ["ln1", "ln2"] {
            self.ones(&format!("{prefix}.{norm}.weight"), WIDTH);
            self.put(&format!("{prefix}.{norm}.bias"), &[WIDTH], 0.1);
        }
        for scale in ["ls1", "ls2"] {
            self.put(&format!("{prefix}.{scale}.weight"), &[WIDTH], 0.5);
        }
        for matrix in ["attn_q", "attn_k", "attn_v", "attn_out"] {
            self.put(&format!("{prefix}.{matrix}.weight"), &[WIDTH, WIDTH], 0.3);
        }
        self.put(&format!("{prefix}.ffn_up.weight"), &[FFN, WIDTH], 0.3);
        self.put(&format!("{prefix}.ffn_down.weight"), &[WIDTH, FFN], 0.3);
    }

    fn resnet(&mut self, prefix: &str, dim: usize) {
        self.conv(&format!("{prefix}.res_conv1"), [dim / 2, dim, 3], dim / 2);
        self.conv(&format!("{prefix}.res_conv2"), [dim, dim / 2, 1], dim);
    }
}

fn weights() -> Weights {
    Weights {
        rng: StdRng::seed_from_u64(7),
        tensors: Tensors::new(),
    }
}

fn backbone() -> Tensors {
    let mut w = weights();
    w.put("token_embd.weight", &[PIECES.len(), WIDTH], 0.5);
    w.put("output.weight", &[PIECES.len() - 1, WIDTH], FLAT);
    w.ones("output_norm.weight", WIDTH);
    for norm in ["attn_norm", "ffn_norm"] {
        w.ones(&format!("blk.0.{norm}.weight"), WIDTH);
    }
    for matrix in ["attn_q", "attn_k", "attn_v", "attn_output"] {
        w.put(&format!("blk.0.{matrix}.weight"), &[WIDTH, WIDTH], 0.3);
    }
    w.put("blk.0.ffn_gate.weight", &[FFN, WIDTH], 0.3);
    w.put("blk.0.ffn_up.weight", &[FFN, WIDTH], 0.3);
    w.put("blk.0.ffn_down.weight", &[WIDTH, FFN], 0.3);
    w.tensors
}

fn mmproj() -> Tensors {
    let mut w = weights();
    for (half, books) in [("first", None), ("rest", Some(CODEBOOKS - 1))] {
        let shape = [books.unwrap_or(1), CODES, BOOK];
        let shape = &shape[usize::from(books.is_none())..];
        w.put(
            &format!("a.codec.vq.{half}.in_proj.weight"),
            &[BOOK, WIDTH],
            0.5,
        );
        w.put(&format!("a.codec.vq.{half}.codebook.weight"), shape, 1.0);
        w.put(
            &format!("a.gen.wav.quant.{half}.out_proj.weight"),
            &[WIDTH, BOOK],
            0.5,
        );
        w.put(
            &format!("a.gen.wav.quant.{half}.codebook.weight"),
            shape,
            1.0,
        );
    }
    let entries = CODES + 1;
    for table in ["mm.a.code_embd", "a.gen.code.out_embd"] {
        w.put(
            &format!("{table}.weight"),
            &[CODEBOOKS, entries, WIDTH],
            0.5,
        );
    }
    w.put("a.gen.code.proj_in.weight", &[MATRICES, WRITER, WIDTH], 0.3);
    w.put("a.gen.code.tok_embd.weight", &[PIECES.len(), WRITER], 0.5);
    w.put(
        "a.gen.code.embd.weight",
        &[CODEBOOKS - 1, entries, WRITER],
        0.5,
    );
    w.put("a.gen.code.head.weight", &[CODEBOOKS, CODES, WRITER], 0.3);
    let writer = "a.gen.code.blk.0";
    for matrix in ["attn_q", "attn_k", "attn_v", "attn_out"] {
        let name = format!("{writer}.{matrix}.weight");
        w.put(&name, &[MATRICES, WRITER, WRITER], 0.3);
    }
    w.put(
        &format!("{writer}.ffn_gate.weight"),
        &[MATRICES, WRITER_FFN, WRITER],
        0.3,
    );
    w.put(
        &format!("{writer}.ffn_up.weight"),
        &[MATRICES, WRITER_FFN, WRITER],
        0.3,
    );
    w.put(
        &format!("{writer}.ffn_down.weight"),
        &[MATRICES, WRITER, WRITER_FFN],
        0.3,
    );
    w.ones(&format!("{writer}.ln1.weight"), WRITER);
    w.ones(&format!("{writer}.ln2.weight"), WRITER);

    let widest = FILTERS << RATIOS.len();
    w.conv("a.seanet.conv_in", [FILTERS, 1, 7], FILTERS);
    w.conv("a.seanet.conv_out", [WIDTH, widest, 3], WIDTH);
    w.conv("a.gen.wav.seanet.conv_in", [widest, WIDTH, 7], widest);
    w.conv("a.gen.wav.seanet.conv_out", [1, FILTERS, 3], 1);
    for (i, &ratio) in RATIOS.iter().enumerate() {
        let up = widest >> i;
        let stage = format!("a.gen.wav.seanet.blk.{i}");
        w.conv(
            &format!("{stage}.scale_conv"),
            [up, up / 2, 2 * ratio],
            up / 2,
        );
        w.resnet(&stage, up / 2);
        let stage = format!("a.seanet.blk.{}", RATIOS.len() - 1 - i);
        w.conv(&format!("{stage}.scale_conv"), [up, up / 2, 2 * ratio], up);
        w.resnet(&stage, up / 2);
    }
    w.put("a.downsample.conv.weight", &[WIDTH, WIDTH, 4], 0.3);
    w.put("a.gen.wav.upsample.weight", &[WIDTH, 1, 4], 0.5);
    w.codec_layer("a.blk.0");
    w.codec_layer("a.gen.wav.tfm.blk.0");
    w.tensors
}

fn checkpoint() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let pieces = PIECES.map(|(piece, _)| Value::String(piece.to_string()));
    let types = PIECES.map(|(_, kind)| Value::I32(kind));
    let float = |key: &str, value: f32| (key.to_string(), Value::F32(value));
    let metadata = vec![
        text("general.architecture", "moshi"),
        text("general.type", "model"),
        number("moshi.embedding_length", WIDTH),
        number("moshi.feed_forward_length", FFN),
        number("moshi.block_count", 1),
        number("moshi.attention.head_count", 2),
        number("moshi.attention.sliding_window", 1500),
        float("moshi.rope.freq_base", 100_000.0),
        float("moshi.attention.layer_norm_rms_epsilon", 1e-8),
        float("general.sampling.temp", 0.8),
        ("general.sampling.top_k".to_string(), Value::I32(9)),
        text("tokenizer.ggml.model", "llama"),
        (
            "tokenizer.ggml.tokens".to_string(),
            Value::Array(pieces.to_vec()),
        ),
        (
            "tokenizer.ggml.token_type".to_string(),
            Value::Array(types.to_vec()),
        ),
        number("tokenizer.ggml.eos_token_id", 2),
    ];
    write(&dir.path().join("tiny.gguf"), &metadata, &backbone())?;
    let metadata = vec![
        text("general.architecture", "clip"),
        text("general.type", "mmproj"),
        text("clip.gen.audio.projector_type", "moshi_gen"),
        number("clip.gen.audio.attention.head_count", 2),
        number("clip.gen.audio.block_count", 1),
        float("clip.gen.audio.attention.layer_norm_epsilon", 1e-8),
    ];
    write(&dir.path().join("mmproj-tiny.gguf"), &metadata, &mmproj())?;
    Ok(dir)
}

fn tone(seconds: f32) -> Vec<f32> {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let len = (seconds * RATE as f32) as usize;
    let sample = |i: usize| {
        let t = i as f32 / RATE as f32;
        0.4 * (t * 1400.0).sin() * (t * 9.0).cos()
    };
    (0..len).map(sample).collect()
}

fn wav(samples: &[f32]) -> anyhow::Result<Vec<u8>> {
    let mut wav = Vec::new();
    inference_models_speech::utils::write_pcm_as_wav(&mut wav, samples, RATE, 1)?;
    Ok(wav)
}

fn translation(format: TranscriptionResponseFormat) -> TranscriptionRequest {
    TranscriptionRequest {
        task: TranscriptionTask::Translate,
        timestamp_granularities: vec![TimestampGranularity::Word],
        ..TranscriptionRequest::new(format)
    }
}

fn builder(model: &Path) -> TranscriptionModelBuilder {
    TranscriptionModelBuilder::new(model.to_string_lossy()).with_dtype(ModelDType::F32)
}

#[tokio::test]
async fn a_clip_is_translated_and_spoken() -> anyhow::Result<()> {
    let dir = checkpoint()?;
    // the folder and the file that names the pair are the same model
    let by_file = builder(&dir.path().join("tiny.gguf")).with_force_cpu();
    let by_file = by_file.build().await?;
    let model = builder(dir.path()).with_force_cpu().build().await?;
    let clip = wav(&tone(1.03))?;

    let verbose = translation(TranscriptionResponseFormat::VerboseJson);
    let answer = model.transcription(verbose.clone(), &clip).await?;
    assert_eq!(by_file.transcription(verbose, &clip).await?, answer);
    let answer: VerboseTranscriptionResponse = serde_json::from_str(&answer.body)?;
    let words = answer.words.unwrap();
    let joined = words.iter().map(|w| w.word.as_str()).collect::<Vec<_>>();
    assert!(!joined.is_empty());
    assert_eq!(joined.join(" "), answer.text);
    assert!(!answer.text.contains(['<', '\u{2581}']), "{}", answer.text);
    assert!(words.windows(2).all(|pair| pair[0].start < pair[1].start));

    let spoken = translation(TranscriptionResponseFormat::Wav);
    let spoken: TranscriptionOutput = model.transcription(spoken, &clip).await?;
    assert_eq!(spoken.body, answer.text);
    let audio = inference_audio::AudioInput::from_bytes(&spoken.into_bytes())?;
    assert_eq!(audio.sample_rate, RATE);
    // whole frames, past the clip's end and the last word
    let frames = audio.samples.len() / mimi::FRAME;
    assert_eq!(audio.samples.len() % mimi::FRAME, 0);
    assert!(frames >= 13, "{frames} frames");
    #[allow(clippy::cast_precision_loss)]
    let seconds = (frames * mimi::FRAME) as f64 / f64::from(RATE);
    assert!(words.last().unwrap().end <= seconds);
    Ok(())
}

#[tokio::test]
async fn it_only_translates_and_only_a_translation_is_spoken() -> anyhow::Result<()> {
    let dir = checkpoint()?;
    let model = builder(dir.path()).with_force_cpu().build().await?;
    let clip = wav(&tone(0.5))?;
    let transcribe = |format| TranscriptionRequest {
        task: TranscriptionTask::Transcribe,
        ..translation(format)
    };
    let refused = model.transcription(transcribe(TranscriptionResponseFormat::Json), &clip);
    let refused = refused.await.unwrap_err().message;
    assert!(refused.contains("does not transcribe"), "{refused}");
    let refused = model.transcription(transcribe(TranscriptionResponseFormat::Wav), &clip);
    let refused = refused.await.unwrap_err().message;
    assert!(refused.contains("spoken translation"), "{refused}");
    Ok(())
}

#[test]
fn a_stream_is_heard_the_same_in_pieces_of_any_size() -> anyhow::Result<()> {
    let dir = checkpoint()?;
    let found = gguf_layout::find(dir.path())?.expect("Hibiki's files");
    let parts = hibiki::llama_cpp::parts(&found, DType::F32, &Device::Cpu)?;
    let encoder = mimi::Encoder::new(CODEBOOKS, &parts.codec)?;
    let clip = tone(12.0 * mimi::FRAME as f32 / RATE as f32);
    let heard = |frames: usize| -> anyhow::Result<Vec<Vec<u32>>> {
        let mut stream = mimi::EncoderStream::default();
        let mut codes = Vec::new();
        for samples in clip.chunks(frames * mimi::FRAME) {
            codes.extend(encoder.push(&mut stream, samples)?);
        }
        Ok(codes)
    };
    let whole = heard(12)?;
    assert_eq!(whole.len(), 12);
    assert!(whole.windows(2).any(|pair| pair[0] != pair[1]));
    assert_eq!(heard(1)?, whole);
    assert_eq!(heard(5)?, whole);
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn it_translates_on_cuda_as_on_the_cpu() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("skipping: no CUDA device");
        return Ok(());
    }
    let dir = checkpoint()?;
    let clip = wav(&tone(1.03))?;
    let mut answers = Vec::new();
    for on_cpu in [true, false] {
        let builder = builder(dir.path());
        let builder = if on_cpu {
            builder.with_force_cpu()
        } else {
            builder
        };
        let request = translation(TranscriptionResponseFormat::Text);
        answers.push(
            builder
                .build()
                .await?
                .transcription(request, &clip)
                .await?
                .body,
        );
    }
    assert!(!answers[0].is_empty());
    assert_eq!(answers[0], answers[1]);
    Ok(())
}
