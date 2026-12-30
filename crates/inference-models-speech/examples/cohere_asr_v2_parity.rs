//! Checks Cohere Transcribe 2 against transformers' answers: every clip of a `samples.json` as the release ships it
//! (`tests/samples.json`) in both transcript modes, its transcript letter for letter and its word times.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::Parser;
use inference_models_speech::cohere_asr_v2::{CohereAsrV2, files_in};
use inference_models_speech::gguf_layout;
use inference_models_speech::{TimedText, TranscriptionOptions};
use inference_tensor::{DType, Device};
use serde_json::Value;

const MODES: [&str; 2] = ["verbatim", "clean"];

#[derive(Parser)]
struct Args {
    /// A checkpoint directory, or a GGUF (its projector beside it).
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    samples: PathBuf,
    #[arg(long)]
    cpu: bool,
    #[arg(long)]
    vulkan: bool,
    /// f32, bf16 or f16.
    #[arg(long, default_value = "f32")]
    dtype: String,
    /// Leave the language to the model.
    #[arg(long)]
    auto_language: bool,
    /// The most a word may start or end from the reference's, in seconds.
    #[arg(long, default_value_t = 0.01)]
    max_shift: f64,
    /// The most transcripts that may differ.
    #[arg(long, default_value_t = 0)]
    max_differing: usize,
}

fn read_clip(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.channels != 1 {
        bail!("{} is not mono", path.display());
    }
    let pcm = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| Ok(f32::from(s?) / 32768.))
            .collect::<Result<_>>()?,
    };
    Ok((pcm, spec.sample_rate))
}

/// The largest distance between our words' boundaries and the reference's, which leaves punctuation out.
fn shift(ours: &[TimedText], reference: &[Value]) -> Option<f64> {
    if ours.len() != reference.len() {
        return None;
    }
    ours.iter()
        .zip(reference)
        .try_fold(0f64, |most, (word, reference)| {
            let text = reference[0].as_str()?;
            if !word.text.contains(text.trim()) {
                return None;
            }
            let start = (word.start - reference[1].as_f64()?).abs();
            let end = (word.end - reference[2].as_f64()?).abs();
            Some(most.max(start).max(end))
        })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let device = match (args.cpu, args.vulkan) {
        (true, _) => Device::Cpu,
        (_, true) => Device::new_vulkan(0)?,
        _ => Device::cuda_if_available(0)?,
    };
    let dtype = match args.dtype.as_str() {
        "bf16" => DType::BF16,
        "f16" => DType::F16,
        _ => DType::F32,
    };
    let model = if args.model.is_dir() {
        CohereAsrV2::load(&files_in(&args.model), &device, dtype)?
    } else {
        let found = gguf_layout::find(&args.model)?.context("not a GGUF of the model")?;
        CohereAsrV2::load_gguf(&found, &device, dtype)?
    };
    let samples: Value = serde_json::from_str(&std::fs::read_to_string(&args.samples)?)?;
    let dir = args.samples.parent().unwrap_or(Path::new("."));
    let (mut runs, mut differing, mut words, mut moved, mut worst) = (0, 0, 0, 0, 0f64);
    let (mut audio, mut spent) = (0f64, 0f64);
    let mut unmatched = 0;
    for sample in samples["samples"].as_array().into_iter().flatten() {
        let (pcm, rate) = read_clip(&dir.join(sample["audio"].as_str().unwrap_or_default()))?;
        for mode in MODES {
            let reference = &sample["outputs"][mode];
            let Some(text) = reference["transcript"].as_str() else {
                continue;
            };
            let options = TranscriptionOptions {
                language: (!args.auto_language)
                    .then(|| sample["language"].as_str().map(str::to_string))
                    .flatten(),
                transcript_mode: Some(mode.to_string()),
                ..Default::default()
            };
            let started = Instant::now();
            let ours = model.transcribe(&pcm, rate, &options)?;
            spent += started.elapsed().as_secs_f64();
            audio += ours.duration;
            runs += 1;
            if ours.text != text {
                differing += 1;
                println!(
                    "{} {mode}\n  ours {}\n  ref  {text}",
                    sample["sample_id"], ours.text
                );
                continue;
            }
            if !model.times_words() {
                continue;
            }
            let reference = reference["words"].as_array().map_or(&[][..], Vec::as_slice);
            words += reference.len();
            match shift(&ours.words, reference) {
                Some(shift) => {
                    moved += usize::from(shift > 0.005);
                    worst = worst.max(shift);
                }
                None => {
                    unmatched += 1;
                    let list = |w: &[TimedText]| {
                        w.iter()
                            .map(|w| w.text.clone())
                            .collect::<Vec<_>>()
                            .join("|")
                    };
                    println!(
                        "{} {mode}: other words\n  ours {}\n  ref  {}",
                        sample["sample_id"],
                        list(&ours.words),
                        reference
                            .iter()
                            .filter_map(|w| w[0].as_str())
                            .collect::<Vec<_>>()
                            .join("|")
                    );
                }
            }
        }
    }
    for sample in samples["samples"].as_array().into_iter().flatten() {
        let (Some(text), true) = (sample["aligned"]["text"].as_str(), model.times_words()) else {
            continue;
        };
        let (pcm, rate) = read_clip(&dir.join(sample["audio"].as_str().unwrap_or_default()))?;
        let ours = model.align(&pcm, rate, text, sample["language"].as_str())?;
        let reference = sample["aligned"]["words"].as_array();
        let reference = reference.map_or(&[][..], Vec::as_slice);
        let moved = shift(&ours.unwrap_or_default(), reference);
        println!(
            "{}: {} words aligned, moved at most {moved:?} s",
            sample["sample_id"],
            reference.len()
        );
        match moved {
            Some(moved) => worst = worst.max(moved),
            None => unmatched += 1,
        }
    }
    println!(
        "{runs} transcripts, {differing} differ; {words} words, {moved} transcripts with a word moved (at most \
         {worst:.2} s), {unmatched} with other words; {audio:.0} s of audio in {spent:.1} s ({:.0}x)",
        audio / spent
    );
    if differing > args.max_differing || unmatched > 0 || worst > args.max_shift + 0.005 {
        bail!("ours differs from the reference");
    }
    Ok(())
}
