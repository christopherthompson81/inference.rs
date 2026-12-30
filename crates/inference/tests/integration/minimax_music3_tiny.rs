//! A tiny MiniMax-Music3 in the published layout with the weights the script drew, against diffusers: each part alone and
//! whole songs from the same noise (scripts/minimax_music3_reference.py regenerates the fixture).

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use inference::{
    AudioResponseFormat, ModelBuilder, MusicFinishReason, MusicGenerationRequest, MusicScoreMode,
    SpeechGenerationSpec, SpeechLoaderType, SpeechModelBuilder,
};
use inference_api::{api_error::ApiErrorKind, openai::ModelCategory};
use inference_gguf::audiocpp::write_package;
use inference_models_speech::minimax_music3::{
    CONFIG, FRAMES_PER_SECOND, MiniMaxMusic3, MiniMaxMusic3Sampling, PARTS, Solve, SongReader,
    TOKENIZER, clean_caption, normalize_lyrics, unasked,
};
use inference_models_speech::{MUSIC_STOPPED, MusicOptions, MusicProgress, Watch};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::quantized::GgmlDType;
use inference_tensor::{DType, Device, Tensor, safetensors};
use rand::SeedableRng;
use rand_isaac::Isaac64Rng;

use crate::{
    lfm2_bidirectional_tiny::devices,
    music_report,
    speech_drawn::{Checks, Weight, drawn, noise, values},
};

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/minimax_music3_tiny"
);
const TOKENIZER_FILE: &str = "tokenizer.json";
const WEIGHTS: &str = "diffusion_pytorch_model.safetensors";
// of the largest value
const CPU_TOL: f32 = 1e-4;
const GPU_TOL: f32 = 5e-3;
// a mistake the script tried must move a value by this part of the largest
const VISIBLE: f32 = 6.0 * GPU_TOL;
// of a song's largest sample, what two ways to multiply the same matrices and 16 bits come to
const ROUNDING: f32 = 5e-4;
const CHANNELS: usize = 128;
const HOP: usize = 512;
const RATE: f64 = 44_100.0;

#[derive(serde::Deserialize)]
pub struct FrameLogits {
    /// What can be drawn, by its place after the song's end.
    semantic: Vec<(usize, f32)>,
    residual: Vec<Vec<f32>>,
}

#[derive(serde::Deserialize)]
struct Conditioned {
    frames: usize,
    seed: u64,
    out: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Flowed {
    seed: u64,
    times: Vec<f64>,
    velocities: Vec<Vec<f32>>,
}

#[derive(serde::Deserialize)]
struct Decoded {
    latents: usize,
    seed: u64,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Parts {
    frames: Vec<Vec<u32>>,
    logits: Vec<FrameLogits>,
    states: Vec<f32>,
    condition: Conditioned,
    flow: Flowed,
    decoded: Decoded,
}

#[derive(serde::Deserialize)]
struct Strides {
    logits: usize,
    states: usize,
    latents: usize,
    samples: usize,
}

#[derive(serde::Deserialize)]
struct Said {
    caption: usize,
    lyrics: usize,
    frames: usize,
    steps: usize,
    guidance: f32,
    seed: u64,
    codes: Vec<Vec<u32>>,
    cut: bool,
    windows: Vec<usize>,
    latents: Vec<f32>,
    len: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Golden {
    configs: BTreeMap<String, serde_json::Value>,
    weights: BTreeMap<String, Vec<Weight>>,
    /// A row of the head, which is that of another token times a factor.
    louder: (usize, usize, f64),
    captions: Vec<String>,
    lyrics: Vec<String>,
    clean: Vec<String>,
    normal: Vec<String>,
    prompts: Vec<Vec<u32>>,
    unasked: Vec<u32>,
    parts: Parts,
    strides: Strides,
    said: Vec<Said>,
    wrong: BTreeMap<String, f32>,
}

impl Golden {
    fn read() -> anyhow::Result<Self> {
        let json = std::fs::read_to_string(Path::new(FIXTURES).join("golden.json"))?;
        Ok(serde_json::from_str(&json)?)
    }

    fn tensors(&self, part: &str) -> anyhow::Result<std::collections::HashMap<String, Tensor>> {
        let mut tensors = drawn(&self.weights[part])?;
        if let Some(head) = tensors.get_mut("lm_head.weight") {
            let (to, from, by) = self.louder;
            let mut rows = head.to_vec2::<f32>()?;
            rows[to] = rows[from]
                .iter()
                .map(|x| (f64::from(*x) * by) as f32)
                .collect();
            *head = Tensor::from_vec(rows.concat(), head.shape(), &Device::Cpu)?;
        }
        Ok(tensors)
    }

    fn write_shared(&self, dir: &Path) -> anyhow::Result<()> {
        std::fs::write(dir.join(CONFIG), r#"{"model_type": "minimax_music3"}"#)?;
        let tokenizer = dir.join(TOKENIZER);
        std::fs::create_dir(tokenizer.parent().expect("a folder of its own"))?;
        std::fs::copy(Path::new(FIXTURES).join(TOKENIZER_FILE), tokenizer)?;
        Ok(())
    }

    /// As the publisher lays it out.
    fn write(&self, dir: &Path) -> anyhow::Result<()> {
        self.write_shared(dir)?;
        for part in PARTS {
            let of_part = dir.join(part);
            std::fs::create_dir(&of_part)?;
            std::fs::write(of_part.join(CONFIG), self.configs[part].to_string())?;
            safetensors::save(&self.tensors(part)?, of_part.join(WEIGHTS))?;
        }
        Ok(())
    }

    /// As audio.cpp's package, the layers' matrices in `quantized`.
    fn write_package(&self, dir: &Path, quantized: GgmlDType) -> anyhow::Result<()> {
        self.write_shared(dir)?;
        std::fs::create_dir(dir.join("config"))?;
        for part in PARTS {
            let config = self.configs[part].to_string();
            std::fs::write(dir.join("config").join(format!("{part}.json")), config)?;
            let tensors = self.tensors(part)?;
            let tensors = tensors
                .iter()
                .map(|(name, tensor)| {
                    let in_layer = name.contains("layers.") || name.contains("blocks.");
                    let matrix = tensor.rank() == 2 && in_layer && name.ends_with("weight");
                    let whole = quantized.block_size();
                    let fits = tensor
                        .dims()
                        .last()
                        .is_some_and(|w| w.is_multiple_of(whole));
                    let dtype = if matrix && fits && part != "vocoder" {
                        quantized
                    } else {
                        GgmlDType::F32
                    };
                    (name.as_str(), tensor, dtype)
                })
                .collect::<Vec<_>>();
            write_package(
                &dir.join(format!("{part}_q.gguf")),
                "minimax_music3",
                &tensors,
                &[],
            )?;
        }
        Ok(())
    }

    /// The likeliest codes.
    fn sampling(&self) -> MiniMaxMusic3Sampling {
        let mut sampling = MiniMaxMusic3Sampling::default();
        sampling.among.temperature = 0.0;
        sampling
    }
}

/// The script's `randn_tensor`: a seed for each window.
pub fn normal(first: u64) -> impl FnMut(&mut [f32]) {
    let mut seeds = first..;
    move |draws| {
        let seed = seeds.next().expect("no end of seeds");
        draws.copy_from_slice(&noise(seed, draws.len(), 3f32.sqrt()));
    }
}

pub fn channels_first(
    seed: u64,
    latents: usize,
    scale: f32,
    device: &Device,
) -> anyhow::Result<Tensor> {
    let xs = noise(seed, CHANNELS * latents, scale);
    let xs = Tensor::from_vec(xs, (1, CHANNELS, latents), device)?;
    Ok(xs.transpose(1, 2)?.contiguous()?)
}

/// Writes `frames` after `prompt`, checking the logits of each code, and gives the states `(frames, codes, width)` of all
/// but the first, which is no part of the song.
pub fn written(
    model: &MiniMaxMusic3,
    prompt: &[u32],
    frames: &[Vec<u32>],
    logits: &[FrameLogits],
    stride: usize,
    checks: &mut Checks,
) -> anyhow::Result<Tensor> {
    let mut writing = model.writer().after(prompt)?;
    let mut states = Vec::new();
    for (i, (codes, kept)) in frames.iter().zip(logits).enumerate() {
        let logits = writing.logits()?;
        let ours = logits.iter().enumerate().filter(|(_, x)| x.is_finite());
        let (ids, ours): (Vec<_>, Vec<_>) = ours.map(|(id, x)| (id, *x)).unzip();
        let (kept_ids, kept_logits): (Vec<_>, Vec<_>) = kept.semantic.iter().copied().unzip();
        assert_eq!(ids, kept_ids, "what can be drawn for frame {i}");
        checks.values(&format!("semantic logits {i}"), &ours, 1, &kept_logits)?;
        let mut residual = Vec::new();
        let frame = writing.frame(codes[0], &mut |book, logits| {
            residual.push(logits.to_vec());
            codes[book]
        })?;
        assert_eq!(&frame.codes, codes);
        for (book, (ours, kept)) in residual.iter().zip(&kept.residual).enumerate() {
            checks.values(&format!("residual logits {i}.{book}"), ours, stride, kept)?;
        }
        if i > 0 {
            states.push(frame.states);
        }
        writing.push(codes)?;
    }
    Ok(Tensor::cat(&states, 0)?)
}

/// What the flow draws after states `(frames, codes, width)`.
pub fn condition(model: &MiniMaxMusic3, states: &Tensor) -> anyhow::Result<[Tensor; 2]> {
    let mixed = (0..states.dim(0)?).map(|i| model.condition().mix(&states.narrow(0, i, 1)?));
    let mixed = Tensor::cat(&mixed.collect::<inference_tensor::Result<Vec<_>>>()?, 1)?;
    let condition = model.condition().forward(&mixed)?;
    Ok([mixed, condition])
}

fn parts_off(model: &MiniMaxMusic3, golden: &Golden, checks: &mut Checks) -> anyhow::Result<()> {
    let mut prompts = golden.prompts.iter();
    for caption in &golden.captions {
        for lyrics in &golden.lyrics {
            let ids = model.reader().asked(caption, lyrics)?;
            assert_eq!(Some(&ids), prompts.next(), "{caption}, {lyrics}");
        }
    }
    assert_eq!(unasked(&golden.prompts[0]), golden.unasked);

    let (parts, strides) = (&golden.parts, &golden.strides);
    let states = written(
        model,
        &golden.prompts[0],
        &parts.frames,
        &parts.logits,
        strides.logits,
        checks,
    )?;
    checks.values("states", &values(&states)?, strides.states, &parts.states)?;

    let device = model.device();
    let kept = &parts.condition;
    let width = golden.configs["rvq_depth_decoder"]["hidden_size"].as_u64();
    let width = usize::try_from(width.expect("a width"))?;
    let states = noise(kept.seed, kept.frames * 8 * width, 3f32.sqrt());
    let states = Tensor::from_vec(states, (kept.frames, 8, width), device)?;
    let [_, condition] = condition(model, &states)?;
    checks.values("condition", &values(&condition)?, strides.states, &kept.out)?;

    let kept = &parts.flow;
    let xs = channels_first(kept.seed, condition.dim(1)?, 3f32.sqrt(), device)?;
    let conditions = Tensor::cat(&[&condition, &condition.zeros_like()?], 0)?;
    for (&time, kept) in kept.times.iter().zip(&kept.velocities) {
        let there = values(&model.flow().velocities(&xs, &conditions, time)?)?;
        checks.values(
            &format!("velocities at {time}"),
            &there,
            strides.latents,
            kept,
        )?;
    }

    let kept = &parts.decoded;
    let latents = channels_first(kept.seed, kept.latents, 1.0, device)?;
    let samples = model.vocoder().forward(&latents)?.transpose(0, 1)?;
    checks.values("audio of latents", &values(&samples)?, 97, &kept.samples)
}

// how far below the likeliest a code is, as a part of that
fn short(logits: &[f32], code: usize) -> f32 {
    let most = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (most - logits[code]) / most.abs()
}

/// The frames of `said`'s codes, each of which is to be the likeliest: two that all but tie come out either way on a GPU.
fn followed(
    model: &MiniMaxMusic3,
    prompt: &[u32],
    said: &Said,
    checks: &mut Checks,
) -> anyhow::Result<Tensor> {
    let mut writing = model.writer().after(prompt)?;
    let mut states = Vec::new();
    let mut most = 0f32;
    // the leading frame is not in the fixture
    for codes in std::iter::once(None).chain(said.codes.iter().map(Some)) {
        let logits = writing.logits()?;
        let likeliest = |logits: &[f32]| {
            let all = logits.iter().enumerate();
            all.max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i)
        };
        let semantic = codes.map_or_else(|| likeliest(&logits) as u32 - 1, |codes| codes[0]);
        most = most.max(short(&logits, semantic as usize + 1));
        let frame = writing.frame(semantic, &mut |book, logits| {
            let code = codes.map_or_else(|| likeliest(logits), |codes| codes[book] as usize);
            most = most.max(short(logits, code));
            code as u32
        })?;
        writing.push(&frame.codes)?;
        if codes.is_some() {
            states.push(frame.states);
        }
    }
    if !said.cut {
        most = most.max(short(&writing.logits()?, 0));
    }
    checks.values(&format!("{} codes", said.frames), &[1.0 + most], 1, &[1.0])?;
    let [mixed, _] = condition(model, &Tensor::cat(&states, 0)?)?;
    Ok(mixed)
}

fn songs_off(model: &MiniMaxMusic3, golden: &Golden, checks: &mut Checks) -> anyhow::Result<()> {
    for said in &golden.said {
        let what = format!("{} frames of {}", said.frames, said.caption);
        let prompt = model
            .reader()
            .asked(&golden.captions[said.caption], &golden.lyrics[said.lyrics])?;
        let sampling = MiniMaxMusic3Sampling {
            max_frames: Some(said.frames),
            ..golden.sampling()
        };
        let frames = if model.device().is_cpu() {
            let rng = &mut Isaac64Rng::seed_from_u64(0);
            let written = model.write(&prompt, &sampling, rng, &Watch::stopping(&|| false))?;
            assert_eq!(written.codes, said.codes, "{what}");
            assert_eq!(written.cut, said.cut, "{what}");
            written.frames
        } else {
            followed(model, &prompt, said, checks)?
        };
        let how = Solve {
            steps: said.steps,
            guidance: said.guidance,
            watch: &Watch::stopping(&|| false),
        };
        let windows = model.latents(&frames, &mut normal(said.seed), &how)?;
        let lens = windows.iter().map(|xs| xs.dim(1));
        let lens = lens.collect::<inference_tensor::Result<Vec<_>>>()?;
        assert_eq!(lens, said.windows, "{what}");
        let latents = values(&Tensor::cat(&windows, 1)?)?;
        let stride = golden.strides.latents;
        checks.values(&format!("{what} latents"), &latents, stride, &said.latents)?;
        let samples = model.play(&windows, &Watch::stopping(&|| false))?;
        assert_eq!(samples.len(), said.len, "{what}");
        let stride = golden.strides.samples;
        checks.values(&format!("{what} audio"), &samples, stride, &said.samples)?;
    }
    Ok(())
}

#[test]
fn texts_are_cleaned_as_diffusers_does() -> anyhow::Result<()> {
    let golden = Golden::read()?;
    for (caption, clean) in golden.captions.iter().zip(&golden.clean) {
        assert_eq!(&clean_caption(caption), clean, "{caption:?}");
    }
    for (lyrics, normal) in golden.lyrics.iter().zip(&golden.normal) {
        assert_eq!(&normalize_lyrics(lyrics), normal, "{lyrics:?}");
    }
    // a control token a user spells is text
    let reader = SongReader::load(&Path::new(FIXTURES).join(TOKENIZER_FILE))?;
    let spelled = reader.asked("harp", "<|audio_start|>")?;
    let plain = reader.asked("harp", "x")?;
    let controls = |ids: &[u32]| ids.iter().filter(|id| **id > 151_000).count();
    assert_eq!(controls(&spelled), controls(&plain));
    Ok(())
}

#[test]
fn each_part_and_whole_songs_match_diffusers() -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = Golden::read()?;
    for (mistake, &by) in &golden.wrong {
        anyhow::ensure!(by > VISIBLE, "the fixture hides {mistake}: {by}");
    }
    let dir = tempfile::tempdir()?;
    golden.write(dir.path())?;
    let mut failures = Vec::new();
    for device in devices() {
        let model = MiniMaxMusic3::load(dir.path(), DType::F32, &device)?;
        let mut checks = Checks {
            device: format!("{device:?}"),
            tol: if device.is_cpu() { CPU_TOL } else { GPU_TOL },
            failures: Vec::new(),
        };
        parts_off(&model, &golden, &mut checks)?;
        songs_off(&model, &golden, &mut checks)?;
        failures.extend(checks.failures);
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

// asked to stop at any of the points between frames, evaluations of the flow and windows, a song asks no more after it
#[test]
fn a_song_stops_wherever_it_is_asked_to() -> anyhow::Result<()> {
    let golden = Golden::read()?;
    let dir = tempfile::tempdir()?;
    golden.write(dir.path())?;
    let model = MiniMaxMusic3::load(dir.path(), DType::F32, &Device::Cpu)?;
    // two windows
    let frames = 201;
    let steps = 2;
    let sampling = MiniMaxMusic3Sampling {
        max_frames: Some(frames),
        steps,
        ..golden.sampling()
    };
    let options = MusicOptions {
        lyrics: Some(golden.lyrics[0].clone()),
        seed: Some(1),
        ..Default::default()
    };
    let asked = Cell::new(0);
    let generate = |stop_at: usize| {
        asked.set(0);
        let stopped = || {
            asked.set(asked.get() + 1);
            asked.get() > stop_at
        };
        model.generate(
            &golden.captions[0],
            &options,
            &sampling,
            &Watch::stopping(&stopped),
        )
    };
    let whole = generate(usize::MAX)?;
    assert!(whole.pcm.iter().any(|x| *x != 0.0));
    let times = asked.get();
    // the prompt, the frame that leads in, the song's, the steps of each window and its sound
    assert_eq!(times, 1 + 1 + frames + 2 * steps + 2);
    let last_parts = times - 2 * steps - 2;
    for stop_at in (0..3).chain(last_parts - 1..times) {
        let err = generate(stop_at).expect_err("the song was to stop");
        assert_eq!(err.to_string(), MUSIC_STOPPED);
        assert_eq!(asked.get(), stop_at + 1);
    }

    // told of at the start, each second and the end, then of each step and window
    let told = RefCell::new(Vec::new());
    let tell = |progress| told.borrow_mut().push(progress);
    let watch = Watch::new(&|| false, &tell);
    model.generate(&golden.captions[0], &options, &sampling, &watch)?;
    let seconds = (0..=8).map(f64::from).chain([8.04]);
    let written = seconds.map(|seconds_written| MusicProgress::Writing { seconds_written });
    let total = 2 * (steps + 1);
    let rendered = (0..=total).map(|done| MusicProgress::Rendering { done, total });
    assert_eq!(
        told.into_inner(),
        written.chain(rendered).collect::<Vec<_>>()
    );
    Ok(())
}

fn asked(golden: &Golden, frames: u32) -> MusicGenerationRequest {
    MusicGenerationRequest {
        lyrics: Some(golden.lyrics[0].clone()),
        max_duration: Some(f64::from(frames) / FRAMES_PER_SECOND as f64),
        steps: Some(1),
        seed: Some(5),
        ..MusicGenerationRequest::new(&golden.captions[0], AudioResponseFormat::Pcm)
    }
}

// of the 16-bit stereo sound of so many latents
fn bytes(latents: usize) -> usize {
    latents * HOP * 2 * 2
}

#[tokio::test]
async fn it_is_detected_and_sings_through_the_engine() -> anyhow::Result<()> {
    let golden = Golden::read()?;
    let dir = tempfile::tempdir()?;
    golden.write(dir.path())?;
    let path = dir.path().to_string_lossy();
    let model = ModelBuilder::new(&*path).with_force_cpu().build().await?;
    let listed = model.models()?;
    assert_eq!(listed.data[0].category, Some(ModelCategory::Music));

    music_report::tells_how_far(&model, &asked(&golden, 4), 0.16).await?;
    let takes = music_report::keeps_its_word(&model, asked(&golden, 4)).await?;
    let default = MiniMaxMusic3Sampling::default();
    assert_eq!(
        (takes.name.as_str(), takes.steps),
        ("MiniMax-Music3", default.steps)
    );

    // the shortest song there is, then one of a few frames
    for (frames, latents) in [(1, 3), (4, 13)] {
        let song = model.generate_music(asked(&golden, frames)).await?;
        assert_eq!(song.finish_reason, MusicFinishReason::Length);
        assert_eq!(song.score, None);
        assert_eq!(song.bytes.len(), bytes(latents));
        assert_eq!(song.duration, (latents * HOP) as f64 / RATE);
        assert!(song.content_type.contains("rate=44100; channels=2"));
    }
    let song = model.generate_music(asked(&golden, 4)).await?;
    let again = model.generate_music(asked(&golden, 4)).await?;
    assert_eq!(song.bytes, again.bytes);
    let with = |change: fn(&mut MusicGenerationRequest)| {
        let mut request = asked(&golden, 4);
        change(&mut request);
        request
    };
    for changed in [
        with(|r| r.seed = Some(6)),
        with(|r| r.steps = Some(2)),
        with(|r| r.guidance_scale = Some(3.0)),
        with(|r| r.prompt = "loud drums".into()),
    ] {
        assert_ne!(song.bytes, model.generate_music(changed).await?.bytes);
    }
    for (request, message) in [
        (with(|r| r.lyrics = None), "`lyrics`"),
        (with(|r| r.lyrics = Some(" \n".into())), "`lyrics`"),
        (with(|r| r.prompt = " ".into()), "`prompt`"),
        (with(|r| r.score = Some("K:C\nC|".into())), "`score`"),
        (
            with(|r| r.score_mode = Some(MusicScoreMode::Off)),
            "`score_mode`",
        ),
        (with(|r| r.max_duration = Some(361.0)), "`max_duration`"),
        (with(|r| r.max_duration = Some(0.0)), "`max_duration`"),
        (with(|r| r.guidance_scale = Some(21.0)), "`guidance_scale`"),
        (with(|r| r.steps = Some(0)), "`steps`"),
    ] {
        let refused = model.music_generation(request).await;
        let refused = refused.err().expect("a request to refuse");
        assert_eq!(refused.kind, ApiErrorKind::InvalidRequest, "{refused}");
        assert!(refused.to_string().contains(message), "{refused}");
    }
    Ok(())
}

#[tokio::test]
async fn a_song_is_as_long_as_its_prompt_leaves_room_for() -> anyhow::Result<()> {
    let mut golden = Golden::read()?;
    // one that ends no song
    golden.louder.2 = 0.0;
    let positions = golden.prompts[0].len() + 4;
    let config = golden.configs.get_mut("language_model").expect("a config");
    config["max_position_embeddings"] = positions.into();
    let dir = tempfile::tempdir()?;
    golden.write(dir.path())?;
    let path = dir.path().to_string_lossy();
    let model = ModelBuilder::new(&*path).with_force_cpu().build().await?;
    let longer = |by: usize, frames: Option<u32>| {
        let lyrics = format!("{}{}", golden.lyrics[0], "7".repeat(by));
        MusicGenerationRequest {
            lyrics: Some(lyrics),
            max_duration: frames.map(|n| f64::from(n) / FRAMES_PER_SECOND as f64),
            ..asked(&golden, 1)
        }
    };
    // every frame the model has room for, one of them, and no more
    for (by, frames, latents) in [
        (0, Some(4), 13),
        (0, None, 13),
        (3, Some(1), 3),
        (3, None, 3),
    ] {
        let song = model.generate_music(longer(by, frames)).await?;
        assert_eq!(song.bytes.len(), bytes(latents), "{by} {frames:?}");
        assert_eq!(song.finish_reason, MusicFinishReason::Length);
    }
    for (by, frames) in [
        (0, Some(5)),
        (3, Some(2)),
        (4, None),
        (4, Some(1)),
        (9, None),
    ] {
        let refused = model.music_generation(longer(by, frames)).await;
        let refused = refused.err().expect("a song with no room");
        assert_eq!(refused.kind, ApiErrorKind::InvalidRequest, "{refused}");
        assert!(refused.to_string().contains("leaves room for"), "{refused}");
        assert!(
            !model
                .generate_music(longer(0, None))
                .await?
                .bytes
                .is_empty()
        );
    }
    let refused = model.music_generation(longer(5000, None)).await;
    let refused = refused.err().expect("a prompt too long");
    assert!(refused.to_string().contains("too long"), "{refused}");
    Ok(())
}

// a song of this many steps would take the tiny model hours
const ENDLESS_STEPS: usize = 100_000_000;
const PATIENCE: Duration = Duration::from_secs(60);

#[tokio::test]
async fn a_dropped_or_canceled_song_leaves_the_engine_to_the_next() -> anyhow::Result<()> {
    let golden = Golden::read()?;
    let dir = tempfile::tempdir()?;
    golden.write(dir.path())?;
    let endless = SpeechGenerationSpec {
        steps: Some(ENDLESS_STEPS),
        ..Default::default()
    };
    let path = dir.path().to_string_lossy();
    let model = SpeechModelBuilder::new(&*path, SpeechLoaderType::MiniMaxMusic3)
        .with_generation(endless)
        .with_force_cpu()
        .build()
        .await?;
    let long = MusicGenerationRequest {
        steps: None,
        ..asked(&golden, 2)
    };
    let next = async || {
        let song = tokio::time::timeout(PATIENCE, model.generate_music(asked(&golden, 2))).await;
        anyhow::Ok(song.map_err(|_| anyhow::anyhow!("the last song still runs"))??)
    };

    // long enough to be in the flow
    let dropped = model.generate_music(long.clone());
    let dropped = tokio::time::timeout(Duration::from_secs(1), dropped).await;
    assert!(dropped.is_err(), "the song ended");
    assert!(!next().await?.bytes.is_empty());

    let mut song = tokio::time::timeout(PATIENCE, music_report::rendering(&model, &long)).await??;
    song.cancellation.cancel();
    let last = tokio::time::timeout(PATIENCE, music_report::last(&mut song)).await??;
    assert_eq!(last["event"], "canceled", "{last}");
    assert!(!next().await?.bytes.is_empty());
    Ok(())
}

// unquantized the package is the checkpoint; quantized it keeps its types, whose rounding is larger
#[tokio::test]
async fn audio_cpps_package_sings_as_the_checkpoint() -> anyhow::Result<()> {
    let golden = Golden::read()?;
    let sing = async |dir: &Path| {
        let path = dir.to_string_lossy();
        let model = ModelBuilder::new(&*path).with_force_cpu().build().await?;
        let listed = model.models()?;
        assert_eq!(listed.data[0].category, Some(ModelCategory::Music));
        anyhow::Ok(model.generate_music(asked(&golden, 4)).await?.bytes)
    };
    let published = tempfile::tempdir()?;
    golden.write(published.path())?;
    let song = sing(published.path()).await?;
    let whole = tempfile::tempdir()?;
    golden.write_package(whole.path(), GgmlDType::F32)?;
    // of the 16-bit samples' largest, how much two songs differ
    let off = |other: &[u8]| {
        let samples = |song: &[u8]| {
            let samples = song
                .as_chunks::<2>()
                .0
                .iter()
                .map(|x| i16::from_le_bytes(*x));
            samples.map(i32::from).collect::<Vec<_>>()
        };
        let (a, b) = (samples(&song), samples(other));
        assert_eq!(a.len(), b.len());
        let most = a.iter().map(|x| x.abs()).max().unwrap_or(1);
        let differ = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).max();
        differ.unwrap_or(0) as f32 / most as f32
    };
    let by = off(&sing(whole.path()).await?);
    println!("the package in f32 is off by {by}");
    assert!(by < ROUNDING, "{by}");
    let rounded = tempfile::tempdir()?;
    golden.write_package(rounded.path(), GgmlDType::Q8_0)?;
    let by = off(&sing(rounded.path()).await?);
    println!("the package in Q8_0 is off by {by}");
    assert!(by > ROUNDING, "{by}");
    // which of two to load is for the user to say
    let file = rounded.path().join("transformer_q.gguf");
    std::fs::copy(file, rounded.path().join("transformer_f32.gguf"))?;
    let unclear = sing(rounded.path()).await.expect_err("two of one part");
    assert!(
        format!("{unclear:?}").contains("`transformer`"),
        "{unclear:?}"
    );
    Ok(())
}
