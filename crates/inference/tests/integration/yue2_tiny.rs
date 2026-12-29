//! A tiny YuE2 in the published layout with the weights the script drew, against the authors' package: each part alone and
//! whole songs from the same noise (scripts/yue2_reference.py regenerates the fixture).

use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use base64::{Engine as _, prelude::BASE64_STANDARD};
use futures::StreamExt;
use inference::{
    AudioResponseFormat, ModelBuilder, MusicFinishReason, MusicGenerationRequest, MusicScoreMode,
    MusicWithDetails, SpeechGenerationRequest, SpeechGenerationSpec, SpeechLoaderType,
    SpeechModelBuilder,
};
use inference_api::{api_error::ApiErrorKind, openai::ModelCategory};
use inference_models_speech::yue2::{
    CONFIG, Draw, Song, TOKENIZER, TextReader, VAE_DIR, WEIGHTS, Written, Yue2, Yue2Sampling,
};
use inference_models_speech::{MUSIC_STOPPED, MusicOptions, ScoreMode};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::{DType, Device, Tensor, safetensors};
use rand::SeedableRng;
use rand_isaac::Isaac64Rng;

use crate::{
    lfm2_bidirectional_tiny::devices,
    speech_drawn::{Weight, drawn, noise, samples_off_by},
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/yue2_tiny");
// of the largest value
const CPU_TOL: f32 = 1e-4;
const GPU_TOL: f32 = 1e-2;
// a mistake the script tried must move a value by this part of the largest
const VISIBLE: f32 = 3.0 * GPU_TOL;
pub const LATENT: usize = 64;

#[derive(serde::Deserialize)]
struct Prompts {
    mode: String,
    score: Vec<u32>,
    before_score: Option<Vec<u32>>,
    before_codes: Vec<u32>,
    unasked: Vec<u32>,
}

#[derive(serde::Deserialize)]
struct WrittenPart {
    tokens: Vec<u32>,
    logits: Vec<f32>,
    chances: Vec<(u32, f32)>,
}

#[derive(serde::Deserialize)]
struct FlowPart {
    codes: Vec<u32>,
    frames: usize,
    seed: u64,
    times: Vec<f64>,
    velocities: Vec<Vec<f32>>,
}

#[derive(serde::Deserialize)]
struct Parts {
    abc: WrittenPart,
    semantic: WrittenPart,
    flow: FlowPart,
}

#[derive(serde::Deserialize)]
struct WithoutScore {
    louder: (usize, f32),
    chances: Vec<(u32, f32)>,
}

#[derive(serde::Deserialize)]
struct Decoded {
    frames: usize,
    seed: u64,
    stride: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Limits {
    score: (usize, usize),
    codes: (usize, usize),
}

#[derive(serde::Deserialize)]
struct Strides {
    logits: usize,
    samples: usize,
    latents: usize,
}

#[derive(serde::Deserialize)]
struct Said {
    mode: String,
    guidance: Option<f32>,
    score: Option<String>,
    steps: Option<usize>,
    seed: u64,
    score_ids: Vec<u32>,
    text: Option<String>,
    codes: Vec<u32>,
    cut: bool,
    latents: Vec<f32>,
    len: usize,
    samples: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Golden {
    config: serde_json::Value,
    vae_config: serde_json::Value,
    weights: Vec<Weight>,
    vae_weights: Vec<Weight>,
    /// Rows of the head, each that of another token times a factor.
    louder: Vec<(usize, usize, f64)>,
    style: String,
    lyrics: String,
    ids: Vec<(String, Vec<u32>)>,
    prompts: Vec<Prompts>,
    parts: Parts,
    without_score: WithoutScore,
    decoded: Decoded,
    limits: Limits,
    steps: usize,
    strides: Strides,
    said: Vec<Said>,
    wrong: BTreeMap<String, f32>,
}

impl Golden {
    fn read() -> anyhow::Result<Self> {
        let json = std::fs::read_to_string(Path::new(FIXTURES).join("golden.json"))?;
        Ok(serde_json::from_str(&json)?)
    }

    fn song<'a>(&'a self, mode: &str) -> Song<'a> {
        Song {
            style: &self.style,
            lyrics: &self.lyrics,
            mode: mode_of(mode),
        }
    }

    /// The likeliest tokens, within the script's limits.
    fn sampling(&self) -> Yue2Sampling {
        let default = Yue2Sampling::default();
        let likeliest = |mut draw: Draw, (min_tokens, max_tokens)| {
            draw.among.temperature = 0.0;
            Draw {
                min_tokens,
                max_tokens,
                ..draw
            }
        };
        Yue2Sampling {
            score: likeliest(default.score, self.limits.score),
            codes: likeliest(default.codes, self.limits.codes),
            steps: self.steps,
            guidance_scale: None,
        }
    }

    /// The model's directory and its audio decoder's, in `dir`.
    fn write(&self, dir: &Path) -> anyhow::Result<[std::path::PathBuf; 2]> {
        let dirs = [dir.join("model"), dir.join("vae")];
        let mut weights = drawn(&self.weights)?;
        let mut head = weights["lm_head.weight"].to_vec2::<f32>()?;
        for &(to, from, by) in &self.louder {
            head[to] = head[from]
                .iter()
                .map(|x| (f64::from(*x) * by) as f32)
                .collect();
        }
        let (rows, width) = (head.len(), head[0].len());
        let head = Tensor::from_vec(head.concat(), (rows, width), &Device::Cpu)?;
        weights.insert("lm_head.weight".to_string(), head);
        let parts = [
            (&self.config, weights),
            (&self.vae_config, drawn(&self.vae_weights)?),
        ];
        for (dir, (config, weights)) in dirs.iter().zip(parts) {
            std::fs::create_dir(dir)?;
            std::fs::write(dir.join(CONFIG), config.to_string())?;
            safetensors::save(&weights, dir.join(WEIGHTS))?;
        }
        std::fs::copy(Path::new(FIXTURES).join(TOKENIZER), dirs[0].join(TOKENIZER))?;
        Ok(dirs)
    }
}

fn mode_of(name: &str) -> ScoreMode {
    match name {
        "full" => ScoreMode::Full,
        "melody" => ScoreMode::Melody,
        _ => ScoreMode::Off,
    }
}

/// The script's `randn`.
fn normal(seed: u64) -> impl FnMut(&mut [f32]) {
    move |draws| draws.copy_from_slice(&noise(seed, draws.len(), 3f32.sqrt()))
}

pub fn values(xs: &Tensor) -> anyhow::Result<Vec<f32>> {
    Ok(xs.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
}

/// Collects what is off by more than a tolerance.
pub struct Checks {
    pub device: String,
    pub tol: f32,
    pub failures: Vec<String>,
}

impl Checks {
    pub fn off(&mut self, part: &str, off: f32, tol: f32) {
        let line = format!("{}: {part} off by {off}", self.device);
        eprintln!("{line}");
        if off > tol {
            self.failures.push(line);
        }
    }

    pub fn values(
        &mut self,
        part: &str,
        ours: &[f32],
        stride: usize,
        kept: &[f32],
    ) -> anyhow::Result<()> {
        self.off(part, samples_off_by(ours, stride, kept)?, self.tol);
        Ok(())
    }

    pub fn chances(&mut self, part: &str, ours: &[(u32, f32)], kept: &[(u32, f32)]) {
        let of = |id: u32, chances: &[(u32, f32)]| {
            let found = chances.iter().find(|(other, _)| *other == id);
            found.map_or(0.0, |(_, chance)| *chance)
        };
        let ids = ours.iter().chain(kept).map(|(id, _)| *id);
        let off = ids.map(|id| (of(id, ours) - of(id, kept)).abs());
        self.off(part, off.fold(0.0, f32::max), self.tol);
    }
}

pub fn written(
    model: &Yue2,
    kind: Written,
    prompt: &[u32],
    tokens: &[u32],
) -> anyhow::Result<Vec<f32>> {
    let mut writing = model.after(kind, prompt, None)?;
    for &token in tokens {
        writing.push(token)?;
    }
    Ok(writing.logits().to_vec())
}

fn parts_off(model: &Yue2, golden: &Golden, checks: &mut Checks) -> anyhow::Result<()> {
    let reader = model.reader();
    for (text, ids) in &golden.ids {
        assert_eq!(&reader.ids(text)?, ids, "{text}");
    }
    for asked in &golden.prompts {
        let song = golden.song(&asked.mode);
        if let Some(before_score) = &asked.before_score {
            assert_eq!(&reader.before_score(&song)?, before_score);
        }
        assert_eq!(
            reader.before_codes(&song, &asked.score)?,
            asked.before_codes
        );
        assert_eq!(reader.unasked(song.mode, &asked.score)?, asked.unasked);
    }

    let asked = &golden.prompts[0];
    let before_score = asked.before_score.as_ref().expect("a mode with a score");
    let default = Yue2Sampling::default();
    let any = |draw: Draw| Draw {
        min_tokens: 0,
        ..draw
    };
    for (what, kind, prompt, part, draw) in [
        (
            "score",
            Written::Score,
            before_score,
            &golden.parts.abc,
            default.score,
        ),
        (
            "codes",
            Written::Codes,
            &asked.before_codes,
            &golden.parts.semantic,
            default.codes,
        ),
    ] {
        let logits = written(model, kind, prompt, &part.tokens)?;
        checks.values(
            &format!("{what}' logits"),
            &logits,
            golden.strides.logits,
            &part.logits,
        )?;
        let chances = kind.chances(logits, &part.tokens, &any(draw));
        checks.chances(&format!("{what}' chances"), &chances, &part.chances);
    }
    let without = &golden.prompts[2];
    let tokens = &golden.parts.semantic.tokens;
    let mut logits = written(model, Written::Codes, &without.before_codes, tokens)?;
    let (code, more) = golden.without_score.louder;
    // the end is before the codes
    logits[1 + code] = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) + more;
    let draw = any(default.codes).for_mode(ScoreMode::Off);
    let chances = Written::Codes.chances(logits, tokens, &draw);
    assert_eq!(chances.len(), golden.without_score.chances.len());
    checks.chances(
        "chances without a score",
        &chances,
        &golden.without_score.chances,
    );

    let flow = &golden.parts.flow;
    let shape = (1, flow.frames, LATENT);
    let xs = noise(flow.seed, flow.frames * LATENT, 3f32.sqrt());
    let xs = Tensor::from_vec(xs, shape, model.device())?;
    let codes = Written::Codes.ids(&flow.codes);
    for (&time, kept) in flow.times.iter().zip(&flow.velocities) {
        let velocity = values(&model.velocity(&asked.before_codes, &codes, &xs, time)?)?;
        checks.values(
            &format!("velocity at {time}"),
            &velocity,
            golden.strides.latents,
            kept,
        )?;
    }

    let decoded = &golden.decoded;
    let latents = noise(decoded.seed, decoded.frames * LATENT, 1.0);
    let latents = Tensor::from_vec(latents, (1, LATENT, decoded.frames), model.device())?;
    let latents = latents.transpose(1, 2)?;
    // the shortest song: one latent, less what the odd stride leaves out
    let shortest = model.vae().decode(&latents.narrow(1, 0, 1)?, &|| false)?;
    assert_eq!(shortest.len(), 2 * (1920 - 64));
    assert!(shortest.iter().all(|x| x.is_finite()));
    let samples = model.vae().decode(&latents, &|| false)?;
    checks.values(
        "audio of latents",
        &samples,
        decoded.stride,
        &decoded.samples,
    )
}

fn songs_off(model: &Yue2, golden: &Golden, checks: &mut Checks) -> anyhow::Result<()> {
    for said in &golden.said {
        let what = format!("{} {:?}", said.mode, said.score);
        let sampling = Yue2Sampling {
            guidance_scale: said.guidance,
            steps: said.steps.unwrap_or(golden.steps),
            ..golden.sampling()
        };
        let given = said.score.as_ref().map(|abc| model.reader().ids(abc));
        let composed = model.compose(
            &golden.song(&said.mode),
            given.transpose()?,
            &sampling,
            &mut Isaac64Rng::seed_from_u64(0),
            &mut normal(said.seed),
            &|| false,
        )?;
        assert_eq!(composed.score, said.score_ids, "{what}");
        assert_eq!(composed.codes, Written::Codes.ids(&said.codes), "{what}");
        assert_eq!(composed.cut, said.cut, "{what}");
        if let (Some(text), None) = (&said.text, &said.score) {
            assert_eq!(&model.reader().text(&composed.score)?, text, "{what}");
        }
        let latents = values(&composed.latents)?;
        checks.values(
            &format!("{what} latents"),
            &latents,
            golden.strides.latents,
            &said.latents,
        )?;
        let samples = model.vae().decode(&composed.latents, &|| false)?;
        assert_eq!(samples.len(), said.len, "{what}");
        checks.values(
            &format!("{what} audio"),
            &samples,
            golden.strides.samples,
            &said.samples,
        )?;
    }
    Ok(())
}

#[test]
fn each_part_and_whole_songs_match_the_package() -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = Golden::read()?;
    for (mistake, &by) in &golden.wrong {
        anyhow::ensure!(by > VISIBLE, "the fixture hides {mistake}: {by}");
    }
    let dir = tempfile::tempdir()?;
    let [model, vae] = golden.write(dir.path())?;
    let mut failures = Vec::new();
    for device in devices() {
        let model = Yue2::load(&model, &vae, DType::F32, &device)?;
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

// asked to stop at any of the points between tokens, readings of the latents and tiles, a song asks no more after it
#[test]
fn a_song_stops_wherever_it_is_asked_to() -> anyhow::Result<()> {
    let golden = Golden::read()?;
    let dir = tempfile::tempdir()?;
    let [model, vae] = golden.write(dir.path())?;
    let model = Yue2::load(&model, &vae, DType::F32, &Device::Cpu)?;
    let mut sampling = golden.sampling();
    (sampling.score.max_tokens, sampling.codes.max_tokens) = (4, 6);
    let song = golden.song("full");
    let options = MusicOptions {
        lyrics: Some(song.lyrics.to_string()),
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
        model.generate(song.style, &options, &sampling, &stopped)
    };
    let whole = generate(usize::MAX)?;
    assert!(whole.pcm.iter().any(|x| *x != 0.0));
    let times = asked.get();
    // each token, each reading, each prompt and the one tile
    let readings = 2 * golden.steps;
    assert!(times > 4 + 6 + readings, "asked only {times} times");
    for stop_at in 0..times {
        let err = generate(stop_at).expect_err("the song was to stop");
        assert_eq!(err.to_string(), MUSIC_STOPPED);
        assert_eq!(asked.get(), stop_at + 1);
    }
    Ok(())
}

/// The tiny checkpoint in one directory, as a release beside its audio decoder.
fn checkpoint(golden: &Golden, dir: &Path) -> anyhow::Result<String> {
    let [model, vae] = golden.write(dir)?;
    std::fs::rename(vae, model.join(VAE_DIR))?;
    Ok(model.to_string_lossy().into_owned())
}

// sung from the lyrics alone, since a score's limit is past what the tiny model reads
fn asked(golden: &Golden) -> MusicGenerationRequest {
    MusicGenerationRequest {
        lyrics: Some(golden.lyrics.clone()),
        score_mode: Some(MusicScoreMode::Off),
        max_duration: Some(0.4),
        steps: Some(1),
        seed: Some(5),
        ..MusicGenerationRequest::new(&golden.style, AudioResponseFormat::Pcm)
    }
}

#[tokio::test]
async fn it_is_detected_and_sings_through_the_engine() -> anyhow::Result<()> {
    let golden = Golden::read()?;
    let dir = tempfile::tempdir()?;
    let path = checkpoint(&golden, dir.path())?;
    let model = ModelBuilder::new(&path).with_force_cpu().build().await?;
    let listed = model.models()?;
    assert_eq!(listed.data[0].category, Some(ModelCategory::Music));

    let song = model.generate_music(asked(&golden)).await?;
    assert_eq!(song.finish_reason, MusicFinishReason::Length);
    assert_eq!(song.score, None);
    // ten codes, less what the odd stride leaves out
    let frames = 10 * 1920 - 64;
    assert_eq!(song.bytes.len(), frames * 2 * 2);
    assert_eq!(song.duration, frames as f64 / 48_000.0);
    assert!(song.content_type.contains("rate=48000; channels=2"));
    let again = model.generate_music(asked(&golden)).await?;
    assert_eq!(song.bytes, again.bytes);
    for changed in [
        MusicGenerationRequest {
            seed: Some(6),
            ..asked(&golden)
        },
        MusicGenerationRequest {
            steps: Some(2),
            ..asked(&golden)
        },
        MusicGenerationRequest {
            guidance_scale: Some(3.0),
            ..asked(&golden)
        },
        MusicGenerationRequest {
            score: Some("K:C\nCDEF|".into()),
            score_mode: Some(MusicScoreMode::Melody),
            ..asked(&golden)
        },
    ] {
        assert_ne!(song.bytes, model.generate_music(changed).await?.bytes);
    }
    let detailed = MusicGenerationRequest {
        response_format: AudioResponseFormat::Wav,
        score: Some("K:C\nCDEF|".into()),
        score_mode: None,
        details: true,
        ..asked(&golden)
    };
    let detailed = model.generate_music(detailed).await?;
    assert_eq!(detailed.content_type, "application/json");
    let detailed: MusicWithDetails = serde_json::from_slice(&detailed.bytes)?;
    assert_eq!(detailed.score.as_deref(), Some("K:C\nCDEF|"));
    assert_eq!(detailed.finish_reason, MusicFinishReason::Length);
    assert_eq!(detailed.duration, song.duration);
    assert!(BASE64_STANDARD.decode(detailed.audio)?.starts_with(b"RIFF"));

    let with = |change: fn(&mut MusicGenerationRequest)| {
        let mut request = asked(&golden);
        change(&mut request);
        request
    };
    for (request, message) in [
        (with(|r| r.lyrics = None), "`lyrics`"),
        (with(|r| r.prompt = " ".into()), "`prompt`"),
        (with(|r| r.score = Some("K:C\nC|".into())), "`score`"),
        (with(|r| r.max_duration = Some(361.0)), "`max_duration`"),
        (with(|r| r.max_duration = Some(0.0)), "`max_duration`"),
        (with(|r| r.max_duration = Some(f64::NAN)), "`max_duration`"),
        (with(|r| r.guidance_scale = Some(21.0)), "`guidance_scale`"),
        (with(|r| r.steps = Some(0)), "`steps`"),
        (
            with(|r| r.response_format = AudioResponseFormat::Mp3),
            "wav and pcm",
        ),
    ] {
        let refused = model.generate_music(request).await;
        let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
        assert!(refused.contains(message), "{refused}");
    }
    let unknown = model.music_generation_json(br#"{"prompt": "x", "voice": "y"}"#);
    let unknown = unknown.await.err().expect("a field songs do not have");
    assert!(unknown.to_string().contains("voice"), "{unknown}");
    let spoken = SpeechGenerationRequest::new("The tide turns.", AudioResponseFormat::Pcm);
    let spoken = model.generate_speech(spoken).await.err();
    let spoken = spoken.map(|err| err.to_string()).unwrap_or_default();
    assert!(spoken.contains("/v1/audio/music"), "{spoken}");
    Ok(())
}

// the end, the edges and one code with its latent
const LEAST_ROOM: usize = 5;

#[tokio::test]
async fn a_prompt_that_leaves_no_room_for_a_song_is_refused() -> anyhow::Result<()> {
    let golden = Golden::read()?;
    let dir = tempfile::tempdir()?;
    let path = checkpoint(&golden, dir.path())?;
    let reader = TextReader::load(&Path::new(&path).join(TOKENIZER))?;
    let positions = golden.config["max_position_embeddings"].as_u64();
    let positions = usize::try_from(positions.expect("a context"))?;
    let filling = |len: usize| -> anyhow::Result<String> {
        let mut lyrics = String::new();
        loop {
            let song = Song {
                lyrics: &lyrics,
                ..golden.song("off")
            };
            let read = reader.before_codes(&song, &[])?.len();
            anyhow::ensure!(read <= len, "no lyrics of {len} tokens");
            if read == len {
                return Ok(lyrics);
            }
            lyrics.push('7');
        }
    };
    let model = ModelBuilder::new(&path).with_force_cpu().build().await?;
    let with = |lyrics: String, codes: u32| MusicGenerationRequest {
        lyrics: Some(lyrics),
        max_duration: Some(f64::from(codes) / 25.0),
        ..asked(&golden)
    };
    let longest = positions - LEAST_ROOM;
    // one code, and as many as are left, each a part of its own
    for codes in [1, 5] {
        let song = model.generate_music(with(filling(longest)?, codes)).await?;
        let frames = codes as usize * 1920 - 64;
        assert_eq!(song.bytes.len(), frames * 2 * 2);
        assert_eq!(song.duration, frames as f64 / 48_000.0);
    }
    for len in longest + 1..=positions + 1 {
        let refused = model.music_generation(with(filling(len)?, 1)).await;
        let refused = refused.err().expect("a prompt too long");
        assert_eq!(refused.kind, ApiErrorKind::InvalidRequest, "{refused}");
        assert!(
            refused.to_string().contains("no room for a song"),
            "{refused}"
        );
        assert!(!model.generate_music(asked(&golden)).await?.bytes.is_empty());
    }
    Ok(())
}

// a song of this many steps would take the tiny model hours
const ENDLESS_STEPS: usize = 100_000_000;
const PATIENCE: Duration = Duration::from_secs(60);

#[tokio::test]
async fn a_dropped_or_canceled_song_leaves_the_engine_to_the_next() -> anyhow::Result<()> {
    let golden = Golden::read()?;
    let dir = tempfile::tempdir()?;
    let path = checkpoint(&golden, dir.path())?;
    let endless = SpeechGenerationSpec {
        steps: Some(ENDLESS_STEPS),
        ..Default::default()
    };
    let model = SpeechModelBuilder::new(&path, SpeechLoaderType::Yue2)
        .with_generation(endless)
        .with_force_cpu()
        .build()
        .await?;
    let long = MusicGenerationRequest {
        steps: None,
        ..asked(&golden)
    };
    let next = async || {
        let song = tokio::time::timeout(PATIENCE, model.generate_music(asked(&golden))).await;
        anyhow::Ok(song.map_err(|_| anyhow::anyhow!("the last song still runs"))??)
    };

    // long enough to be in the flow
    let dropped = model.generate_music(long.clone());
    let dropped = tokio::time::timeout(Duration::from_secs(1), dropped).await;
    assert!(dropped.is_err(), "the song ended");
    assert!(!next().await?.bytes.is_empty());

    let body = serde_json::to_vec(&long)?;
    let mut song = model.music_generation_stream_json(&body).await?;
    let early = tokio::time::timeout(Duration::from_secs(1), song.events.next()).await;
    assert!(early.is_err(), "the song ended: {early:?}");
    song.cancellation.cancel();
    let last = tokio::time::timeout(PATIENCE, song.events.next()).await?;
    let last: serde_json::Value = serde_json::from_str(&last.expect("a last event"))?;
    assert_eq!(last["event"], "canceled", "{last}");
    assert!(song.events.next().await.is_none());
    assert!(!next().await?.bytes.is_empty());

    let body = serde_json::to_vec(&asked(&golden))?;
    let mut song = model.music_generation_stream_json(&body).await?;
    let last = song.events.next().await.expect("an event");
    let last: serde_json::Value = serde_json::from_str(&last)?;
    assert_eq!(last["event"], "done", "{last}");
    assert_eq!(last["data"]["finish_reason"], "length");
    Ok(())
}
