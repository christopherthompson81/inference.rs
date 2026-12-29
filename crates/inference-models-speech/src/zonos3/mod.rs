//! ZONOS3-Mini (`Zyphra/ZONOS3-Mini`): a small mixture of experts over text and delayed frames of codec codes, which speaks
//! in the voice of an embedding or of a clip's own codes, and ZAC-1 (`Zyphra/ZAC-1`), its codec.

mod backbone;
mod codec;
mod config;
mod encoder;
mod speaker;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use inference_audio::mel::resample;
use inference_nn::prompt_text::{PromptPiece, encode_prompt_pieces};
use inference_nn::utils::tokenizer::tokenizer_from_file;
use inference_quant::{ShardedSafeTensors, ShardedVarBuilder};
use inference_tensor::{DType, Device, Result, Tensor, safetensors};
use rand::SeedableRng;
use rand_isaac::Isaac64Rng;
use tokenizers::Tokenizer;

use backbone::Backbone;
pub use backbone::Cache;
pub use codec::Codec;
pub use config::{
    ConditionEdges, MODEL_TYPE, ProcessorConfig, VoicePrompt, ZacConfig, Zonos3Config,
    Zonos3Sampling,
};
pub use encoder::Encoder;
use speaker::SpeakerEncoder;

use crate::utils::{penalize, sample_token};
use crate::{
    OptionUse, SpeechCapabilities, SpeechGenerationOutput, SpeechOptions, SpeechReference,
};

pub const CONFIG: &str = "config.json";
pub const WEIGHTS: &str = "model.safetensors";
pub const TOKENIZER: &str = "tokenizer.json";
pub const PROCESSOR: &str = "processor_config.json";
/// What a repo must hold beside its config.
pub const FILES: [&str; 3] = [WEIGHTS, TOKENIZER, PROCESSOR];
/// The folder of a checkpoint's voices, each its codes and its embedding.
pub const VOICES_DIR: &str = "voices";
/// The codec's repo, or its folder beside a local checkpoint, with a config and weights named as the model's.
pub const CODEC_REPO: &str = "Zyphra/ZAC-1";
pub const CODEC_DIR: &str = "ZAC-1";

const TEXT_START: &str = "<|zonos_bos|>";
const TEXT_END: &str = "<|zonos_eos|>";
const CONDITIONS: [&str; 3] = ["loudness", "fmax", "speaking_rate"];
const UNKNOWN: &str = "unknown";
/// Ten minutes, the most that the model speaks at once.
pub const MAX_FRAMES: usize = 9000;
// frames of silence that the speech goes on from
const SILENCE: usize = 3;
// UTF-8 bytes a second of the slowest speech, and frames spared for what is written shorter than it is said
const SLOWEST_BYTES: usize = 3;
const SPARE_FRAMES: usize = 150;
const SHORTEST_CLIP_SECONDS: f32 = 0.5;
const LONGEST_CLIP_SECONDS: usize = 60;
const SPEEDS: std::ops::RangeInclusive<f32> = 0.5..=2.0;

/// Whose voice speaks, before the text.
#[derive(Clone, Debug)]
pub enum Voice {
    /// A clip's frames, a code for each codebook.
    Codes(Vec<Vec<u32>>),
    /// `(1, width)`.
    Embedding(Tensor),
}

/// What the model reads before it speaks.
#[derive(Clone, Debug)]
pub struct Prompt {
    pub voice: Option<Voice>,
    /// The conditions' tokens and the text between its marks.
    pub ids: Vec<u32>,
}

type HeardClip = (Arc<SpeechReference>, Vec<Vec<u32>>);

pub struct Zonos3 {
    backbone: Backbone,
    speaker: SpeakerEncoder,
    codec: Codec,
    codec_weights: PathBuf,
    // the clip heard last, with its codes: a request often comes again with the same one
    heard: Mutex<Option<HeardClip>>,
    tokenizer: Tokenizer,
    voices: BTreeMap<String, PathBuf>,
    processor: ProcessorConfig,
    cfg: Zonos3Config,
    device: Device,
}

fn weights(path: &Path, dtype: DType, device: &Device) -> Result<ShardedVarBuilder> {
    // SAFETY: the weights are read-only for the model's life; a file changed underneath it is undefined
    unsafe { ShardedSafeTensors::sharded(&[path], dtype, device, None, Arc::new(|_| true)) }
}

/// `frames` with each codebook a frame later than the one before it, `padding` in the gaps.
fn delayed(frames: &[Vec<u32>], padding: u32) -> Vec<Vec<u32>> {
    let Some(codebooks) = frames.first().map(Vec::len) else {
        return Vec::new();
    };
    let code = |row: usize, j: usize| row.checked_sub(j).and_then(|i| frames.get(i));
    (0..frames.len() + codebooks - 1)
        .map(|row| {
            (0..codebooks)
                .map(|j| code(row, j).map_or(padding, |frame| frame[j]))
                .collect()
        })
        .collect()
}

/// The whole frames of delayed `rows` before the first that has `end`.
pub fn undelayed(rows: &[Vec<u32>], end: u32) -> Vec<Vec<u32>> {
    let codebooks = rows.first().map_or(1, Vec::len);
    let whole = (rows.len() + 1).saturating_sub(codebooks);
    let ends = rows.iter().enumerate().flat_map(|(i, row)| {
        let ends = row.iter().enumerate().filter(|&(_, &code)| code == end);
        ends.map(move |(j, _)| i.saturating_sub(j))
    });
    let len = ends.min().unwrap_or(whole).min(whole);
    (0..len)
        .map(|i| (0..codebooks).map(|j| rows[i + j][j]).collect())
        .collect()
}

impl Zonos3 {
    /// A checkpoint's directory, its codec's, and the files of its voices.
    pub fn load(
        dir: &Path,
        codec: &Path,
        voices: &[PathBuf],
        dtype: DType,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let cfg = Zonos3Config::from_json(&std::fs::read_to_string(dir.join(CONFIG))?)?;
        let processor = serde_json::from_str(&std::fs::read_to_string(dir.join(PROCESSOR))?)?;
        let codec_cfg = ZacConfig::from_json(&std::fs::read_to_string(codec.join(CONFIG))?)?;
        anyhow::ensure!(
            codec_cfg.num_codebooks == cfg.num_codebooks,
            "the codec has {} codebooks and the model speaks {}",
            codec_cfg.num_codebooks,
            cfg.num_codebooks
        );
        let (path, codec_weights) = (dir.join(WEIGHTS), codec.join(WEIGHTS));
        let voices = voices
            .iter()
            .filter_map(|path| Some((path.file_stem()?.to_str()?.to_lowercase(), path.clone())))
            .collect();
        Ok(Self {
            backbone: Backbone::new(&cfg, &weights(&path, dtype, device)?)?,
            speaker: SpeakerEncoder::new(
                &cfg.speaker_encoder_config,
                &weights(&path, DType::F32, device)?.pp("speaker_encoder"),
            )?,
            codec: Codec::new(
                &codec_cfg,
                MAX_FRAMES + SILENCE,
                &weights(&codec_weights, DType::F32, device)?,
            )?,
            codec_weights,
            heard: Mutex::new(None),
            tokenizer: tokenizer_from_file(&dir.join(TOKENIZER))?,
            voices,
            processor,
            cfg,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn config(&self) -> &Zonos3Config {
        &self.cfg
    }

    pub fn codec(&self) -> &Codec {
        &self.codec
    }

    /// What a request may ask of this checkpoint.
    pub fn capabilities(&self) -> SpeechCapabilities {
        SpeechCapabilities {
            voice: OptionUse::optional_if(!self.voices.is_empty()),
            voices: self.voices.keys().cloned().collect(),
            default_voice: None,
            blends_voices: false,
            invents_voice: true,
            languages: Vec::new(),
            reference_audio: OptionUse::Optional,
            reference_text: OptionUse::Unused,
            instructions: OptionUse::Unused,
            instruction_tags: Vec::new(),
            speed: true,
            seed: true,
        }
    }

    /// Checks a request's options without generating.
    pub fn validate(&self, options: &SpeechOptions) -> anyhow::Result<()> {
        anyhow::ensure!(
            options.phonemes.is_none(),
            "ZONOS3 speaks `input` text; it does not take `phonemes`"
        );
        anyhow::ensure!(
            options.language.is_none(),
            "ZONOS3 tells the language from the text; it does not take `language`"
        );
        anyhow::ensure!(
            options.instructions.is_none(),
            "ZONOS3 takes no `instructions`; pick a `voice` or give a `reference_audio`"
        );
        anyhow::ensure!(
            options.speed.is_none_or(|speed| SPEEDS.contains(&speed)),
            "ZONOS3 speaks at a `speed` of {} to {}",
            SPEEDS.start(),
            SPEEDS.end()
        );
        if let Some(clip) = &options.reference {
            #[allow(clippy::cast_precision_loss)]
            let seconds = clip.pcm.len() as f32 / clip.sample_rate as f32;
            anyhow::ensure!(
                seconds >= SHORTEST_CLIP_SECONDS,
                "ZONOS3 needs a reference clip of half a second or more, not {seconds:.2}"
            );
        } else if let Some(name) = &options.voice {
            self.voice_path(name)?;
        }
        Ok(())
    }

    fn voice_path(&self, name: &str) -> anyhow::Result<&PathBuf> {
        self.voices.get(&name.to_lowercase()).ok_or_else(|| {
            let names = self.voices.keys().map(String::as_str).collect::<Vec<_>>();
            anyhow::anyhow!(
                "unknown ZONOS3 voice `{name}`; this checkpoint has {}",
                names.join(", ")
            )
        })
    }

    /// One of the checkpoint's own voices.
    pub fn voice(&self, name: &str, prompt: VoicePrompt) -> anyhow::Result<Voice> {
        let mut tensors = safetensors::load(self.voice_path(name)?, &self.device)?;
        let mut part = |part: &str| {
            let tensor = tensors.remove(part);
            tensor.ok_or_else(|| anyhow::anyhow!("the voice `{name}` has no `{part}`"))
        };
        Ok(match prompt {
            VoicePrompt::Codes => {
                Voice::Codes(part("codes")?.to_dtype(DType::U32)?.to_vec2::<u32>()?)
            }
            VoicePrompt::Embedding => Voice::Embedding(part("embedding")?.unsqueeze(0)?),
        })
    }

    /// The speaker's embedding `(1, width)` of a clip.
    pub fn embedded(&self, clip: &SpeechReference) -> Result<Tensor> {
        let most = LONGEST_CLIP_SECONDS * clip.sample_rate as usize;
        let samples = &clip.pcm[..clip.pcm.len().min(most)];
        self.speaker.embed(samples, clip.sample_rate)
    }

    /// The codec's encoder, several times the size of the rest and only for clips, so it is loaded when one is heard.
    pub fn encoder(&self) -> Result<Encoder> {
        let vb = weights(&self.codec_weights, DType::F32, &self.device)?;
        Encoder::new(self.codec.config(), &vb.pp("encoder"))
    }

    /// The frames of a clip, a code for each codebook.
    pub fn encoded(&self, clip: &Arc<SpeechReference>) -> anyhow::Result<Vec<Vec<u32>>> {
        let mut heard = self.heard.lock().unwrap_or_else(|err| err.into_inner());
        if let Some((last, codes)) = heard.as_ref()
            && last == clip
        {
            return Ok(codes.clone());
        }
        let cfg = self.codec.config();
        let rate = u32::try_from(cfg.sampling_rate)?;
        let mut samples = resample(&clip.pcm, clip.sample_rate, rate)?.into_owned();
        samples.truncate(self.processor.reference_max_frames * cfg.hop());
        let codes = self.encoder()?.encode(&samples, &self.codec.quantizer)?;
        *heard = Some((clip.clone(), codes.clone()));
        Ok(codes)
    }

    fn condition(&self, name: &str, value: Option<f32>) -> anyhow::Result<u32> {
        let edges = &self.processor.condition_edges;
        let edges = match name {
            "loudness" => &edges.loudness,
            "fmax" => &edges.fmax,
            _ => &edges.speaking_rate,
        };
        let bucket = value.map_or(UNKNOWN.to_string(), |value| {
            edges.partition_point(|&edge| edge <= value).to_string()
        });
        let token = format!("<|{name}_{bucket}|>");
        self.tokenizer
            .token_to_id(&token)
            .ok_or_else(|| anyhow::anyhow!("ZONOS3's tokenizer has no `{token}`"))
    }

    /// `text` after what `sampling` asks of the speech.
    pub fn text_ids(&self, text: &str, sampling: &Zonos3Sampling) -> anyhow::Result<Vec<u32>> {
        let values = [sampling.loudness, sampling.fmax, sampling.speaking_rate];
        let conditions = CONDITIONS.into_iter().zip(values);
        let mut ids = conditions
            .map(|(name, value)| self.condition(name, value))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let pieces = [
            PromptPiece::Engine(TEXT_START),
            PromptPiece::Text(text),
            PromptPiece::Engine(TEXT_END),
        ];
        ids.extend(encode_prompt_pieces(&self.tokenizer, &pieces)?);
        Ok(ids)
    }

    /// `prompt` without its voice and what it asks of the speech, which guidance leads away from.
    pub fn unconditional(&self, prompt: &Prompt) -> anyhow::Result<Prompt> {
        let mut ids = CONDITIONS
            .into_iter()
            .map(|name| self.condition(name, None))
            .collect::<anyhow::Result<Vec<_>>>()?;
        ids.extend(&prompt.ids[CONDITIONS.len()..]);
        Ok(Prompt { voice: None, ids })
    }

    /// The delayed frames of silence that every prompt ends with.
    pub fn silence(&self) -> Vec<Vec<u32>> {
        let frames = vec![self.cfg.silence_frame.clone(); SILENCE];
        let mut rows = delayed(&frames, self.cfg.audio_stream_bos_id);
        rows.truncate(SILENCE);
        rows
    }

    /// The first frame's logits `(codebooks, ids)`, and what the model keeps of `prompt`.
    pub fn read(&self, prompt: &Prompt) -> Result<(Tensor, Cache)> {
        let mut rows = Vec::with_capacity(3);
        match &prompt.voice {
            Some(Voice::Codes(codes)) => {
                let codes = &codes[..codes.len().min(self.processor.reference_max_frames)];
                let codes = delayed(codes, self.cfg.audio_stream_bos_id);
                rows.push(self.backbone.embed_frames(&codes)?);
            }
            Some(Voice::Embedding(embedding)) => rows.push(self.backbone.embed_speaker(embedding)?),
            None => {}
        }
        rows.push(self.backbone.embed_text(&prompt.ids)?);
        rows.push(self.backbone.embed_frames(&self.silence())?);
        let mut cache = self.backbone.cache()?;
        let logits = self.backbone.read(&Tensor::cat(&rows, 1)?, &mut cache)?;
        Ok((logits, cache))
    }

    /// The logits of the frame after `frame`, a delayed row.
    pub fn step(&self, frame: &[u32], cache: &mut Cache) -> Result<Tensor> {
        let rows = self.backbone.embed_frames(&[frame.to_vec()])?;
        self.backbone.read(&rows, cache)
    }

    fn sampled(
        &self,
        mut logits: Vec<Vec<f32>>,
        spoken: &[Vec<u32>],
        sampling: &Zonos3Sampling,
        rng: &mut Isaac64Rng,
    ) -> Vec<u32> {
        let recent = &spoken[spoken.len().saturating_sub(sampling.repetition_window)..];
        let codes = u32::try_from(self.cfg.codebook_size).unwrap_or(u32::MAX);
        let draw = |(j, logits): (usize, &mut Vec<f32>)| {
            let past_codes = logits.iter_mut().enumerate().skip(self.cfg.codebook_size);
            for (_, logit) in
                past_codes.filter(|&(id, _)| id != self.cfg.audio_stream_eos_id as usize)
            {
                *logit = f32::NEG_INFINITY;
            }
            if sampling.repetition_penalty > 1.0 && j < sampling.repetition_codebooks {
                let mut seen = recent.iter().map(|row| row[j]).collect::<Vec<_>>();
                seen.retain(|&code| code < codes);
                seen.sort_unstable();
                seen.dedup();
                penalize(logits, &seen, sampling.repetition_penalty);
            }
            let Zonos3Sampling {
                temperature,
                top_k,
                top_p,
                ..
            } = *sampling;
            sample_token(logits, temperature, top_k, top_p, rng)
        };
        logits.iter_mut().enumerate().map(draw).collect()
    }

    /// The delayed rows spoken after `prompt`, at most `most`.
    pub fn spoken(
        &self,
        prompt: &Prompt,
        most: usize,
        sampling: &Zonos3Sampling,
        rng: &mut Isaac64Rng,
    ) -> anyhow::Result<Vec<Vec<u32>>> {
        let (mut logits, mut cache) = self.read(prompt)?;
        let guidance = f64::from(sampling.guidance_scale);
        let mut unguided = (guidance != 1.0)
            .then(|| anyhow::Ok(self.read(&self.unconditional(prompt)?)?))
            .transpose()?;
        let room = self.cfg.max_position_embeddings - cache.len();
        let most = most.min(sampling.max_frames).min(room);
        let mut rows: Vec<Vec<u32>> = Vec::new();
        // the other codebooks of the last frame come after the first end
        let mut left = None;
        while rows.len() < most && left != Some(0) {
            if let Some(row) = rows.last() {
                logits = self.step(row, &mut cache)?;
                if let Some((logits, cache)) = &mut unguided {
                    *logits = self.step(row, cache)?;
                }
            }
            let guided = match &unguided {
                Some((without, _)) => (without + ((&logits - without)? * guidance)?)?,
                None => logits.clone(),
            };
            let row = self.sampled(guided.to_vec2::<f32>()?, &rows, sampling, rng);
            left = match left {
                Some(left) => Some(left - 1),
                None => row
                    .contains(&self.cfg.audio_stream_eos_id)
                    .then_some(self.cfg.num_codebooks),
            };
            rows.push(row);
        }
        if left.is_none() {
            tracing::warn!("ZONOS3 ran to its length limit without ending the speech");
        }
        Ok(rows)
    }

    /// The samples of delayed rows spoken after the silence.
    pub fn samples(&self, rows: &[Vec<u32>]) -> Result<Vec<f32>> {
        let rows = [&self.silence(), rows].concat();
        let frames = undelayed(&rows, self.cfg.audio_stream_eos_id);
        if frames.len() <= SILENCE {
            return Ok(Vec::new());
        }
        let mut samples = self.codec.decode(&frames)?;
        self.limit(&mut samples);
        Ok(samples)
    }

    /// Leaves headroom, and bends what still comes near full scale.
    fn limit(&self, samples: &mut [f32]) {
        let of_decibels = |decibels: f32| 10f32.powf(decibels / 20.0);
        let gain = of_decibels(-self.processor.headroom_db);
        let knee = of_decibels(self.processor.output_limit_dbfs);
        let above = 1.0 - knee;
        for sample in samples {
            *sample *= gain;
            let size = sample.abs();
            if size > knee {
                *sample = (knee + above * ((size - knee) / above).tanh()).copysign(*sample);
            }
        }
    }

    /// The prompt of a request.
    pub fn prompt(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &Zonos3Sampling,
    ) -> anyhow::Result<Prompt> {
        let mut sampling = *sampling;
        if let Some(speed) = options.speed.filter(|&speed| speed != 1.0) {
            let edges = &self.processor.condition_edges.speaking_rate;
            let rate = sampling.speaking_rate.unwrap_or(edges[edges.len() / 2]);
            sampling.speaking_rate = Some(rate * speed);
        }
        let voice = match (&options.reference, &options.voice) {
            (Some(clip), _) => Some(match sampling.voice_prompt {
                VoicePrompt::Codes => Voice::Codes(self.encoded(clip)?),
                VoicePrompt::Embedding => Voice::Embedding(self.embedded(clip)?),
            }),
            (None, Some(name)) => Some(self.voice(name, sampling.voice_prompt)?),
            (None, None) => None,
        };
        Ok(Prompt {
            voice,
            ids: self.text_ids(text, &sampling)?,
        })
    }

    pub fn generate(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &Zonos3Sampling,
        seed: u64,
    ) -> anyhow::Result<SpeechGenerationOutput> {
        self.validate(options)?;
        anyhow::ensure!(sampling.max_frames > 0, "no frames were asked for");
        let text = text.trim();
        anyhow::ensure!(!text.is_empty(), "there is no text to speak");
        let prompt = self.prompt(text, options, sampling)?;
        let frame_rate = self.codec.config().frame_rate;
        let most = text.len() * frame_rate / SLOWEST_BYTES + SPARE_FRAMES;
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        let rows = self.spoken(&prompt, most.min(MAX_FRAMES), sampling, &mut rng)?;
        Ok(SpeechGenerationOutput {
            pcm: Arc::new(self.samples(&rows)?),
            rate: self.codec.config().sampling_rate,
            channels: 1,
            words: None,
        })
    }
}
