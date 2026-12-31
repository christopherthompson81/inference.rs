//! Cohere Transcribe 2: a rotary conformer encoder under a grouped-query text decoder, prompted with the transcript's
//! style and the language (or asked to tell it), and two heads on the encoder that time the transcript's words.

mod align;
mod decoder;
mod encoder;
mod gguf_checkpoint;
mod heads;
mod layers;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference_audio::nemo::{NemoMel, NemoMelConfig};
use inference_nn::utils::tokenizer::tokenizer_from_file;
use inference_quant::{QuantMethod, ShardedSafeTensors, ShardedVarBuilder, linear_b};
use inference_tensor::cpu_fallback::ForwardScope;
use inference_tensor::nn::VarBuilder;
use inference_tensor::{DType, Device, Error, Result, Tensor};
use tokenizers::Tokenizer;

use crate::cohere_asr::chunks;
use crate::{TimedText, Transcription, TranscriptionOptions, parakeet};
use align::{Aligner, BoundaryLimits, ChunkScores, PlacedWord, WORD_START, is_unspaced};
use decoder::Decoder;
use encoder::Encoder;
pub use gguf_checkpoint::{LLAMA_CPP, SINGLE_FILE, is_cohere_asr_v2_gguf};
use heads::Heads;

pub const MODEL_TYPE: &str = "cohere_asr_v2";
/// The checkpoint's files beside its config, tokenizer and weights.
pub const PROCESSOR_CONFIG: &str = "processor_config.json";
pub const ALIGNMENT_TOKENIZER: &str = "alignment_tokenizer/tokenizer.json";

// `generation_config.json`'s `max_length`, the prompt included
const MAX_TOKENS: usize = 512;
const EOS: &str = "<|endoftext|>";
const PROMPT_START: [&str; 4] = [
    WORD_START,
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|pnc|>",
];
const AUTO_LANGUAGE: &str = "unklang";
const VERBATIM: &str = "verbatim";
// languages written without spaces between words: chunk texts join with none, and tokens are timed
const NO_SPACE_LANGUAGES: [&str; 2] = ["ja", "zh"];
// the features normalize over at least this many frames
const MIN_FRAMES: usize = 2;
const ENCODER: &str = "encoder";
const DECODER: &str = "transf_decoder._decoder";
const HEADS: &str = "aux_ctc";
const POINTWISE_CONVS: [&str; 2] = [
    ".conv.pointwise_conv1.weight",
    ".conv.pointwise_conv2.weight",
];

fn msg(e: impl std::fmt::Display) -> Error {
    Error::Msg(e.to_string())
}

/// Whether a `config.json` is Cohere Transcribe 2's.
pub fn is_cohere_asr_v2_config(config: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(config)
        .ok()
        .and_then(|v| v.get("model_type")?.as_str().map(|t| t == MODEL_TYPE))
        .unwrap_or(false)
}

#[derive(Debug, Clone, inference_json::FromJson)]
struct RopeParameters {
    rope_theta: f32,
}

#[derive(Debug, Clone, inference_json::FromJson)]
struct EncoderConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    rms_norm_eps: f64,
    rope_parameters: RopeParameters,
    conv_kernel_size: usize,
    subsampling_factor: usize,
    subsampling_conv_channels: usize,
    subsampling_conv_kernel_size: usize,
    subsampling_conv_stride: usize,
    num_mel_bins: usize,
    feed_forward_residual_scale: f64,
}

impl EncoderConfig {
    fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    fn rope_theta(&self) -> f32 {
        self.rope_parameters.rope_theta
    }
}

// the fields the shared subsampling reads
impl From<&EncoderConfig> for parakeet::EncoderConfig {
    fn from(cfg: &EncoderConfig) -> Self {
        Self {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_hidden_layers: cfg.num_hidden_layers,
            num_attention_heads: cfg.num_attention_heads,
            num_mel_bins: cfg.num_mel_bins,
            conv_kernel_size: cfg.conv_kernel_size,
            subsampling_conv_channels: cfg.subsampling_conv_channels,
            subsampling_conv_kernel_size: cfg.subsampling_conv_kernel_size,
            subsampling_conv_stride: cfg.subsampling_conv_stride,
            subsampling_factor: cfg.subsampling_factor,
            attention_bias: false,
            convolution_bias: true,
            scale_input: false,
            model_type: None,
            sliding_window: None,
            default_num_lookahead_tokens: None,
        }
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
struct DecoderConfig {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    rms_norm_eps: f64,
    rope_parameters: RopeParameters,
}

impl DecoderConfig {
    fn rope_theta(&self) -> f32 {
        self.rope_parameters.rope_theta
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
struct AlignmentConfig {
    word_timestamp_layer: usize,
    vocab_size: usize,
    word_boundary_layer: usize,
    hidden_size: usize,
    kernel_size: usize,
    word_boundary_dilations: Vec<usize>,
}

/// The release's `config.json`, the fields the model reads.
#[derive(Debug, Clone, inference_json::FromJson)]
struct Config {
    encoder_config: EncoderConfig,
    decoder_config: DecoderConfig,
    alignment_head_config: Option<AlignmentConfig>,
}

#[derive(Debug, Clone, inference_json::FromJson)]
struct FeatureConfig {
    feature_size: usize,
    sampling_rate: u32,
    n_fft: usize,
    win_length: usize,
    hop_length: usize,
    preemphasis: f32,
    max_audio_clip_s: f64,
    overlap_chunk_second: f64,
}

#[derive(Debug, Clone, inference_json::FromJson)]
struct PromptSlot {
    values: Vec<String>,
}

#[derive(Debug, Clone, inference_json::FromJson)]
struct PromptSlots {
    language: PromptSlot,
    transcript_mode: PromptSlot,
}

/// The release's `processor_config.json`.
#[derive(Debug, Clone, inference_json::FromJson)]
struct ProcessorConfig {
    feature_extractor: FeatureConfig,
    word_boundary_window_frames: usize,
    word_boundary_penalty: f64,
    word_boundary_min_duration_frames: usize,
    prompt_slots: PromptSlots,
}

impl ProcessorConfig {
    fn limits(&self) -> BoundaryLimits {
        BoundaryLimits {
            window: self.word_boundary_window_frames,
            penalty: self.word_boundary_penalty,
            min_duration: self.word_boundary_min_duration_frames,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CohereAsrV2Files {
    pub config: PathBuf,
    pub tokenizer: PathBuf,
    pub processor_config: PathBuf,
    /// The CTC head's tokenizer; without it the words are not timed.
    pub alignment_tokenizer: Option<PathBuf>,
    pub weights: Vec<PathBuf>,
}

struct Parts {
    config: Config,
    processor: ProcessorConfig,
    tokenizer: Tokenizer,
    alignment_tokenizer: Option<Tokenizer>,
    // the linears and norms as the file quantizes them: the encoder's and its bridge to the decoder, and the decoder's
    audio: ShardedVarBuilder,
    text: ShardedVarBuilder,
    // the convolutions and alignment heads, dense
    dense: VarBuilder<'static>,
}

struct Timing {
    heads: Heads,
    aligner: Aligner,
}

/// What a request asks of the decoder.
struct Prompt {
    // none where the model tells it
    language: Option<String>,
    tokens: Vec<u32>,
}

// one chunk of the audio encoded: what the decoder reads, and what the alignment heads do
struct EncodedChunk {
    output: Tensor,
    head_states: Vec<Tensor>,
    features: Tensor,
}

pub struct CohereAsrV2 {
    mel: NemoMel,
    encoder: Encoder,
    bridge: Arc<dyn QuantMethod>,
    decoder: Decoder,
    timing: Option<Timing>,
    tokenizer: Tokenizer,
    languages: Vec<String>,
    modes: Vec<String>,
    prompt_start: Vec<u32>,
    eos: u32,
    sample_rate: u32,
    chunk_samples: usize,
    search_samples: usize,
    device: Device,
    dtype: DType,
}

fn read_json<T: inference_json::FromJson>(path: &Path) -> Result<T> {
    let text =
        std::fs::read_to_string(path).map_err(|e| msg(format!("{}: {e}", path.display())))?;
    inference_json::from_str(&text).map_err(|e| msg(format!("{}: {e}", path.display())))
}

fn joins_unspaced(language: Option<&str>, text: &str) -> bool {
    match language {
        Some(language) => NO_SPACE_LANGUAGES.contains(&language),
        None => is_unspaced(text),
    }
}

impl CohereAsrV2 {
    pub fn load(files: &CohereAsrV2Files, device: &Device, dtype: DType) -> Result<Self> {
        let mut tensors = HashMap::new();
        for file in &files.weights {
            for (name, tensor) in inference_tensor::safetensors::load(file, &Device::Cpu)? {
                // the 1x1 convolutions run as the linears they are
                let tensor = match POINTWISE_CONVS.iter().any(|c| name.ends_with(c)) {
                    true => tensor.squeeze(2)?,
                    false => tensor,
                };
                tensors.insert(name, tensor);
            }
        }
        let dense = VarBuilder::from_tensors(tensors.clone(), dtype, device);
        let vb = ShardedSafeTensors::wrap(tensors, dtype, device.clone());
        let tokenizer = |path: &PathBuf| tokenizer_from_file(path).map_err(msg);
        Self::new(Parts {
            config: read_json(&files.config)?,
            processor: read_json(&files.processor_config)?,
            tokenizer: tokenizer(&files.tokenizer)?,
            alignment_tokenizer: files
                .alignment_tokenizer
                .as_ref()
                .map(tokenizer)
                .transpose()?,
            dense,
            audio: vb.clone(),
            text: vb,
        })
    }

    fn new(parts: Parts) -> Result<Self> {
        let Parts {
            config,
            processor,
            tokenizer,
            alignment_tokenizer,
            audio,
            text,
            dense,
        } = parts;
        let (device, dtype) = (audio.device().clone(), audio.dtype());
        let fe = &processor.feature_extractor;
        let encoder_config = &config.encoder_config;
        let samples = |s: f64| (s * f64::from(fe.sampling_rate)).round() as usize;
        let chunk_samples = samples(fe.max_audio_clip_s);
        let max_frames =
            (chunk_samples / fe.hop_length + 1).div_ceil(encoder_config.subsampling_factor);
        let timing = match (&config.alignment_head_config, alignment_tokenizer) {
            (Some(alignment), Some(labels)) => Some(Timing {
                heads: Heads::new(alignment, encoder_config, dense.pp(HEADS))?,
                aligner: Aligner::new(
                    tokenizer.clone(),
                    labels,
                    processor.limits(),
                    encoder_config.subsampling_factor,
                )?,
            }),
            _ => None,
        };
        let id = |token: &str| {
            tokenizer
                .token_to_id(token)
                .ok_or_else(|| msg(format!("the tokenizer has no `{token}`")))
        };
        let slots = processor.prompt_slots;
        Ok(Self {
            mel: NemoMel::new(NemoMelConfig {
                sample_rate: fe.sampling_rate,
                n_fft: fe.n_fft,
                win_length: fe.win_length,
                hop_length: fe.hop_length,
                n_mels: fe.feature_size,
                preemphasis: Some(fe.preemphasis),
                normalize: true,
                bf16_constants: false,
                reflect_pad: false,
            }),
            encoder: Encoder::new(
                encoder_config,
                max_frames,
                audio.pp(ENCODER),
                dense.pp(ENCODER),
            )?,
            decoder: Decoder::new(&config.decoder_config, MAX_TOKENS, text.pp(DECODER))?,
            bridge: linear_b(
                encoder_config.hidden_size,
                config.decoder_config.hidden_size,
                false,
                &None,
                audio.pp(DECODER).pp("encoder_bridge"),
            )?,
            timing,
            prompt_start: PROMPT_START
                .iter()
                .map(|t| id(t))
                .collect::<Result<Vec<_>>>()?,
            eos: id(EOS)?,
            languages: slots.language.values,
            modes: slots.transcript_mode.values,
            sample_rate: fe.sampling_rate,
            chunk_samples,
            search_samples: samples(fe.overlap_chunk_second),
            tokenizer,
            device,
            dtype,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Whether the checkpoint holds the heads that time words; llama.cpp's conversion leaves them out.
    pub fn times_words(&self) -> bool {
        self.timing.is_some()
    }

    // the request's language as one of the model's codes
    fn language(&self, options: &TranscriptionOptions) -> Result<Option<String>> {
        let Some(language) = options.language.as_deref() else {
            return Ok(None);
        };
        let code = language.split(['-', '_']).next().unwrap_or(language);
        match self.languages.iter().find(|l| l.eq_ignore_ascii_case(code)) {
            Some(known) => Ok(Some(known.clone())),
            // an identifier's guess outside the model's languages leaves it to the model
            None if options.language_identified => Ok(None),
            None => Err(msg(format!(
                "Cohere Transcribe 2 does not transcribe language `{language}`; it takes {}",
                self.languages.join(", ")
            ))),
        }
    }

    fn prompt(&self, options: &TranscriptionOptions) -> Result<Prompt> {
        let language = self.language(options)?;
        let mode = options.transcript_mode.as_deref().unwrap_or(VERBATIM);
        if !self.modes.iter().any(|m| m == mode) {
            return Err(msg(format!(
                "`{mode}` is not a transcript mode of Cohere Transcribe 2; it takes {}",
                self.modes.join(", ")
            )));
        }
        let mut tokens = self.prompt_start.clone();
        for name in [mode, language.as_deref().unwrap_or(AUTO_LANGUAGE)] {
            let token = format!("<|{name}|>");
            tokens.push(
                self.tokenizer
                    .token_to_id(&token)
                    .ok_or_else(|| msg(format!("the tokenizer has no `{token}`")))?,
            );
        }
        Ok(Prompt { language, tokens })
    }

    // the `(start, end)` sample spans of 16 kHz `pcm` encoded alone, a last one too short to have features left out
    fn chunks(&self, pcm: &[f32]) -> Vec<(usize, usize)> {
        let mut spans = chunks(pcm, self.chunk_samples, self.search_samples);
        let hop = self.mel.config().hop_length;
        if spans.len() > 1 {
            spans.retain(|(start, end)| end - start >= MIN_FRAMES * hop);
        }
        spans
    }

    fn encode(&self, pcm: &[f32]) -> Result<EncodedChunk> {
        let (features, frames) = self.mel.features(pcm).map_err(msg)?;
        let n_mels = self.mel.config().n_mels;
        let features = Tensor::from_vec(features, (1, frames, n_mels), &self.device)?;
        let keep: &[usize] = match &self.timing {
            Some(timing) => timing.heads.layers(),
            None => &[],
        };
        let encoded = self
            .encoder
            .forward(&features.to_dtype(self.dtype)?, keep)?;
        Ok(EncodedChunk {
            output: self.bridge.forward(&encoded.output)?,
            head_states: encoded.blocks,
            features,
        })
    }

    // greedy token ids after `prompt`, end of text excluded
    fn decode(&self, chunk: &EncodedChunk, prompt: &[u32]) -> Result<Vec<u32>> {
        let mut cache = self.decoder.cache(&chunk.output)?;
        let budget = self.decoder.max_tokens() - prompt.len();
        let mut step = prompt.to_vec();
        let mut ids = Vec::new();
        while ids.len() < budget {
            let logits = self.decoder.forward(&step, &mut cache)?;
            let token = logits.get(logits.dim(0)? - 1)?.argmax(0)?;
            let token = ForwardScope::outside(|| token.to_scalar::<u32>())?;
            if token == self.eos {
                break;
            }
            ids.push(token);
            step = vec![token];
        }
        Ok(ids)
    }

    /// Transcribes mono `pcm` at `sample_rate`; audio past a chunk (35 s) is cut at quiet points into chunks, each
    /// decoded alone and their texts joined.
    pub fn transcribe(
        &self,
        pcm: &[f32],
        sample_rate: u32,
        options: &TranscriptionOptions,
    ) -> Result<Transcription> {
        if options.translate {
            return Err(msg(
                "Cohere Transcribe 2 transcribes; it does not translate",
            ));
        }
        if options.beam_size.is_some_and(|b| b > 1) {
            return Err(msg(
                "Cohere Transcribe 2 decodes greedily; it has no beam search",
            ));
        }
        let prompt = self.prompt(options)?;
        let language = prompt.language.as_deref();
        let pcm =
            inference_audio::mel::resample(pcm, sample_rate, self.sample_rate).map_err(msg)?;
        let mut texts: Vec<String> = Vec::new();
        let mut words = Vec::new();
        for (start, end) in self.chunks(&pcm) {
            let chunk = self.encode(&pcm[start..end])?;
            let ids = self.decode(&chunk, &prompt.tokens)?;
            let text = self.tokenizer.decode(&ids, true).map_err(msg)?;
            let text = text.trim();
            if text.is_empty() {
                continue;
            }
            if self.timing.is_some() {
                let unspaced = joins_unspaced(language, text);
                words.extend(self.time(text, unspaced, &[chunk], start)?);
            }
            texts.push(text.to_string());
        }
        let separator = match joins_unspaced(language, &texts.concat()) {
            true => "",
            false => " ",
        };
        Ok(Transcription {
            segments: Vec::new(),
            text: texts.join(separator),
            tokens: Vec::new(),
            words,
            duration: pcm.len() as f64 / f64::from(self.sample_rate),
            language: prompt.language,
            spoken: None,
        })
    }

    /// Times the words of `transcript`, what mono `pcm` at `sample_rate` says; none without the alignment heads.
    pub fn align(
        &self,
        pcm: &[f32],
        sample_rate: u32,
        transcript: &str,
        language: Option<&str>,
    ) -> Result<Option<Vec<TimedText>>> {
        if self.timing.is_none() {
            return Ok(None);
        }
        let language = self.language(&TranscriptionOptions {
            language: language.map(str::to_string),
            ..Default::default()
        })?;
        let unspaced = joins_unspaced(language.as_deref(), transcript);
        let pcm =
            inference_audio::mel::resample(pcm, sample_rate, self.sample_rate).map_err(msg)?;
        let chunks = self
            .chunks(&pcm)
            .into_iter()
            .map(|(start, end)| self.encode(&pcm[start..end]))
            .collect::<Result<Vec<_>>>()?;
        self.time(transcript.trim(), unspaced, &chunks, 0).map(Some)
    }

    // `text`'s words over `chunks`, the first starting at sample `start` of the audio
    fn time(
        &self,
        text: &str,
        unspaced: bool,
        chunks: &[EncodedChunk],
        start: usize,
    ) -> Result<Vec<TimedText>> {
        let Some(Timing { heads, aligner }) = &self.timing else {
            return Ok(Vec::new());
        };
        let words = aligner.words(text, unspaced)?;
        let classes = aligner.classes(&words);
        let scores = chunks
            .iter()
            .map(|chunk| heads.scores(&chunk.head_states, &chunk.features, &classes))
            .collect::<Result<Vec<ChunkScores>>>()?;
        let total = scores.iter().map(|s| s.frames).sum();
        let placed: Vec<PlacedWord> = aligner.place(words, &classes, &scores);
        let frames_per_second = f64::from(self.sample_rate) / self.mel.config().hop_length as f64;
        let offset = start as f64 / f64::from(self.sample_rate);
        // times are whole frames: rounding to milliseconds only removes float noise
        let seconds =
            |frame: usize| ((offset + frame as f64 / frames_per_second) * 1000.).round() / 1000.;
        Ok(aligner
            .joined(placed, total)?
            .into_iter()
            .map(|(text, start, end)| TimedText {
                text,
                start: seconds(start),
                end: seconds(end),
            })
            .collect())
    }
}

/// The files of a checkpoint directory in the release's layout.
pub fn files_in(dir: &Path) -> CohereAsrV2Files {
    let alignment = dir.join(ALIGNMENT_TOKENIZER);
    CohereAsrV2Files {
        config: dir.join("config.json"),
        tokenizer: dir.join("tokenizer.json"),
        processor_config: dir.join(PROCESSOR_CONFIG),
        alignment_tokenizer: alignment.is_file().then_some(alignment),
        weights: vec![dir.join("model.safetensors")],
    }
}
