//! LFM2-Audio as a speaker: LFM2 writes audio frames after `<|audio_start|>`, the depthformer spells each frame's eight
//! codes, and a codec turns the frames into samples: LiquidAI's detokenizer, a small LFM2 with an inverse STFT, for
//! LFM2.5-Audio, and Mimi for the release before.

use inference_nn::utils::tokenizer::tokenizer_from_file;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use inference_models_speech::{
    Lfm2AudioSampling, SpeechGenerationOutput, SpeechOptions, kokoro::dsp::istft_same, mimi,
    utils::sample_token,
};
use inference_nn::{
    device_map::DummyDeviceMapper,
    loaders::{AUDIO_DETOKENIZER_KEY, MIMI_FILE, audio_detokenizer_beside},
    prompt_text::{PromptPiece, encode_prompt_pieces},
};
use inference_quant::{ShardedSafeTensors, ShardedVarBuilder};
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};
use rand::SeedableRng;
use rand_isaac::Isaac64Rng;
use tokenizers::Tokenizer;

use crate::{
    layers::RmsNorm,
    lfm2,
    lfm2_bidirectional::{CausalState, HF_NAMES, LayerShape, Trunk, config_shapes},
};

/// What a repo must hold beside `config.json` and an audio detokenizer.
pub const FILES: [&str; 2] = [WEIGHTS, TOKENIZER];
const CONFIG: &str = "config.json";
const WEIGHTS: &str = "model.safetensors";
const TOKENIZER: &str = "tokenizer.json";
const TEXT: &str = "lfm";
pub(super) const SAMPLE_RATE: usize = 24_000;
const HOP: usize = 320;
/// The detokenizer's positions for a frame of codes.
const UPSAMPLE: usize = 6;
/// Frames of a finished recording run through the codec at once; its state carries over between them.
const CODEC_FRAMES: usize = 85;
/// A sample is whole once the frames of the spectrogram that overlap it, this many before its own, are in.
const OVERLAP: usize = 3;
/// A codebook's codes; one more ends the audio.
pub(crate) const CODES: usize = 2048;
const AUDIO_END: u32 = 2048;
// the package builds the depthformer with these whatever the config says
const DEPTH_HEADS: usize = 32;
const DEPTH_KV_HEADS: usize = 8;
const DEPTH_ROPE_THETA: f32 = 1e6;
const DEPTH_NORM_EPS: f64 = 1e-5;
pub(super) const AUDIO_START: &str = "<|audio_start|>";
const TURN_END: &str = "<|im_end|>";
/// The voices the model was trained to speak in, as its system prompt names them.
pub const VOICES: [&str; 4] = ["US male", "US female", "UK male", "UK female"];

#[derive(Clone, Debug, inference_json::FromJson)]
struct DepthformerConfig {
    layers: usize,
    dim: usize,
}

#[derive(Clone, Debug, inference_json::FromJson)]
pub(super) struct SpeechConfig {
    codebooks: usize,
    depthformer: DepthformerConfig,
    lfm: lfm2::Config,
}

#[derive(Clone, Debug, inference_json::FromJson)]
struct DetokenizerConfig {
    sliding_window: usize,
    output_size: usize,
}

impl SpeechConfig {
    pub(super) fn vocab_size(&self) -> usize {
        self.lfm.vocab_size
    }
}

/// Audio frames, a code per codebook each.
pub type Frames = Vec<Vec<u32>>;

fn trunk<'a>(
    shapes: impl Iterator<Item = LayerShape<'a>>,
    layers: &ShardedVarBuilder,
    norm: Option<ShardedVarBuilder>,
) -> Result<Trunk> {
    let mapper = Box::new(DummyDeviceMapper {
        nm_device: layers.device().clone(),
    });
    Trunk::new(shapes, &HF_NAMES, layers, norm, mapper, false)
}

/// One codebook of the depthformer: its codes' embeddings, which are its head too.
struct Codebook {
    codes: Tensor,
    norm: RmsNorm,
}

/// Spells a frame's codes one codebook at a time, each reading the ones before.
struct Depthformer {
    from_text: Linear,
    trunk: Trunk,
    codebooks: Vec<Codebook>,
    dim: usize,
}

impl Depthformer {
    fn new(cfg: &SpeechConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let DepthformerConfig { layers, dim } = cfg.depthformer;
        let out = cfg.codebooks * dim;
        let from_text = Linear::new(
            vb.pp("depth_linear")
                .get((out, cfg.lfm.hidden_size), "weight")?,
            Some(vb.pp("depth_linear").get(out, "bias")?),
        );
        // LFM2's attention layers but for the names, q, k and v in one matrix, and RoPE over adjacent pairs
        let head_dim = dim / DEPTH_HEADS;
        let kv_dim = DEPTH_KV_HEADS * head_dim;
        let mut tensors = HashMap::new();
        let mut intermediate_size = 0;
        for i in 0..layers {
            let from = vb.pp("depthformer").pp("layers").pp(i);
            let mut keep =
                |to: &str, tensor: Tensor| tensors.insert(format!("{i}.{to}.weight"), tensor);
            for name in ["operator_norm", "ffn_norm"] {
                keep(name, from.get(dim, &format!("{name}.weight"))?);
            }
            for name in ["feed_forward.w1", "feed_forward.w2", "feed_forward.w3"] {
                let weight = from.get_unchecked(&format!("{name}.weight"))?;
                intermediate_size = weight.elem_count() / dim;
                keep(name, weight);
            }
            let operator = from.pp("operator");
            let qkv = operator.get((dim + 2 * kv_dim, dim), "qkv_proj.weight")?;
            keep("self_attn.q_proj", qkv.narrow(0, 0, dim)?);
            keep("self_attn.k_proj", qkv.narrow(0, dim, kv_dim)?);
            keep("self_attn.v_proj", qkv.narrow(0, dim + kv_dim, kv_dim)?);
            keep(
                "self_attn.out_proj",
                operator.get((dim, dim), "out_proj.weight")?,
            );
            for name in ["q_layernorm", "k_layernorm"] {
                let norm = operator.get(head_dim, &format!("bounded_attention.{name}.weight"))?;
                keep(&format!("self_attn.{name}"), norm);
            }
        }
        let shapes = (0..layers).map(|_| LayerShape {
            width: dim,
            heads: DEPTH_HEADS,
            kv_heads: Some(DEPTH_KV_HEADS),
            intermediate_size,
            rope_theta: DEPTH_ROPE_THETA,
            is_gptx: false,
            max_positions: cfg.codebooks,
            norm_eps: DEPTH_NORM_EPS,
            quantization_config: &None,
        });
        let layers = ShardedSafeTensors::wrap(tensors, vb.dtype(), vb.device().clone());
        let codebooks = (0..cfg.codebooks)
            .map(|i| {
                let vb = vb.pp("depth_embeddings").pp(i);
                Ok(Codebook {
                    codes: vb.pp("embedding").get((CODES + 1, dim), "weight")?,
                    norm: RmsNorm::new(dim, DEPTH_NORM_EPS, vb.pp("embedding_norm"))?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            from_text,
            trunk: trunk(shapes, &layers, None)?,
            codebooks,
            dim,
        })
    }

    /// The frame after LFM2's last hidden state, `(1, 1, width)`; none when it ends the audio.
    fn frame(
        &self,
        hidden: &Tensor,
        sampling: &Lfm2AudioSampling,
        rng: &mut Isaac64Rng,
    ) -> Result<Option<Vec<u32>>> {
        let from_text =
            self.from_text
                .forward(hidden)?
                .reshape((1, self.codebooks.len(), self.dim))?;
        let mut state = CausalState::default();
        let mut previous: Option<Tensor> = None;
        let mut frame = Vec::with_capacity(self.codebooks.len());
        for (i, codebook) in self.codebooks.iter().enumerate() {
            let mut xs = from_text.narrow(1, i, 1)?;
            if let Some(previous) = previous {
                xs = (xs + previous)?;
            }
            let ys = codebook
                .norm
                .forward(&self.trunk.forward_causal(xs, &mut state, None)?)?;
            let mut logits = ys
                .squeeze(1)?
                .matmul(&codebook.codes.t()?)?
                .flatten_all()?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            // only the first codebook ends the audio
            if i > 0 {
                logits.truncate(CODES);
            }
            let code = sample_token(&logits, sampling.temperature, sampling.top_k, 1.0, rng);
            if code == AUDIO_END {
                return Ok(None);
            }
            previous = Some(codebook.codes.narrow(0, code as usize, 1)?.unsqueeze(0)?);
            frame.push(code);
        }
        Ok(Some(frame))
    }
}

/// Frames of codes to samples, in f32 as published.
struct Detokenizer {
    codes: Tensor,
    trunk: Trunk,
    head: Linear,
    codebooks: usize,
    window: usize,
    n_fft: usize,
}

impl Detokenizer {
    fn new(dir: &Path, codebooks: usize, device: &Device) -> anyhow::Result<Self> {
        let json = std::fs::read_to_string(dir.join(CONFIG))?;
        let cfg: lfm2::Config = serde_json::from_str(&json)?;
        let DetokenizerConfig {
            sliding_window,
            output_size,
        } = serde_json::from_str(&json)?;
        let vb = weights(&dir.join(WEIGHTS), DType::F32, device)?;
        let text = vb.pp(TEXT);
        Ok(Self {
            codes: vb
                .pp("emb")
                .pp("emb")
                .get((codebooks * CODES, cfg.hidden_size), "weight")?,
            trunk: trunk(
                config_shapes(&cfg),
                &text.pp("layers"),
                Some(text.pp("embedding_norm")),
            )?,
            head: Linear::new(
                vb.pp("lin").get((output_size, cfg.hidden_size), "weight")?,
                Some(vb.pp("lin").get(output_size, "bias")?),
            ),
            codebooks,
            window: sliding_window,
            // the head writes a log magnitude and an angle for each of n_fft / 2 + 1 bins
            n_fft: output_size - 2,
        })
    }

    /// The spectrogram of the frames after those `state` has read: log magnitudes and angles by row, then position.
    fn spectra(&self, frames: &[Vec<u32>], state: &mut CausalState) -> Result<Vec<Vec<f32>>> {
        let codes = codebook_rows(frames, CODES, self.codes.device())?;
        let positions = frames.len() * UPSAMPLE;
        let xs = self
            .codes
            .index_select(&codes, 0)?
            .reshape((frames.len(), self.codebooks, ()))?
            .mean(1)?
            .unsqueeze(1)?
            .repeat((1, UPSAMPLE, 1))?
            .reshape((1, positions, ()))?;
        let ys = self.trunk.forward_causal(xs, state, Some(self.window))?;
        self.head.forward(&ys)?.squeeze(0)?.t()?.to_vec2::<f32>()
    }
}

/// The detokenizer's samples of frames that arrive a few at a time, the same whatever the split of their spectrogram.
#[derive(Default)]
struct SpectrumStream {
    state: CausalState,
    /// the newest positions' spectra, which the next samples overlap
    kept: Vec<Vec<f32>>,
}

impl SpectrumStream {
    /// The samples no later frame adds to.
    fn push(&mut self, detokenizer: &Detokenizer, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let new = detokenizer.spectra(frames, &mut self.state)?;
        let held = self.kept.first().map_or(0, Vec::len);
        if self.kept.is_empty() {
            self.kept = new;
        } else {
            for (kept, new) in self.kept.iter_mut().zip(new) {
                kept.extend(new);
            }
        }
        let positions = self.kept[0].len();
        let trimmed = (detokenizer.n_fft - HOP) / 2;
        let samples = istft_same(&self.kept, detokenizer.n_fft, HOP);
        let ready =
            samples[(held * HOP).saturating_sub(trimmed)..positions * HOP - trimmed].to_vec();
        for row in &mut self.kept {
            row.drain(..positions - OVERLAP);
        }
        Ok(ready)
    }

    /// The samples held back for frames that did not come.
    fn finish(self, detokenizer: &Detokenizer) -> Vec<f32> {
        let positions = self.kept.first().map_or(0, Vec::len);
        if positions == 0 {
            return Vec::new();
        }
        let trimmed = (detokenizer.n_fft - HOP) / 2;
        istft_same(&self.kept, detokenizer.n_fft, HOP)[positions * HOP - trimmed..].to_vec()
    }
}

/// What turns frames into samples.
enum Codec {
    Detokenizer(Detokenizer),
    Mimi(Box<mimi::Decoder>),
}

/// The samples of frames that arrive a few at a time: what the codec in use keeps of them.
#[derive(Default)]
pub(super) struct SampleStream {
    spectrum: SpectrumStream,
    mimi: mimi::DecoderStream,
}

impl Codec {
    /// `path` is LiquidAI's detokenizer where it is a folder, else Mimi's weights. Both are published in f32.
    fn new(path: &Path, codebooks: usize, device: &Device) -> anyhow::Result<Self> {
        Ok(match path.is_dir() {
            true => Self::Detokenizer(Detokenizer::new(path, codebooks, device)?),
            false => {
                let vb = weights(path, DType::F32, device)?;
                Self::Mimi(Box::new(mimi::Decoder::new(codebooks, &vb)?))
            }
        })
    }

    /// The samples no later frame adds to.
    fn push(&self, stream: &mut SampleStream, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        match self {
            Self::Detokenizer(detokenizer) => stream.spectrum.push(detokenizer, frames),
            Self::Mimi(mimi) => mimi.push(&mut stream.mimi, frames),
        }
    }

    fn finish(&self, stream: SampleStream) -> Vec<f32> {
        match self {
            Self::Detokenizer(detokenizer) => stream.spectrum.finish(detokenizer),
            Self::Mimi(_) => Vec::new(),
        }
    }

    /// The samples of `frames` run `at_once` at a time.
    fn samples(&self, frames: &[Vec<u32>], at_once: usize) -> Result<Vec<f32>> {
        let mut stream = SampleStream::default();
        let mut samples = Vec::new();
        for frames in frames.chunks(at_once) {
            samples.extend(self.push(&mut stream, frames)?);
        }
        samples.extend(self.finish(stream));
        Ok(samples)
    }
}

/// Every code of `frames` as its row in a table of all codebooks, `rows` to each.
fn codebook_rows(frames: &[Vec<u32>], rows: usize, device: &Device) -> Result<Tensor> {
    let ids = frames
        .iter()
        .flat_map(|frame| frame.iter().enumerate())
        .map(|(i, &code)| u32::try_from(i * rows).expect("the tables fit u32") + code)
        .collect::<Vec<_>>();
    let len = ids.len();
    Tensor::from_vec(ids, len, device)
}

fn weights(file: &Path, dtype: DType, device: &Device) -> Result<ShardedVarBuilder> {
    // SAFETY: the weights are read-only for the model's life; a file changed underneath it is undefined
    unsafe { ShardedSafeTensors::sharded(&[file], dtype, device, None, Arc::new(|_| true)) }
}

/// What speaks beside LFM2: the frame after a hidden state, the embedding LFM2 reads it back by, and its samples.
pub(super) struct AudioOutput {
    depthformer: Depthformer,
    codes: Tensor,
    codec: Codec,
}

impl AudioOutput {
    pub(super) fn new(
        cfg: &SpeechConfig,
        vb: &ShardedVarBuilder,
        codec: &Path,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            codes: vb
                .pp("audio_embedding")
                .pp("embedding")
                .get((cfg.codebooks * (CODES + 1), cfg.lfm.hidden_size), "weight")?,
            depthformer: Depthformer::new(cfg, vb)?,
            codec: Codec::new(codec, cfg.codebooks, vb.device())?,
        })
    }

    /// The frame after LFM2's last hidden state, `(1, 1, width)`; one that ends the audio is `AUDIO_END` throughout.
    pub(super) fn frame(
        &self,
        hidden: &Tensor,
        sampling: &Lfm2AudioSampling,
        rng: &mut Isaac64Rng,
    ) -> Result<Vec<u32>> {
        let frame = self.depthformer.frame(hidden, sampling, rng)?;
        Ok(frame.unwrap_or_else(|| vec![AUDIO_END; self.depthformer.codebooks.len()]))
    }

    /// What LFM2 reads in place of a token's embedding, `(1, width)`.
    pub(super) fn embed(&self, frame: &[u32]) -> Result<Tensor> {
        let rows = codebook_rows(&[frame.to_vec()], CODES + 1, self.codes.device())?;
        self.codes.index_select(&rows, 0)?.sum_keepdim(0)
    }

    pub(super) fn push(&self, stream: &mut SampleStream, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        self.codec.push(stream, frames)
    }

    pub(super) fn finish(&self, stream: SampleStream) -> Vec<f32> {
        self.codec.finish(stream)
    }
}

/// Whether `frame` ended the audio.
pub(super) fn ends_audio(frame: &[u32]) -> bool {
    frame[0] == AUDIO_END
}

/// Why `model` does not speak.
pub fn needs_detokenizer(model: &dyn std::fmt::Display) -> String {
    format!(
        "`{model}` has nothing that turns LFM2-Audio's frames into samples: neither `{AUDIO_DETOKENIZER_KEY}/` \
         (LFM2.5-Audio) nor `{MIMI_FILE}` (LFM2-Audio)"
    )
}

pub struct Lfm2AudioSpeaker {
    tokenizer: Tokenizer,
    tokens: Tensor,
    trunk: Trunk,
    output: AudioOutput,
    audio_start: u32,
    turn_end: u32,
    device: Device,
}

impl Lfm2AudioSpeaker {
    /// A checkpoint directory: the config, weights and tokenizer, and what `audio_detokenizer_beside` finds.
    pub fn load(dir: &Path, dtype: DType, device: &Device) -> anyhow::Result<Self> {
        let cfg: SpeechConfig = serde_json::from_str(&std::fs::read_to_string(dir.join(CONFIG))?)?;
        let tokenizer = tokenizer_from_file(&dir.join(TOKENIZER))?;
        let special = |token: &str| {
            tokenizer
                .token_to_id(token)
                .ok_or_else(|| anyhow::anyhow!("the tokenizer has no `{token}`"))
        };
        let codec = audio_detokenizer_beside(dir)
            .ok_or_else(|| anyhow::anyhow!("{}", needs_detokenizer(&dir.display())))?;
        let vb = weights(&dir.join(WEIGHTS), dtype, device)?;
        let text = vb.pp(TEXT);
        let lfm = &cfg.lfm;
        Ok(Self {
            audio_start: special(AUDIO_START)?,
            turn_end: special(TURN_END)?,
            tokens: text
                .pp("embed_tokens")
                .get((lfm.vocab_size, lfm.hidden_size), "weight")?,
            trunk: trunk(
                config_shapes(lfm),
                &text.pp("layers"),
                Some(text.pp("embedding_norm")),
            )?,
            output: AudioOutput::new(&cfg, &vb, &codec)?,
            tokenizer,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    fn voice(options: &SpeechOptions) -> anyhow::Result<&'static str> {
        let Some(asked) = &options.voice else {
            return Ok(VOICES[0]);
        };
        let plain = asked.replace(['_', '-'], " ");
        VOICES
            .into_iter()
            .find(|voice| voice.eq_ignore_ascii_case(plain.trim()))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "unknown voice `{asked}`; this model speaks as {}",
                    VOICES.join(", ")
                )
            })
    }

    /// Checks a request's options without generating.
    pub fn validate(options: &SpeechOptions) -> anyhow::Result<()> {
        for (given, name) in [
            (options.phonemes.is_some(), "phonemes"),
            (options.instructions.is_some(), "instructions"),
            (options.reference.is_some(), "reference_audio"),
        ] {
            anyhow::ensure!(!given, "LFM2-Audio speaks text; it does not take `{name}`");
        }
        Self::voice(options).map(|_| ())
    }

    /// The chat that asks for `text` to be spoken.
    pub fn prompt_ids(&self, text: &str, options: &SpeechOptions) -> anyhow::Result<Vec<u32>> {
        let voice = Self::voice(options)?;
        let before = format!(
            "<|startoftext|><|im_start|>system\nPerform TTS. Use the {voice} voice.<|im_end|>\n\
             <|im_start|>user\n"
        );
        let pieces = [
            PromptPiece::Engine(&before),
            PromptPiece::Text(text),
            PromptPiece::Engine("<|im_end|>\n<|im_start|>assistant\n"),
        ];
        encode_prompt_pieces(&self.tokenizer, &pieces)
    }

    /// The frames spoken after `prompt`: greedy text up to `<|audio_start|>`, then sampled audio, until the turn ends.
    pub fn frames(
        &self,
        prompt: &[u32],
        sampling: &Lfm2AudioSampling,
        seed: u64,
    ) -> Result<Frames> {
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        let embed = |ids: &[u32]| {
            let ids = Tensor::new(ids, &self.device)?;
            self.tokens.index_select(&ids, 0)?.unsqueeze(0)
        };
        let mut state = CausalState::default();
        let mut xs = embed(prompt)?;
        let mut frames = Frames::new();
        let mut speaking = false;
        // text and frames both count, so a turn that never speaks ends too
        for _ in 0..=sampling.max_frames {
            let len = xs.dim(1)?;
            let hidden = self
                .trunk
                .forward_causal(xs, &mut state, None)?
                .narrow(1, len - 1, 1)?;
            if !speaking {
                let token = hidden
                    .squeeze(1)?
                    .matmul(&self.tokens.t()?)?
                    .argmax(D::Minus1)?
                    .to_vec1::<u32>()?[0];
                if token == self.turn_end {
                    break;
                }
                speaking = token == self.audio_start;
                xs = embed(&[token])?;
                continue;
            }
            let frame = self.output.frame(&hidden, sampling, &mut rng)?;
            xs = self.output.embed(&frame)?.unsqueeze(0)?;
            speaking = !ends_audio(&frame);
            if speaking {
                frames.push(frame);
            }
        }
        Ok(frames)
    }

    /// Frames of codes to samples.
    pub fn samples(&self, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        self.samples_by(frames, CODEC_FRAMES)
    }

    /// `samples`, the frames reaching the codec `at_once` at a time.
    pub fn samples_by(&self, frames: &[Vec<u32>], at_once: usize) -> Result<Vec<f32>> {
        self.output.codec.samples(frames, at_once)
    }

    /// Speaks `text`; `seed` drives the audio's sampling.
    pub fn generate(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &Lfm2AudioSampling,
        seed: u64,
    ) -> anyhow::Result<SpeechGenerationOutput> {
        let prompt = self.prompt_ids(text, options)?;
        let frames = self.frames(&prompt, sampling, seed)?;
        Ok(SpeechGenerationOutput {
            pcm: Arc::new(self.samples(&frames)?),
            rate: SAMPLE_RATE,
            channels: 1,
            words: None,
        })
    }
}
