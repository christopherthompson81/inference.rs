//! LFM2-Audio as a speaker: LFM2 writes audio frames after `<|audio_start|>`, the depthformer spells each frame's eight
//! codes, and a codec turns the frames into samples: LiquidAI's detokenizer, a small LFM2 with an inverse STFT, for
//! LFM2.5-Audio, and Mimi for the release before.

use inference_nn::utils::tokenizer::tokenizer_from_file;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference_models_speech::{
    Lfm2AudioSampling, OptionUse, SpeechCapabilities, SpeechGenerationOutput, SpeechOptions,
    kokoro::dsp::istft_same, mimi, utils::sample_token,
};
use inference_nn::{
    device_map::DummyDeviceMapper,
    loaders::{AUDIO_CODEC_KEY, AUDIO_DETOKENIZER_KEY, MIMI_FILE, audio_detokenizer_beside},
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
    lfm2_bidirectional::{
        CausalState, HF_NAMES, LFM3_NAMES, LFM3_PLAIN_NAMES, LayerNames, LayerShape, Trunk,
        config_shapes,
    },
    lfm3_audio::{
        self,
        codec::{LiquidCodecConfig, MODEL_TYPE},
    },
    utils::unvarbuilder::UnVarBuilder,
};

/// What a repo must hold beside `config.json` and an audio detokenizer.
pub const FILES: [&str; 2] = [WEIGHTS, TOKENIZER];
const CONFIG: &str = "config.json";
const WEIGHTS: &str = "model.safetensors";
const TOKENIZER: &str = "tokenizer.json";
const TEXT: &str = "lfm";
const CODE_EMBEDDINGS: &str = "audio_embedding.embedding";
pub(crate) const SAMPLE_RATE: usize = 24_000;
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
pub(crate) const AUDIO_START: &str = "<|audio_start|>";
pub(crate) const TEXT_END: &str = "<|text_end|>";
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

pub(crate) fn trunk<'a>(
    shapes: impl Iterator<Item = LayerShape<'a>>,
    names: &LayerNames,
    layers: &ShardedVarBuilder,
    norm: Option<ShardedVarBuilder>,
) -> Result<Trunk> {
    let mapper = Box::new(DummyDeviceMapper {
        nm_device: layers.device().clone(),
    });
    Trunk::new(shapes, names, layers, norm, mapper, false)
}

/// The trunk under `stack`, and its layers' tensors as the checkpoint names them. The layers stay as they are stored, out
/// of what ISQ and a UQFF count as the text model's.
pub(crate) fn stored_trunk<'a>(
    shapes: impl Fn() -> Box<dyn Iterator<Item = LayerShape<'a>> + 'a>,
    names: &LayerNames,
    stack: &ShardedVarBuilder,
) -> Result<(Trunk, Vec<(String, Tensor)>)> {
    let mut stored = Vec::new();
    let mut tensors = HashMap::new();
    for (i, shape) in shapes().enumerate() {
        for name in names.tensors(&shape) {
            let name = format!("{i}.{name}.weight");
            let tensor = stack.pp("layers").get_unchecked(&name)?;
            stored.push((format!("layers.{name}"), tensor.clone()));
            tensors.insert(name, tensor);
        }
    }
    let layers = ShardedSafeTensors::wrap(tensors, stack.dtype(), stack.device().clone());
    let norm = Some(stack.pp("embedding_norm"));
    Ok((trunk(shapes(), names, &layers, norm)?, stored))
}

/// One codebook of what spells a frame: its codes' embeddings, which are its head too.
pub(crate) struct Codebook {
    codes: Tensor,
    norm: RmsNorm,
}

impl Codebook {
    pub(crate) fn new(
        (codes, dim): (usize, usize),
        norm_eps: f64,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            codes: vb.pp("embedding").get((codes, dim), "weight")?,
            norm: RmsNorm::new(dim, norm_eps, vb.pp("embedding_norm"))?,
        })
    }

    /// `code` as the next pass reads it, `(1, 1, dim)`.
    pub(crate) fn embed(&self, code: u32) -> Result<Tensor> {
        self.codes.narrow(0, code as usize, 1)?.unsqueeze(0)
    }

    /// The scores of the codes after `ys`, `(1, 1, dim)`, as `(1, codes)`.
    pub(crate) fn logits(&self, ys: &Tensor) -> Result<Tensor> {
        self.norm.forward(ys)?.squeeze(1)?.matmul(&self.codes.t()?)
    }

    pub(crate) fn residual_tensors(&self, uvb: &UnVarBuilder) {
        uvb.pp("embedding").add_tensor("weight", self.codes.clone());
        uvb.pp("embedding_norm").add(&self.norm);
    }
}

/// What spells the frame after a hidden state of the text model.
pub(crate) trait FrameSpeller: Send + Sync {
    fn codebooks(&self) -> usize;
    /// The frame's codes, `None` when it ends the audio. `before` are the frames of the same reply so far.
    fn frame(
        &self,
        hidden: &Tensor,
        before: &[Vec<u32>],
        sampling: &Lfm2AudioSampling,
        rng: &mut Isaac64Rng,
    ) -> Result<Option<Vec<u32>>>;
    fn residual_tensors(&self, uvb: &UnVarBuilder);
}

/// Spells a frame's codes one codebook at a time, each reading the ones before.
struct Depthformer {
    from_text: Linear,
    trunk: Trunk,
    codebooks: Vec<Codebook>,
    dim: usize,
    /// its layers' tensors as the checkpoint names them
    layers: Vec<(String, Tensor)>,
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
        let mut stored = Vec::new();
        let mut intermediate_size = 0;
        for i in 0..layers {
            let from = vb.pp("depthformer").pp("layers").pp(i);
            let mut store =
                |name: &str, tensor: &Tensor| stored.push((format!("{i}.{name}"), tensor.clone()));
            let mut keep =
                |to: &str, tensor: Tensor| tensors.insert(format!("{i}.{to}.weight"), tensor);
            for name in ["operator_norm", "ffn_norm"] {
                let norm = from.get(dim, &format!("{name}.weight"))?;
                store(&format!("{name}.weight"), &norm);
                keep(name, norm);
            }
            for name in ["feed_forward.w1", "feed_forward.w2", "feed_forward.w3"] {
                let weight = from.get_unchecked(&format!("{name}.weight"))?;
                intermediate_size = weight.elem_count() / dim;
                store(&format!("{name}.weight"), &weight);
                keep(name, weight);
            }
            let operator = from.pp("operator");
            let qkv = operator.get((dim + 2 * kv_dim, dim), "qkv_proj.weight")?;
            store("operator.qkv_proj.weight", &qkv);
            keep("self_attn.q_proj", qkv.narrow(0, 0, dim)?);
            keep("self_attn.k_proj", qkv.narrow(0, dim, kv_dim)?);
            keep("self_attn.v_proj", qkv.narrow(0, dim + kv_dim, kv_dim)?);
            let out = operator.get((dim, dim), "out_proj.weight")?;
            store("operator.out_proj.weight", &out);
            keep("self_attn.out_proj", out);
            for name in ["q_layernorm", "k_layernorm"] {
                let norm = operator.get(head_dim, &format!("bounded_attention.{name}.weight"))?;
                store(&format!("operator.bounded_attention.{name}.weight"), &norm);
                keep(&format!("self_attn.{name}"), norm);
            }
        }
        let shapes = (0..layers).map(|_| LayerShape {
            width: dim,
            heads: DEPTH_HEADS,
            kv_heads: Some(DEPTH_KV_HEADS),
            head_dim,
            conv_taps: 0,
            intermediate_size,
            rope_theta: DEPTH_ROPE_THETA,
            rotated: 1.0,
            window: None,
            is_gptx: false,
            max_positions: cfg.codebooks,
            norm_eps: DEPTH_NORM_EPS,
            quantization_config: &None,
        });
        let layers = ShardedSafeTensors::wrap(tensors, vb.dtype(), vb.device().clone());
        let codebooks = (0..cfg.codebooks)
            .map(|i| {
                Codebook::new(
                    (CODES + 1, dim),
                    DEPTH_NORM_EPS,
                    &vb.pp("depth_embeddings").pp(i),
                )
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            from_text,
            trunk: trunk(shapes, &HF_NAMES, &layers, None)?,
            codebooks,
            dim,
            layers: stored,
        })
    }
}

impl FrameSpeller for Depthformer {
    fn codebooks(&self) -> usize {
        self.codebooks.len()
    }

    fn residual_tensors(&self, uvb: &UnVarBuilder) {
        uvb.pp("depth_linear").add(&self.from_text);
        uvb.pp("depthformer")
            .pp("layers")
            .extend(self.layers.clone());
        for (i, codebook) in self.codebooks.iter().enumerate() {
            codebook.residual_tensors(&uvb.pp("depth_embeddings").pp(i));
        }
    }

    fn frame(
        &self,
        hidden: &Tensor,
        _before: &[Vec<u32>],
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
            let mut logits = codebook
                .logits(&self.trunk.forward_causal(xs, &mut state)?)?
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
            previous = Some(codebook.embed(code)?);
            frame.push(code);
        }
        Ok(Some(frame))
    }
}

/// Frames of codes to samples, in f32 as published.
pub(crate) struct Detokenizer {
    /// a table of each codebook's codes, one after another; a frame's embedding is the mean of its rows
    pub codes: Tensor,
    pub trunk: Trunk,
    pub head: Linear,
    pub codebooks: usize,
    pub n_fft: usize,
}

impl Detokenizer {
    fn new(json: &str, codebooks: usize, vb: &ShardedVarBuilder) -> anyhow::Result<Self> {
        if let Some(codec) = liquid_codec(json)? {
            anyhow::ensure!(
                codec.n_q == codebooks,
                "the model speaks {codebooks} codebooks and its codec {}",
                codec.n_q
            );
            return codec.load(vb);
        }
        let cfg: lfm2::Config = serde_json::from_str(json)?;
        let DetokenizerConfig {
            sliding_window,
            output_size,
        } = serde_json::from_str(json)?;
        let text = vb.pp(TEXT);
        let shapes = config_shapes(&cfg).map(|shape| LayerShape {
            window: Some(sliding_window),
            ..shape
        });
        Ok(Self {
            codes: vb
                .pp("emb")
                .pp("emb")
                .get((codebooks * CODES, cfg.hidden_size), "weight")?,
            trunk: trunk(
                shapes,
                &HF_NAMES,
                &text.pp("layers"),
                Some(text.pp("embedding_norm")),
            )?,
            head: Linear::new(
                vb.pp("lin").get((output_size, cfg.hidden_size), "weight")?,
                Some(vb.pp("lin").get(output_size, "bias")?),
            ),
            codebooks,
            // the head writes a log magnitude and an angle for each of n_fft / 2 + 1 bins
            n_fft: output_size - 2,
        })
    }

    /// The spectrogram of the frames after those `state` has read: log magnitudes and angles by row, then position.
    fn spectra(&self, frames: &[Vec<u32>], state: &mut CausalState) -> Result<Vec<Vec<f32>>> {
        let rows = self.codes.dim(0)? / self.codebooks;
        let codes = codebook_rows(frames, rows, self.codes.device())?;
        let positions = frames.len() * UPSAMPLE;
        let xs = self
            .codes
            .index_select(&codes, 0)?
            .reshape((frames.len(), self.codebooks, ()))?
            .mean(1)?
            .unsqueeze(1)?
            .repeat((1, UPSAMPLE, 1))?
            .reshape((1, positions, ()))?;
        let ys = self.trunk.forward_causal(xs, state)?;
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

/// LFM3's codec, where `json` is its config and not LFM2.5-Audio's detokenizer's. What it shares with that is fixed.
fn liquid_codec(json: &str) -> anyhow::Result<Option<LiquidCodecConfig>> {
    let config: serde_json::Value = serde_json::from_str(json)?;
    if config["model_type"] != MODEL_TYPE {
        return Ok(None);
    }
    let codec: LiquidCodecConfig = serde_json::from_str(json)?;
    let timing = (
        codec.stft_hop_length,
        codec.stft_frame_stack,
        codec.sampling_rate,
    );
    anyhow::ensure!(
        timing == (HOP, UPSAMPLE, SAMPLE_RATE),
        "a LiquidCodec of another hop, frame or rate: {timing:?}"
    );
    Ok(Some(codec))
}

/// The detokenizer's tensors under the names LiquidAI's folder has them by.
fn detokenizer_tensors(json: &str) -> anyhow::Result<Vec<String>> {
    if let Some(codec) = liquid_codec(json)? {
        return Ok(codec.tensors()?);
    }
    let cfg: lfm2::Config = serde_json::from_str(json)?;
    let mut names = [
        "emb.emb.weight",
        "lfm.embedding_norm.weight",
        "lin.weight",
        "lin.bias",
    ]
    .map(String::from)
    .to_vec();
    for (i, layer) in config_shapes(&cfg).enumerate() {
        let modules = HF_NAMES.tensors(&layer).into_iter();
        names.extend(modules.map(|name| format!("lfm.layers.{i}.{name}.weight")));
    }
    Ok(names)
}

/// What the runtime config's `AUDIO_DETOKENIZER_KEY` says of the codec.
pub(crate) enum CodecSource {
    /// LiquidAI's detokenizer where it is a folder, else Mimi's weights
    Files(PathBuf),
    /// the detokenizer's config, its tensors among the model's own under the key
    Inline(String),
}

impl CodecSource {
    pub(crate) fn new(value: serde_json::Value) -> Self {
        match value {
            serde_json::Value::String(path) => Self::Files(path.into()),
            config => Self::Inline(config.to_string()),
        }
    }

    pub(crate) fn size_in_bytes(&self, codebooks: usize) -> anyhow::Result<usize> {
        match self {
            Self::Files(path) => {
                let weights = if path.is_dir() {
                    &path.join(WEIGHTS)
                } else {
                    path
                };
                Ok(usize::try_from(std::fs::metadata(weights)?.len())?)
            }
            Self::Inline(json) => {
                let (cfg, codes, output_size) = match liquid_codec(json)? {
                    Some(codec) => (codec.decoder()?, codec.codes(), codec.output_size()),
                    None => {
                        let DetokenizerConfig { output_size, .. } = serde_json::from_str(json)?;
                        (
                            serde_json::from_str::<lfm2::Config>(json)?,
                            CODES,
                            output_size,
                        )
                    }
                };
                let h = cfg.hidden_size;
                // q, k, v and o, or a convolution's 3h and h, and the feed-forward
                let layer = 4 * h * h + 3 * h * cfg.intermediate_size();
                let layers = config_shapes(&cfg).count() * layer;
                let elems = (codebooks * codes + output_size) * h + layers;
                Ok(elems * DType::F32.size_in_bytes())
            }
        }
    }
}

/// What turns frames into samples.
enum Codec {
    Detokenizer(Detokenizer),
    Mimi(Box<mimi::Decoder>),
}

/// The samples of frames that arrive a few at a time: what the codec in use keeps of them.
#[derive(Default)]
pub(crate) struct SampleStream {
    spectrum: SpectrumStream,
    mimi: mimi::DecoderStream,
}

impl Codec {
    /// The codec, in f32 as published, and the tensors of an inline one. `vb` is the model's own.
    fn new(
        source: &CodecSource,
        codebooks: usize,
        vb: &ShardedVarBuilder,
    ) -> anyhow::Result<(Self, Vec<(String, Tensor)>)> {
        let device = vb.device();
        let (codec, inline) = match source {
            CodecSource::Files(path) if path.is_dir() => {
                let json = std::fs::read_to_string(path.join(CONFIG))?;
                let vb = weights(&path.join(WEIGHTS), DType::F32, device)?;
                let detokenizer = Detokenizer::new(&json, codebooks, &vb)?;
                (Self::Detokenizer(detokenizer), Vec::new())
            }
            CodecSource::Files(path) => {
                let vb = weights(path, DType::F32, device)?;
                let mimi = mimi::Decoder::new(codebooks, &vb)?;
                (Self::Mimi(Box::new(mimi)), Vec::new())
            }
            CodecSource::Inline(json) => {
                let from = vb.pp(AUDIO_DETOKENIZER_KEY).set_dtype(DType::F32);
                let tensors = detokenizer_tensors(json)?
                    .into_iter()
                    .map(|name| from.get_unchecked(&name).map(|tensor| (name, tensor)))
                    .collect::<Result<Vec<_>>>()?;
                let map = tensors.iter().cloned().collect::<HashMap<_, _>>();
                let vb = ShardedSafeTensors::wrap(map, DType::F32, device.clone());
                let detokenizer = Detokenizer::new(json, codebooks, &vb)?;
                (Self::Detokenizer(detokenizer), tensors)
            }
        };
        Ok((codec, inline))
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
pub(crate) struct AudioOutput {
    speller: Box<dyn FrameSpeller>,
    codes: Tensor,
    codes_name: &'static str,
    codec: Codec,
    /// the codec's tensors where the model's own weights hold them
    inline_codec: Vec<(String, Tensor)>,
}

impl AudioOutput {
    pub(super) fn new(
        cfg: &SpeechConfig,
        vb: &ShardedVarBuilder,
        codec: &CodecSource,
    ) -> anyhow::Result<Self> {
        let shape = (cfg.codebooks * (CODES + 1), cfg.lfm.hidden_size);
        let codes = vb.pp(CODE_EMBEDDINGS).get(shape, "weight")?;
        let speller = Box::new(Depthformer::new(cfg, vb)?);
        Self::with(speller, (CODE_EMBEDDINGS, codes), vb, codec)
    }

    /// `codes` are the embeddings frames are read back by, a table of each codebook's codes and one that ends the audio.
    pub(crate) fn with(
        speller: Box<dyn FrameSpeller>,
        (codes_name, codes): (&'static str, Tensor),
        vb: &ShardedVarBuilder,
        codec: &CodecSource,
    ) -> anyhow::Result<Self> {
        let (codec, inline_codec) = Codec::new(codec, speller.codebooks(), vb)?;
        Ok(Self {
            speller,
            codes,
            codes_name,
            codec,
            inline_codec,
        })
    }

    /// The rows of each codebook in the table of embeddings.
    fn rows(&self) -> usize {
        self.codes.dims()[0] / self.speller.codebooks()
    }

    /// The code that ends the audio, its codebook's last.
    fn end(&self) -> u32 {
        u32::try_from(self.rows() - 1).expect("the tables fit u32")
    }

    /// Whether `frame` ended the audio.
    pub(crate) fn ends_audio(&self, frame: &[u32]) -> bool {
        frame[0] == self.end()
    }

    /// The weights this was read from, but for a codec in files of its own.
    pub(crate) fn residual_tensors(&self, uvb: &UnVarBuilder) {
        uvb.pp(self.codes_name)
            .add_tensor("weight", self.codes.clone());
        self.speller.residual_tensors(uvb);
        uvb.pp(AUDIO_DETOKENIZER_KEY)
            .extend(self.inline_codec.clone());
    }

    /// The frame after the last hidden state, `(1, 1, width)`; one that ends the audio is its code throughout.
    pub(crate) fn frame(
        &self,
        hidden: &Tensor,
        before: &[Vec<u32>],
        sampling: &Lfm2AudioSampling,
        rng: &mut Isaac64Rng,
    ) -> Result<Vec<u32>> {
        let frame = self.speller.frame(hidden, before, sampling, rng)?;
        Ok(frame.unwrap_or_else(|| vec![self.end(); self.speller.codebooks()]))
    }

    /// What LFM2 reads in place of a token's embedding, `(1, width)`.
    pub(crate) fn embed(&self, frame: &[u32]) -> Result<Tensor> {
        let rows = codebook_rows(&[frame.to_vec()], self.rows(), self.codes.device())?;
        self.codes.index_select(&rows, 0)?.sum_keepdim(0)
    }

    /// What LFM2 reads in place of `frames`'s embeddings, `(frames.len(), width)`.
    pub(crate) fn embed_batch(&self, frames: &[Vec<u32>]) -> Result<Tensor> {
        let codebooks = self.speller.codebooks();
        let rows = codebook_rows(frames, self.rows(), self.codes.device())?;
        let dim = self.codes.dim(1)?;
        self.codes
            .index_select(&rows, 0)?
            .reshape((frames.len(), codebooks, dim))?
            .sum(1)
    }

    pub(crate) fn push(&self, stream: &mut SampleStream, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        self.codec.push(stream, frames)
    }

    pub(crate) fn finish(&self, stream: SampleStream) -> Vec<f32> {
        self.codec.finish(stream)
    }
}

/// Why `model` does not speak.
pub fn needs_detokenizer(model: &dyn std::fmt::Display) -> String {
    format!(
        "`{model}` has nothing that turns its frames into samples: neither `{AUDIO_DETOKENIZER_KEY}/` (LFM2.5-Audio), \
         `{MIMI_FILE}` (LFM2-Audio) nor `{AUDIO_CODEC_KEY}/` (LFM3)"
    )
}

/// How a family is asked to read aloud, and what its answer opens with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Lfm2,
    /// `opening` is written for it, so its answer is audio from the start
    Lfm3 {
        opening: &'static str,
    },
}

const LFM3_OPENING: &str = "<|audio_start|>";
// LFM3-Omni's template closes the thinking it turned off
const LFM3_OMNI_OPENING: &str = "<think></think><|audio_start|>";

pub struct Lfm2AudioSpeaker {
    family: Family,
    sampling: Lfm2AudioSampling,
    tokenizer: Tokenizer,
    tokens: Tensor,
    trunk: Trunk,
    output: AudioOutput,
    audio_start: u32,
    turn_ends: Vec<u32>,
    device: Device,
}

impl Lfm2AudioSpeaker {
    /// A checkpoint directory: the config, weights and tokenizer, and what `audio_detokenizer_beside` finds.
    pub fn load(dir: &Path, dtype: DType, device: &Device) -> anyhow::Result<Self> {
        let config = std::fs::read_to_string(dir.join(CONFIG))?;
        let tokenizer = tokenizer_from_file(&dir.join(TOKENIZER))?;
        let codec = audio_detokenizer_beside(dir)
            .ok_or_else(|| anyhow::anyhow!("{}", needs_detokenizer(&dir.display())))?;
        let vb = weights(&dir.join(WEIGHTS), dtype, device)?;
        if lfm3_audio::config::hears(&serde_json::from_str(&config)?) {
            let cfg = lfm3_audio::AudioConfig::from_json(&config)?;
            let codec = serde_json::to_value(codec)?;
            let output = lfm3_audio::reply::audio_output(&cfg, Some(codec), &vb)?;
            let (Some(output), Some(speech)) = (output, &cfg.speech) else {
                anyhow::bail!("`{}` has no depth decoder", dir.display());
            };
            let family = Family::Lfm3 {
                opening: match cfg.names.depth.is_empty() {
                    true => LFM3_OPENING,
                    false => LFM3_OMNI_OPENING,
                },
            };
            let sampling = speech.sampling;
            let names = match cfg.text.use_sandwich_norm {
                true => &LFM3_NAMES,
                false => &LFM3_PLAIN_NAMES,
            };
            let text = (&cfg.text, names, vb.pp(cfg.names.text));
            return Self::with(family, sampling, text, output, tokenizer);
        }
        let cfg: SpeechConfig = serde_json::from_str(&config)?;
        let output = AudioOutput::new(&cfg, &vb, &CodecSource::Files(codec))?;
        let sampling = Lfm2AudioSampling::default();
        let text = (&cfg.lfm, &HF_NAMES, vb.pp(TEXT));
        Self::with(Family::Lfm2, sampling, text, output, tokenizer)
    }

    fn with(
        family: Family,
        sampling: Lfm2AudioSampling,
        (cfg, names, text): (&lfm2::Config, &LayerNames, ShardedVarBuilder),
        output: AudioOutput,
        tokenizer: Tokenizer,
    ) -> anyhow::Result<Self> {
        let special = |token: &str| {
            tokenizer
                .token_to_id(token)
                .ok_or_else(|| anyhow::anyhow!("the tokenizer has no `{token}`"))
        };
        let turn_ends = match family {
            Family::Lfm2 => vec![special(TURN_END)?],
            Family::Lfm3 { .. } => vec![special(TURN_END)?, special(TEXT_END)?],
        };
        Ok(Self {
            family,
            sampling,
            audio_start: special(AUDIO_START)?,
            turn_ends,
            tokens: text
                .pp("embed_tokens")
                .get((cfg.vocab_size, cfg.hidden_size), "weight")?,
            trunk: trunk(
                config_shapes(cfg),
                names,
                &text.pp("layers"),
                Some(text.pp("embedding_norm")),
            )?,
            output,
            tokenizer,
            device: text.device().clone(),
        })
    }

    /// The sampling the model's publisher speaks it with.
    pub fn sampling(&self) -> Lfm2AudioSampling {
        self.sampling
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

    /// What a request may ask of this checkpoint.
    pub fn capabilities(&self) -> SpeechCapabilities {
        let names = |names: &[&str]| names.iter().map(ToString::to_string).collect::<Vec<_>>();
        let (voices, languages) = match self.family {
            Family::Lfm2 => (names(&VOICES), Vec::new()),
            Family::Lfm3 { .. } => (
                names(&lfm3_audio::script::VOICES),
                names(&lfm3_audio::script::languages().collect::<Vec<_>>()),
            ),
        };
        SpeechCapabilities {
            voice: OptionUse::Optional,
            default_voice: voices.first().cloned(),
            voices,
            blends_voices: false,
            invents_voice: false,
            languages,
            reference_audio: OptionUse::Unused,
            reference_text: OptionUse::Unused,
            instructions: OptionUse::Unused,
            instruction_tags: Vec::new(),
            speed: false,
            seed: true,
        }
    }

    /// Checks a request's options without generating.
    pub fn validate(&self, options: &SpeechOptions) -> anyhow::Result<()> {
        for (given, name) in [
            (options.phonemes.is_some(), "phonemes"),
            (options.instructions.is_some(), "instructions"),
            (options.reference.is_some(), "reference_audio"),
        ] {
            anyhow::ensure!(!given, "LFM2-Audio speaks text; it does not take `{name}`");
        }
        match self.family {
            Family::Lfm2 => Self::voice(options).map(|_| ()),
            Family::Lfm3 { .. } => lfm3_audio::script::system(options).map(|_| ()),
        }
    }

    /// The chat that asks for `text` to be spoken.
    pub fn prompt_ids(&self, text: &str, options: &SpeechOptions) -> anyhow::Result<Vec<u32>> {
        let (system, opening) = match self.family {
            Family::Lfm2 => {
                let voice = Self::voice(options)?;
                (format!("Perform TTS. Use the {voice} voice."), "")
            }
            Family::Lfm3 { opening } => (lfm3_audio::script::system(options)?, opening),
        };
        let before =
            format!("<|startoftext|><|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n");
        let after = format!("<|im_end|>\n<|im_start|>assistant\n{opening}");
        let pieces = [
            PromptPiece::Engine(&before),
            PromptPiece::Text(text),
            PromptPiece::Engine(&after),
        ];
        encode_prompt_pieces(&self.tokenizer, &pieces)
    }

    /// The frames spoken after `prompt`: greedy text up to `<|audio_start|>`, where `prompt` does not end with it, then
    /// sampled audio, until the turn ends.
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
        let mut speaking = prompt.last() == Some(&self.audio_start);
        // text and frames both count, so a turn that never speaks ends too
        for _ in 0..=sampling.max_frames {
            let len = xs.dim(1)?;
            let hidden = self
                .trunk
                .forward_causal(xs, &mut state)?
                .narrow(1, len - 1, 1)?;
            if !speaking {
                let token = hidden
                    .squeeze(1)?
                    .matmul(&self.tokens.t()?)?
                    .argmax(D::Minus1)?
                    .to_vec1::<u32>()?[0];
                if self.turn_ends.contains(&token) {
                    break;
                }
                speaking = token == self.audio_start;
                xs = embed(&[token])?;
                continue;
            }
            let frame = self.output.frame(&hidden, &frames, sampling, &mut rng)?;
            xs = self.output.embed(&frame)?.unsqueeze(0)?;
            speaking = !self.output.ends_audio(&frame);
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
