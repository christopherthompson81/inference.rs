//! What a model family knows about loading its models: the loader traits and their sizing and placement helpers.

mod decoder;
mod image_text;
mod isq;
mod mamba_ssm;
mod non_finite;
mod placement;
mod rope;
mod sizing;
mod types;

pub use decoder::*;
pub use image_text::*;
pub use isq::*;
pub use mamba_ssm::*;
pub use non_finite::*;
pub use placement::*;
pub use rope::*;
pub use sizing::*;
pub use types::*;

// A loader's vtable carries its trait defaults, so building the box where the loader is defined compiles them there.
#[macro_export]
macro_rules! boxed_loaders {
    ($loader_trait:ident: $($loader:ident),+ $(,)?) => {$(
        impl $loader {
            pub fn boxed() -> Box<dyn $crate::loaders::$loader_trait> {
                Box::new(Self)
            }
        }
    )+};
}

use std::borrow::Cow;
use std::fmt::Debug;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device};

use crate::attention::ATTENTION_CHUNK_SIZE;
use crate::device_map::{AutoDeviceMapParams, DeviceMapper};
use crate::matformer::MatformerSliceConfig;
use crate::media_inputs::{preprocessor_config::PreProcessorConfig, video::VideoFrameSampling};
use crate::model::{
    EmbeddingModel, MultimodalModel, NormalLoadingMetadata, NormalModel, RopePairing,
};
use crate::paged_attention::{AttentionImplementation, ModelConfigLike};
use crate::utils::varbuilder_utils::DeviceForLoadTensor;

// a config that names its text model's repository instead of describing it (Ultravox)
const COMPANION_MODEL_KEY: &str = "text_model_id";
const COMPANION_CONFIG_KEY: &str = "text_config";

#[derive(Clone, PartialEq, Eq)]
pub enum SupportedModality {
    Text,
    Audio,
    Vision,
    Video,
    Embedding,
}

impl Debug for SupportedModality {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Text => write!(f, "📝 Text"),
            Self::Audio => write!(f, "🔊 Audio"),
            Self::Vision => write!(f, "🖼️ Vision"),
            Self::Video => write!(f, "🎬 Video"),
            Self::Embedding => write!(f, "🔢 Embedding"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Modalities {
    pub input: Vec<SupportedModality>,
    pub output: Vec<SupportedModality>,
}

/// What a model's prompts hold in place of media, where its chat template takes text only; nothing where the template
/// writes it for each content part.
pub trait MultimodalPromptPrefixer: Send + Sync {
    /// What stands for the image at `index` of the conversation's.
    fn image(&self, _index: usize) -> String {
        String::new()
    }
    fn audio(&self, _index: usize) -> String {
        String::new()
    }
    fn video(&self, _index: usize) -> String {
        String::new()
    }
    /// What a message's own text may hold to say where its images go; it then has to hold one for each.
    fn placed_image(&self) -> Option<&'static str> {
        None
    }
    /// What goes between the parts of a message with media.
    fn separator(&self) -> &'static str {
        ""
    }
    /// What goes before and after the text of a message with this many clips, for a model that knows no other order.
    fn around_text(&self, _audios: usize) -> Option<(String, String)> {
        None
    }
    /// Whether the model hears a video's own sound along with its frames.
    fn hears_video(&self) -> bool {
        false
    }
}

/// A part of a message, its media by their indexes among the conversation's of their kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MessagePart {
    Text(String),
    Image(usize),
    Audio(usize),
    Video(usize),
}

/// A message's parts with the text that stands for its media.
#[derive(Debug, Default)]
pub struct PlacedParts {
    pub parts: Vec<MessagePart>,
    /// The bytes that are not the client's, in the text of all parts together.
    pub written: Vec<Range<usize>>,
    len: usize,
}

impl PlacedParts {
    fn push(&mut self, part: MessagePart) {
        if let MessagePart::Text(text) = &part {
            self.len += text.len();
        }
        self.parts.push(part);
    }

    fn write(&mut self, text: String) {
        if !text.is_empty() {
            self.written.push(self.len..self.len + text.len());
            self.push(MessagePart::Text(text));
        }
    }

    pub fn text(&self) -> String {
        let texts = self.parts.iter().filter_map(|part| match part {
            MessagePart::Text(text) => Some(text.as_str()),
            _ => None,
        });
        texts.collect()
    }
}

/// `parts` in their order, each medium followed by what stands for it in text.
pub fn place_media(
    prefixer: &dyn MultimodalPromptPrefixer,
    parts: Vec<MessagePart>,
) -> PlacedParts {
    let count = |of: fn(&MessagePart) -> bool| parts.iter().filter(|part| of(part)).count();
    let texts = count(|part| matches!(part, MessagePart::Text(_)));
    let images = count(|part| matches!(part, MessagePart::Image(_)));
    let audios = count(|part| matches!(part, MessagePart::Audio(_)));
    let has_media = texts < parts.len();
    let mut placed = PlacedParts::default();

    let around = (audios > 0).then(|| prefixer.around_text(audios)).flatten();
    if let Some((before, after)) = around {
        let (texts, media): (Vec<_>, Vec<_>) = parts
            .into_iter()
            .partition(|part| matches!(part, MessagePart::Text(_)));
        media.into_iter().for_each(|part| placed.push(part));
        placed.write(before);
        texts.into_iter().for_each(|part| placed.push(part));
        placed.write(after);
        return placed;
    }

    let mark = prefixer.placed_image().filter(|mark| {
        let marks = parts.iter().map(|part| match part {
            MessagePart::Text(text) => text.matches(mark).count(),
            _ => 0,
        });
        images > 0 && marks.sum::<usize>() == images
    });
    for part in parts {
        let stands = match &part {
            MessagePart::Text(text) => text.clone(),
            MessagePart::Image(_) if mark.is_some() => String::new(),
            MessagePart::Image(index) => prefixer.image(*index),
            MessagePart::Audio(index) => prefixer.audio(*index),
            MessagePart::Video(index) => prefixer.video(*index),
        };
        if has_media && placed.len > 0 && !stands.is_empty() {
            placed.write(prefixer.separator().to_string());
        }
        if let MessagePart::Text(text) = &part {
            let marks = mark.into_iter().flat_map(|mark| text.match_indices(mark));
            let start = placed.len;
            let marks = marks.map(|(at, mark)| start + at..start + at + mark.len());
            placed.written.extend(marks);
            placed.push(part);
        } else {
            placed.push(part);
            placed.write(stands);
        }
    }
    placed
}

/// A loader's checkpoint tensor sizes, by tensor name, safetensors dtype and stored bytes (see
/// [`DeviceMappedModelLoader::checkpoint_tensor_bytes`]).
pub type CheckpointTensorBytes = Box<dyn Fn(&str, &str, usize) -> Option<usize>>;

pub trait DeviceMappedModelLoader {
    /// Maximum activation size of non-mapped parts of this model.
    /// Useful for the multimodal models which may prefer to keep the vison components on the GPU.
    fn non_mapped_max_act_size_elems(
        &self,
        _config: &str,
        _params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        Ok(0)
    }
    /// The dtype the non-mapped parts' activations take on `device` when the model's is `dtype`.
    fn non_mapped_act_dtype(
        &self,
        _config: &str,
        dtype: DType,
        _device: &inference_tensor::Device,
    ) -> Result<DType> {
        Ok(dtype)
    }
    /// Maximum activation size of mapped parts of the model; the default is a text decoder's attention scores.
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        Ok(params.max_batch_size()
            * self.model_config(config)?.num_attn_heads()
            * params.max_seq_len().min(ATTENTION_CHUNK_SIZE).pow(2))
    }
    /// weight_pack_factor only applies to quantized weights.
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&AutoDeviceMapQuantization<'_>>,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize>;
    /// The bytes of a token embedding no head shares, part of `non_mapped_size_in_bytes`, which can stay in host
    /// memory; `None` when the loader doesn't size it apart or the head is tied.
    fn untied_embedding_size_in_bytes(
        &self,
        _config: &str,
        _dtype: DType,
        _weight_pack_factor: inference_quant::PackFactor,
        _quantization: Option<&AutoDeviceMapQuantization<'_>>,
    ) -> Result<Option<usize>> {
        Ok(None)
    }
    /// Decoder layers that load with the non-mapped weights (an MTP head) and are counted in `non_mapped_size_in_bytes`,
    /// in order after the mapped layers.
    fn non_mapped_layer_sizes_in_bytes(
        &self,
        _config: &str,
        _dtype: DType,
        _weight_pack_factor: inference_quant::PackFactor,
    ) -> Result<Vec<usize>> {
        Ok(Vec::new())
    }
    /// A built-in MTP head's expert stacks, by the names the model loads them under: while the model's experts are
    /// offloaded these stay on the GPU, requantized small, so a draft never waits on a miss.
    fn mtp_head_expert_weights(&self, _config: &str) -> Result<Vec<String>> {
        Ok(Vec::new())
    }
    /// Activation bytes each prompt token adds to a prefill chunk, where the loader knows them: an MoE model whose
    /// experts stay in host memory sizes its prompt chunk by them.
    fn prompt_activation_bytes_per_token(&self, _config: &str) -> Result<Option<usize>> {
        Ok(None)
    }
    /// The tokens of the longest image or clip the processor makes, for a model whose sliding pool at its usual size
    /// may be too short for one.
    fn longest_media_tokens(
        &self,
        _config: &str,
        _preprocessor: &PreProcessorConfig,
        _max_edge: Option<u32>,
    ) -> Result<Option<usize>> {
        Ok(None)
    }
    /// Whether the model's quantized matmuls take residual activation blocks unless the load says otherwise
    /// (`inference_tensor::residual`): measured where int8 activations alone cost it real divergence.
    fn residual_activations(&self, _config: &str) -> bool {
        false
    }
    /// Whether an `auto` dtype is f32 on CUDA, for a model measured to lose accuracy in bf16.
    fn f32_by_default(&self, _config: &str) -> bool {
        false
    }
    /// Whether the model's residual stream is known to pass f16's largest value (65504): `auto` then never picks f16, and
    /// asking for it fails the load.
    fn f16_overflows(&self, _config: &str) -> bool {
        false
    }
    /// weight_pack_factor only applies to quantized weights.
    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>>;
    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        None
    }
    fn non_mapped_sub_models_for_config(
        &self,
        _config: &str,
    ) -> Result<Option<Vec<NonMappedSubModel>>> {
        Ok(self.non_mapped_sub_models())
    }
    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(self.model_config(config)?.num_layers())
    }
    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>>;

    /// [`Self::model_config`] of a MatFormer slice, which may leave layers of the config out.
    fn sliced_model_config(
        &self,
        config: &str,
        _slice: &MatformerSliceConfig,
    ) -> Result<Box<dyn ModelConfigLike>> {
        self.model_config(config)
    }

    /// [`Self::model_config`] for a load onto `device` with this paged cache, which a model may lay its cache out
    /// for (Inkling 2's sliding layers keep a window of their own on CUDA).
    fn model_config_for(
        &self,
        config: &str,
        _device: &inference_tensor::Device,
        _paged: Option<crate::paged_attention::PagedKvLayout>,
    ) -> Result<Box<dyn ModelConfigLike>> {
        self.model_config(config)
    }

    fn checkpoint_layer_index(&self, _config: &str, tensor_name: &str) -> Option<usize> {
        standard_layer_index(tensor_name)
    }
    /// What a speculative verify step's row past a decode step's holds in a captured graph (the logits, a proposer's
    /// taps, a recurrent rollback's stash), in bytes; `None` when the loader does not size it.
    fn speculative_row_bytes(&self, _config: &str) -> Result<Option<usize>> {
        Ok(None)
    }
    /// The depths below the configured one an auto-depth target also captures verify graphs for, up to
    /// `AUTO_EXTRA_DEPTH_GRAPH_MAX_BATCH` sequences.
    fn speculative_auto_depths(&self) -> &'static [usize] {
        &[]
    }
    /// Read from `config` once a sizing pass: a checkpoint tensor's bytes once loaded, by its name, safetensors dtype
    /// and stored bytes, where the loader keeps it otherwise than the inventory assumes (a float tensor at the model's
    /// dtype, any other as stored); `None` for that.
    fn checkpoint_tensor_bytes(&self, _config: &str) -> CheckpointTensorBytes {
        Box::new(|_, _, _| None)
    }
    /// The mapped layer each checkpoint layer belongs to, by checkpoint layer, where several make one (Nemotron-H's
    /// mixer and the feed-forward after it); `None` when they map one to one.
    fn checkpoint_layer_groups(&self, _config: &str) -> Result<Option<Vec<usize>>> {
        Ok(None)
    }
}

/// A config whose context length, at `key`, is cut to `max_model_len`, for a loader whose RoPE and sizing read only
/// that length (not one, like LongRoPE, that scales attention by it); longer than the trained context is an error.
pub fn cap_context_length<'a>(
    config: &'a str,
    key: &str,
    max_model_len: Option<usize>,
) -> Result<Cow<'a, str>> {
    let Some(max_model_len) = max_model_len else {
        return Ok(Cow::Borrowed(config));
    };
    let mut value: serde_json::Value = serde_json::from_str(config)?;
    let trained = value
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| anyhow::anyhow!("the config has no `{key}` to cut to max_model_len"))?;
    if max_model_len == 0 || max_model_len as u64 > trained {
        anyhow::bail!(
            "max_model_len={max_model_len} is outside the model's context of {trained} tokens"
        );
    }
    value[key] = serde_json::Value::from(max_model_len);
    Ok(Cow::Owned(serde_json::to_string(&value)?))
}

pub trait NormalModelLoader: IsqModelLoader + Send + Sync + DeviceMappedModelLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>>;
    fn runtime_config<'a>(
        &self,
        config: &'a str,
        max_model_len: Option<usize>,
    ) -> Result<Cow<'a, str>> {
        if let Some(max_model_len) = max_model_len {
            anyhow::bail!("max_model_len={max_model_len} is not supported by this model loader");
        }
        Ok(Cow::Borrowed(config))
    }
    fn is_gptx(&self, _config: &str) -> Result<bool> {
        Ok(true)
    }
    fn is_gptx_for(
        &self,
        config: &str,
        normal_loading_metadata: &NormalLoadingMetadata,
    ) -> Result<bool> {
        match normal_loading_metadata.rope_pairing {
            Some(RopePairing::Adjacent) => Ok(false),
            Some(RopePairing::HalfSplit) => Ok(true),
            None => match qk_rope_layout_from_config(config)? {
                Some(RopePairing::Adjacent) => Ok(false),
                Some(RopePairing::HalfSplit) => Ok(true),
                None => self.is_gptx(config),
            },
        }
    }
    fn supports_paged_attention(&self, _config: &str) -> Result<bool> {
        Ok(true)
    }
    /// [`Self::supports_paged_attention`] on `device`, for a model whose attention reads the paged cache on some only.
    fn supports_paged_attention_on(&self, config: &str, _device: &Device) -> Result<bool> {
        self.supports_paged_attention(config)
    }
    /// The chat template of a family whose checkpoints ship none, used when the checkpoint and request give none.
    fn default_chat_template(&self, _config: &str) -> Option<String> {
        None
    }
    /// The `(bos, eos)` tokens of a checkpoint that ships no tokenizer config.
    fn default_bos_eos(&self, _config: &str) -> Option<(String, String)> {
        None
    }
    /// The template for a checkpoint whose prompt format shows in `source`: the text of the encoder it ships in place
    /// of a template (inspected, never run), or a template its GGUF embeds, which this one then replaces.
    fn encoder_chat_template(&self, _config: &str, _source: &str) -> Option<String> {
        None
    }
    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>>;
    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        layer_indexed_device(
            LAYER_INDEX_PATTERN,
            self.model_config(config)?.num_layers(),
            loading_isq,
        )
    }
}

/// One clip's transcript as an audio-in decoder writes it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TranscriptText {
    pub language: Option<String>,
    pub text: String,
    /// The spans a model times itself (VibeVoice-ASR), in seconds on the clip; none for a plain transcript.
    pub segments: Vec<TimedSegment>,
}

/// A span of a transcript as the model timed it, with the speaker it names.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct TimedSegment {
    pub start: f64,
    pub end: f64,
    pub speaker: Option<u32>,
    pub text: String,
}

/// A transcript's word, timed on its clip by a model's alignment head; `speaker` the `<spk:N>` tag the transcript gave it.
#[derive(Clone, Debug, PartialEq)]
pub struct AlignedWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub speaker: Option<u32>,
}

/// How an audio-in decoder serves a transcription request: the whole prompt around one clip's placeholder, with the
/// answer prefix that forces an ISO-639-1 `language` when one is given, and the parse of its answer.
#[derive(Clone, Copy)]
pub struct AudioTranscriber {
    pub prompt: fn(language: Option<&str>, context: Option<&str>) -> anyhow::Result<String>,
    pub parse: fn(&str) -> TranscriptText,
    /// The model's own speaker attribution, for a model that writes it.
    pub speakers: Option<SpeakerPrompt>,
}

/// An audio-in decoder's own speaker attribution: the prompt asking for a `<spk:N>` tag before each speaker's turn,
/// and the parse of its answer to the plain transcript (the model's alignment head times the tagged answer).
#[derive(Clone, Copy)]
pub struct SpeakerPrompt {
    pub prompt: fn(language: Option<&str>, context: Option<&str>) -> anyhow::Result<String>,
    pub parse: fn(&str) -> TranscriptText,
}

impl std::fmt::Debug for AudioTranscriber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AudioTranscriber")
    }
}

pub trait MultimodalModelLoader: IsqModelLoader + Send + Sync + DeviceMappedModelLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>>;
    fn runtime_config<'a>(
        &self,
        config: &'a str,
        max_model_len: Option<usize>,
    ) -> Result<Cow<'a, str>> {
        if let Some(max_model_len) = max_model_len {
            anyhow::bail!(
                "max_model_len={max_model_len} is not supported by this multimodal loader"
            );
        }
        Ok(Cow::Borrowed(config))
    }
    /// The config with the processor config's media budgets in place of its own, where the activation estimates count
    /// tokens the processor makes.
    fn with_processor_budgets<'a>(
        &self,
        config: &'a str,
        _preprocessor: &PreProcessorConfig,
    ) -> Result<Cow<'a, str>> {
        Ok(Cow::Borrowed(config))
    }
    fn is_gptx(&self, _config: &str) -> bool {
        true
    }
    fn is_gptx_for(
        &self,
        config: &str,
        normal_loading_metadata: &NormalLoadingMetadata,
    ) -> Result<bool> {
        match normal_loading_metadata.rope_pairing {
            Some(RopePairing::Adjacent) => Ok(false),
            Some(RopePairing::HalfSplit) => Ok(true),
            None => match qk_rope_layout_from_config(config)? {
                Some(RopePairing::Adjacent) => Ok(false),
                Some(RopePairing::HalfSplit) => Ok(true),
                None => Ok(self.is_gptx(config)),
            },
        }
    }
    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>>;
    fn supports_paged_attention(&self, config: &str) -> bool;
    /// [`Self::supports_paged_attention`] on `device`, for a model whose attention reads the paged cache on some only.
    fn supports_paged_attention_on(&self, config: &str, _device: &Device) -> bool {
        self.supports_paged_attention(config)
    }
    fn supports_encoder_cache(&self, _config: &str) -> bool {
        false
    }
    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        // Default is false, specific model must override.
        false
    }
    fn auto_device_map_params(
        &self,
        _config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<AutoDeviceMapParams> {
        Ok(params.maybe_promote_to_multimodal())
    }
    fn modalities(&self, config: &str) -> Result<Modalities>;
    fn prefixer(&self, config: &str) -> Arc<dyn MultimodalPromptPrefixer>;
    /// For an audio-in decoder that transcribes, how a transcription request becomes its prompt and back.
    fn audio_transcriber(&self, _config: &str) -> Option<AudioTranscriber> {
        None
    }
    /// The tokenizer's special tokens are part of the model's answer (DeepSeek-OCR's layout and table tags), so the
    /// reply keeps them, all but the token that stops it.
    fn output_special_tokens(&self, _config: &str) -> bool {
        false
    }
    /// How to sample frames when decoding video inputs for this model.
    fn video_frame_sampling(
        &self,
        _config: &str,
        _processor: &PreProcessorConfig,
    ) -> VideoFrameSampling {
        VideoFrameSampling::default()
    }
    /// Return a default chat template (Jinja string) for models that don't ship a
    /// `tokenizer_config.json` or `chat_template.jinja`. Returns `None` by default.
    /// The `config` parameter is the raw model config JSON, used by `AutoMultimodalLoader`
    /// to delegate to the correct concrete loader.
    fn default_chat_template(&self, _config: &str) -> Option<String> {
        None
    }
    /// The template for a checkpoint whose prompt format shows in `source`: the text of the encoder it ships in place
    /// of a template (inspected, never run), or a template its GGUF embeds, which this one then replaces.
    fn encoder_chat_template(&self, _config: &str, _source: &str) -> Option<String> {
        None
    }
    /// Whether [`Self::default_chat_template`] also replaces a template a GGUF embeds: true for a family whose
    /// published GGUFs carry another model's template.
    fn template_overrides_gguf(&self, _config: &str) -> bool {
        false
    }
    /// Whether [`Self::default_chat_template`] also replaces the template of the checkpoint's own files: true for a
    /// family published with another model's.
    fn template_overrides_checkpoint(&self, _config: &str) -> bool {
        false
    }
    /// Return default (bos_token, eos_token) strings for models that don't ship a
    /// `tokenizer_config.json`. Used to populate the chat template context and
    /// EOS token detection. Returns `None` by default.
    fn default_bos_eos(&self, _config: &str) -> Option<(String, String)> {
        None
    }
    /// Whether the model times transcripts with its own tokenizer (a forced aligner), which loading then hands it
    /// under [`ALIGNMENT_TOKENIZER_KEY`] as an alignment tokenizer.
    fn aligns_with_own_tokenizer(&self, _config: &str) -> bool {
        false
    }
    /// `config` with the config of the text model its `text_model_id` names (`companion`) merged in; `tokenizer` is
    /// the checkpoint's `tokenizer.json`.
    fn with_companion_config(
        &self,
        _config: &str,
        _companion: &str,
        _tokenizer: &str,
    ) -> Result<String> {
        anyhow::bail!("this model loads no text model from another repository")
    }
    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        layer_indexed_device(
            LAYER_INDEX_PATTERN,
            self.model_config(config)?.num_layers(),
            loading_isq,
        )
    }
}

// the `model_type` of DeepSeek's own Janus repositories
const JANUS_ORIGINAL: &str = "multi_modality";

/// Refuses the config of a Janus Pro repository in DeepSeek's own layout, naming the converted ones.
pub fn refuse_original_janus(config: &str) -> Result<()> {
    #[derive(inference_json::FromJson)]
    struct Layout {
        model_type: Option<String>,
    }
    let layout: Layout = serde_json::from_str(config)?;
    if layout.model_type.as_deref() == Some(JANUS_ORIGINAL) {
        anyhow::bail!(
            "This is Janus Pro in DeepSeek's original layout, which is not supported. Load the converted weights \
             instead: `deepseek-community/Janus-Pro-7B` or `deepseek-community/Janus-Pro-1B`."
        );
    }
    Ok(())
}

/// A checkpoint's CTC alignment tokenizer (Nemotron 3.5 Transcribe's word timestamp head), which the loaders carry
/// inside the model's config under [`ALIGNMENT_TOKENIZER_KEY`].
pub const ALIGNMENT_TOKENIZER_FILE: &str = "alignment_tokenizer/tokenizer.json";
pub const ALIGNMENT_TOKENIZER_KEY: &str = "alignment_tokenizer";

/// The prompt encoder DeepSeek-V4 ships in place of a chat template.
pub const PROMPT_ENCODER_FILE: &str = "encoding/encoding_dsv4.py";

/// `config` with the alignment `tokenizer`'s JSON under [`ALIGNMENT_TOKENIZER_KEY`].
pub fn with_alignment_tokenizer(config: &str, tokenizer: &str) -> Result<String> {
    with_config_at(config, ALIGNMENT_TOKENIZER_KEY, tokenizer)
}

/// The config and weights of the audio codec a checkpoint keeps in a folder of its own (MiMo V2.5), which the loaders
/// carry inside the model's config under [`AUDIO_CODEC_KEY`] and among its weight files.
pub const AUDIO_CODEC_CONFIG_FILE: &str = "audio_tokenizer/config.json";
pub const AUDIO_CODEC_WEIGHTS_FILE: &str = "audio_tokenizer/model.safetensors";
pub const AUDIO_CODEC_KEY: &str = "audio_tokenizer";

/// `config` with the audio `codec`'s JSON under [`AUDIO_CODEC_KEY`].
pub fn with_audio_codec(config: &str, codec: &str) -> Result<String> {
    with_config_at(config, AUDIO_CODEC_KEY, codec)
}

/// The model that turns LFM2.5-Audio's frames into samples, in a folder beside the config. Its tensors share names with
/// the model's own, so the model reads the folder itself, whose path the runtime config carries under
/// [`AUDIO_DETOKENIZER_KEY`]. LFM2-Audio has [`MIMI_FILE`] in its place, and LFM2.5-Audio both.
pub const AUDIO_DETOKENIZER_FILES: [&str; 2] = [
    "audio_detokenizer/config.json",
    "audio_detokenizer/model.safetensors",
];
pub const AUDIO_DETOKENIZER_KEY: &str = "audio_detokenizer";
/// Kyutai's Mimi, under the name its own repositories give it.
pub const MIMI_FILE: &str = "tokenizer-e351c8d8-checkpoint125.safetensors";

/// The files of LFM3's codec, whose folder has the name of MiMo V2.5's.
pub const LIQUID_CODEC_FILES: [&str; 2] = [AUDIO_CODEC_CONFIG_FILE, AUDIO_CODEC_WEIGHTS_FILE];
const LIQUID_CODEC: &str = "liquid_codec";

/// Whether `config_file` is that of LFM3's codec, which the model reads from its folder as `AUDIO_DETOKENIZER_FILES`.
pub fn is_liquid_codec(config_file: &std::path::Path) -> bool {
    let json = std::fs::read(config_file).unwrap_or_default();
    serde_json::from_slice::<serde_json::Value>(&json)
        .is_ok_and(|config| config["model_type"] == LIQUID_CODEC)
}

/// The folder of the detokenizer or of LFM3's codec where `dir` holds a whole one, else Mimi's file.
pub fn audio_detokenizer_beside(dir: &std::path::Path) -> Option<PathBuf> {
    if dir.join(AUDIO_CODEC_WEIGHTS_FILE).is_file()
        && is_liquid_codec(&dir.join(AUDIO_CODEC_CONFIG_FILE))
    {
        return Some(dir.join(AUDIO_CODEC_KEY));
    }
    if AUDIO_DETOKENIZER_FILES
        .iter()
        .all(|file| dir.join(file).is_file())
    {
        return Some(dir.join(AUDIO_DETOKENIZER_KEY));
    }
    Some(dir.join(MIMI_FILE)).filter(|file| file.is_file())
}

/// The files of what `audio_detokenizer_beside` finds in `dir`, each with its path there.
pub fn audio_detokenizer_files_beside(dir: &std::path::Path) -> Vec<(PathBuf, PathBuf)> {
    let files = match audio_detokenizer_beside(dir) {
        Some(found) if found.ends_with(AUDIO_CODEC_KEY) => LIQUID_CODEC_FILES.to_vec(),
        Some(found) if found.is_dir() => AUDIO_DETOKENIZER_FILES.to_vec(),
        Some(_) => vec![MIMI_FILE],
        None => Vec::new(),
    };
    files
        .into_iter()
        .map(|file| (dir.join(file), PathBuf::from(file)))
        .collect()
}

/// `config` naming what `audio_detokenizer_beside` finds in `config_file`'s directory.
pub fn with_audio_detokenizer_beside<'a>(
    config: Cow<'a, str>,
    config_file: &std::path::Path,
) -> Result<Cow<'a, str>> {
    let Some(path) = config_file.parent().and_then(audio_detokenizer_beside) else {
        return Ok(config);
    };
    let path = serde_json::to_string(&path)?;
    Ok(Cow::Owned(with_config_at(
        &config,
        AUDIO_DETOKENIZER_KEY,
        &path,
    )?))
}

fn with_config_at(config: &str, key: &str, value: &str) -> Result<String> {
    let mut config: serde_json::Value = serde_json::from_str(config)?;
    config
        .as_object_mut()
        .context("the model config is not a JSON object")?
        .insert(key.to_string(), serde_json::from_str(value)?);
    Ok(config.to_string())
}

/// The repository a config names for its text model when it does not describe that model itself (Ultravox's
/// `text_model_id`), whose config [`MultimodalModelLoader::with_companion_config`] merges in.
pub fn companion_model_id(config: &str) -> Result<Option<String>> {
    let config: serde_json::Value = serde_json::from_str(&encode_non_finite_floats(config))?;
    if config.get(COMPANION_CONFIG_KEY).is_some() {
        return Ok(None);
    }
    Ok(config
        .get(COMPANION_MODEL_KEY)
        .and_then(|model_id| model_id.as_str())
        .map(str::to_string))
}

pub trait EmbeddingModelLoader: IsqModelLoader + Send + Sync + DeviceMappedModelLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn EmbeddingModel + Send + Sync>>;
    /// Half-split RoPE, unless a GGUF translation stamped the adjacent pairs llama.cpp's Llama converter writes.
    fn is_gptx(&self, config: &str) -> Result<bool> {
        Ok(!matches!(
            qk_rope_layout_from_config(config)?,
            Some(RopePairing::Adjacent)
        ))
    }
    fn has_causal_attention(&self, config: &str) -> Result<bool>;
    /// A classifier outputs its logits per input, with no sentence-transformers modules after it.
    fn is_classifier(&self, _config: &str) -> Result<bool> {
        Ok(false)
    }
    /// Whether it is a classifier that scores a (query, document) pair with one logit, as reranking needs.
    fn scores_pairs(&self, _config: &str) -> Result<bool> {
        Ok(false)
    }
    /// The tasks a request may name, each picking one of the model's adapters; `None` for a model without them.
    fn embedding_tasks(&self, _config: &str) -> Result<Option<crate::embedding::EmbeddingTasks>> {
        Ok(None)
    }
    /// Whether the model's own code pools the last token, for a `modules.json` that lists no pooling.
    fn pools_last_token(&self, _config: &str) -> Result<bool> {
        Ok(false)
    }
    /// The width of the states the model returns, to be pooled.
    fn state_width(&self, config: &str) -> Result<usize> {
        Ok(self.model_config(config)?.hidden_size())
    }
    /// Whether the model keeps attention off the tokens `EmbeddingExtras::attended` hides, as late interaction needs.
    fn hides_tokens(&self, _config: &str) -> Result<bool> {
        Ok(false)
    }
    /// A decision model's budgets and calibration; `None` for an embedder or a reranker.
    fn decision_spec(&self, _config: &str) -> Result<Option<crate::decision::DecisionSpec>> {
        Ok(None)
    }
    /// How the model reads images and audio; `None` for one that embeds text only, which leaves the processor config
    /// unread.
    fn media_processor(
        &self,
        _config: &str,
        _preprocessor: &dyn Fn() -> Result<PreProcessorConfig>,
    ) -> Result<Option<Arc<dyn crate::embedding::media::EmbeddingMediaProcessor>>> {
        Ok(None)
    }
    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>>;
    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        layer_indexed_device(
            LAYER_INDEX_PATTERN,
            self.model_config(config)?.num_layers(),
            loading_isq,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{MessagePart, MultimodalPromptPrefixer, cap_context_length, place_media};

    const IMAGE: &str = "<image>";

    #[derive(Default)]
    struct Marks {
        separator: &'static str,
        takes_marks: bool,
        clip_last: bool,
    }

    impl MultimodalPromptPrefixer for Marks {
        fn image(&self, _index: usize) -> String {
            IMAGE.to_string()
        }
        fn audio(&self, index: usize) -> String {
            format!("<audio {index}>")
        }
        fn placed_image(&self) -> Option<&'static str> {
            self.takes_marks.then_some(IMAGE)
        }
        fn separator(&self) -> &'static str {
            self.separator
        }
        fn around_text(&self, audios: usize) -> Option<(String, String)> {
            self.clip_last
                .then(|| ("Do: ".to_string(), "<clip>".repeat(audios)))
        }
    }

    fn text(text: &str) -> MessagePart {
        MessagePart::Text(text.to_string())
    }

    /// The text of the placed parts, what the engine wrote in brackets.
    fn placed(prefixer: &Marks, parts: &[MessagePart]) -> String {
        let placed = place_media(prefixer, parts.to_vec());
        let (text, mut shown, mut last) = (placed.text(), String::new(), 0);
        for range in placed.written {
            shown += &format!("{}[{}]", &text[last..range.start], &text[range.clone()]);
            last = range.end;
        }
        shown + &text[last..]
    }

    #[test]
    fn media_stay_where_the_message_has_them() {
        let (image, audio) = (MessagePart::Image, MessagePart::Audio);
        let marks = Marks::default();
        let mixed = [
            text("a"),
            image(0),
            text("b "),
            text("c"),
            audio(3),
            image(1),
        ];
        assert_eq!(placed(&marks, &mixed), "a[<image>]b c[<audio 3>][<image>]");
        let kept = place_media(&marks, mixed.to_vec()).parts;
        let written = [text(IMAGE), text("<audio 3>")];
        let kept = kept.into_iter().filter(|part| !written.contains(part));
        assert_eq!(kept.collect::<Vec<_>>(), mixed);

        let blocks = Marks {
            separator: "|",
            ..Marks::default()
        };
        assert_eq!(placed(&blocks, &mixed[..3]), "a[|][<image>][|]b ");
        assert_eq!(placed(&blocks, &[text("a"), text("b")]), "ab");

        let clip_last = Marks {
            clip_last: true,
            ..Marks::default()
        };
        assert_eq!(
            placed(&clip_last, &[audio(0), text("hear")]),
            "[Do: ]hear[<clip>]"
        );
        assert_eq!(placed(&clip_last, &[text("read")]), "read");
    }

    #[test]
    fn placeholders_are_told_from_text_that_spells_them() {
        let image = MessagePart::Image;
        let spelled = text("a <image> b");
        assert_eq!(
            placed(&Marks::default(), &[image(0), spelled.clone()]),
            "[<image>]a <image> b"
        );
        let marks = Marks {
            takes_marks: true,
            ..Marks::default()
        };
        // one spelled for two images places none of them
        assert_eq!(
            placed(&marks, &[image(0), image(1), spelled.clone()]),
            "[<image>][<image>]a <image> b"
        );
        assert_eq!(
            placed(&marks, &[image(0), text("x "), spelled.clone()]),
            "x a [<image>] b"
        );
        assert_eq!(placed(&marks, &[spelled]), "a <image> b");
    }

    const KEY: &str = "max_position_embeddings";
    const CONFIG: &str = r#"{"max_position_embeddings":131072,"hidden_size":64}"#;

    #[test]
    fn a_context_cap_cuts_only_within_the_trained_length() -> anyhow::Result<()> {
        assert_eq!(cap_context_length(CONFIG, KEY, None)?, CONFIG);
        let capped: serde_json::Value =
            serde_json::from_str(&cap_context_length(CONFIG, KEY, Some(4096))?)?;
        assert_eq!(capped[KEY], 4096);
        assert_eq!(capped["hidden_size"], 64);
        assert!(cap_context_length(CONFIG, KEY, Some(262_144)).is_err());
        assert!(cap_context_length(CONFIG, KEY, Some(0)).is_err());
        assert!(cap_context_length(CONFIG, "seq_length", Some(4096)).is_err());
        Ok(())
    }
}
