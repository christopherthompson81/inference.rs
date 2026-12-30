//! LFM3-VL (`Lfm3VlForConditionalGeneration`): a hybrid vision tower in front of LFM3, for images and video. LFM3-Audio
//! has the parts of `lfm3_audio` in its place, and LFM3-Omni both.

pub mod inputs_processor;
pub mod vision;

use std::{
    any::Any,
    sync::{Arc, Mutex, OnceLock},
};

use inference_nn::loaders::AUDIO_DETOKENIZER_KEY;
use inference_quant::{PackFactor, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Result, Tensor};
use tokenizers::Tokenizer;

use crate::{
    amoe::AnyMoeBaseModelMixin,
    kv_cache::EitherCache,
    layers::Activation,
    lfm2,
    lfm2_audio::{
        reply::{ReplySpeaker, ReplyStep, speak, without_tokens},
        speech::CodecSource,
    },
    lfm3_audio::{self, AudioConfig, reply::speaker, tower::AudioTower},
    media_inputs::{
        audio_reply::{AudioReplyHandle, AudioReplyOptions},
        image_prompt::ImagePromptArgs,
        media::place_token_features,
    },
    model::{
        BlockDiffusionMixin, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
        NormalModel,
    },
    paged_attention::{
        AttentionImplementation, ModelConfigLike, ModelConfigMetadata,
        encoder_cache::EncoderCacheManager,
    },
    speculative::SpeculativeTargetMixin,
    utils::unvarbuilder::UnVarBuilder,
    vision::image_text::{ImageTower, encode_images},
};

use vision::VisionTower;

const VL: &str = "LFM3-VL";
const AUDIO: &str = "LFM3-Audio";
const OMNI: &str = "LFM3-Omni";
const SPEECH_NEEDS: &str = "These weights lack LFM3's depth decoder or its codec. To hear replies, load the original \
    safetensors repository or a UQFF written from it.";
/// Where a checkpoint keeps the text model.
pub(crate) const TEXT: &str = "model.language_model";
const ENCODER_CACHE_IMAGES: usize = 32;

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct VisionRope {
    pub rope_theta: f64,
    pub rope_type: String,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub layer_types: Vec<String>,
    pub conv_kernel_size: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub norm_eps: f64,
    pub rope_parameters: VisionRope,
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn patch_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size.pow(2)
    }

    fn weight_elems(&self) -> usize {
        let (h, ff, head_dim) = (self.hidden_size, self.intermediate_size, self.head_dim());
        let attention = 2 * h * (h + self.num_key_value_heads * head_dim) + 2 * head_dim;
        let conv = 4 * h * h + h * self.conv_kernel_size.pow(2);
        let layers = self.layer_types.iter().map(|kind| match kind.as_str() {
            vision::CONV => conv,
            _ => attention,
        });
        let shared = 3 * h * ff + 2 * h;
        self.patch_dim() * h + h + layers.map(|operator| operator + shared).sum::<usize>()
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Config {
    pub text_config: lfm2::Config,
    pub vision_config: VisionConfig,
    pub image_token_id: u32,
    pub video_token_id: u32,
    /// The pixels an image keeps where the processor config, which a GGUF pair has not, says nothing.
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    /// The pixels a larger image is scaled down to before its size is fitted, as d1 bounds its pictures.
    pub input_max_pixels: Option<usize>,
    pub downsample_factor: usize,
    pub projector_bias: bool,
    pub projector_hidden_act: Activation,
    pub projector_hidden_size: usize,
    pub projector_layer_norm_eps: f64,
}

impl Config {
    /// The weights of the tower and the projector.
    pub fn tower_elems(&self) -> usize {
        let vision = &self.vision_config;
        let (merged, hidden) = (
            vision.hidden_size * self.downsample_factor.pow(2),
            self.projector_hidden_size,
        );
        let bias = usize::from(self.projector_bias);
        let out = self.text_config.hidden_size;
        let projector = 2 * vision.hidden_size + (merged + bias) * hidden + (hidden + bias) * out;
        vision.weight_elems() + projector
    }
}

/// The config of a model that sees, hears or does both.
#[derive(Debug, Clone)]
pub struct MediaConfig {
    pub vision: Option<Config>,
    pub audio: Option<AudioConfig>,
    /// `inference_nn::loaders::AUDIO_DETOKENIZER_KEY`, where the model has a codec
    pub codec: Option<serde_json::Value>,
}

impl MediaConfig {
    pub fn from_json(json: &str) -> anyhow::Result<Self> {
        let config: serde_json::Value = serde_json::from_str(json)?;
        let has = |key: &str| config.get(key).is_some();
        let vision = has("vision_config").then(|| Config::from_json(json));
        let audio = lfm3_audio::config::hears(&config).then(|| AudioConfig::from_json(json));
        let config = Self {
            vision: vision.transpose()?,
            audio: audio.transpose()?,
            codec: config.get(AUDIO_DETOKENIZER_KEY).cloned(),
        };
        anyhow::ensure!(
            config.vision.is_some() || config.audio.is_some(),
            "an LFM3 media config has neither a vision nor an audio encoder"
        );
        Ok(config)
    }

    pub fn text(&self) -> &lfm2::Config {
        let vision = self.vision.as_ref().map(|cfg| &cfg.text_config);
        vision
            .or(self.audio.as_ref().map(|cfg| &cfg.text))
            .expect("one of the two")
    }

    /// Where the checkpoint keeps the text model.
    pub fn text_name(&self) -> &'static str {
        self.audio.as_ref().map_or(TEXT, |cfg| cfg.names.text)
    }

    /// The weights that hear and speak, counted as f32 where the model keeps them so.
    pub fn audio_elems(&self) -> anyhow::Result<usize> {
        let Some(audio) = &self.audio else {
            return Ok(0);
        };
        let stack = |cfg: &lfm2::Config| -> usize {
            let layers = cfg.layer_sizes_in_bytes(DType::U8, PackFactor::ONE);
            layers.into_iter().sum()
        };
        let widened = DType::F32.size_in_bytes() / DType::BF16.size_in_bytes();
        let encoder = widened * (stack(&audio.encoder.stack) + audio.encoder.front_elems());
        let (Some(codec), Some(speech)) = (&self.codec, &audio.speech) else {
            return Ok(encoder);
        };
        let (dim, width) = (speech.depth.hidden_size, audio.text.hidden_size);
        let codes = speech.codebooks * speech.rows * (dim + width);
        let depth = codes + speech.codebooks * dim * width + stack(&speech.depth);
        let codec = CodecSource::new(codec.clone()).size_in_bytes(speech.codebooks)?;
        Ok(encoder + depth + codec / DType::BF16.size_in_bytes())
    }

    pub fn model(&self) -> &'static str {
        match (&self.vision, &self.audio) {
            (_, None) => VL,
            (None, Some(_)) => AUDIO,
            (Some(_), Some(_)) => OMNI,
        }
    }
}

/// What a step knows of its replies: those spoken, and what the others may not say.
pub struct ReplyArgs {
    pub(crate) spoken: Option<ReplyStep>,
    pub(crate) unspeakable: Vec<u32>,
}

pub struct Lfm3VlModel {
    model: &'static str,
    text_name: &'static str,
    vision: Option<VisionTower>,
    audio: Option<AudioTower>,
    speaker: Option<ReplySpeaker>,
    text: lfm2::Model,
    vocab: usize,
    encoder_cache: Mutex<EncoderCacheManager>,
    /// what to add to the logits of a reply in text alone
    text_only: OnceLock<Tensor>,
}

impl Lfm3VlModel {
    pub fn new(
        cfg: &MediaConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> anyhow::Result<Self> {
        let vb_tower = vb.clone().without_lora_registry();
        let vb_tower = vb_tower.set_device(normal_loading_metadata.real_device.clone());
        let vision = cfg.vision.as_ref();
        let audio = cfg.audio.as_ref();
        let tower = |audio: &AudioConfig| AudioTower::new(&audio.encoder, &audio.names, &vb_tower);
        let speaker = audio.map(|audio| speaker(cfg.model(), audio, cfg.codec.clone(), &vb_tower));
        Ok(Self {
            model: cfg.model(),
            text_name: cfg.text_name(),
            vision: vision
                .map(|vision| VisionTower::new(vision, &vb_tower))
                .transpose()?,
            audio: audio.map(tower).transpose()?,
            speaker: speaker.transpose()?.flatten(),
            text: lfm2::Model::new_inner(
                cfg.text(),
                vb.pp(cfg.text_name()),
                vb.pp("lm_head"),
                is_gptx,
                normal_loading_metadata,
                attention_mechanism,
            )?,
            vocab: cfg.text().vocab_size,
            encoder_cache: Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_IMAGES)),
            text_only: OnceLock::new(),
        })
    }

    /// `logits` of replies in text alone, without the tokens that open speech or stand for media.
    fn without_speech(&self, logits: &Tensor, tokens: &[u32]) -> Result<Tensor> {
        // the placeholder of rows a scorer took
        if logits.dim(D::Minus1)? == 1 {
            return Ok(logits.clone());
        }
        if self.text_only.get().is_none() {
            let mask = without_tokens(tokens, self.vocab, logits.device())?;
            let _ = self.text_only.set(mask);
        }
        // not every step's logits have the same type
        let mask = self.text_only.get().expect("set above");
        logits.broadcast_add(&mask.to_dtype(logits.dtype())?)
    }

    fn logits(
        &self,
        input_ids: &Tensor,
        mut embeds: Tensor,
        ReplyArgs {
            spoken,
            unspeakable,
        }: ReplyArgs,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let (Some(speaker), Some(step)) = (&self.speaker, spoken) else {
            let logits = self.text.forward_embeds(input_ids, embeds, ctx)?;
            return self.without_speech(&logits, &unspeakable);
        };
        if !step.frames.is_empty() {
            let token = Tensor::new(&[step.frame_token], embeds.device())?;
            embeds = speaker.place_frames(embeds, input_ids, &step, &self.text.embed(&token)?)?;
        }
        let hidden = self.text.hidden_embeds(input_ids, embeds, ctx)?;
        let logits = ctx.lm_head(self.text.head(), &hidden)?;
        speak(&hidden, &logits, &step, |logits| {
            self.without_speech(logits, &unspeakable)
        })
    }
}

impl IsqModel for Lfm3VlModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        if let Some(vision) = &self.vision {
            uvb.extend(vision.residual_tensors());
        }
        if let Some(audio) = &self.audio {
            audio
                .residual_tensors(&uvb)
                .expect("views of weights already loaded");
        }
        if let Some(speaker) = &self.speaker {
            speaker.residual_tensors(&uvb);
        }
        let mut tensors = uvb.to_safetensors();
        let text = UnVarBuilder::new().pp(self.text_name);
        tensors.extend(self.text.residual_tensors_m(text));
        tensors
    }
}

impl AnyMoeBaseModelMixin for Lfm3VlModel {}
impl SpeculativeTargetMixin for Lfm3VlModel {}
impl BlockDiffusionMixin for Lfm3VlModel {}

impl MultimodalModel for Lfm3VlModel {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        self.text.layer_stream()
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let ImagePromptArgs {
            mut images,
            clips,
            replies,
            ..
        } = *model_specific_args
            .downcast()
            .expect("an image model's arguments are `ImagePromptArgs`");
        let mut embeds = self.text.embed(input_ids)?;
        images.sort_by_key(|image| image.token);
        for images in images.chunk_by(|a, b| a.token == b.token) {
            let Some(tower) = &self.vision else {
                inference_tensor::bail!("{} sees no images", self.model)
            };
            let features = encode_images(tower, images, &self.encoder_cache)?;
            let token = images[0].token;
            embeds = place_token_features(&embeds, input_ids, token, &features, self.model)?;
        }
        if let (Some(tower), Some(clip)) = (&self.audio, clips.first()) {
            let token = clip.token;
            let heard = clips
                .iter()
                .map(|clip| tower.forward(&clip.features.to_device(tower.device())?))
                .collect::<Result<Vec<_>>>()?;
            let heard = Tensor::cat(&heard, 0)?;
            embeds = place_token_features(&embeds, input_ids, token, &heard, self.model)?;
        }
        match replies {
            Some(replies) => {
                let replies = *replies
                    .downcast()
                    .expect("LFM3's prompt gives its replies as `ReplyArgs`");
                self.logits(input_ids, embeds, replies, ctx)
            }
            None => self.text.forward_embeds(input_ids, embeds, ctx),
        }
    }

    fn device(&self) -> &Device {
        self.text.device()
    }

    fn cache(&self) -> &EitherCache {
        self.text.cache()
    }

    fn max_seq_len(&self) -> usize {
        self.text.max_seq_len()
    }

    fn config(&self) -> &ModelConfigMetadata {
        self.text.config()
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.text.model_config()
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(ImagePromptArgs::default())
    }

    fn supports_packed_prefill(&self) -> bool {
        self.text.supports_packed_prefill()
    }

    fn bidirectional_prompt(&self) -> bool {
        NormalModel::bidirectional_prompt(&self.text)
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }

    fn speaks_replies(&self) -> bool {
        self.speaker.is_some()
    }

    fn speech_needs(&self) -> Option<&'static str> {
        (self.audio.is_some() && self.speaker.is_none()).then_some(SPEECH_NEEDS)
    }

    fn start_audio_reply(
        &self,
        options: &AudioReplyOptions,
        tokenizer: &Tokenizer,
    ) -> Result<Option<AudioReplyHandle>> {
        self.speaker
            .as_ref()
            .map(|speaker| speaker.start(options, tokenizer))
            .transpose()
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }
}
