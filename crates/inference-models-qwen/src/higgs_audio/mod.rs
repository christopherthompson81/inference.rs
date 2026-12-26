//! Higgs Audio v3 STT: Whisper's encoder over 4 s chunks, pooled by two before its final norm, a projector that halves
//! the positions again, and a Qwen3 decoder whose audio placeholders take the projected audio.

pub mod config;
pub mod inputs_processor;
pub mod transcription;

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Conv1d, Conv1dConfig, Linear, Module};
use inference_tensor::{Device, Result, Tensor};

use crate::qwen2_audio::POOL;
use crate::qwen3::Model as Qwen3;
use crate::{
    amoe::AnyMoeBaseModelMixin,
    audio::whisper::WhisperEncoder,
    kv_cache::EitherCache,
    layers::{conv1d, linear},
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, ModelConfigMetadata},
    utils::unvarbuilder::UnVarBuilder,
};
pub use config::Config;

const MODEL: &str = "Higgs Audio";
pub const PROJECTOR: &str = "audio_encoder_proj";
pub const LM_HEAD: &str = "audio_decoder_proj.text_lm_head";
pub const PROJECTOR_KERNEL: usize = 3;
const PROJECTOR_STRIDE: usize = 2;
/// The projector's inner width, whatever the decoder's.
pub const PROJECTOR_HIDDEN: usize = 2048;
// 4 s chunks encoded at once, which bounds a long recording's activations
const CHUNK_BATCH: usize = 16;

/// One clip's `(chunks, n_mels, frames)` log-mel, with the encoder positions each chunk's real frames give.
pub struct AudioClip {
    pub mel: Tensor,
    pub positions: Vec<usize>,
}

/// The encoder positions `frames` log-mel frames give through its stride-2 convolution.
pub fn encoder_positions(frames: usize) -> usize {
    frames.saturating_sub(1) / 2 + 1
}

/// The tokens a chunk of `positions` encoder positions fills: whole pooled pairs, then the projector's stride.
pub fn token_count(positions: usize) -> usize {
    (positions / POOL).div_ceil(PROJECTOR_STRIDE)
}

pub struct HiggsAudioSpecificArgs {
    /// The clips of the batch whose placeholders this step holds, in prompt order.
    pub audio: Vec<AudioClip>,
}

pub struct Projector {
    temporal: Conv1d,
    linear1: Linear,
    linear2: Linear,
}

impl Projector {
    pub fn new(d_model: usize, hidden: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let depthwise = Conv1dConfig {
            padding: 1,
            stride: PROJECTOR_STRIDE,
            groups: d_model,
            ..Default::default()
        };
        Ok(Self {
            temporal: conv1d(
                d_model,
                d_model,
                PROJECTOR_KERNEL,
                depthwise,
                vb.pp("temporal"),
            )?,
            linear1: linear(d_model, PROJECTOR_HIDDEN, vb.pp("linear1"))?,
            linear2: linear(PROJECTOR_HIDDEN, hidden, vb.pp("linear2"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self
            .temporal
            .forward(&xs.transpose(1, 2)?)?
            .transpose(1, 2)?;
        self.linear2.forward(&self.linear1.forward(&xs)?.relu()?)
    }

    fn residual_tensors(&self, uvb: &UnVarBuilder) {
        uvb.pp("temporal").add(&self.temporal);
        uvb.pp("linear1").add(&self.linear1);
        uvb.pp("linear2").add(&self.linear2);
    }
}

pub struct HiggsAudioModel {
    text: Qwen3,
    audio: WhisperEncoder,
    projector: Projector,
    audio_token: u32,
}

impl HiggsAudioModel {
    pub fn new(
        config: &Config,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let audio_vb = vb
            .clone()
            .without_lora_registry()
            .set_device(normal_loading_metadata.real_device.clone());
        let audio_config = &config.audio_encoder_config;
        let text_config = config.text();
        let audio = WhisperEncoder::new(&audio_config.encoder(), audio_vb.pp("audio_tower"))?;
        let projector = Projector::new(
            audio_config.d_model,
            text_config.hidden_size,
            audio_vb.pp(PROJECTOR),
        )?;
        let text = Qwen3::new_inner(
            &text_config.decoder_spec()?,
            vb.clone(),
            vb.pp(LM_HEAD),
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            text,
            audio,
            projector,
            audio_token: config.audio_in_token_idx,
        })
    }

    // chunks of the same length run together; a shorter last one attends to its real positions only
    fn embed_audio(&self, clip: &AudioClip) -> Result<Tensor> {
        let mel = clip.mel.to_dtype(self.projector.linear1.weight().dtype())?;
        let mut projected = Vec::new();
        let mut start = 0;
        for same in clip.positions.chunk_by(|a, b| a == b) {
            for batch in same.chunks(CHUNK_BATCH) {
                // a tail of a frame or two fills no token
                if token_count(batch[0]) > 0 {
                    let mel = mel.narrow(0, start, batch.len())?;
                    projected.push(self.embed_chunks(&mel, batch[0])?);
                }
                start += batch.len();
            }
        }
        Tensor::cat(&projected, 0)
    }

    fn embed_chunks(&self, mel: &Tensor, positions: usize) -> Result<Tensor> {
        let xs = self.audio.embed(mel)?;
        let (chunks, width, hidden) = xs.dims3()?;
        let keys = (positions < width).then_some(positions);
        let xs = self.audio.encode_keys(&xs, keys)?;
        let pooled = xs
            .narrow(1, 0, width / POOL * POOL)?
            .reshape((chunks, width / POOL, POOL, hidden))?
            .mean(2)?;
        self.projector
            .forward(&self.audio.norm(&pooled)?)?
            .narrow(1, 0, token_count(positions))?
            .contiguous()?
            .flatten(0, 1)
    }

    fn forward_inner(
        &self,
        input_ids: &Tensor,
        args: HiggsAudioSpecificArgs,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut embeds = self.text.get_input_embeddings(input_ids)?;
        if !args.audio.is_empty() {
            let projected = args
                .audio
                .iter()
                .map(|clip| self.embed_audio(clip))
                .collect::<Result<Vec<_>>>()?;
            let projected = Tensor::cat(&projected, 0)?;
            embeds = place_token_features(&embeds, input_ids, self.audio_token, &projected, MODEL)?;
        }
        self.text.forward_embeds(input_ids, embeds, ctx)
    }
}

impl IsqModel for HiggsAudioModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let mut tensors = self.text.residual_tensors_m(UnVarBuilder::new());
        let uvb = UnVarBuilder::new();
        self.projector.residual_tensors(&uvb.pp(PROJECTOR));
        tensors.extend(uvb.to_safetensors());
        tensors.extend(
            self.audio
                .residual_tensors()
                .into_iter()
                .map(|(name, tensor)| (format!("audio_tower.{name}"), tensor)),
        );
        tensors
    }
}

impl crate::speculative::SpeculativeTargetMixin for HiggsAudioModel {}
impl crate::model::BlockDiffusionMixin for HiggsAudioModel {}
impl AnyMoeBaseModelMixin for HiggsAudioModel {}

impl MultimodalModel for HiggsAudioModel {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        self.text.layer_stream()
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn std::any::Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let args = *model_specific_args
            .downcast::<HiggsAudioSpecificArgs>()
            .expect("Cannot downcast into `HiggsAudioSpecificArgs`");
        self.forward_inner(input_ids, args, ctx)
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

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn std::any::Any> {
        Box::new(HiggsAudioSpecificArgs { audio: Vec::new() })
    }

    fn supports_packed_prefill(&self) -> bool {
        false
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }
}
