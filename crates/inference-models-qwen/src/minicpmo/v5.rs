//! MiniCPM-o 5.5 (`openbmb/MiniCPM-o-5_5`): Qwen3.5 MoE text backbone (`llm.*`),
//! MiniCPM-V 4.7 vision tower (`vpm.*` + `resampler.mlp.0.*`), and Whisper-medium audio
//! encoder (`apm.*` + `audio_projection_layer.*` + `AvgPool1d`).

use std::{
    any::Any,
    sync::{Arc, Mutex},
};

use inference_nn::audio::whisper::WhisperEncoder;
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    kv_cache::EitherCache,
    layers::linear,
    media_inputs::image_prompt::PromptImage,
    minicpm_v::MiniCpmVTower,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, ModelConfigLike, ModelConfigMetadata,
        encoder_cache::{CacheModality, EncoderCacheManager},
    },
    qwen3_5::Qwen3_5TextModel,
    utils::unvarbuilder::UnVarBuilder,
    vision::{
        image_text::encode_images,
        mrope::{PromptPlanes, text_decode_position_ids_from_context},
    },
};

use super::config::{MiniCpmO5AudioConfig, MiniCpmO5Config};

const ENCODER_CACHE_ITEMS: usize = 32;

pub struct MiniCpmO5AudioTower {
    apm: WhisperEncoder,
    linear1: Linear,
    linear2: Linear,
    pool_step: usize,
    device: Device,
    dtype: DType,
}

impl MiniCpmO5AudioTower {
    pub fn new(
        audio_cfg: &MiniCpmO5AudioConfig,
        llm_hidden: usize,
        pool_step: usize,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let apm = WhisperEncoder::new(&audio_cfg.encoder(), vb.pp("apm"))?;
        let proj_vb = vb.pp("audio_projection_layer");
        let linear1 = linear(audio_cfg.d_model, llm_hidden, proj_vb.pp("linear1"))?;
        let linear2 = linear(llm_hidden, llm_hidden, proj_vb.pp("linear2"))?;
        Ok(Self {
            apm,
            linear1,
            linear2,
            pool_step: pool_step.max(1),
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    /// `(1, n_mels, frames)` log-mel -> `(out_tokens, llm_hidden)`.
    pub fn encode(&self, mel: &Tensor) -> Result<Tensor> {
        let mel = mel.to_device(&self.device)?.to_dtype(self.dtype)?;
        let states = self.apm.forward(&mel)?;
        let projected = self
            .linear2
            .forward(&self.linear1.forward(&states)?.relu()?)?;
        let (_b, seq_len, hidden) = projected.dims3()?;
        let pooled = if seq_len >= self.pool_step {
            let out_len = seq_len / self.pool_step;
            projected
                .narrow(1, 0, out_len * self.pool_step)?
                .reshape((out_len, self.pool_step, hidden))?
                .mean(1)?
        } else {
            projected.mean(1)?
        };
        Ok(pooled)
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp("apm").extend(self.apm.residual_tensors());
        let proj = uvb.pp("audio_projection_layer");
        proj.pp("linear1").add(&self.linear1);
        proj.pp("linear2").add(&self.linear2);
        uvb.to_safetensors()
    }
}

#[derive(Clone)]
pub struct MiniCpmO5AudioClip {
    pub mel: Tensor,
    pub hash: u64,
}

#[derive(Clone, Copy, Default)]
pub struct MiniCpmO5Markers {
    pub im_start: u32,
    pub im_end: u32,
    pub slice_start: u32,
    pub slice_end: u32,
    pub audio_start: u32,
    pub audio_end: u32,
    pub unk: u32,
}

#[derive(Default)]
pub struct MiniCpmO5SpecificArgs {
    pub images: Vec<PromptImage>,
    pub audios: Vec<MiniCpmO5AudioClip>,
    pub markers: MiniCpmO5Markers,
    pub positions: Option<PromptPlanes>,
}

fn find_delimited_unk_positions(ids: &[u32], m: MiniCpmO5Markers) -> (Vec<u32>, Vec<u32>) {
    let mut image_pos = Vec::new();
    let mut audio_pos = Vec::new();
    let mut in_image = false;
    let mut in_audio = false;
    for (i, &id) in ids.iter().enumerate() {
        if id == m.im_start || id == m.slice_start {
            in_image = true;
            continue;
        }
        if id == m.im_end || id == m.slice_end {
            in_image = false;
            continue;
        }
        if id == m.audio_start {
            in_audio = true;
            continue;
        }
        if id == m.audio_end {
            in_audio = false;
            continue;
        }
        if id == m.unk {
            let pos = u32::try_from(i).expect("token index fits u32");
            if in_image {
                image_pos.push(pos);
            } else if in_audio {
                audio_pos.push(pos);
            }
        }
    }
    (image_pos, audio_pos)
}

fn place_at_positions(
    embeds: &Tensor,
    positions: &[u32],
    features: &Tensor,
    label: &str,
) -> Result<Tensor> {
    if positions.len() != features.dim(0)? {
        inference_tensor::bail!(
            "MiniCPM-o 5.5 {label} features and placeholder tokens do not match, tokens: {}, features: {}",
            positions.len(),
            features.dim(0)?
        );
    }
    if positions.is_empty() {
        return Ok(embeds.clone());
    }
    let shape = embeds.shape().clone();
    let flat = embeds.reshape(((), embeds.dim(D::Minus1)?))?;
    let pos_t = Tensor::new(positions, flat.device())?;
    let replace = (features.to_device(flat.device())?.to_dtype(flat.dtype())?
        - flat.index_select(&pos_t, 0)?)?;
    flat.index_add(&pos_t, &replace, 0)?.reshape(shape)
}

pub struct MiniCpmO5Model {
    llm: Qwen3_5TextModel,
    vision: Option<MiniCpmVTower>,
    audio: Option<MiniCpmO5AudioTower>,
    encoder_cache: Mutex<EncoderCacheManager>,
}

impl MiniCpmO5Model {
    pub fn new(
        cfg: &MiniCpmO5Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let real_device = normal_loading_metadata.real_device.clone();
        let media_vb = vb.clone().without_lora_registry().set_device(real_device);

        let vision = if cfg.init_vision {
            let v_cfg = cfg.as_vision_config(0);
            let tower_vb = media_vb.pp("vpm");
            let merger_vb = if media_vb.contains_tensor("vit_merger.layer_norm1.weight") {
                media_vb.pp("vit_merger")
            } else {
                tower_vb.pp("vit_merger")
            };
            Some(MiniCpmVTower::new_with_prefixes(
                &v_cfg,
                &tower_vb,
                &merger_vb,
                &media_vb.pp("resampler").pp("mlp").pp(0),
                vec!["vpm"],
                vec!["resampler", "mlp", "0"],
            )?)
        } else {
            None
        };

        let audio = match (cfg.init_audio, &cfg.audio_config) {
            (true, Some(audio_cfg)) => Some(MiniCpmO5AudioTower::new(
                audio_cfg,
                cfg.text_config.hidden_size,
                cfg.audio_pool_step,
                &media_vb,
            )?),
            _ => None,
        };

        let mut text_cfg = cfg.text_config.clone();
        if cfg.quantization_config.is_some() {
            text_cfg.quantization_config = cfg.quantization_config.clone();
        }
        let llm = Qwen3_5TextModel::new(
            &text_cfg,
            vb.pp("llm"),
            cfg.tie_word_embeddings,
            cfg.mtp,
            cfg.mtp_checkpoint.as_deref().map(std::path::Path::new),
            normal_loading_metadata,
            attention_mechanism,
        )?;

        Ok(Self {
            llm,
            vision,
            audio,
            encoder_cache: Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ITEMS)),
        })
    }

    fn encode_audios(&self, clips: &[MiniCpmO5AudioClip]) -> Result<Tensor> {
        let audio = self.audio.as_ref().ok_or_else(|| {
            inference_tensor::Error::Msg("MiniCPM-o 5.5 audio tower is not initialized".into())
        })?;
        let mut encoded = Vec::with_capacity(clips.len());
        for clip in clips {
            if let Some(cached) = self
                .encoder_cache
                .lock()
                .expect("encoder cache lock poisoned")
                .get(CacheModality::Audio, clip.hash)
                && let Some(first) = cached.into_iter().next()
            {
                encoded.push(first);
                continue;
            }
            let feat = audio.encode(&clip.mel)?;
            self.encoder_cache
                .lock()
                .expect("encoder cache lock poisoned")
                .insert(CacheModality::Audio, clip.hash, vec![feat.clone()]);
            encoded.push(feat);
        }
        if encoded.len() == 1 {
            Ok(encoded.remove(0))
        } else {
            Tensor::cat(&encoded, 0)
        }
    }
}

inference_nn::delegate_speculative_target!(MiniCpmO5Model, llm: Qwen3_5TextModel);

impl AnyMoeBaseModelMixin for MiniCpmO5Model {}
impl crate::model::BlockDiffusionMixin for MiniCpmO5Model {}

impl IsqModel for MiniCpmO5Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let mut tensors = self
            .llm
            .residual_tensors()
            .into_iter()
            .map(|(k, v)| (format!("llm.{k}"), v))
            .collect::<Vec<_>>();
        if let Some(vision) = &self.vision {
            tensors.extend(crate::vision::image_text::ImageTower::residual_tensors(
                vision,
            ));
        }
        if let Some(audio) = &self.audio {
            tensors.extend(audio.residual_tensors());
        }
        tensors
    }
}

impl MultimodalModel for MiniCpmO5Model {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        NormalModel::layer_stream(&self.llm)
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let MiniCpmO5SpecificArgs {
            images,
            audios,
            markers,
            positions,
        } = *model_specific_args
            .downcast()
            .expect("MiniCPM-o 5.5 arguments are `MiniCpmO5SpecificArgs`");

        let mut embeds = self.llm.embed_tokens(input_ids)?;

        if !images.is_empty() || !audios.is_empty() {
            let ids = input_ids
                .flatten_all()?
                .to_dtype(DType::U32)?
                .to_vec1::<u32>()?;
            let (image_pos, audio_pos) = find_delimited_unk_positions(&ids, markers);

            if !images.is_empty() {
                let vision = self.vision.as_ref().ok_or_else(|| {
                    inference_tensor::Error::Msg(
                        "MiniCPM-o 5.5 vision tower is not initialized".into(),
                    )
                })?;
                let features = encode_images(vision, &images, &self.encoder_cache)?;
                embeds = place_at_positions(&embeds, &image_pos, &features, "vision")?;
            }

            if !audios.is_empty() {
                let features = self.encode_audios(&audios)?;
                embeds = place_at_positions(&embeds, &audio_pos, &features, "audio")?;
            }
        }

        let positions = match positions {
            Some(prompt) => Some(prompt.for_input(input_ids)?),
            None => text_decode_position_ids_from_context(input_ids, ctx)?,
        };
        self.llm.forward_prompt(input_ids, embeds, positions, ctx)
    }

    fn supports_packed_prefill(&self) -> bool {
        self.llm.supports_packed_prefill()
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }

    fn supports_decode_graphs(&self) -> bool {
        self.llm.supports_decode_graphs()
    }

    fn device(&self) -> &Device {
        self.llm.device()
    }

    fn cache(&self) -> &EitherCache {
        self.llm.cache()
    }

    fn max_seq_len(&self) -> usize {
        self.llm.max_seq_len()
    }

    fn config(&self) -> &ModelConfigMetadata {
        NormalModel::config(&self.llm)
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.llm.model_config()
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(MiniCpmO5SpecificArgs::default())
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }
}
