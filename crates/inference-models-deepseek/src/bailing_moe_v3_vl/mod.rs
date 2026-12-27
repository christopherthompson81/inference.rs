//! Ling 3.0 VL (`BailingMoeV3VLForConditionalGeneration`): Qwen3-VL's vision tower with the merger's projections beside
//! the text model, in front of Ling 3.0, whose rotations read a frame, a row and a column.

pub mod inputs_processor;

use std::{
    any::Any,
    sync::{Arc, Mutex},
};

use inference_nn::decoder::PlaneTables;
use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    bailing_moe_v3::BailingMoeV3Config,
    kda_mla::KdaMlaModel,
    kv_cache::EitherCache,
    media_inputs::{
        image_prompt::{ImagePromptArgs, PromptImage},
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
    utils::unvarbuilder::UnVarBuilder,
    vision::{
        image_text::{ImageTower, encode_images},
        mrope::text_decode_position_ids_from_context,
        qwen3_vl::{Qwen3VLVisionModel, VisionConfig},
    },
};

use inputs_processor::POSITION_ORIGIN;

pub(crate) const MODEL: &str = "Ling 3.0 VL";
const PROJECTOR: &str = "linear_proj";
const ENCODER_CACHE_IMAGES: usize = 32;
const FRAME: u32 = 0;
const ROW: u32 = 1;
const COLUMN: u32 = 2;

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct BailingMoeV3VlConfig {
    pub text_config: BailingMoeV3Config,
    pub vision_config: VisionConfig,
    pub image_token_id: u32,
    pub video_token_id: Option<u32>,
    pub quantization_config: Option<QuantizedConfig>,
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
}

impl BailingMoeV3VlConfig {
    pub fn text(&self) -> BailingMoeV3Config {
        let mut text = self.text_config.clone();
        if text.quantization_config.is_none() {
            text.quantization_config = self.quantization_config.clone();
        }
        text.mtp |= self.mtp;
        text
    }

    /// The tower, its projections into the text model included.
    pub fn vision(&self) -> VisionConfig {
        VisionConfig {
            out_hidden_size: self.text_config.hidden_size,
            ..self.vision_config.clone()
        }
    }
}

struct Tower(Qwen3VLVisionModel);

impl ImageTower for Tower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let (rows, columns) = image.grid.whole;
        let side = |side: usize| u32::try_from(side).map_err(inference_tensor::Error::wrap);
        let grid = Tensor::new(&[[1, side(rows)?, side(columns)?]], &Device::Cpu)?;
        let pixels = image.pixels.to_device(self.0.device())?;
        Ok(self.0.forward(&pixels, &grid)?.0)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        self.0.fill_residual_tensors(&uvb.pp("model").pp("visual"));
        self.0.fill_projector_residual_tensors(&uvb.pp(PROJECTOR));
        uvb.to_safetensors()
    }
}

/// Rotary tables of positions in three planes: the first frequencies alternate between rows and columns, the rest are
/// frames'.
struct PlaneRope {
    plane_of: Tensor,
    inv_freq: Tensor,
}

impl PlaneRope {
    #[allow(clippy::cast_precision_loss)]
    fn new(cfg: &BailingMoeV3Config, device: &Device) -> Result<Self> {
        let frequencies = cfg.qk_rope_head_dim / 2;
        let Some(&[frames, rows, columns]) = cfg.mrope_section.as_deref() else {
            inference_tensor::bail!("{MODEL} needs an `mrope_section` of three");
        };
        if frames + rows + columns != frequencies {
            inference_tensor::bail!("{MODEL}'s `mrope_section` is not of {frequencies}");
        }
        let plane_of = (0..frequencies).map(|i| match i {
            i if i >= rows + columns => FRAME,
            i if i % 2 == 0 => ROW,
            _ => COLUMN,
        });
        let inv_freq =
            (0..frequencies).map(|i| cfg.rope_theta.powf(-(i as f32) / frequencies as f32));
        Ok(Self {
            plane_of: Tensor::from_iter(plane_of, device)?,
            inv_freq: Tensor::from_iter(inv_freq, device)?,
        })
    }

    /// `(cos, sin)` with a row for each token.
    fn turned(&self, positions: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        let angles = positions.broadcast_mul(&self.inv_freq)?;
        Ok((
            angles.cos()?.to_dtype(dtype)?,
            angles.sin()?.to_dtype(dtype)?,
        ))
    }

    fn text(&self, count: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        self.turned(&count.to_dtype(DType::F32)?.reshape(((), 1))?, dtype)
    }
}

impl PlaneTables for PlaneRope {
    fn tables(&self, positions: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        self.turned(&positions.index_select(&self.plane_of, 0)?.t()?, dtype)
    }
}

pub struct BailingMoeV3VlModel {
    tower: Tower,
    text: KdaMlaModel,
    rope: Arc<PlaneRope>,
    encoder_cache: Mutex<EncoderCacheManager>,
}

impl BailingMoeV3VlModel {
    pub fn new(
        cfg: &BailingMoeV3VlConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let device = normal_loading_metadata.real_device.clone();
        let text = cfg.text();
        let tower = Qwen3VLVisionModel::with_projector(
            &cfg.vision(),
            vb.pp("model").pp("visual").set_device(device.clone()),
            vb.pp(PROJECTOR).set_device(device.clone()),
        )?;
        let rope = Arc::new(PlaneRope::new(&text, &device)?);
        let mut text = KdaMlaModel::new(
            &text.spec()?,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        if let Some(mtp) = text.mtp_mut() {
            mtp.set_plane_tables(rope.clone());
        }
        Ok(Self {
            tower: Tower(tower),
            rope,
            text,
            encoder_cache: Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_IMAGES)),
        })
    }
}

impl IsqModel for BailingMoeV3VlModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let mut tensors = self.tower.residual_tensors();
        tensors.extend(self.text.residual_tensors());
        tensors
    }
}

impl AnyMoeBaseModelMixin for BailingMoeV3VlModel {}
inference_nn::delegate_speculative_target!(BailingMoeV3VlModel, text: KdaMlaModel);
impl BlockDiffusionMixin for BailingMoeV3VlModel {}

impl MultimodalModel for BailingMoeV3VlModel {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        crate::model::NormalModel::layer_stream(&self.text)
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
            positions,
            ..
        } = *model_specific_args
            .downcast()
            .expect("an image model's arguments are `ImagePromptArgs`");
        let mut embeds = self.text.embed(input_ids)?;
        images.sort_by_key(|image| image.token);
        for images in images.chunk_by(|a, b| a.token == b.token) {
            let features = encode_images(&self.tower, images, &self.encoder_cache)?;
            embeds = place_token_features(&embeds, input_ids, images[0].token, &features, MODEL)?;
        }
        let planes = positions
            .map(|planes| {
                planes.for_input(input_ids)?.to_dtype(DType::F32)? - f64::from(POSITION_ORIGIN)
            })
            .transpose()?;
        if let Some(mtp) = self.text.mtp() {
            mtp.record_planes(planes.as_ref())?;
        }
        let tables = match planes {
            Some(planes) => self.rope.tables(&planes.flatten_from(1)?, embeds.dtype())?,
            None => {
                let count = match text_decode_position_ids_from_context(input_ids, ctx)? {
                    Some(count) => Some(count),
                    None => ctx
                        .text_positions(input_ids.device(), input_ids.dim(1)?)?
                        .cloned(),
                };
                let Some(count) = count else {
                    inference_tensor::bail!("{MODEL} got no positions");
                };
                self.rope.text(&count, embeds.dtype())?
            }
        };
        ctx.set_rope_tables(tables.0, tables.1);
        self.text.forward_embeds(input_ids, embeds, ctx)
    }

    fn device(&self) -> &Device {
        NormalModel::device(&self.text)
    }

    fn cache(&self) -> &EitherCache {
        NormalModel::cache(&self.text)
    }

    fn max_seq_len(&self) -> usize {
        NormalModel::max_seq_len(&self.text)
    }

    fn config(&self) -> &ModelConfigMetadata {
        NormalModel::config(&self.text)
    }

    fn model_config(&self) -> std::sync::Arc<dyn ModelConfigLike + Send + Sync> {
        NormalModel::model_config(&self.text)
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(ImagePromptArgs::default())
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }
}
