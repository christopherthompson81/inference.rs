//! T5, FLAN-T5, mT5 and UMT5: the encoder-decoder for text generation, and the encoder alone for embeddings.

use std::sync::Arc;

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{DType, Device, Module, Result, Tensor};

use inference_nn::t5::{
    T5_MAX_SEQ_LEN, T5Attention, T5AttentionKind, T5Encoder, T5FeedForward, T5Linear,
    additive_mask, t5_norm, t5_token_embedding,
};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::FlashParams,
    embedding::EmbeddingExtras,
    kv_cache::{EitherCache, KvCache, NormalCache},
    layers::{F32RmsNorm, contains_tensor_or_weight_source},
    model::{EmbeddingModel, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, KvCacheLayout, ModelConfigMetadata},
    utils::unvarbuilder::UnVarBuilder,
};

pub use inference_nn::t5::T5Config;

pub fn model_config(cfg: &T5Config, num_layers: usize) -> ModelConfigMetadata {
    ModelConfigMetadata {
        max_seq_len: T5_MAX_SEQ_LEN,
        num_layers,
        hidden_size: cfg.d_model,
        num_kv_heads: cfg.num_heads,
        num_attn_heads: cfg.num_heads,
        sliding_window: None,
        k_head_dim: cfg.d_kv,
        v_head_dim: cfg.d_kv,
        kv_cache_layout: KvCacheLayout::Standard,
    }
}

fn load_encoder(
    cfg: &T5Config,
    vb: &ShardedVarBuilder,
    metadata: &NormalLoadingMetadata,
) -> Result<(Arc<dyn QuantMethod>, T5Encoder)> {
    let vb = metadata
        .mapper
        .set_nm_device(vb.clone(), metadata.loading_isq);
    let embed = t5_token_embedding(cfg, &vb)?;
    let encoder = T5Encoder::new(cfg, embed.clone(), &vb)?;
    Ok((embed, encoder))
}

/// The encoder alone (`T5EncoderModel`).
pub struct T5EncoderModel {
    encoder: T5Encoder,
    device: Device,
}

impl T5EncoderModel {
    pub fn new(
        cfg: &T5Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
    ) -> Result<Self> {
        let (_, encoder) = load_encoder(cfg, &vb, &normal_loading_metadata)?;
        Ok(Self {
            encoder,
            device: normal_loading_metadata.real_device,
        })
    }
}

impl EmbeddingModel for T5EncoderModel {
    fn forward(
        &self,
        input_ids: &Tensor,
        _extras: &EmbeddingExtras,
        _flash_params: &FlashParams,
    ) -> Result<Tensor> {
        self.encoder.forward(input_ids)
    }

    fn device(&self) -> &Device {
        &self.device
    }
}

impl IsqModel for T5EncoderModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        self.encoder.residual_tensors(&uvb);
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for T5EncoderModel {}

struct T5DecoderBlock {
    self_attention: T5Attention,
    cross_attention: T5Attention,
    feed_forward: T5FeedForward,
}

/// What a decoder layer adds to its scores in one step.
struct DecoderBias {
    // the relative position bias of the layers without their own, before `own_slots`
    shared: Option<Tensor>,
    // each row's self-attention slots, up to the query
    own_slots: Tensor,
    // each row's encoder slots
    encoder_slots: Tensor,
}

impl T5DecoderBlock {
    fn new(cfg: &T5Config, layer: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let vb = vb.pp("layer");
        Ok(Self {
            self_attention: T5Attention::new(
                cfg,
                T5AttentionKind::DecoderSelf { layer },
                vb.pp(0),
            )?,
            cross_attention: T5Attention::new(cfg, T5AttentionKind::Cross, vb.pp(1))?,
            feed_forward: T5FeedForward::new(cfg, vb.pp(2))?,
        })
    }

    // the cache holds a row's encoder keys and values first, projected by the cross-attention, then the decoder's own
    fn forward(
        &self,
        xs: &Tensor,
        encoded: Option<&Tensor>,
        bias: &mut DecoderBias,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        let normed = self.self_attention.norm(xs)?;
        let (mut keys, mut values) = self.self_attention.keys_values(&normed)?;
        if let Some(encoded) = encoded {
            let (encoder_keys, encoder_values) = self.cross_attention.keys_values(encoded)?;
            keys = Tensor::cat(&[&encoder_keys, &keys], 2)?;
            values = Tensor::cat(&[&encoder_values, &values], 2)?;
        }
        let (keys, values) = cache.append(&keys, &values)?;
        if let Some(own) = self
            .self_attention
            .relative_bias(xs.dim(1)?, keys.dim(2)?)?
        {
            bias.shared = Some(own);
        }
        let own_slots = match &bias.shared {
            Some(relative) => &bias.own_slots.broadcast_add(relative)?,
            None => &bias.own_slots,
        };
        let attended = self
            .self_attention
            .attend(&normed, (&keys, &values), Some(own_slots))?;
        let xs = (xs + attended.to_dtype(DType::F32)?)?;
        let attended = self.cross_attention.attend(
            &self.cross_attention.norm(&xs)?,
            (&keys, &values),
            Some(&bias.encoder_slots),
        )?;
        let xs = (xs + attended.to_dtype(DType::F32)?)?;
        &xs + self.feed_forward.forward(&xs)?.to_dtype(DType::F32)?
    }
}

/// The encoder and decoder (`T5ForConditionalGeneration`). A sequence is the encoder's prompt, then the decoder's
/// start token, then what it generates.
pub struct T5ForConditionalGeneration {
    embed: Arc<dyn QuantMethod>,
    encoder: T5Encoder,
    blocks: Vec<T5DecoderBlock>,
    final_norm: F32RmsNorm,
    output_scale: Option<f64>,
    lm_head: T5Linear,
    start_token: u32,
    mapper: Box<dyn crate::device_map::DeviceMapper + Send + Sync>,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    cfg: ModelConfigMetadata,
}

impl T5ForConditionalGeneration {
    pub fn new(
        cfg: &T5Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        if matches!(attention_mechanism, AttentionImplementation::PagedAttention) {
            inference_tensor::bail!(
                "T5 keeps its cross-attention in the sequence cache, not PagedAttention's"
            );
        }
        let (embed, encoder) = load_encoder(cfg, &vb, &normal_loading_metadata)?;
        let mapper = normal_loading_metadata.mapper;
        let loading_isq = normal_loading_metadata.loading_isq;
        let vb_nm = mapper.set_nm_device(vb.clone(), loading_isq);
        let layers = cfg.decoder_layers();
        let vb_d = vb.pp("decoder");
        let blocks = (0..layers)
            .map(|layer| {
                let vb = mapper.set_device(layer, vb_d.pp("block").pp(layer), loading_isq);
                T5DecoderBlock::new(cfg, layer, vb)
            })
            .collect::<Result<Vec<_>>>()?;
        // a file with a head of its own keeps it whatever `tie_word_embeddings` says (FLAN-T5)
        let vb_head = vb_nm.pp("lm_head");
        let lm_head = if contains_tensor_or_weight_source(&vb_head, "weight") {
            ReplicatedLayer::new(
                cfg.d_model,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                vb_head,
            )?
        } else {
            embed.clone()
        };
        Ok(Self {
            embed,
            encoder,
            blocks,
            final_norm: t5_norm(cfg, vb_nm.pp("decoder").pp("final_layer_norm"))?,
            output_scale: cfg.output_scale(),
            lm_head: lm_head.into(),
            start_token: cfg.decoder_start_token(),
            mapper,
            dtype: vb.dtype(),
            device: normal_loading_metadata.real_device,
            // the start token follows a prompt of the whole context
            cache: EitherCache::Normal(NormalCache::new(layers, T5_MAX_SEQ_LEN + 1)),
            cfg: model_config(cfg, layers),
        })
    }

    fn forward_step(
        &self,
        input_ids: &Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let (batch, len) = input_ids.dims2()?;
        let mut cache = self.cache.normal();
        let past = cache.0[0].current_seq_len();
        let encoder_lens = match ctx.sequence_rows() {
            [] if past == 0 => vec![len - 1; batch],
            rows => rows
                .iter()
                .map(|row| row.prompt_len - 1)
                .collect::<Vec<_>>(),
        };
        if encoder_lens.len() != batch {
            inference_tensor::bail!(
                "T5 needs the prompt length of each of its {batch} rows, got {}",
                encoder_lens.len()
            );
        }
        let (decoder_ids, encoded) = if past == 0 {
            let prompt = encoder_lens[0];
            if prompt == 0 || encoder_lens.iter().any(|len| *len != prompt) {
                inference_tensor::bail!(
                    "T5 encodes prompts of one length together, got {encoder_lens:?}"
                );
            }
            (
                input_ids.narrow(1, prompt, len - prompt)?,
                Some(self.encoder.forward(&input_ids.narrow(1, 0, prompt)?)?),
            )
        } else {
            (input_ids.clone(), None)
        };
        let slots = past + len;
        let queries = decoder_ids.dim(1)?;
        let dims = (batch, queries, slots);
        let own_slots = additive_mask(dims, &self.device, |row, query, slot| {
            slot >= encoder_lens[row] && slot <= slots - queries + query
        })?;
        let encoder_slots =
            additive_mask(dims, &self.device, |row, _, slot| slot < encoder_lens[row])?;
        let mut bias = DecoderBias {
            shared: None,
            own_slots,
            encoder_slots,
        };
        let mut xs = self.embed.embedding_forward(&decoder_ids, DType::F32)?;
        for (layer, block) in self.blocks.iter().enumerate() {
            xs = self.mapper.map(xs, layer)?;
            let device = xs.device();
            let encoded = encoded
                .as_ref()
                .map(|encoded| encoded.to_device(device))
                .transpose()?;
            if !bias.own_slots.device().same_device(device) {
                bias = DecoderBias {
                    shared: bias
                        .shared
                        .map(|shared| shared.to_device(device))
                        .transpose()?,
                    own_slots: bias.own_slots.to_device(device)?,
                    encoder_slots: bias.encoder_slots.to_device(device)?,
                };
            }
            xs = block.forward(&xs, encoded.as_ref(), &mut bias, &mut cache.0[layer])?;
        }
        let xs = self.final_norm.forward(&xs.to_device(&self.device)?)?;
        let xs = match self.output_scale {
            Some(scale) => (xs * scale)?,
            None => xs,
        };
        // every step samples after its last token
        let xs = xs.narrow(1, queries - 1, 1)?.contiguous()?;
        self.lm_head.forward(&xs.to_dtype(self.dtype)?)
    }
}

impl crate::speculative::SpeculativeTargetMixin for T5ForConditionalGeneration {}
impl crate::model::BlockDiffusionMixin for T5ForConditionalGeneration {}

impl NormalModel for T5ForConditionalGeneration {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward_step(input_ids, ctx)
    }
    fn cache(&self) -> &EitherCache {
        &self.cache
    }
    fn device(&self) -> &Device {
        &self.device
    }
    fn max_seq_len(&self) -> usize {
        self.cfg.max_seq_len
    }
    fn config(&self) -> &ModelConfigMetadata {
        &self.cfg
    }
    fn bidirectional_prompt(&self) -> bool {
        true
    }
    fn reads_sequence_rows(&self) -> bool {
        true
    }
    fn decoder_start_token(&self) -> Option<u32> {
        Some(self.start_token)
    }
}

impl IsqModel for T5ForConditionalGeneration {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        self.encoder.residual_tensors(&uvb);
        let uvb_d = uvb.pp("decoder");
        uvb_d.pp("final_layer_norm").add(&self.final_norm);
        for (layer, block) in self.blocks.iter().enumerate() {
            let uvb = uvb_d.pp("block").pp(layer).pp("layer");
            block.self_attention.residual_tensors(&uvb.pp(0));
            block.cross_attention.residual_tensors(&uvb.pp(1));
            block.feed_forward.residual_tensors(&uvb.pp(2));
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for T5ForConditionalGeneration {}
