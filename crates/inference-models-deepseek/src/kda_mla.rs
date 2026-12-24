//! A decoder of Kimi Delta Attention layers with a full MLA layer in every few, over DeepSeek-V3's MoE: Kimi-Linear and
//! Ling 3.0. The KDA layers keep their state in the hybrid cache's recurrent pool, the MLA layers a paged latent cache.

use std::collections::{HashMap, hash_map::Entry};
use std::sync::{Arc, Mutex};

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{DType, Device, Module, Result, Tensor};

use crate::attention::AttentionMask;
use crate::decoder::{LayerAttention, LayerFfn};
use crate::deepseek_family::{
    FamilyAttention, FamilyConfig, LayerCtx, MlaAttention, MlaConfig, MoeOrMlp,
};
use crate::device_map::DeviceMappedMask;
use crate::gdn::{GdnLayerCache, KdaConfig};
use crate::kda_mla_common::{
    KdaMlaMixer, build_kda_hybrid_cache, load_kda_mla_mixer, load_kda_moe_or_mlp,
};
use crate::kv_cache::{EitherCache, HybridLayerCache};
use crate::layers::masker::{CausalMaskConfig, PastKvLenCache};
use crate::layers::{CausalMasker, RmsNorm, embedding_with_legacy_tied_uqff};
use crate::model::{
    ForwardMaskCache, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel,
};
use crate::paged_attention::{
    AttentionImplementation, HybridPagedKvCacheConfig, ModelConfigLike, ModelConfigMetadata,
};
use crate::utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder};

const MLP: &str = "mlp";
// KDA's recurrence advances its state in f32
const STATE_DTYPE: DType = DType::F32;

/// What the checkpoint calls the modules the families name differently.
#[derive(Clone, Copy, Debug)]
pub struct KdaMlaNames {
    pub embed_tokens: &'static str,
    pub attention: &'static str,
    /// The MoE layers' feed-forward; a dense layer's is `mlp`.
    pub moe: &'static str,
}

#[derive(Clone)]
pub struct KdaMlaSpec {
    pub family: FamilyConfig<MlaConfig>,
    pub kda: KdaConfig,
    /// Which layers attend in full; the others are KDA.
    pub full_layers: Vec<bool>,
    /// Whether the MLA layers rotate the rope part of their keys.
    pub rotary: bool,
    pub names: KdaMlaNames,
}

impl KdaMlaSpec {
    /// A sequence's recurrent state: per KDA layer its conv window over q|k|v and its heads' matrices.
    pub fn recurrent_state_bytes(&self, dtype: DType) -> usize {
        let kda = &self.kda;
        let matrices = kda.heads * kda.head_dim * kda.head_dim * STATE_DTYPE.size_in_bytes();
        let layers = self.full_layers.iter().filter(|full| !**full).count();
        layers * (kda.conv_dim() * kda.conv_kernel * dtype.size_in_bytes() + matrices)
    }
}

struct Layer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    mixer: KdaMlaMixer,
    ffn: MoeOrMlp,
    ffn_name: &'static str,
}

pub struct KdaMlaModel {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    cache: EitherCache,
    mapper: Box<dyn crate::device_map::DeviceMapper + Send + Sync>,
    device: Device,
    dtype: DType,
    cfg: ModelConfigMetadata,
    paged_layers: Vec<bool>,
    recurrent_state_bytes: usize,
    max_seq_len: usize,
    names: KdaMlaNames,
    label: &'static str,
}

impl KdaMlaModel {
    pub fn new(
        spec: &KdaMlaSpec,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let KdaMlaSpec {
            family: cfg,
            kda,
            full_layers,
            rotary,
            names,
        } = spec;
        let vb_m = vb.pp("model");
        let mapper = normal_loading_metadata.mapper;
        let loading_isq = normal_loading_metadata.loading_isq;
        let real_device = normal_loading_metadata.real_device.clone();
        let dtype = vb.dtype();
        let embed_tokens = embedding_with_legacy_tied_uqff(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(vb_m.pp(names.embed_tokens), false),
            cfg.tie_word_embeddings
                .then(|| mapper.set_nm_device(vb.pp("lm_head"), false)),
            &cfg.quantization_config,
        )?;
        let lm_head = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                mapper.set_nm_device(vb.pp("lm_head"), loading_isq),
            )?
        };
        let norm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            mapper.set_nm_device(vb_m.pp("norm"), false),
        )?;
        let mut ropes = HashMap::new();
        if *rotary {
            for layer_idx in 0..cfg.num_hidden_layers {
                let device = mapper.device_for(layer_idx, false).unwrap_or(&real_device);
                if let Entry::Vacant(entry) = ropes.entry(device.location()) {
                    let rope_dtype = mapper.activation_dtype_on(device).unwrap_or(dtype);
                    entry.insert(Arc::new(MlaAttention::rope(
                        cfg, rope_dtype, device, false,
                    )?));
                }
            }
        }
        let vb_l = vb_m.pp("layers");
        let layers = NiceProgressBar::<_, 'b'>(
            0..cfg.num_hidden_layers,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer_idx| {
            let vb = vb_l.pp(layer_idx);
            let device = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&real_device)
                .clone();
            let comm = mapper.get_comm_for(layer_idx)?;
            let ctx = LayerCtx {
                cfg,
                mapper: &*mapper,
                layer_idx,
                loading_isq,
                comm: &comm,
                dsa_shared: None,
                dsa_aux_layer_idx: None,
            };
            let norm = |name: &str| {
                RmsNorm::new(
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                    mapper.set_device(layer_idx, vb.pp(name), false),
                )
            };
            let mixer = load_kda_mla_mixer(
                full_layers[layer_idx],
                ropes.get(&device.location()).cloned(),
                attention_mechanism,
                &device,
                &ctx,
                kda,
                vb.pp(names.attention),
                loading_isq,
            )?;
            let (ffn, ffn_name) = load_kda_moe_or_mlp(
                cfg.is_moe_layer(layer_idx),
                &ctx,
                cfg,
                &vb,
                names.moe,
                MLP,
                cfg.hidden_act,
                real_device.clone(),
                loading_isq,
            )?;
            Ok(Layer {
                input_layernorm: norm("input_layernorm")?,
                post_attention_layernorm: norm("post_attention_layernorm")?,
                mixer,
                ffn,
                ffn_name,
            })
        })?;
        let cache = build_kda_hybrid_cache(
            full_layers,
            &*mapper,
            &real_device,
            cfg.max_position_embeddings,
            kda,
            STATE_DTYPE,
            dtype,
        )?;
        let world_size = mapper.get_comm_for(0)?.world_size();
        let metadata = MlaAttention::metadata(cfg, &attention_mechanism, &real_device, world_size);
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(cache))),
            mapper,
            device: real_device,
            dtype,
            cfg: metadata,
            paged_layers: full_layers.clone(),
            recurrent_state_bytes: spec.recurrent_state_bytes(dtype),
            max_seq_len: cfg.max_position_embeddings,
            names: *names,
            label: cfg.attn.label,
        })
    }

    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    fn missing(&self, layer_idx: usize, what: &str) -> inference_tensor::Error {
        inference_tensor::Error::msg(format!("{} layer {layer_idx} has no {what}", self.label))
    }

    /// The logits of `x`, the embeddings of `input_ids` or what a vision tower put in their place.
    pub fn forward_embeds(
        &self,
        input_ids: &Tensor,
        mut x: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let metadata = ctx.recurrent_metadata().cloned().ok_or_else(|| {
            inference_tensor::Error::msg(format!(
                "{} needs the hybrid cache's recurrent metadata",
                self.label
            ))
        })?;
        let mut cache = self.cache.hybrid();
        // later chunks attend through the paged cache, so only the first needs a mask
        let mask = if ctx.is_first_prompt_chunk() {
            if ctx.is_paged() {
                CausalMasker.make_causal_mask(
                    input_ids,
                    &ForwardMaskCache::Paged(ctx.seqlen_offsets()),
                    x.dtype(),
                    &CausalMaskConfig::default(),
                )?
            } else {
                CausalMasker.make_causal_mask(
                    input_ids,
                    &*cache as &dyn PastKvLenCache,
                    x.dtype(),
                    &CausalMaskConfig::default(),
                )?
            }
        } else {
            AttentionMask::None
        };
        let mask = DeviceMappedMask::new(mask, &*self.mapper)?;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            x = self.mapper.map(x, layer_idx)?;
            let xn = layer.input_layernorm.forward(&x)?;
            let out = match &layer.mixer {
                KdaMlaMixer::Mla(attn) => {
                    let Some(HybridLayerCache::Attention(kv_cache)) = cache.get_mut(layer_idx)
                    else {
                        return Err(self.missing(layer_idx, "KV cache"));
                    };
                    attn.forward(
                        &xn,
                        &mask.get(xn.device()),
                        Some(kv_cache),
                        ctx,
                        layer_idx,
                        None,
                    )?
                }
                KdaMlaMixer::Kda(kda) => {
                    let indices = cache
                        .state_indices_for_layer(layer_idx)?
                        .ok_or_else(|| self.missing(layer_idx, "recurrent state indices"))?;
                    let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(layer_idx) else {
                        return Err(self.missing(layer_idx, "recurrent state"));
                    };
                    let mut state =
                        GdnLayerCache::checkout(pool, &indices, metadata.state_indices_host())?;
                    let out = kda.forward(&xn, &mut state, metadata.batch_kind())?;
                    state.commit(pool, &indices, metadata.state_indices_host())?;
                    out
                }
            };
            let x_attn = (x + out)?;
            let ffn = layer
                .ffn
                .forward(&layer.post_attention_layernorm.forward(&x_attn)?)?;
            x = (x_attn + ffn)?;
        }
        let x = self.mapper.cast_nm_device(&x, false)?;
        let x = self.norm.forward(&x)?;
        let x = ctx.logits(&x)?;
        ctx.lm_head(&*self.lm_head, &x)
    }
}

impl IsqModel for KdaMlaModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");
        uvb_m.pp(self.names.embed_tokens).add(&self.embed_tokens);
        uvb_m.pp("norm").add(&self.norm);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_m.pp("layers").pp(layer_idx);
            uvb_l.pp("input_layernorm").add(&layer.input_layernorm);
            uvb_l
                .pp("post_attention_layernorm")
                .add(&layer.post_attention_layernorm);
            let attn = uvb_l.pp(self.names.attention);
            layer.mixer.add_residual(&attn);
            layer.ffn.add_residual(&uvb_l.pp(layer.ffn_name));
        }
        uvb.to_safetensors()
    }
}

impl crate::speculative::SpeculativeTargetMixin for KdaMlaModel {}

impl NormalModel for KdaMlaModel {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward_embeds(input_ids, self.embed(input_ids)?, ctx)
    }

    fn cache(&self) -> &EitherCache {
        &self.cache
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.cfg
    }

    // the MLA layers page their latent cache, the KDA layers keep theirs in the recurrent pool
    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        Arc::new(
            HybridPagedKvCacheConfig::new(self.cfg.clone(), self.paged_layers.clone())
                .with_recurrent_state_bytes(self.recurrent_state_bytes),
        )
    }
}

impl crate::amoe::AnyMoeBaseModelMixin for KdaMlaModel {}
