//! A decoder of Kimi Delta Attention layers with a full MLA layer in every few, over DeepSeek-V3's MoE: Kimi-Linear and
//! Ling 3.0. The KDA layers keep their state in the hybrid cache's recurrent pool, the MLA layers a paged latent cache.
//! Ling's MTP layer drafts after the stack.

use std::collections::{HashMap, hash_map::Entry};
use std::sync::{Arc, Mutex};

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{DType, Device, Module, Result, Tensor};

use crate::attention::AttentionMask;
use crate::decoder::{LayerAttention, LayerFfn, MtpHead, StandardMtpBlock};
use crate::deepseek_family::{
    FamilyAttention, FamilyConfig, LayerCtx, MlaAttention, MlaConfig, MoeOrMlp,
    build_nextn_mtp_head,
};
use crate::device_map::DeviceMappedMask;
use crate::gdn::{KdaConfig, KimiDeltaAttention};
use crate::kda_mla_common::{
    KdaMlaMixer, build_kda_hybrid_cache, load_kda_mla_mixer, load_kda_moe_or_mlp,
};
use crate::kv_cache::{EitherCache, HybridLayerCache};
use crate::layers::masker::{CausalMaskConfig, PastKvLenCache};
use crate::layers::{
    CausalMasker, DeepSeekV2RotaryEmbedding, RmsNorm, embedding_with_legacy_tied_uqff,
};
use crate::model::{
    BuildOn, ForwardMaskCache, IsqModel, LayerSite, ModelForwardContext, NormalLoadingMetadata,
    NormalModel, OuterWeights, RunLayer, StackStream, one_by_one, unchanged,
};
use crate::paged_attention::{
    AttentionImplementation, HybridPagedKvCacheConfig, ModelConfigLike, ModelConfigMetadata,
};
use crate::raon1_mini::{RaonMhc, RaonMhcConfig};
use crate::recurrent_pass::{RecurrentPass, RecurrentReplays};
use crate::speculative::{
    SpeculativeAttachInfo, SpeculativeBatchPlan, SpeculativeCommitRow, SpeculativeConfig,
    SpeculativePrefillCtx, SpeculativeProposalBatch, SpeculativeProposeBatchCtx,
    SpeculativeTargetMixin,
};
use crate::utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder};

const MLP: &str = "mlp";
const DEFAULT_MTP_N_PREDICT: usize = 1;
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
    /// Optional Raon-1 mini Helmert-chart hyper-connections around attention and FFN.
    pub raon_mhc: Option<RaonMhcConfig>,
    pub names: KdaMlaNames,
}

impl KdaMlaSpec {
    /// Which layers keep paged K/V, the MTP layer's after the stack's.
    pub fn paged_layers(&self) -> Vec<bool> {
        let mut layers = self.full_layers.clone();
        layers.extend(std::iter::repeat_n(true, self.family.mtp_layers));
        layers
    }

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
    attn_mhc: Option<RaonMhc>,
    ffn_mhc: Option<RaonMhc>,
    mixer: KdaMlaMixer,
    ffn: MoeOrMlp,
    ffn_name: &'static str,
}

impl Layer {
    fn load(
        spec: &KdaMlaSpec,
        site: LayerSite<'_>,
        rope: Option<Arc<DeepSeekV2RotaryEmbedding>>,
    ) -> Result<Self> {
        let cfg = &spec.family;
        let LayerSite {
            vb,
            mapper,
            layer_idx,
            device,
            loading_isq,
            attention,
        } = site;
        let comm = mapper.get_comm_for(layer_idx)?;
        let ctx = LayerCtx {
            cfg,
            mapper,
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
            spec.full_layers[layer_idx],
            rope,
            attention,
            &device,
            &ctx,
            &spec.kda,
            vb.pp(spec.names.attention),
            loading_isq,
        )?;
        let (ffn, ffn_name) = load_kda_moe_or_mlp(
            cfg.is_moe_layer(layer_idx),
            &ctx,
            cfg,
            &vb,
            spec.names.moe,
            MLP,
            cfg.hidden_act,
            device.clone(),
            loading_isq,
        )?;
        let (attn_mhc, ffn_mhc) = match spec.raon_mhc {
            Some(mhc_cfg) => (
                Some(RaonMhc::load(
                    mhc_cfg,
                    cfg.hidden_size,
                    mapper.set_device(layer_idx, vb.pp("self_attn_raon_mhc"), false),
                )?),
                Some(RaonMhc::load(
                    mhc_cfg,
                    cfg.hidden_size,
                    mapper.set_device(layer_idx, vb.pp("mlp_raon_mhc"), false),
                )?),
            ),
            None => (None, None),
        };
        Ok(Layer {
            input_layernorm: norm("input_layernorm")?,
            post_attention_layernorm: norm("post_attention_layernorm")?,
            attn_mhc,
            ffn_mhc,
            mixer,
            ffn,
            ffn_name,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        mix: impl FnOnce(&KdaMlaMixer, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        if let (Some(attn_mhc), Some(ffn_mhc)) = (&self.attn_mhc, &self.ffn_mhc) {
            let (attn_in, attn_post, attn_comb) = attn_mhc.pre(x)?;
            let attn_out = mix(&self.mixer, &self.input_layernorm.forward(&attn_in)?)?;
            let x = attn_mhc.post(x, &attn_out, &attn_post, &attn_comb)?;
            let (ffn_in, ffn_post, ffn_comb) = ffn_mhc.pre(&x)?;
            let ffn_out = self
                .ffn
                .forward(&self.post_attention_layernorm.forward(&ffn_in)?)?;
            return ffn_mhc.post(&x, &ffn_out, &ffn_post, &ffn_comb);
        }
        let x_attn = (x + mix(&self.mixer, &self.input_layernorm.forward(x)?)?)?;
        let ffn = self
            .ffn
            .forward(&self.post_attention_layernorm.forward(&x_attn)?)?;
        x_attn + ffn
    }

    // the layer a run streams
    fn streamed(spec: &KdaMlaSpec, on: &BuildOn<'_>, dtype: DType) -> Result<RunLayer> {
        let layer_idx = on.unit.start;
        let rope = spec
            .rotary
            .then(|| MlaAttention::rope(&spec.family, dtype, on.device, false).map(Arc::new));
        let layer = Self::load(spec, on.site(layer_idx), rope.transpose()?)?;
        let kda_config = spec.kda.clone();
        Ok(Box::new(move |xs, run| {
            layer.forward(xs, |mixer, xn| {
                mixer.forward_alone(xn, &kda_config, layer_idx, run)
            })
        }))
    }
}

pub type KdaMlaMtp = MtpHead<StandardMtpBlock<MlaAttention, MoeOrMlp>>;

pub struct KdaMlaModel {
    // where a run builds the layers one at a time, and none are loaded
    stream: Option<StackStream>,
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    mtp: Option<KdaMlaMtp>,
    kda_replays: RecurrentReplays<KimiDeltaAttention>,
    cache: EitherCache,
    mapper: Box<dyn crate::device_map::DeviceMapper + Send + Sync>,
    device: Device,
    dtype: DType,
    cfg: ModelConfigMetadata,
    paged_layers: Vec<bool>,
    recurrent_state_bytes: usize,
    max_seq_len: usize,
    raon_mhc_streams: Option<usize>,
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
            raon_mhc,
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
        let streamed = crate::decoder::layers_streamed();
        let layers = NiceProgressBar::<_, 'b'>(
            0..if streamed { 0 } else { cfg.num_hidden_layers },
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer_idx| {
            let device = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&real_device)
                .clone();
            let rope = ropes.get(&device.location()).cloned();
            Layer::load(
                spec,
                LayerSite {
                    vb: vb_l.pp(layer_idx),
                    mapper: &*mapper,
                    layer_idx,
                    device,
                    loading_isq,
                    attention: attention_mechanism,
                },
                rope,
            )
        })?;
        let mtp = (cfg.mtp_layers > 0)
            .then(|| {
                build_nextn_mtp_head::<MlaAttention>(
                    cfg,
                    &vb,
                    &real_device,
                    dtype,
                    false,
                    loading_isq,
                    &attention_mechanism,
                    &*mapper,
                    names.attention,
                )
            })
            .transpose()?;
        let cache = build_kda_hybrid_cache(
            full_layers,
            &*mapper,
            &real_device,
            cfg.max_position_embeddings,
            kda,
            STATE_DTYPE,
            dtype,
        )?;
        let stream = streamed.then(|| {
            let (norm, build_spec) = (norm.clone(), spec.clone());
            let hc = raon_mhc.map(|m| m.streams);
            let embedded: Box<dyn Fn(Tensor) -> Result<Tensor> + Send + Sync> = match hc {
                Some(streams) => Box::new(move |xs| {
                    let (b, s, h) = xs.dims3()?;
                    xs.unsqueeze(2)?
                        .broadcast_as((b, s, streams, h))?
                        .contiguous()
                }),
                None => unchanged(),
            };
            let norm_fn: Box<dyn Fn(Tensor) -> Result<Tensor> + Send + Sync> = match hc {
                Some(_) => Box::new(move |xs| norm.forward(&xs.mean(2)?)),
                None => Box::new(move |xs| norm.forward(&xs)),
            };
            StackStream {
                units: one_by_one(cfg.num_hidden_layers),
                vb_l: vb_l.clone(),
                build: Box::new(move |on| Layer::streamed(&build_spec, on, dtype)),
                weights: OuterWeights {
                    vocab_size: cfg.vocab_size,
                    hidden_size: cfg.hidden_size,
                    quantization_config: cfg.quantization_config.clone(),
                    embed_prefix: Some(vb_m.pp(names.embed_tokens).prefix()),
                    head_prefix: (!cfg.tie_word_embeddings).then(|| vb.pp("lm_head").prefix()),
                },
                device: real_device.clone(),
                dtype,
                embed_tokens: embed_tokens.clone(),
                embedded,
                norm: norm_fn,
                lm_head: lm_head.clone(),
                finish: unchanged(),
            }
        });
        let world_size = mapper.get_comm_for(0)?.world_size();
        let metadata = MlaAttention::metadata(cfg, &attention_mechanism, &real_device, world_size);
        Ok(Self {
            stream,
            embed_tokens,
            layers,
            norm,
            lm_head,
            mtp,
            kda_replays: RecurrentReplays::default(),
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(cache))),
            mapper,
            device: real_device,
            dtype,
            cfg: metadata,
            paged_layers: spec.paged_layers(),
            recurrent_state_bytes: spec.recurrent_state_bytes(dtype),
            max_seq_len: cfg.max_position_embeddings,
            raon_mhc_streams: raon_mhc.map(|m| m.streams),
            names: *names,
            label: cfg.attn.label,
        })
    }

    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    // the MTP head while it drafts
    fn drafting(&self) -> Option<&KdaMlaMtp> {
        self.mtp.as_ref().filter(|mtp| mtp.n_predict() > 0)
    }

    pub fn mtp(&self) -> Option<&KdaMlaMtp> {
        self.mtp.as_ref()
    }

    pub fn mtp_mut(&mut self) -> Option<&mut KdaMlaMtp> {
        self.mtp.as_mut()
    }

    /// The logits of `x`, the embeddings of `input_ids` or what a vision tower put in their place.
    pub fn forward_embeds(
        &self,
        input_ids: &Tensor,
        mut x: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut kda_pass = RecurrentPass::new(ctx, self.label, self.drafting().is_some())?;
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
        if let Some(streams) = self.raon_mhc_streams {
            let (b, s, h) = x.dims3()?;
            x = x
                .unsqueeze(2)?
                .broadcast_as((b, s, streams, h))?
                .contiguous()?;
        }
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            x = self.mapper.map(x, layer_idx)?;
            x = layer.forward(&x, |mixer, xn| match mixer {
                KdaMlaMixer::Mla(attn) => {
                    let Some(HybridLayerCache::Attention(kv_cache)) = cache.get_mut(layer_idx)
                    else {
                        inference_tensor::bail!("{} layer {layer_idx} has no KV cache", self.label);
                    };
                    attn.forward(
                        xn,
                        &mask.get(xn.device()),
                        Some(kv_cache),
                        ctx,
                        layer_idx,
                        None,
                    )
                }
                KdaMlaMixer::Kda(kda) => kda_pass.forward(&**kda, layer_idx, xn, &mut cache),
            })?;
        }
        self.kda_replays.keep(kda_pass);
        if self.raon_mhc_streams.is_some() {
            x = x.mean(2)?;
        }
        let x = self.mapper.cast_nm_device(&x, false)?;
        let full = self.norm.forward(&x)?;
        let selected = ctx.logits(&full)?;
        if let Some(mtp) = &self.mtp {
            mtp.record(&full, &selected);
        }
        ctx.lm_head(&*self.lm_head, &selected)
    }
}

impl IsqModel for KdaMlaModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");
        uvb_m.pp(self.names.embed_tokens).add(&self.embed_tokens);
        uvb_m.pp("norm").add(&self.norm);
        if let Some(mtp) = &self.mtp {
            mtp.add_residual(&uvb_m);
        }
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_m.pp("layers").pp(layer_idx);
            uvb_l.pp("input_layernorm").add(&layer.input_layernorm);
            uvb_l
                .pp("post_attention_layernorm")
                .add(&layer.post_attention_layernorm);
            if let Some(mhc) = &layer.attn_mhc {
                mhc.add_residual(&uvb_l.pp("self_attn_raon_mhc"));
            }
            if let Some(mhc) = &layer.ffn_mhc {
                mhc.add_residual(&uvb_l.pp("mlp_raon_mhc"));
            }
            let attn = uvb_l.pp(self.names.attention);
            layer.mixer.add_residual(&attn);
            layer.ffn.add_residual(&uvb_l.pp(layer.ffn_name));
        }
        uvb.to_safetensors()
    }
}

impl SpeculativeTargetMixin for KdaMlaModel {
    fn attach_speculative(
        &mut self,
        config: SpeculativeConfig,
    ) -> Result<Option<SpeculativeAttachInfo>> {
        let SpeculativeConfig::Mtp(config) = config else {
            if let Some(mtp) = &mut self.mtp {
                mtp.set_n_predict(0);
            }
            return Ok(None);
        };
        if !config.is_builtin() {
            inference_tensor::bail!("{} drafts with its built-in MTP layer only", self.label);
        }
        let Some(mtp) = &mut self.mtp else {
            inference_tensor::bail!(
                "`--mtp` asked for this model's MTP head, which its checkpoint does not carry"
            );
        };
        let n_predict = config.n_predict.unwrap_or(DEFAULT_MTP_N_PREDICT);
        if n_predict == 0 {
            inference_tensor::bail!("MTP needs at least one draft token");
        }
        mtp.set_draft_lm_head(&self.lm_head, config.drafter_isq)?;
        mtp.set_n_predict(n_predict);
        Ok(Some(SpeculativeAttachInfo::mtp(
            "built-in".to_string(),
            n_predict,
        )))
    }

    fn has_speculative_proposer(&self) -> bool {
        self.drafting().is_some()
    }

    fn speculative_plan(&self, _batch_size: usize) -> Option<SpeculativeBatchPlan> {
        self.drafting()
            .map(|mtp| SpeculativeBatchPlan::new(mtp.n_predict()))
    }

    fn speculative_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        self.drafting()
            .map_or(Ok(None), |mtp| mtp.target_hiddens(rows))
    }

    fn speculative_prefill(&mut self, ctx: SpeculativePrefillCtx<'_>) -> Result<()> {
        self.drafting()
            .map_or(Ok(()), |mtp| mtp.prefill(&|tokens| self.embed(tokens), ctx))
    }

    fn speculative_propose(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        self.drafting().map_or(Ok(None), |mtp| {
            mtp.propose(&|tokens| self.embed(tokens), &*self.lm_head, ctx)
        })
    }

    fn speculative_commit(&mut self, rows: &[SpeculativeCommitRow]) -> Result<()> {
        let kda = |layer: usize| match &self.layers[layer].mixer {
            KdaMlaMixer::Kda(kda) => Some(&**kda),
            KdaMlaMixer::Mla(_) => None,
        };
        self.kda_replays.rewind(&mut self.cache.hybrid(), kda, rows)
    }

    fn release_speculative_sequences(&mut self, seq_ids: &[usize]) -> Result<()> {
        if let Some(mtp) = &self.mtp {
            mtp.release(seq_ids);
        }
        Ok(())
    }
}

impl NormalModel for KdaMlaModel {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        self.stream.as_ref().map(|stream| stream as _)
    }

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
