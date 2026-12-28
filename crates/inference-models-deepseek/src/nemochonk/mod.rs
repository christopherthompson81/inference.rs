//! NemoChonk (Mistral's hybrid MoE): recurrent Gated DeltaProduct layers with a multi-query sparse attention layer every
//! few blocks, over three residual streams that each sublayer reads and writes by constant weights. Its latent experts
//! are routed by what the block's mixer read, not by the mixer's output.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

mod attention;
pub mod config;
mod moe;
mod streams;
pub mod vl;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{DType, Device, Module, Result, Tensor};

use crate::attention::AttentionMask;
use crate::decoder::{MtpBlock, MtpHead, MtpHeadParts, MtpPlace, MtpSpec, Norm, NormKind};
use crate::device_map::{DeviceMappedMask, DeviceMapper, DummyDeviceMapper};
use crate::gdn::{GatedDeltaProduct, RecurrentBatchKind};
use crate::kv_cache::{
    EitherCache, HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, KvCache,
    RecurrentLayerConfig, RecurrentStateSpec,
};
use crate::layers::masker::{CausalMaskConfig, PastKvLenCache};
use crate::layers::{
    CausalMasker, PlainMlp, RmsNorm, contains_tensor_or_weight_source,
    embedding_with_legacy_tied_uqff,
};
use crate::model::{
    BuildOn, ForwardMaskCache, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel,
    OuterWeights, RunLayer, StackStream, WholeRun, one_by_one, unchanged,
};
use crate::paged_attention::{
    AttentionImplementation, AuxiliaryPagedKvCacheConfig, HybridPagedKvCacheConfig, KvCacheLayout,
    ModelConfigLike, ModelConfigMetadata,
};
use crate::recurrent_pass::{RecurrentPass, RecurrentReplays};
use crate::utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder};

use attention::SparseMqa;
use config::{Block, Config, FfnKind, MTP_LAYER, STATE_DTYPE};
use moe::{LatentMoe, UNGATED_MLP};
use streams::{StreamRead, StreamWrite};

const LABEL: &str = "NemoChonk";
const EMBEDDINGS: &str = "tok_embeddings";
const HEAD: &str = "output";
const FINAL_NORM: &str = "norm";
const FINAL_READ: &str = "wide_residual_readout";
const ATTENTION: &str = "attention";
const ATTENTION_NORM: &str = "attention_norm";
const ATTENTION_STREAMS: &str = "attention_connection";
const FFN_NORM: &str = "ffn_norm";
const FFN_STREAMS: &str = "ffn_connection";
// a dense feed-forward's own module inside its sublayer
const DENSE_FFN: [&str; 2] = ["ffn", "ffn"];
const SHORTCUT_NORM: &str = "shortcut_moe_pre_norm";
const SHORTCUT_READ: &str = "shortcut_moe_reader";
const MTP_NAMES: MtpSpec = MtpSpec {
    embedding_norm: "mtp_norm_e",
    hidden_norm: "mtp_norm_h",
    projection: "mtp_linear",
    block: MTP_LAYER,
    final_norm: Some("mtp_norm"),
    place: MtpPlace::Stack,
    ..MtpSpec::DEEPSEEK
};

/// Builds a layer's modules on its device.
#[derive(Clone, Copy)]
struct LayerLoad<'a> {
    cfg: &'a Config,
    mapper: &'a dyn DeviceMapper,
    layer_idx: usize,
    device: &'a Device,
    loading_isq: bool,
    attention: AttentionImplementation,
    comm: &'a Arc<inference_quant::Comm>,
}

impl LayerLoad<'_> {
    fn plain(&self, vb: ShardedVarBuilder) -> ShardedVarBuilder {
        self.mapper.set_device(self.layer_idx, vb, false)
    }

    fn quantizable(&self, vb: ShardedVarBuilder) -> ShardedVarBuilder {
        self.mapper.set_device(self.layer_idx, vb, self.loading_isq)
    }

    fn norm(&self, vb: ShardedVarBuilder) -> Result<RmsNorm> {
        RmsNorm::new(self.cfg.dim, self.cfg.norm_eps, self.plain(vb))
    }
}

enum Mixer {
    Recurrent(Box<GatedDeltaProduct>),
    Attention(Box<SparseMqa>),
}

enum Ffn {
    Dense(PlainMlp),
    Moe {
        shortcut: StreamRead,
        shortcut_norm: RmsNorm,
        moe: Box<LatentMoe>,
    },
}

struct FfnHalf {
    streams: StreamWrite,
    norm: RmsNorm,
    ffn: Ffn,
}

struct Layer {
    block: Block,
    mixer_streams: StreamWrite,
    mixer_norm: RmsNorm,
    mixer: Mixer,
    ffn: Option<FfnHalf>,
}

impl Layer {
    fn load(
        load: &LayerLoad<'_>,
        block: Block,
        aux_layer_idx: Option<usize>,
        vb_l: &ShardedVarBuilder,
    ) -> Result<Self> {
        let cfg = load.cfg;
        let streams = |vb| StreamWrite::load(&cfg.residual.wide_residual, load.plain(vb));
        let vb = vb_l.pp(block.mixer);
        let vb_mixer = vb.pp(ATTENTION);
        let mixer = if block.recurrent {
            Mixer::Recurrent(Box::new(GatedDeltaProduct::load(
                &cfg.gdp(),
                load.quantizable(vb_mixer.clone()),
                load.plain(vb_mixer),
            )?))
        } else {
            let attention = SparseMqa::load(load, &cfg.dsa, aux_layer_idx, vb_mixer)?;
            Mixer::Attention(Box::new(attention))
        };
        let ffn = block
            .ffn
            .map(|(idx, kind)| -> Result<FfnHalf> {
                let vb = vb_l.pp(idx);
                let ffn = match kind {
                    FfnKind::Dense => Ffn::Dense(PlainMlp::new(
                        load.quantizable(vb.pp(DENSE_FFN[0]).pp(DENSE_FFN[1])),
                        &[cfg.dim, cfg.hidden_dim],
                        &UNGATED_MLP,
                        false,
                        &cfg.quantization_config,
                        cfg.activation(),
                        load.comm,
                    )?),
                    FfnKind::Moe => Ffn::Moe {
                        shortcut: StreamRead::load(
                            cfg.streams(),
                            &load.plain(vb.pp(SHORTCUT_READ)),
                        )?,
                        shortcut_norm: load.norm(vb.pp(SHORTCUT_NORM))?,
                        moe: Box::new(LatentMoe::load(load, vb.clone())?),
                    },
                };
                Ok(FfnHalf {
                    streams: streams(vb.pp(FFN_STREAMS))?,
                    norm: load.norm(vb.pp(FFN_NORM))?,
                    ffn,
                })
            })
            .transpose()?;
        Ok(Self {
            block,
            mixer_streams: streams(vb.pp(ATTENTION_STREAMS))?,
            mixer_norm: load.norm(vb.pp(ATTENTION_NORM))?,
            mixer,
            ffn,
        })
    }

    // the residual streams `(batch, tokens, streams, hidden)` in f32, the modules in `dtype`
    fn forward(
        &self,
        streams: &Tensor,
        dtype: DType,
        mix: impl FnOnce(&Mixer, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let read = |read: &StreamRead, norm: &RmsNorm, streams: &Tensor| {
            norm.forward(&read.forward(streams)?.to_dtype(dtype)?)
        };
        let mixed = mix(
            &self.mixer,
            &read(&self.mixer_streams.read, &self.mixer_norm, streams)?,
        )?;
        let written = self.mixer_streams.forward(streams, &mixed)?;
        let Some(half) = &self.ffn else {
            return Ok(written);
        };
        let xs = read(&half.streams.read, &half.norm, &written)?;
        let out = match &half.ffn {
            Ffn::Dense(mlp) => crate::amoe::MlpLayer::forward(mlp, &xs)?,
            Ffn::Moe {
                shortcut,
                shortcut_norm,
                moe,
            } => moe.forward(&xs, &read(shortcut, shortcut_norm, streams)?)?,
        };
        half.streams.forward(&written, &out)
    }

    fn add_residual(&self, uvb_l: &UnVarBuilder) {
        let uvb = uvb_l.pp(self.block.mixer);
        self.mixer_streams.add_residual(&uvb.pp(ATTENTION_STREAMS));
        uvb.pp(ATTENTION_NORM).add(&self.mixer_norm);
        match &self.mixer {
            Mixer::Recurrent(gdp) => gdp.add_residual(&uvb.pp(ATTENTION)),
            Mixer::Attention(mqa) => mqa.add_residual(&uvb.pp(ATTENTION)),
        }
        if let (Some(half), Some((idx, _))) = (&self.ffn, self.block.ffn) {
            let uvb = uvb_l.pp(idx);
            half.streams.add_residual(&uvb.pp(FFN_STREAMS));
            uvb.pp(FFN_NORM).add(&half.norm);
            if let Ffn::Moe {
                shortcut,
                shortcut_norm,
                moe,
            } = &half.ffn
            {
                shortcut.add_residual(&uvb.pp(SHORTCUT_READ));
                uvb.pp(SHORTCUT_NORM).add(shortcut_norm);
                moe.add_residual(&uvb);
            }
        }
    }

    // the layer of `on.unit` as a run streams it
    fn streamed(cfg: &Config, on: &BuildOn<'_>) -> Result<RunLayer> {
        let layer_idx = on.unit.start;
        let comm = on.mapper.get_comm_for(layer_idx)?;
        let load = LayerLoad {
            cfg,
            mapper: on.mapper,
            layer_idx,
            device: on.device,
            loading_isq: false,
            attention: on.attention,
            comm: &comm,
        };
        let block = cfg.blocks()?[layer_idx];
        let layer = Self::load(&load, block, None, &on.vb_l)?;
        let dtype = on.vb_l.dtype();
        let gdp = cfg.gdp();
        Ok(Box::new(move |xs, run| {
            layer.forward(xs, dtype, |mixer, xs| mixer.forward_alone(xs, &gdp, run))
        }))
    }
}

impl Mixer {
    // over a streamed run, from no state of its own
    fn forward_alone(
        &self,
        xs: &Tensor,
        gdp: &crate::gdn::GdpConfig,
        run: &mut WholeRun<'_>,
    ) -> Result<Tensor> {
        match self {
            Self::Recurrent(mixer) => {
                let mut state = gdp.fresh_state(run.batch, xs.dtype(), run.device)?;
                mixer.forward(xs, &mut state, RecurrentBatchKind::Prefill)
            }
            Self::Attention(attention) => {
                let (mask, mut cache) = (run.mask(None)?, run.cache());
                attention.forward(xs, &mask, &mut cache, &mut run.ctx, 0)
            }
        }
    }
}

/// The MTP layer, on one plain residual: the experts are routed by the block's input, as the stack's are.
struct DraftBlock {
    attention_norm: RmsNorm,
    attention: SparseMqa,
    ffn_norm: RmsNorm,
    // a GGUF may leave the norm out, and then the experts read what the shared expert does
    shortcut_norm: Option<RmsNorm>,
    moe: LatentMoe,
}

impl MtpBlock for DraftBlock {
    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut KvCache,
        ctx: &mut ModelForwardContext<'_>,
        kv_layer_idx: usize,
    ) -> Result<Tensor> {
        let attended = self.attention.forward(
            &self.attention_norm.forward(xs)?,
            &AttentionMask::None,
            kv_cache,
            ctx,
            kv_layer_idx,
        )?;
        let residual = (xs + attended)?;
        let ffn_in = self.ffn_norm.forward(&residual)?;
        let shortcut = match &self.shortcut_norm {
            Some(norm) => norm.forward(xs)?,
            None => ffn_in.clone(),
        };
        residual + self.moe.forward(&ffn_in, &shortcut)?
    }

    fn cuda_decode_graphs(&self) -> bool {
        false
    }

    fn add_residual(&self, uvb_m: &UnVarBuilder) {
        let uvb = uvb_m.pp(MTP_LAYER);
        uvb.pp(ATTENTION_NORM).add(&self.attention_norm);
        self.attention.add_residual(&uvb.pp(ATTENTION));
        uvb.pp(FFN_NORM).add(&self.ffn_norm);
        if let Some(norm) = &self.shortcut_norm {
            uvb.pp(SHORTCUT_NORM).add(norm);
        }
        self.moe.add_residual(&uvb);
    }
}

pub struct Model {
    // where a run builds the layers a few at a time, and none are loaded
    stream: Option<StackStream>,
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<Layer>,
    final_read: StreamRead,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    streams: usize,
    mtp: Option<MtpHead<DraftBlock>>,
    mtp_depth: usize,
    replays: RecurrentReplays<GatedDeltaProduct>,
    cache: EitherCache,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    device: Device,
    dtype: DType,
    metadata: ModelConfigMetadata,
    paged_config: Arc<dyn ModelConfigLike + Send + Sync>,
}

impl Config {
    /// The paged pool's layers: K/V for the attention blocks and the MTP layer, then the indexers' keys for each of them.
    pub fn paged_kv_config(&self, dtype: DType) -> Result<AuxiliaryPagedKvCacheConfig> {
        let paged = self.paged_layers()?;
        let indexers = paged.iter().filter(|&&paged| paged).count();
        let hybrid = HybridPagedKvCacheConfig::new(self.metadata(paged.len()), paged)
            .with_recurrent_state_bytes(self.recurrent_state_bytes(dtype)?);
        Ok(AuxiliaryPagedKvCacheConfig::new(
            Arc::new(hybrid),
            self.dsa.dsa().auxiliary_paged_layers(indexers),
        ))
    }

    fn metadata(&self, num_layers: usize) -> ModelConfigMetadata {
        ModelConfigMetadata {
            max_seq_len: self.max_position_embeddings,
            num_layers,
            hidden_size: self.dim,
            num_kv_heads: self.n_kv_heads,
            num_attn_heads: self.n_heads,
            sliding_window: None,
            k_head_dim: self.head_dim,
            v_head_dim: self.head_dim,
            kv_cache_layout: KvCacheLayout::Standard,
        }
    }
}

fn into_streams(xs: &Tensor, streams: usize) -> Result<Tensor> {
    xs.to_dtype(DType::F32)?
        .unsqueeze(2)?
        .repeat((1, 1, streams, 1))
}

impl Model {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let NormalLoadingMetadata {
            mapper,
            loading_isq,
            real_device,
            multi_progress,
            ..
        } = normal_loading_metadata;
        let dtype = vb.dtype();
        let blocks = cfg.blocks()?;
        let vb_head = vb.pp(HEAD);
        let embed_tokens = embedding_with_legacy_tied_uqff(
            cfg.vocab_size,
            cfg.dim,
            mapper.set_nm_device(vb.pp(EMBEDDINGS), false),
            cfg.tied_embeddings
                .then(|| mapper.set_nm_device(vb_head.clone(), false)),
            &cfg.quantization_config,
        )?;
        let lm_head = if cfg.tied_embeddings {
            embed_tokens.clone()
        } else {
            ReplicatedLayer::new(
                cfg.dim,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                mapper.set_nm_device(vb_head.clone(), loading_isq),
            )?
        };
        let norm = RmsNorm::new(
            cfg.dim,
            cfg.norm_eps,
            mapper.set_nm_device(vb.pp(FINAL_NORM), false),
        )?;
        let final_read = StreamRead::load(
            cfg.streams(),
            &mapper.set_nm_device(vb.pp(FINAL_READ), false),
        )?;

        // the indexers' layers follow the K/V layers in the pool, the MTP layer's last
        let first_indexer = blocks.len() + cfg.mtp_layers();
        let attention_blocks = blocks.iter().enumerate().filter(|(_, b)| !b.recurrent);
        let indexer_layers: HashMap<usize, usize> = attention_blocks
            .enumerate()
            .map(|(nth, (layer, _))| (layer, first_indexer + nth))
            .collect();
        let vb_l = vb.pp("layers");
        let streamed = crate::decoder::layers_streamed();
        let layers = NiceProgressBar::<_, 'b'>(
            0..if streamed { 0 } else { blocks.len() },
            "Loading repeating layers",
            &multi_progress,
        )
        .par_iter_if_isq(|layer_idx| {
            let comm = mapper.get_comm_for(layer_idx)?;
            let load = LayerLoad {
                cfg,
                mapper: &*mapper,
                layer_idx,
                device: mapper.device_for(layer_idx, false).unwrap_or(&real_device),
                loading_isq,
                attention: attention_mechanism,
                comm: &comm,
            };
            let aux = indexer_layers.get(&layer_idx).copied();
            Layer::load(&load, blocks[layer_idx], aux, &vb_l)
        })?;

        let mtp = match &cfg.mtp {
            Some(params) if cfg.mtp_layers() > 0 => {
                let draft_mapper = DummyDeviceMapper::new(real_device.clone());
                let comm = mapper.get_comm_for(0)?;
                let load = LayerLoad {
                    cfg,
                    mapper: &draft_mapper,
                    layer_idx: blocks.len(),
                    device: &real_device,
                    loading_isq,
                    attention: attention_mechanism,
                    comm: &comm,
                };
                let aux_layer_idx = first_indexer + indexer_layers.len();
                Some(load_mtp(&load, &params.dsa, aux_layer_idx, &vb, dtype)?)
            }
            _ => None,
        };

        let layer_devices = (0..blocks.len())
            .map(|layer| {
                let device = mapper.device_for(layer, false);
                device.unwrap_or(&real_device).clone()
            })
            .collect::<Vec<_>>();
        let gdp = cfg.gdp();
        let cache = HybridCache::new(
            HybridCacheConfig {
                initial_capacity: None,
                layer_types: blocks
                    .iter()
                    .map(|block| match block.recurrent {
                        true => HybridLayerType::Recurrent,
                        false => HybridLayerType::Attention,
                    })
                    .collect(),
                max_seq_len: cfg.max_position_embeddings,
                recurrent: RecurrentLayerConfig {
                    conv_dim: gdp.conv_dim(),
                    conv_width: gdp.conv_kernel,
                    state: RecurrentStateSpec::Gdn {
                        heads: gdp.heads,
                        key_dim: gdp.k_head_dim,
                        value_dim: gdp.v_head_dim,
                    },
                    recurrent_dtype: Some(STATE_DTYPE),
                },
                auxiliary: Vec::new(),
            },
            dtype,
            &layer_devices,
        )?;
        let stream = streamed.then(|| {
            let (norm, final_read, spec) = (norm.clone(), final_read.clone(), cfg.clone());
            let streams = cfg.streams();
            StackStream {
                units: one_by_one(blocks.len()),
                // blocks index the checkpoint's layers themselves
                vb_l: vb_l.clone(),
                build: Box::new(move |on| Layer::streamed(&spec, on)),
                weights: OuterWeights {
                    vocab_size: cfg.vocab_size,
                    hidden_size: cfg.dim,
                    quantization_config: cfg.quantization_config.clone(),
                    embed_prefix: Some(vb.pp(EMBEDDINGS).prefix()),
                    head_prefix: (!cfg.tied_embeddings).then(|| vb_head.prefix()),
                },
                device: real_device.clone(),
                dtype,
                embed_tokens: embed_tokens.clone(),
                embedded: Box::new(move |xs| into_streams(&xs, streams)),
                norm: Box::new(move |xs| norm.forward(&final_read.forward(&xs)?.to_dtype(dtype)?)),
                lm_head: lm_head.clone(),
                finish: unchanged(),
            }
        });
        Ok(Self {
            stream,
            embed_tokens,
            layers,
            final_read,
            norm,
            lm_head,
            streams: cfg.streams(),
            mtp,
            mtp_depth: cfg.mtp.as_ref().map_or(1, |mtp| mtp.depth),
            replays: RecurrentReplays::default(),
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(cache))),
            mapper,
            device: real_device,
            dtype,
            metadata: cfg.metadata(first_indexer),
            paged_config: Arc::new(cfg.paged_kv_config(dtype)?),
        })
    }

    pub fn get_input_embeddings(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    fn drafting(&self) -> Option<&MtpHead<DraftBlock>> {
        self.mtp.as_ref().filter(|mtp| mtp.n_predict() > 0)
    }

    pub fn forward_embeds(
        &self,
        input_ids: &Tensor,
        xs: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut pass = RecurrentPass::new(ctx, LABEL, self.drafting().is_some())?;
        let mut cache = self.cache.hybrid();
        let mask = if !ctx.is_first_prompt_chunk() {
            AttentionMask::None
        } else {
            let offsets;
            let past: &dyn PastKvLenCache = if ctx.is_paged() {
                offsets = ForwardMaskCache::Paged(ctx.seqlen_offsets());
                &offsets
            } else {
                &*cache
            };
            let config = CausalMaskConfig::default();
            CausalMasker.make_causal_mask(input_ids, past, self.dtype, &config)?
        };
        let mask = DeviceMappedMask::new(mask, &*self.mapper)?;

        let mut streams = into_streams(&xs, self.streams)?;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            streams = self.mapper.map(streams, layer_idx)?;
            streams = layer.forward(&streams, self.dtype, |mixer, xs| match mixer {
                Mixer::Recurrent(gdp) => pass.forward(&**gdp, layer_idx, xs, &mut cache),
                Mixer::Attention(attention) => {
                    let Some(HybridLayerCache::Attention(kv)) = cache.get_mut(layer_idx) else {
                        inference_tensor::bail!("{LABEL} layer {layer_idx} has no KV cache");
                    };
                    attention.forward(xs, &mask.get(xs.device()), kv, ctx, layer_idx)
                }
            })?;
        }
        self.replays.keep(pass);

        let streams = streams.to_device(&self.device)?;
        let xs = self.final_read.forward(&streams)?.to_dtype(self.dtype)?;
        let full = self.norm.forward(&xs)?;
        let selected = ctx.logits(&full)?;
        if let Some(mtp) = &self.mtp {
            mtp.record(&full, &selected);
        }
        ctx.lm_head(&*self.lm_head, &selected)
    }
}

fn load_mtp(
    load: &LayerLoad<'_>,
    indexer: &config::IndexerParams,
    aux_layer_idx: usize,
    vb: &ShardedVarBuilder,
    dtype: DType,
) -> Result<MtpHead<DraftBlock>> {
    let cfg = load.cfg;
    let vb_block = vb.pp(MTP_LAYER);
    if !contains_tensor_or_weight_source(&vb.pp(MTP_NAMES.projection), "weight") {
        inference_tensor::bail!("the checkpoint does not carry {LABEL}'s MTP layer");
    }
    let vb_shortcut = vb_block.pp(SHORTCUT_NORM);
    let block = DraftBlock {
        attention_norm: load.norm(vb_block.pp(ATTENTION_NORM))?,
        attention: SparseMqa::load(load, indexer, Some(aux_layer_idx), vb_block.pp(ATTENTION))?,
        ffn_norm: load.norm(vb_block.pp(FFN_NORM))?,
        shortcut_norm: contains_tensor_or_weight_source(&vb_shortcut, "weight")
            .then(|| load.norm(vb_shortcut))
            .transpose()?,
        moe: LatentMoe::load(load, vb_block)?,
    };
    let norm = |name: &str| {
        Norm::new(
            NormKind::Rms,
            cfg.dim,
            cfg.norm_eps,
            load.plain(vb.pp(name)),
        )
    };
    Ok(MtpHead::from_parts(MtpHeadParts {
        embedding_norm: norm(MTP_NAMES.embedding_norm)?,
        hidden_norm: norm(MTP_NAMES.hidden_norm)?,
        projection: ReplicatedLayer::new(
            2 * cfg.dim,
            cfg.dim,
            &cfg.quantization_config,
            false,
            load.quantizable(vb.pp(MTP_NAMES.projection)),
        )?,
        block,
        final_norm: MTP_NAMES.final_norm.map(norm).transpose()?,
        names: MTP_NAMES,
        lm_head: None,
        kv_layer_idx: load.layer_idx,
        device: load.device.clone(),
        dtype,
    }))
}

impl IsqModel for Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp(EMBEDDINGS).add(&self.embed_tokens);
        uvb.pp(FINAL_NORM).add(&self.norm);
        self.final_read.add_residual(&uvb.pp(FINAL_READ));
        let uvb_l = uvb.pp("layers");
        for layer in &self.layers {
            layer.add_residual(&uvb_l);
        }
        if let Some(mtp) = &self.mtp {
            mtp.add_residual(&uvb);
        }
        uvb.to_safetensors()
    }
}

impl crate::speculative::SpeculativeTargetMixin for Model {
    fn attach_speculative(
        &mut self,
        config: crate::speculative::SpeculativeConfig,
    ) -> Result<Option<crate::speculative::SpeculativeAttachInfo>> {
        let crate::speculative::SpeculativeConfig::Mtp(config) = config else {
            if let Some(mtp) = &mut self.mtp {
                mtp.set_n_predict(0);
            }
            return Ok(None);
        };
        if !config.is_builtin() {
            inference_tensor::bail!("{LABEL} drafts with its built-in MTP layer only");
        }
        let Some(mtp) = &mut self.mtp else {
            inference_tensor::bail!(
                "`--mtp` asked for this model's MTP head, which its checkpoint does not carry"
            );
        };
        let n_predict = config.n_predict.unwrap_or(self.mtp_depth);
        if n_predict == 0 {
            inference_tensor::bail!("MTP needs at least one draft token");
        }
        mtp.set_draft_lm_head(&self.lm_head, config.drafter_isq)?;
        mtp.set_n_predict(n_predict);
        let info = crate::speculative::SpeculativeAttachInfo::mtp("built-in".into(), n_predict);
        Ok(Some(info))
    }

    fn has_speculative_proposer(&self) -> bool {
        self.drafting().is_some()
    }

    fn speculative_plan(
        &self,
        _batch_size: usize,
    ) -> Option<crate::speculative::SpeculativeBatchPlan> {
        self.drafting()
            .map(|mtp| crate::speculative::SpeculativeBatchPlan::new(mtp.n_predict()))
    }

    fn speculative_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        self.drafting()
            .map_or(Ok(None), |mtp| mtp.target_hiddens(rows))
    }

    fn speculative_prefill(
        &mut self,
        ctx: crate::speculative::SpeculativePrefillCtx<'_>,
    ) -> Result<()> {
        self.drafting().map_or(Ok(()), |mtp| {
            mtp.prefill(&|tokens| self.get_input_embeddings(tokens), ctx)
        })
    }

    fn speculative_propose(
        &mut self,
        ctx: crate::speculative::SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<crate::speculative::SpeculativeProposalBatch>> {
        self.drafting().map_or(Ok(None), |mtp| {
            let embed = |tokens: &Tensor| self.get_input_embeddings(tokens);
            mtp.propose(&embed, &*self.lm_head, ctx)
        })
    }

    fn speculative_commit(
        &mut self,
        rows: &[crate::speculative::SpeculativeCommitRow],
    ) -> Result<()> {
        let mixer = |layer: usize| match &self.layers[layer].mixer {
            Mixer::Recurrent(gdp) => Some(&**gdp),
            Mixer::Attention(_) => None,
        };
        self.replays.rewind(&mut self.cache.hybrid(), mixer, rows)
    }
}

impl NormalModel for Model {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        self.stream.as_ref().map(|stream| stream as _)
    }

    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward_embeds(input_ids, self.get_input_embeddings(input_ids)?, ctx)
    }

    fn cache(&self) -> &EitherCache {
        &self.cache
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn max_seq_len(&self) -> usize {
        self.metadata.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.metadata
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.paged_config.clone()
    }
}

impl crate::amoe::AnyMoeBaseModelMixin for Model {}
