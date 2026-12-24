//! GLM-5.3-Flash (`Glm5Next`) text model: hybrid KDA (low-rank gate, `gate_lower_bound`) +
//! nope-MLA with k-pool DSA compression, manifold-constrained hyper-connections (mHC) with an
//! unweighted mean output head, clamped-SwiGLU MoE, and a built-in NextN/MTP draft head.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use inference_nn::mhc::HyperConnection;
use inference_quant::{QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{DType, Device, Module, Result, Tensor};
use serde::Serialize;

use crate::attention::AttentionMask;
use crate::decoder::{
    DecoderLayer, LayerAttention, LayerFfn, LayerNorms, MtpHead, MtpHeadParts, MtpSpec, Norm,
    NormKind, NormNames, StandardMtpBlock,
};
use crate::deepseek_family::{
    FamilyConfig, LayerCtx, MlaAttention, MlaConfig, Moe, MoeOrMlp, MoeSpec, SharedExpert,
    mla_softmax_scale,
};
use crate::device_map::{DeviceMappedMask, DeviceMapper, DummyDeviceMapper};
use crate::dsa::{DsaConfig, DsaSharedState};
use crate::gdn::{
    GdnLayerCache, KdaConfig, KdaReplayInputs, KimiDeltaAttention, RecurrentBatchKind,
};
use crate::kv_cache::{
    EitherCache, HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType,
    RecurrentLayerConfig, RecurrentStateSpec,
};
use crate::layers::masker::{CausalMaskConfig, PastKvLenCache};
use crate::layers::{
    Activation, CausalMasker, Mlp, RmsNorm, contains_tensor_or_weight_source,
    embedding_with_legacy_tied_uqff,
};
use crate::model::{
    ForwardMaskCache, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel,
};
use crate::moe::{GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring};
use crate::paged_attention::{
    AttentionImplementation, AuxiliaryPagedKvCacheConfig, HybridPagedKvCacheConfig,
    ModelConfigLike, ModelConfigMetadata, PagedAttention,
};
use crate::serde_default_fn;
use crate::utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder};

const MLP: &str = "mlp";
const STATE_DTYPE: DType = DType::F32;
const DEFAULT_MTP_N_PREDICT: usize = 1;

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(usize, default_one, 1);
serde_default_fn!(usize, default_kpool, 4);
serde_default_fn!(usize, default_hc_mult, 4);
serde_default_fn!(usize, default_hc_sinkhorn_iters, 20);
serde_default_fn!(f64, default_hc_eps, 1e-6);
serde_default_fn!(f64, default_routed_scaling, 2.5);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(usize, default_max_positions, 1_048_576);
serde_default_fn!(String, default_hidden_act, "silu".to_string());
serde_default_fn!(String, default_scoring_func, "sigmoid".to_string());

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct LinearAttnConfig {
    /// Zero-based indices of full-attention (DSA nope-MLA) layers.
    #[serde(default)]
    pub full_attn_layers: Vec<usize>,
    pub head_dim: usize,
    pub num_heads: usize,
    pub short_conv_kernel_size: usize,
    #[serde(default)]
    pub gate_lower_bound: Option<f32>,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
    pub num_attention_heads: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_max_positions")]
    pub max_position_embeddings: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    #[serde(default)]
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_true")]
    pub mla_use_nope: bool,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    #[serde(default = "default_kpool")]
    pub index_kpool: usize,
    #[serde(default = "default_true")]
    pub index_kpool_always_select_tail: bool,
    #[serde(default)]
    pub indexer_types: Option<Vec<String>>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub mlp_layer_types: Option<Vec<String>>,
    #[serde(default = "default_hc_mult")]
    pub hc_mult: usize,
    #[serde(default = "default_hc_sinkhorn_iters")]
    pub hc_sinkhorn_iters: usize,
    #[serde(default = "default_hc_eps")]
    pub hc_eps: f64,
    #[serde(default, alias = "num_experts")]
    pub n_routed_experts: usize,
    #[serde(default, alias = "num_experts_per_token")]
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(default, alias = "num_shared_experts")]
    pub n_shared_experts: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_one")]
    pub moe_layer_freq: usize,
    #[serde(default = "default_one")]
    pub n_group: usize,
    #[serde(default = "default_one")]
    pub topk_group: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f64,
    #[serde(default)]
    pub swiglu_limit: Option<f64>,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default = "default_scoring_func")]
    pub scoring_func: String,
    pub linear_attn_config: Option<LinearAttnConfig>,
    #[serde(default)]
    pub linear_num_heads: Option<usize>,
    #[serde(default)]
    pub linear_head_dim: Option<usize>,
    #[serde(default)]
    pub linear_conv_kernel_dim: Option<usize>,
    #[serde(default)]
    pub linear_lower_bound: Option<f32>,
    pub quantization_config: Option<QuantizedConfig>,
}

impl Config {
    /// Parses either a flat text config or a multimodal `Glm5NextForConditionalGeneration` config
    /// with a nested `text_config` object.
    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        let mut root: serde_json::Value = serde_json::from_str(json)?;
        let target = if let Some(text) = root.get("text_config").and_then(|v| v.as_object()) {
            let mut merged = text.clone();
            for key in [
                "quantization_config",
                "tie_word_embeddings",
                "_inference_mtp",
            ] {
                if !merged.contains_key(key)
                    && let Some(val) = root.get(key)
                    && !val.is_null()
                {
                    merged.insert(key.to_string(), val.clone());
                }
            }
            serde_json::Value::Object(merged)
        } else {
            root.take()
        };
        inference_json::from_value(&target).map_err(serde::de::Error::custom)
    }

    pub fn mtp_layers(&self) -> usize {
        if self.mtp && self.num_nextn_predict_layers > 0 {
            1
        } else {
            0
        }
    }

    pub fn is_full_attention(&self, layer: usize) -> bool {
        if let Some(types) = &self.layer_types
            && let Some(t) = types.get(layer)
        {
            return matches!(
                t.as_str(),
                "deepseek_sparse_attention" | "indexed_attention" | "full_attention"
            );
        }
        self.linear_attn_config
            .as_ref()
            .is_some_and(|lac| lac.full_attn_layers.contains(&layer))
    }

    pub fn is_moe_layer(&self, layer: usize) -> bool {
        if let Some(types) = &self.mlp_layer_types
            && let Some(t) = types.get(layer)
        {
            return t == "sparse";
        }
        self.n_routed_experts > 0
            && layer >= self.first_k_dense_replace
            && layer.is_multiple_of(self.moe_layer_freq)
    }

    pub fn dsa_is_full_layer(&self, layer: usize) -> bool {
        self.is_full_attention(layer)
            && self
                .indexer_types
                .as_ref()
                .and_then(|v| v.get(layer))
                .is_none_or(|t| t == "full")
    }

    pub fn dsa_full_layers(&self) -> Vec<bool> {
        (0..self.num_hidden_layers)
            .map(|i| self.dsa_is_full_layer(i))
            .collect()
    }

    pub fn dsa_full_layer_count(&self) -> usize {
        (0..self.num_hidden_layers)
            .filter(|&i| self.dsa_is_full_layer(i))
            .count()
    }

    pub fn dsa_config(&self) -> DsaConfig {
        DsaConfig {
            index_n_heads: self.index_n_heads,
            index_head_dim: self.index_head_dim,
            index_topk: self.index_topk,
            qk_rope_head_dim: self.qk_rope_head_dim,
            interleaved_rope: true,
            index_kpool: self.index_kpool,
            index_kpool_always_select_tail: self.index_kpool_always_select_tail,
            ..DsaConfig::DEEPSEEK
        }
    }

    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn activation(&self) -> Result<Activation> {
        if let Some(limit) = self.swiglu_limit {
            if limit <= 0.0 {
                inference_tensor::bail!("GLM-5.3-Flash swiglu_limit must be positive, got {limit}");
            }
            return Ok(Activation::silu_of_clamped(limit));
        }
        match self.hidden_act.as_str() {
            "silu" => Ok(Activation::Silu),
            other => inference_tensor::bail!("unsupported GLM-5.3-Flash hidden_act `{other}`"),
        }
    }

    pub fn kda(&self) -> KdaConfig {
        let (heads, head_dim, conv_kernel, gate_lower_bound) = match &self.linear_attn_config {
            Some(lac) => (
                lac.num_heads,
                lac.head_dim,
                lac.short_conv_kernel_size,
                lac.gate_lower_bound,
            ),
            None => (
                self.linear_num_heads.unwrap_or(self.num_attention_heads),
                self.linear_head_dim.unwrap_or(128),
                self.linear_conv_kernel_dim.unwrap_or(4),
                self.linear_lower_bound,
            ),
        };
        KdaConfig {
            hidden_size: self.hidden_size,
            heads,
            head_dim,
            conv_kernel,
            norm_eps: self.rms_norm_eps,
            full_rank_forget: false,
            full_rank_gate: false,
            gate_lower_bound,
            quantization_config: self.quantization_config.clone(),
        }
    }

    pub fn kda_layer_count(&self) -> usize {
        (0..self.num_hidden_layers)
            .filter(|&layer| !self.is_full_attention(layer))
            .count()
    }

    pub fn recurrent_state_bytes(&self, dtype: DType) -> usize {
        let kda = self.kda();
        let matrices = kda.heads * kda.head_dim * kda.head_dim * STATE_DTYPE.size_in_bytes();
        self.kda_layer_count()
            * (kda.conv_dim() * kda.conv_kernel * dtype.size_in_bytes() + matrices)
    }

    pub fn family(&self) -> Result<FamilyConfig<MlaConfig>> {
        let hidden_act = self.activation()?;
        let scoring = match self.scoring_func.as_str() {
            "sigmoid" => RouterScoring::Sigmoid,
            "softmax" => RouterScoring::Softmax,
            other => inference_tensor::bail!("unsupported GLM-5.3-Flash scoring_func `{other}`"),
        };
        Ok(FamilyConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            mtp_layers: self.mtp_layers(),
            num_attention_heads: self.num_attention_heads,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: None,
            logit_scale: None,
            streams: None,
            mtp_names: None,
            hidden_act,
            quantization_config: self.quantization_config.clone(),
            moe: (self.n_routed_experts > 0).then(|| MoeSpec {
                n_routed_experts: self.n_routed_experts,
                num_experts_per_tok: Some(self.num_experts_per_tok),
                moe_intermediate_size: self.moe_intermediate_size,
                first_k_dense_replace: self.first_k_dense_replace,
                moe_layer_freq: Some(self.moe_layer_freq),
                shared_expert: (self.n_shared_experts > 0).then_some(SharedExpert::Sharded(
                    self.moe_intermediate_size * self.n_shared_experts,
                )),
                router: GroupedRouterConfig {
                    scoring,
                    method: RouterMethod::NoAuxTc,
                    n_group: self.n_group,
                    topk_group: self.topk_group,
                    routed_scaling_factor: self.routed_scaling_factor,
                    renorm: RouterRenorm::TopkProb {
                        norm_topk_prob: self.norm_topk_prob,
                    },
                },
                expert_proj_names: crate::moe::ExpertProjNames::DEFAULT,
                latent_hidden_size: None,
                selection_bias: crate::moe::CORRECTION_BIAS,
                layer_acts: Vec::new(),
            }),
            window: None,
            windowed: None,
            attn: MlaConfig {
                q_lora_rank: Some(self.q_lora_rank),
                kv_lora_rank: self.kv_lora_rank,
                qk_nope_head_dim: self.qk_nope_head_dim,
                qk_rope_head_dim: self.qk_rope_head_dim,
                v_head_dim: self.v_head_dim,
                attention_bias: self.attention_bias,
                softmax_scale: mla_softmax_scale(self.q_head_dim(), None),
                rope_theta: 0.0,
                rope_scaling: None,
                half_split_rope: false,
                qk_norm_eps: None,
                dsa: Some(self.dsa_config()),
                dsa_full_layers: self.dsa_full_layers(),
                output_gate: None,
                sinks: None,
                rescaled_latents: false,
                rope_key_norm: false,
                attention_temperature: None,
                o_proj_name: crate::deepseek_family::O_PROJ,
                label: "GLM-5.3-Flash",
            },
        })
    }
}

fn load_hc(
    cfg: &Config,
    vb: &ShardedVarBuilder,
    flat_prefix: &str,
    nested_name: &str,
) -> Result<(HyperConnection, Option<String>, &'static str)> {
    let flat_base = format!("{flat_prefix}_base");
    if vb.contains_tensor(&flat_base) || vb.pp(&flat_base).contains_tensor("weight") {
        let hc = HyperConnection::load(
            cfg.hidden_size,
            cfg.hc_mult,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
            cfg.rms_norm_eps,
            vb,
            Some(flat_prefix),
        )?;
        Ok((hc, Some(flat_prefix.to_string()), ""))
    } else {
        let hc = HyperConnection::load(
            cfg.hidden_size,
            cfg.hc_mult,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
            cfg.rms_norm_eps,
            &vb.pp(nested_name),
            None,
        )?;
        let nested_key = if nested_name == "attn_hc" {
            "attn_hc"
        } else {
            "ffn_hc"
        };
        Ok((hc, None, nested_key))
    }
}

struct KdaReplay {
    layer_idx: usize,
    indices: Tensor,
    host_indices: Option<Vec<u32>>,
    conv_state: Tensor,
    recurrent_state: Tensor,
    inputs: KdaReplayInputs,
}

enum Mixer {
    Kda(Box<KimiDeltaAttention>),
    Mla(Box<MlaAttention>),
}

struct Layer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    attn_hc: HyperConnection,
    attn_hc_flat: Option<String>,
    attn_hc_nested: &'static str,
    ffn_hc: HyperConnection,
    ffn_hc_flat: Option<String>,
    ffn_hc_nested: &'static str,
    mixer: Mixer,
    ffn: MoeOrMlp,
}

pub struct Model {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    hc_mult: usize,
    mtp: Option<MtpHead<StandardMtpBlock<MlaAttention, MoeOrMlp>>>,
    kda_replay: Mutex<Vec<KdaReplay>>,
    text_prefix: &'static str,
    cache: EitherCache,
    mapper: Box<dyn crate::device_map::DeviceMapper + Send + Sync>,
    device: Device,
    dtype: DType,
    cfg: ModelConfigMetadata,
    paged_layers: Vec<bool>,
    aux_dsa_layers: Option<crate::paged_attention::AuxiliaryPagedLayers>,
    recurrent_state_bytes: usize,
    max_seq_len: usize,
}

impl Model {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        if !cfg.mla_use_nope || cfg.qk_rope_head_dim != 0 {
            inference_tensor::bail!(
                "GLM-5.3-Flash requires nope-only MLA (mla_use_nope=true, qk_rope_head_dim=0)"
            );
        }
        if cfg.hc_mult == 0 {
            inference_tensor::bail!("GLM-5.3-Flash hc_mult must be positive");
        }
        if cfg.index_kpool < 2 || !cfg.index_topk.is_multiple_of(cfg.index_kpool) {
            inference_tensor::bail!(
                "GLM-5.3-Flash requires index_kpool >= 2 dividing index_topk ({}, {})",
                cfg.index_kpool,
                cfg.index_topk
            );
        }
        let family = cfg.family()?;
        let vb_lm = vb.pp("model").pp("language_model");
        let (vb_m, vb_head, text_prefix) =
            if contains_tensor_or_weight_source(&vb_lm.pp("embed_tokens"), "weight") {
                (vb_lm, vb.pp("lm_head"), "model.language_model")
            } else {
                (vb.pp("model"), vb.pp("lm_head"), "model")
            };
        let mapper = normal_loading_metadata.mapper;
        let loading_isq = normal_loading_metadata.loading_isq;
        let real_device = normal_loading_metadata.real_device.clone();
        let dtype = vb.dtype();

        let embed_tokens = embedding_with_legacy_tied_uqff(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(vb_m.pp("embed_tokens"), false),
            cfg.tie_word_embeddings
                .then(|| mapper.set_nm_device(vb_head.clone(), false)),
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
                mapper.set_nm_device(vb_head, loading_isq),
            )?
        };
        let norm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            mapper.set_nm_device(vb_m.pp("norm"), false),
        )?;

        let kda = cfg.kda();
        let dsa_shared = Arc::new(DsaSharedState::default());
        let aux_base = cfg.num_hidden_layers + cfg.mtp_layers();
        let vb_l = vb_m.pp("layers");
        let layers = NiceProgressBar::<_, 'b'>(
            0..cfg.num_hidden_layers,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer_idx| {
            let vb_layer = vb_l.pp(layer_idx);
            let device = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&real_device)
                .clone();
            let comm = mapper.get_comm_for(layer_idx)?;
            let dsa_aux_layer_idx = family
                .attn
                .dsa_aux_offset(layer_idx)
                .map(|off| aux_base + off);
            let ctx = LayerCtx {
                cfg: &family,
                mapper: &*mapper,
                layer_idx,
                loading_isq,
                comm: &comm,
                dsa_shared: Some(&dsa_shared),
                dsa_aux_layer_idx,
            };
            let norm_layer = |name: &str| {
                RmsNorm::new(
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                    mapper.set_device(layer_idx, vb_layer.pp(name), false),
                )
            };
            let vb_hc = mapper.set_device(layer_idx, vb_layer.clone(), false);
            let (attn_hc, attn_hc_flat, attn_hc_nested) =
                load_hc(cfg, &vb_hc, "hc_attn", "attn_hc")?;
            let (ffn_hc, ffn_hc_flat, ffn_hc_nested) = load_hc(cfg, &vb_hc, "hc_ffn", "ffn_hc")?;
            let mixer = if cfg.is_full_attention(layer_idx) {
                let paged_attn = match attention_mechanism {
                    AttentionImplementation::Eager => None,
                    AttentionImplementation::PagedAttention => {
                        Some(PagedAttention::new(cfg.v_head_dim, &device, None)?)
                    }
                };
                Mixer::Mla(Box::new(MlaAttention::load(
                    &ctx,
                    None,
                    vb_layer.pp("self_attn"),
                    paged_attn,
                )?))
            } else {
                Mixer::Kda(Box::new(KimiDeltaAttention::load(
                    &kda,
                    mapper.set_device(layer_idx, vb_layer.pp("self_attn"), loading_isq),
                )?))
            };
            let ffn = if cfg.is_moe_layer(layer_idx) {
                MoeOrMlp::Moe(Box::new(Moe::new(
                    &ctx,
                    vb_layer.pp(MLP),
                    real_device.clone(),
                )?))
            } else {
                MoeOrMlp::Mlp(Mlp::new(
                    mapper.set_device(layer_idx, vb_layer.pp(MLP), loading_isq),
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    &cfg.quantization_config,
                    family.hidden_act,
                    &comm,
                )?)
            };
            Ok(Layer {
                input_layernorm: norm_layer("input_layernorm")?,
                post_attention_layernorm: norm_layer("post_attention_layernorm")?,
                attn_hc,
                attn_hc_flat,
                attn_hc_nested,
                ffn_hc,
                ffn_hc_flat,
                ffn_hc_nested,
                mixer,
                ffn,
            })
        })?;

        let mtp = if cfg.mtp_layers() > 0 {
            Some(build_mtp_head(
                cfg,
                &family,
                &vb_m,
                &real_device,
                dtype,
                loading_isq,
                &attention_mechanism,
                &*mapper,
            )?)
        } else {
            None
        };

        let mut paged_layers: Vec<bool> = (0..cfg.num_hidden_layers)
            .map(|layer| cfg.is_full_attention(layer))
            .collect();
        paged_layers.extend(std::iter::repeat_n(true, cfg.mtp_layers()));

        let layer_devices = (0..cfg.num_hidden_layers)
            .map(|layer| {
                mapper
                    .device_for(layer, false)
                    .unwrap_or(&real_device)
                    .clone()
            })
            .collect::<Vec<_>>();
        let cache = HybridCache::new(
            HybridCacheConfig {
                initial_capacity: None,
                layer_types: (0..cfg.num_hidden_layers)
                    .map(|layer| {
                        if cfg.is_full_attention(layer) {
                            HybridLayerType::Attention
                        } else {
                            HybridLayerType::Recurrent
                        }
                    })
                    .collect(),
                max_seq_len: cfg.max_position_embeddings,
                recurrent: RecurrentLayerConfig {
                    conv_dim: kda.conv_dim(),
                    conv_width: kda.conv_kernel,
                    state: RecurrentStateSpec::Opaque {
                        dims: vec![kda.heads, kda.head_dim, kda.head_dim],
                    },
                    recurrent_dtype: Some(STATE_DTYPE),
                },
                auxiliary: Vec::new(),
            },
            dtype,
            &layer_devices,
        )?;
        let world_size = mapper.get_comm_for(0)?.world_size();
        let metadata =
            MlaAttention::metadata(&family, &attention_mechanism, &real_device, world_size);
        let dsa_full_count = cfg.dsa_full_layer_count();
        let aux_dsa_layers =
            (dsa_full_count > 0).then(|| cfg.dsa_config().auxiliary_paged_layers(dsa_full_count));

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            hc_mult: cfg.hc_mult,
            mtp,
            kda_replay: Mutex::new(Vec::new()),
            text_prefix,
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(cache))),
            mapper,
            device: real_device,
            dtype,
            cfg: metadata,
            paged_layers,
            aux_dsa_layers,
            recurrent_state_bytes: cfg.recurrent_state_bytes(dtype),
            max_seq_len: cfg.max_position_embeddings,
        })
    }

    pub fn get_input_embeddings(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let embeds = self.get_input_embeddings(input_ids)?;
        self.forward_embeds(input_ids, embeds, ctx)
    }

    pub fn forward_embeds(
        &self,
        input_ids: &Tensor,
        x: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let metadata = ctx.recurrent_metadata().cloned().ok_or_else(|| {
            inference_tensor::Error::msg(
                "GLM-5.3-Flash needs the hybrid cache's recurrent metadata",
            )
        })?;
        let stash_replays = self.mtp.as_ref().is_some_and(|m| m.n_predict() > 0)
            && matches!(metadata.batch_kind(), RecurrentBatchKind::SpeculativeDecode);
        let mut replays = Vec::new();
        let mut cache = self.cache.hybrid();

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

        let (bs, seq_len, hidden_size) = x.dims3()?;
        let mut streams = x.unsqueeze(2)?.repeat((1, 1, self.hc_mult, 1))?.reshape((
            bs,
            seq_len,
            self.hc_mult,
            hidden_size,
        ))?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            streams = self.mapper.map(streams, layer_idx)?;
            let (attn_in, attn_mix) = layer.attn_hc.pre_collapse(&streams)?;
            let xn = layer.input_layernorm.forward(&attn_in)?;
            let attn_out = match &layer.mixer {
                Mixer::Mla(attn) => {
                    let Some(HybridLayerCache::Attention(kv_cache)) = cache.get_mut(layer_idx)
                    else {
                        inference_tensor::bail!("GLM-5.3-Flash layer {layer_idx} has no KV cache");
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
                Mixer::Kda(kda) => {
                    let indices = cache.state_indices_for_layer(layer_idx)?.ok_or_else(|| {
                        inference_tensor::Error::msg(format!(
                            "GLM-5.3-Flash layer {layer_idx} has no recurrent state indices"
                        ))
                    })?;
                    let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(layer_idx) else {
                        inference_tensor::bail!("GLM-5.3-Flash layer {layer_idx} is not recurrent");
                    };
                    let mut state =
                        GdnLayerCache::checkout(pool, &indices, metadata.state_indices_host())?;
                    let out = if stash_replays {
                        let (conv_state, recurrent_state) = if state.slots.is_some() {
                            (
                                pool.gather_conv_state(&indices)?,
                                pool.gather_recurrent_state(&indices)?,
                            )
                        } else {
                            (
                                state.conv_state.contiguous()?.copy()?,
                                state.recurrent_state.contiguous()?.copy()?,
                            )
                        };
                        let (out, inputs) =
                            kda.forward_replayable(&xn, &mut state, metadata.batch_kind())?;
                        replays.push(KdaReplay {
                            layer_idx,
                            indices: indices.clone(),
                            host_indices: metadata.state_indices_host().map(<[u32]>::to_vec),
                            conv_state,
                            recurrent_state,
                            inputs,
                        });
                        out
                    } else {
                        kda.forward(&xn, &mut state, metadata.batch_kind())?
                    };
                    state.commit(pool, &indices, metadata.state_indices_host())?;
                    out
                }
            };
            streams = layer.attn_hc.post_merge(&attn_out, &streams, &attn_mix)?;

            let (ffn_in, ffn_mix) = layer.ffn_hc.pre_collapse(&streams)?;
            let ffn_out = layer
                .ffn
                .forward(&layer.post_attention_layernorm.forward(&ffn_in)?)?;
            streams = layer.ffn_hc.post_merge(&ffn_out, &streams, &ffn_mix)?;
        }

        *self
            .kda_replay
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = replays;

        let streams = self.mapper.cast_nm_device(&streams, false)?;
        let collapsed = streams.mean(2)?;
        let full = self.norm.forward(&collapsed)?;
        let selected = ctx.logits(&full)?;
        if let Some(mtp) = &self.mtp {
            mtp.record(&full, &selected);
        }
        ctx.lm_head(&*self.lm_head, &selected)
    }

    fn replay_kda_layers(&self, rows: &[crate::speculative::SpeculativeCommitRow]) -> Result<()> {
        let replays = std::mem::take(
            &mut *self
                .kda_replay
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        let mut groups: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for row in rows.iter().filter(|row| !row.accepted_all) {
            groups
                .entry(row.keep_rows)
                .or_default()
                .push(row.batch_idx as u32);
        }
        if replays.is_empty() || groups.is_empty() {
            return Ok(());
        }
        let mut cache = self.cache.hybrid();
        let batch = replays[0].indices.dim(0)?;
        let device = replays[0].indices.device().clone();
        let group_rows = groups
            .values()
            .map(|rows| {
                let whole =
                    rows.len() == batch && rows.iter().enumerate().all(|(i, &r)| r == i as u32);
                (!whole)
                    .then(|| Tensor::new(rows.as_slice(), &device))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        for replay in &replays {
            let Mixer::Kda(kda) = &self.layers[replay.layer_idx].mixer else {
                inference_tensor::bail!("KDA replay of non-KDA layer {}", replay.layer_idx);
            };
            let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(replay.layer_idx) else {
                inference_tensor::bail!("Hybrid cache layer {} is not recurrent", replay.layer_idx);
            };
            for ((&keep, batch_rows), rows_on_device) in groups.iter().zip(&group_rows) {
                let pick = |t: &Tensor| -> Result<Tensor> {
                    match rows_on_device {
                        Some(rows) => t.contiguous()?.index_select(rows, 0),
                        None => Ok(t.clone()),
                    }
                };
                let conv_state = pick(&replay.conv_state)?;
                let recurrent_state = pick(&replay.recurrent_state)?;
                let slots = pick(&replay.indices)?;
                let host_slots: Option<Vec<u32>> = replay
                    .host_indices
                    .as_ref()
                    .map(|host| batch_rows.iter().map(|&row| host[row as usize]).collect());
                let host_slots = host_slots.as_deref();
                pool.scatter_conv_state_with_host_indices(&slots, host_slots, &conv_state)?;
                pool.scatter_recurrent_state_with_host_indices(
                    &slots,
                    host_slots,
                    &recurrent_state,
                )?;
                let mut state = GdnLayerCache::checkout(pool, &slots, host_slots)?;
                let sub_inputs;
                let inputs = match rows_on_device {
                    Some(rows) => {
                        sub_inputs = replay.inputs.select_rows(rows)?;
                        &sub_inputs
                    }
                    None => &replay.inputs,
                };
                kda.replay(inputs, &mut state, keep)?;
                state.commit(pool, &slots, host_slots)?;
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn build_mtp_head(
    cfg: &Config,
    family: &FamilyConfig<MlaConfig>,
    vb_m: &ShardedVarBuilder,
    device: &Device,
    dtype: DType,
    loading_isq: bool,
    attention_mechanism: &AttentionImplementation,
    stack_mapper: &dyn crate::device_map::DeviceMapper,
) -> Result<MtpHead<StandardMtpBlock<MlaAttention, MoeOrMlp>>> {
    let mtp_idx = cfg.num_hidden_layers;
    let vb_mtp = vb_m.pp("layers").pp(mtp_idx);
    if !contains_tensor_or_weight_source(&vb_mtp.pp("eh_proj"), "weight") {
        inference_tensor::bail!(
            "MTP enabled but NextN layer layers.{mtp_idx}.eh_proj.weight is missing"
        );
    }
    let mtp_mapper = DummyDeviceMapper::new(device.clone());
    let comm = stack_mapper.get_comm_for(0)?;
    let mut dense_cfg = family.clone();
    dense_cfg.attn.dsa = None;
    dense_cfg.attn.dsa_full_layers.clear();
    let ctx = LayerCtx {
        cfg: &dense_cfg,
        mapper: &mtp_mapper,
        layer_idx: mtp_idx,
        loading_isq,
        comm: &comm,
        dsa_shared: None,
        dsa_aux_layer_idx: None,
    };
    let paged_attn = match attention_mechanism {
        AttentionImplementation::Eager => None,
        AttentionImplementation::PagedAttention => {
            Some(PagedAttention::new(cfg.v_head_dim, device, None)?)
        }
    };
    let self_attn = MlaAttention::load(&ctx, None, vb_mtp.pp("self_attn"), paged_attn)?;
    let mlp = if cfg.is_moe_layer(mtp_idx) {
        MoeOrMlp::Moe(Box::new(Moe::new(&ctx, vb_mtp.pp(MLP), device.clone())?))
    } else {
        MoeOrMlp::Mlp(Mlp::new(
            mtp_mapper.set_device(mtp_idx, vb_mtp.pp(MLP), loading_isq),
            cfg.hidden_size,
            cfg.intermediate_size,
            &cfg.quantization_config,
            family.hidden_act,
            &comm,
        )?)
    };
    let norm = |vb: ShardedVarBuilder| {
        Norm::new(
            NormKind::Rms,
            cfg.hidden_size,
            cfg.rms_norm_eps,
            mtp_mapper.set_nm_device(vb, false),
        )
    };
    let layer = DecoderLayer {
        streams: None,
        gated_residuals: None,
        self_attn,
        mlp,
        norms: LayerNorms {
            input: Some(norm(vb_mtp.pp("input_layernorm"))?),
            pre_ffn: Some(norm(vb_mtp.pp("post_attention_layernorm"))?),
            post: None,
        },
    };
    let shared_norm_vb = vb_mtp.pp("shared_head").pp("norm");
    let has_shared_norm = contains_tensor_or_weight_source(&shared_norm_vb, "weight");
    let final_norm = if has_shared_norm {
        norm(shared_norm_vb)?
    } else {
        norm(vb_m.pp("norm"))?
    };
    let eh_proj = ReplicatedLayer::new(
        2 * cfg.hidden_size,
        cfg.hidden_size,
        &cfg.quantization_config,
        false,
        mtp_mapper.set_nm_device(vb_mtp.pp("eh_proj"), loading_isq),
    )?;
    let names = MtpSpec {
        final_norm: MtpSpec::DEEPSEEK.final_norm.filter(|_| has_shared_norm),
        ..MtpSpec::DEEPSEEK
    };
    Ok(MtpHead::from_parts(MtpHeadParts {
        embedding_norm: norm(vb_mtp.pp("enorm"))?,
        hidden_norm: norm(vb_mtp.pp("hnorm"))?,
        projection: eh_proj,
        block: StandardMtpBlock::new(layer, "", NormNames::PRE, "self_attn", false),
        final_norm: Some(final_norm),
        names,
        lm_head: None,
        kv_layer_idx: mtp_idx,
        device: device.clone(),
        dtype,
    }))
}

impl IsqModel for Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = if self.text_prefix == "model.language_model" {
            uvb.pp("model").pp("language_model")
        } else {
            uvb.pp("model")
        };
        uvb_m.pp("embed_tokens").add(&self.embed_tokens);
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
            if let Some(flat) = &layer.attn_hc_flat {
                layer.attn_hc.add_residual(&uvb_l, Some(flat));
            } else {
                layer
                    .attn_hc
                    .add_residual(&uvb_l.pp(layer.attn_hc_nested), None);
            }
            if let Some(flat) = &layer.ffn_hc_flat {
                layer.ffn_hc.add_residual(&uvb_l, Some(flat));
            } else {
                layer
                    .ffn_hc
                    .add_residual(&uvb_l.pp(layer.ffn_hc_nested), None);
            }
            let attn = uvb_l.pp("self_attn");
            match &layer.mixer {
                Mixer::Mla(mla) => mla.add_residual(&attn),
                Mixer::Kda(kda) => kda.add_residual(&attn),
            }
            layer.ffn.add_residual(&uvb_l.pp(MLP));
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
            inference_tensor::bail!("GLM-5.3-Flash only supports its built-in NextN MTP head");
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
        Ok(Some(crate::speculative::SpeculativeAttachInfo::mtp(
            "built-in".to_string(),
            n_predict,
        )))
    }

    fn has_speculative_proposer(&self) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.n_predict() > 0)
    }

    fn speculative_plan(
        &self,
        _batch_size: usize,
    ) -> Option<crate::speculative::SpeculativeBatchPlan> {
        self.mtp
            .as_ref()
            .filter(|m| m.n_predict() > 0)
            .map(|m| crate::speculative::SpeculativeBatchPlan::new(m.n_predict()))
    }

    fn speculative_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        self.mtp
            .as_ref()
            .filter(|m| m.n_predict() > 0)
            .map_or(Ok(None), |m| m.target_hiddens(rows))
    }

    fn speculative_prefill(
        &mut self,
        ctx: crate::speculative::SpeculativePrefillCtx<'_>,
    ) -> Result<()> {
        let Some(mtp) = self.mtp.as_ref().filter(|m| m.n_predict() > 0) else {
            return Ok(());
        };
        mtp.prefill(&|tokens| self.get_input_embeddings(tokens), ctx)
    }

    fn speculative_propose(
        &mut self,
        ctx: crate::speculative::SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<crate::speculative::SpeculativeProposalBatch>> {
        let Some(mtp) = self.mtp.as_ref().filter(|m| m.n_predict() > 0) else {
            return Ok(None);
        };
        mtp.propose(
            &|tokens| self.get_input_embeddings(tokens),
            &*self.lm_head,
            ctx,
        )
    }

    fn speculative_commit(
        &mut self,
        rows: &[crate::speculative::SpeculativeCommitRow],
    ) -> Result<()> {
        self.replay_kda_layers(rows)
    }
}

impl NormalModel for Model {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward(input_ids, ctx)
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

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        let hybrid = Arc::new(
            HybridPagedKvCacheConfig::new(self.cfg.clone(), self.paged_layers.clone())
                .with_recurrent_state_bytes(self.recurrent_state_bytes),
        );
        match self.aux_dsa_layers {
            Some(aux) => Arc::new(AuxiliaryPagedKvCacheConfig::new(hybrid, aux)),
            None => hybrid,
        }
    }
}

impl crate::amoe::AnyMoeBaseModelMixin for Model {}
