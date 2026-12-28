//! Kimi-K3 (`KimiK3ForConditionalGeneration` text model): hybrid KDA + nope-MLA stack with
//! cross-layer residual attention (`attn_res_block_size`), latent MoE (`routed_expert_hidden_size`),
//! `situ` (`SoftcapSilu`) activation, MLA sigmoid output gate, and full-rank KDA gate with
//! `gate_lower_bound`.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::{Arc, Mutex};

use inference_quant::{QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};
use serde::Serialize;

use crate::attention::AttentionMask;
use crate::decoder::{LayerAttention, LayerFfn};
use crate::deepseek_family::{
    FamilyConfig, LayerCtx, MlaAttention, MlaConfig, MoeOrMlp, MoeSpec, SharedExpert, VALUE_GATE,
    mla_softmax_scale,
};
use crate::device_map::DeviceMappedMask;
use crate::dsa::{DsaConfig, DsaSharedState};
use crate::gdn::{GdnLayerCache, KdaConfig};
use crate::kda_mla_common::{
    KdaMlaMixer, build_kda_hybrid_cache, load_kda_mla_mixer, load_kda_moe_or_mlp,
};
use crate::kv_cache::{EitherCache, HybridLayerCache};
use crate::layers::masker::{CausalMaskConfig, PastKvLenCache};
use crate::layers::{
    Activation, CausalMasker, RmsNorm, contains_tensor_or_weight_source,
    embedding_with_legacy_tied_uqff,
};
use crate::model::{
    ForwardMaskCache, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel,
};
use crate::moe::{GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring};
use crate::paged_attention::{
    AttentionImplementation, AuxiliaryPagedKvCacheConfig, AuxiliaryPagedLayers,
    HybridPagedKvCacheConfig, ModelConfigLike, ModelConfigMetadata,
};
use crate::serde_default_fn;
use crate::utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder};

const MOE: &str = "block_sparse_moe";
const MLP: &str = "mlp";
const STATE_DTYPE: DType = DType::F32;
const DEFAULT_SITU_BETA: f64 = 4.0;
const DEFAULT_SITU_LINEAR_BETA: f64 = 25.0;

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(usize, default_one, 1);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(usize, default_max_positions, 1 << 20);
serde_default_fn!(f64, default_situ_beta, DEFAULT_SITU_BETA);
serde_default_fn!(f64, default_situ_linear_beta, DEFAULT_SITU_LINEAR_BETA);
serde_default_fn!(String, default_hidden_act, "situ".to_string());
serde_default_fn!(String, default_router_act, "sigmoid".to_string());

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct LinearAttnConfig {
    /// One-based, as the checkpoint's config numbers them.
    pub full_attn_layers: Vec<usize>,
    pub head_dim: usize,
    pub num_heads: usize,
    pub short_conv_kernel_size: usize,
    #[serde(default)]
    pub gate_lower_bound: Option<f32>,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct DsaConfigRaw {
    /// One-based, like `linear_attn_config.full_attn_layers`.
    pub dsa_layers: Vec<usize>,
    pub index_num_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    #[serde(default)]
    pub index_norm_eps: Option<f64>,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default = "default_true")]
    pub mla_use_nope: bool,
    #[serde(default)]
    pub rope_theta: f32,
    #[serde(alias = "n_routed_experts")]
    pub num_experts: usize,
    #[serde(alias = "num_experts_per_tok")]
    pub num_experts_per_token: usize,
    pub moe_intermediate_size: usize,
    #[serde(default, alias = "n_shared_experts")]
    pub num_shared_experts: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_one")]
    pub moe_layer_freq: usize,
    #[serde(default = "default_true")]
    pub moe_renormalize: bool,
    #[serde(default = "default_router_act")]
    pub moe_router_activation_func: String,
    pub routed_scaling_factor: f64,
    #[serde(default = "default_one")]
    pub num_expert_group: usize,
    #[serde(default = "default_one")]
    pub topk_group: usize,
    #[serde(default)]
    pub routed_expert_hidden_size: Option<usize>,
    #[serde(default)]
    pub attn_res_block_size: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default = "default_situ_beta")]
    pub activation_situ_beta: f64,
    #[serde(default = "default_situ_linear_beta")]
    pub activation_situ_linear_beta: f64,
    #[serde(default = "default_max_positions", alias = "max_position_embeddings")]
    pub model_max_length: usize,
    pub linear_attn_config: LinearAttnConfig,
    #[serde(default)]
    pub dsa_config: Option<DsaConfigRaw>,
    pub quantization_config: Option<QuantizedConfig>,
}

impl Config {
    /// Parses either a flat text config (e.g. synthesized from GGUF) or a multimodal
    /// `KimiK3ForConditionalGeneration` config with a nested `text_config` object.
    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        let mut root: serde_json::Value = serde_json::from_str(json)?;
        let target = if let Some(text) = root.get("text_config").and_then(|v| v.as_object()) {
            let mut merged = text.clone();
            for key in ["quantization_config", "tie_word_embeddings"] {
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

    pub fn is_full_attention(&self, layer: usize) -> bool {
        self.linear_attn_config
            .full_attn_layers
            .contains(&(layer + 1))
    }

    pub fn dsa_config(&self) -> Option<DsaConfig> {
        let dsa = self.dsa_config.as_ref()?;
        (dsa.index_topk > 0).then(|| DsaConfig {
            index_n_heads: dsa.index_num_heads,
            index_head_dim: dsa.index_head_dim,
            index_topk: dsa.index_topk,
            qk_rope_head_dim: 0,
            norm_eps: dsa.index_norm_eps.unwrap_or(self.rms_norm_eps),
            ..DsaConfig::DEEPSEEK
        })
    }

    pub fn dsa_full_layers(&self) -> Vec<bool> {
        match &self.dsa_config {
            Some(dsa) if dsa.index_topk > 0 => (0..self.num_hidden_layers)
                .map(|layer| dsa.dsa_layers.contains(&(layer + 1)))
                .collect(),
            _ => Vec::new(),
        }
    }

    pub fn dsa_full_layer_count(&self) -> usize {
        self.dsa_full_layers().into_iter().filter(|&f| f).count()
    }

    pub fn latent_hidden_size(&self) -> Option<usize> {
        self.routed_expert_hidden_size.filter(|&w| w > 0)
    }

    pub fn activation(&self) -> Result<Activation> {
        match self.hidden_act.as_str() {
            "situ" => {
                if self.activation_situ_beta <= 0.0 || self.activation_situ_linear_beta <= 0.0 {
                    inference_tensor::bail!(
                        "Kimi-K3 situ activation requires positive beta ({}) and linear_beta ({})",
                        self.activation_situ_beta,
                        self.activation_situ_linear_beta
                    );
                }
                Ok(Activation::SoftcapSilu(
                    self.activation_situ_beta,
                    self.activation_situ_linear_beta,
                ))
            }
            "silu" => Ok(Activation::Silu),
            other => inference_tensor::bail!("unsupported Kimi-K3 hidden_act `{other}`"),
        }
    }

    pub fn kda(&self) -> KdaConfig {
        KdaConfig {
            hidden_size: self.hidden_size,
            heads: self.linear_attn_config.num_heads,
            head_dim: self.linear_attn_config.head_dim,
            conv_kernel: self.linear_attn_config.short_conv_kernel_size,
            norm_eps: self.rms_norm_eps,
            full_rank_forget: false,
            full_rank_gate: true,
            decay_rank: None,
            gate_lower_bound: self.linear_attn_config.gate_lower_bound,
            rda_write_gate: false,
            quantization_config: self.quantization_config.clone(),
        }
    }

    fn kda_layers(&self) -> usize {
        (0..self.num_hidden_layers)
            .filter(|layer| !self.is_full_attention(*layer))
            .count()
    }

    pub fn recurrent_state_bytes(&self, dtype: DType) -> usize {
        let kda = self.kda();
        let matrices = kda.heads * kda.head_dim * kda.head_dim * STATE_DTYPE.size_in_bytes();
        self.kda_layers() * (kda.conv_dim() * kda.conv_kernel * dtype.size_in_bytes() + matrices)
    }

    pub fn family(&self) -> Result<FamilyConfig<MlaConfig>> {
        let q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim;
        let hidden_act = self.activation()?;
        let scoring = match self.moe_router_activation_func.as_str() {
            "sigmoid" => RouterScoring::Sigmoid,
            "softmax" => RouterScoring::Softmax,
            other => {
                inference_tensor::bail!("unsupported Kimi-K3 moe_router_activation_func `{other}`")
            }
        };
        Ok(FamilyConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            mtp_layers: 0,
            num_attention_heads: self.num_attention_heads,
            max_position_embeddings: self.model_max_length,
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: None,
            logit_scale: None,
            streams: None,
            mtp_names: None,
            hidden_act,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                n_routed_experts: self.num_experts,
                num_experts_per_tok: Some(self.num_experts_per_token),
                moe_intermediate_size: self.moe_intermediate_size,
                first_k_dense_replace: self.first_k_dense_replace,
                moe_layer_freq: Some(self.moe_layer_freq),
                shared_expert: (self.num_shared_experts > 0).then_some(SharedExpert::Sharded(
                    self.moe_intermediate_size * self.num_shared_experts,
                )),
                router: GroupedRouterConfig {
                    scoring,
                    method: RouterMethod::NoAuxTc,
                    n_group: self.num_expert_group,
                    topk_group: self.topk_group,
                    routed_scaling_factor: self.routed_scaling_factor,
                    renorm: RouterRenorm::TopkProb {
                        norm_topk_prob: self.moe_renormalize,
                    },
                },
                expert_proj_names: crate::moe::ExpertProjNames::MIXTRAL,
                latent_hidden_size: self.latent_hidden_size(),
                selection_bias: crate::moe::CORRECTION_BIAS,
                layer_acts: Vec::new(),
            }),
            window: None,
            windowed: None,
            attn: MlaConfig {
                q_lora_rank: self.q_lora_rank,
                kv_lora_rank: self.kv_lora_rank,
                qk_nope_head_dim: self.qk_nope_head_dim,
                qk_rope_head_dim: self.qk_rope_head_dim,
                v_head_dim: self.v_head_dim,
                attention_bias: false,
                softmax_scale: mla_softmax_scale(q_head_dim, None),
                rope_theta: self.rope_theta,
                rope_scaling: None,
                half_split_rope: false,
                qk_norm_eps: None,
                dsa: self.dsa_config(),
                dsa_full_layers: self.dsa_full_layers(),
                output_gate: Some(VALUE_GATE),
                sinks: None,
                rescaled_latents: false,
                rope_key_norm: false,
                attention_temperature: None,
                o_proj_name: crate::deepseek_family::O_PROJ,
                label: "Kimi-K3",
            },
        })
    }

    pub fn is_moe_layer(&self, layer: usize) -> bool {
        layer >= self.first_k_dense_replace && layer.is_multiple_of(self.moe_layer_freq)
    }
}

/// Loads either a pre-fused GGUF score vector (`{prefix}_score.weight`) or fuses the HF checkpoint's
/// `{prefix}_norm.weight * {prefix}_proj.weight` pair into a single `[hidden_size]` F32 vector.
fn load_res_score(vb: &ShardedVarBuilder, prefix: &str, hidden_size: usize) -> Result<Tensor> {
    let score_vb = vb.pp(format!("{prefix}_score"));
    if contains_tensor_or_weight_source(&score_vb, "weight") {
        return score_vb
            .get_unchecked("weight")?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .reshape((hidden_size,));
    }
    let norm = vb
        .pp(format!("{prefix}_norm"))
        .get_unchecked("weight")?
        .to_dtype(DType::F32)?
        .flatten_all()?;
    let proj = vb
        .pp(format!("{prefix}_proj"))
        .get_unchecked("weight")?
        .to_dtype(DType::F32)?
        .flatten_all()?;
    (norm * proj)?.reshape((hidden_size,))
}

/// Cross-layer residual attention: scores `[resi_stack..., cur]` via RMSNorm + `score_w`,
/// softmaxes across candidates, and returns the weighted sum of the unnormalized candidates.
fn res_mix(cur: &Tensor, resi_stack: &[Tensor], score_w: &Tensor, eps: f64) -> Result<Tensor> {
    if resi_stack.is_empty() {
        return Ok(cur.clone());
    }
    let dtype = cur.dtype();
    let device = cur.device();
    let mut cands = Vec::with_capacity(resi_stack.len() + 1);
    for ckpt in resi_stack {
        let t = if ckpt.device().same_device(device) {
            ckpt.clone()
        } else {
            ckpt.to_device(device)?
        };
        cands.push(t.to_dtype(DType::F32)?);
    }
    cands.push(cur.to_dtype(DType::F32)?);
    let refs: Vec<&Tensor> = cands.iter().collect();
    let stacked = Tensor::stack(&refs, 2)?;
    let normed = inference_nn::mhc::unweighted_rms_norm_f32(&stacked, eps)?;
    let w = if score_w.device().same_device(device) {
        score_w.clone()
    } else {
        score_w.to_device(device)?
    };
    let scores = normed.broadcast_mul(&w)?.sum(D::Minus1)?;
    let probs = inference_tensor::nn::ops::softmax_last_dim(&scores)?;
    let mixed = stacked
        .broadcast_mul(&probs.unsqueeze(D::Minus1)?)?
        .sum(2)?;
    if dtype == DType::F32 {
        Ok(mixed)
    } else {
        mixed.to_dtype(dtype)
    }
}

struct Layer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    attn_res_score: Option<Tensor>,
    ffn_res_score: Option<Tensor>,
    mixer: KdaMlaMixer,
    ffn: MoeOrMlp,
    ffn_name: &'static str,
}

pub struct Model {
    // what the checkpoint nests the text model under
    root: String,
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<Layer>,
    output_res_score: Option<Tensor>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    attn_res_block_size: usize,
    rms_norm_eps: f64,
    cache: EitherCache,
    mapper: Box<dyn crate::device_map::DeviceMapper + Send + Sync>,
    device: Device,
    dtype: DType,
    cfg: ModelConfigMetadata,
    paged_layers: Vec<bool>,
    aux_dsa_layers: Option<AuxiliaryPagedLayers>,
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
        if !cfg.mla_use_nope {
            inference_tensor::bail!("Kimi-K3's MLA carries no positions (`mla_use_nope`)");
        }
        let family = cfg.family()?;
        let vb_root = if contains_tensor_or_weight_source(
            &vb.pp("language_model").pp("model").pp("embed_tokens"),
            "weight",
        ) {
            vb.pp("language_model")
        } else {
            vb
        };
        let root = vb_root.prefix();
        let vb_m = vb_root.pp("model");
        let mapper = normal_loading_metadata.mapper;
        let loading_isq = normal_loading_metadata.loading_isq;
        let real_device = normal_loading_metadata.real_device.clone();
        let dtype = vb_root.dtype();
        let use_attn_res = cfg.attn_res_block_size > 0;

        let embed_tokens = embedding_with_legacy_tied_uqff(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(vb_m.pp("embed_tokens"), false),
            cfg.tie_word_embeddings
                .then(|| mapper.set_nm_device(vb_root.pp("lm_head"), false)),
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
                mapper.set_nm_device(vb_root.pp("lm_head"), loading_isq),
            )?
        };
        let norm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            mapper.set_nm_device(vb_m.pp("norm"), false),
        )?;
        let output_res_score = if use_attn_res {
            let vb_res = mapper.set_nm_device(vb_m.clone(), false);
            Some(load_res_score(&vb_res, "output_attn_res", cfg.hidden_size)?)
        } else {
            None
        };

        let kda = cfg.kda();
        let dsa_shared = Arc::new(DsaSharedState::default());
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
                cfg: &family,
                mapper: &*mapper,
                layer_idx,
                loading_isq,
                comm: &comm,
                dsa_shared: Some(&dsa_shared),
                dsa_aux_layer_idx: None,
            };
            let norm = |name: &str| {
                RmsNorm::new(
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                    mapper.set_device(layer_idx, vb.pp(name), false),
                )
            };
            let (attn_res_score, ffn_res_score) = if use_attn_res {
                let vb_res = mapper.set_device(layer_idx, vb.clone(), false);
                (
                    Some(load_res_score(
                        &vb_res,
                        "self_attention_res",
                        cfg.hidden_size,
                    )?),
                    Some(load_res_score(&vb_res, "mlp_res", cfg.hidden_size)?),
                )
            } else {
                (None, None)
            };
            let mixer = load_kda_mla_mixer(
                cfg.is_full_attention(layer_idx),
                None,
                attention_mechanism,
                &device,
                &ctx,
                &kda,
                vb.pp("self_attn"),
                loading_isq,
            )?;
            let (ffn, ffn_name) = load_kda_moe_or_mlp(
                cfg.is_moe_layer(layer_idx),
                &ctx,
                &family,
                &vb,
                MOE,
                MLP,
                family.hidden_act,
                real_device.clone(),
                loading_isq,
            )?;
            Ok(Layer {
                input_layernorm: norm("input_layernorm")?,
                post_attention_layernorm: norm("post_attention_layernorm")?,
                attn_res_score,
                ffn_res_score,
                mixer,
                ffn,
                ffn_name,
            })
        })?;

        let paged_layers = (0..cfg.num_hidden_layers)
            .map(|layer| cfg.is_full_attention(layer))
            .collect::<Vec<_>>();
        let cache = build_kda_hybrid_cache(
            &paged_layers,
            &*mapper,
            &real_device,
            cfg.model_max_length,
            &kda,
            STATE_DTYPE,
            dtype,
        )?;
        let world_size = mapper.get_comm_for(0)?.world_size();
        let metadata =
            MlaAttention::metadata(&family, &attention_mechanism, &real_device, world_size);
        let dsa_full_count = cfg.dsa_full_layer_count();
        let aux_dsa_layers = cfg
            .dsa_config()
            .filter(|_| dsa_full_count > 0)
            .map(|dsa| dsa.auxiliary_paged_layers(dsa_full_count));
        Ok(Self {
            root,
            embed_tokens,
            layers,
            output_res_score,
            norm,
            lm_head,
            attn_res_block_size: cfg.attn_res_block_size,
            rms_norm_eps: cfg.rms_norm_eps,
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(cache))),
            mapper,
            device: real_device,
            dtype,
            cfg: metadata,
            paged_layers,
            aux_dsa_layers,
            recurrent_state_bytes: cfg.recurrent_state_bytes(dtype),
            max_seq_len: cfg.model_max_length,
        })
    }

    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let embeds = self.get_input_embeddings(input_ids)?;
        self.forward_embeds(input_ids, embeds, ctx)
    }

    pub fn get_input_embeddings(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    pub fn forward_embeds(
        &self,
        input_ids: &Tensor,
        mut x: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let metadata = ctx.recurrent_metadata().cloned().ok_or_else(|| {
            inference_tensor::Error::msg("Kimi-K3 needs the hybrid cache's recurrent metadata")
        })?;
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

        let use_attn_res = self.attn_res_block_size > 0;
        let mut resi_stack: Vec<Tensor> = Vec::new();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            x = self.mapper.map(x, layer_idx)?;
            let mut prefix_sum = x;

            let attn_in = if let Some(score_w) = &layer.attn_res_score {
                res_mix(&prefix_sum, &resi_stack, score_w, self.rms_norm_eps)?
            } else {
                prefix_sum.clone()
            };

            let banked = use_attn_res && layer_idx.is_multiple_of(self.attn_res_block_size);
            if banked {
                resi_stack.push(prefix_sum.clone());
            }

            let xn = layer.input_layernorm.forward(&attn_in)?;
            let out = match &layer.mixer {
                KdaMlaMixer::Mla(attn) => {
                    let Some(HybridLayerCache::Attention(kv_cache)) = cache.get_mut(layer_idx)
                    else {
                        inference_tensor::bail!("Kimi-K3 layer {layer_idx} has no KV cache");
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
                    let indices = cache.state_indices_for_layer(layer_idx)?.ok_or_else(|| {
                        inference_tensor::Error::msg(format!(
                            "Kimi-K3 layer {layer_idx} has no recurrent state indices"
                        ))
                    })?;
                    let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(layer_idx) else {
                        inference_tensor::bail!("Kimi-K3 layer {layer_idx} is not recurrent");
                    };
                    let mut state =
                        GdnLayerCache::checkout(pool, &indices, metadata.state_indices_host())?;
                    let out = kda.forward(&xn, &mut state, metadata.batch_kind())?;
                    state.commit(pool, &indices, metadata.state_indices_host())?;
                    out
                }
            };

            prefix_sum = if banked { out } else { (prefix_sum + out)? };

            let ffn_in = if let Some(score_w) = &layer.ffn_res_score {
                res_mix(&prefix_sum, &resi_stack, score_w, self.rms_norm_eps)?
            } else {
                prefix_sum.clone()
            };
            let ffn_out = layer
                .ffn
                .forward(&layer.post_attention_layernorm.forward(&ffn_in)?)?;
            x = (prefix_sum + ffn_out)?;
        }

        let mut x = self.mapper.cast_nm_device(&x, false)?;
        if let Some(score_w) = &self.output_res_score {
            x = res_mix(&x, &resi_stack, score_w, self.rms_norm_eps)?;
        }
        let x = self.norm.forward(&x)?;
        let x = ctx.logits(&x)?;
        ctx.lm_head(&*self.lm_head, &x)
    }
}

impl IsqModel for Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp(&self.root).pp("model");
        uvb_m.pp("embed_tokens").add(&self.embed_tokens);
        uvb_m.pp("norm").add(&self.norm);
        if let Some(score) = &self.output_res_score {
            uvb_m
                .pp("output_attn_res_score")
                .add_tensor("weight", score.clone());
        }
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_m.pp("layers").pp(layer_idx);
            uvb_l.pp("input_layernorm").add(&layer.input_layernorm);
            uvb_l
                .pp("post_attention_layernorm")
                .add(&layer.post_attention_layernorm);
            if let Some(score) = &layer.attn_res_score {
                uvb_l
                    .pp("self_attention_res_score")
                    .add_tensor("weight", score.clone());
            }
            if let Some(score) = &layer.ffn_res_score {
                uvb_l
                    .pp("mlp_res_score")
                    .add_tensor("weight", score.clone());
            }
            let attn = uvb_l.pp("self_attn");
            layer.mixer.add_residual(&attn);
            layer.ffn.add_residual(&uvb_l.pp(layer.ffn_name));
        }
        uvb.to_safetensors()
    }
}

impl crate::speculative::SpeculativeTargetMixin for Model {}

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
