#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::Arc;

use inference_quant::{
    ColumnParallelLayer, QuantMethod, QuantizedConfig, RowParallelLayer, ShardedVarBuilder,
};
use inference_tensor::{DType, Device, Module, Result, Tensor};

use crate::decoder::{LayerAttention, RopeKind, RopeParameters, RopeShape};
use crate::deepseek_family::{
    FamilyAttention, FamilyConfig, FamilyModel, LayerCtx, MoeSpec, SharedExpert,
};
use crate::kv_cache::KvCache;
use crate::model::ModelForwardContext;
use crate::{
    attention::{AttentionDispatch, AttentionMask, SdpaParams},
    layers::{Activation, RmsNorm, apply_rotary_q, yarn_inv_freq_and_attention_factor},
    moe::{GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring},
    paged_attention::{AttentionImplementation, ModelConfigMetadata, PagedAttention},
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
};

serde_default_fn!(f64, routed_scaling_factor, 1.0);
serde_default_fn!(usize, first_k_dense_replace, 0);
serde_default_fn!(Activation, hidden_act, Activation::Silu);
serde_default_fn!(bool, tie_word_embeddings, false);
serde_default_fn!(usize, n_group, 1);
serde_default_fn!(usize, topk_group, 1);
serde_default_fn!(bool, norm_topk_prob, true);
serde_default_fn!(bool, use_qk_norm, false);
serde_default_fn!(bool, attention_bias, false);

#[derive(inference_json::FromJson, Clone, Debug)]
pub struct Glm4MoeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub partial_rotary_factor: Option<f32>,
    #[serde(default = "use_qk_norm")]
    pub use_qk_norm: bool,
    #[serde(default = "attention_bias")]
    pub attention_bias: bool,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "first_k_dense_replace")]
    pub first_k_dense_replace: usize,
    #[serde(default = "routed_scaling_factor")]
    pub routed_scaling_factor: f64,
    #[serde(default = "n_group")]
    pub n_group: usize,
    #[serde(default = "topk_group")]
    pub topk_group: usize,
    #[serde(default = "norm_topk_prob")]
    pub norm_topk_prob: bool,
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub rope_scaling: Option<RopeParameters>,
    pub max_position_embeddings: usize,
    #[serde(default = "hidden_act")]
    pub hidden_act: Activation,
    #[serde(default = "tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    pub head_dim: Option<usize>,
    #[serde(alias = "quantization")]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Glm4MoeConfig {
    pub(crate) fn router_config(&self) -> GroupedRouterConfig {
        GroupedRouterConfig {
            scoring: RouterScoring::Sigmoid,
            method: RouterMethod::NoAuxTc,
            n_group: self.n_group,
            topk_group: self.topk_group,
            routed_scaling_factor: self.routed_scaling_factor,
            renorm: RouterRenorm::TopkProb {
                norm_topk_prob: self.norm_topk_prob,
            },
        }
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn effective_rope_theta(&self) -> f64 {
        self.rope_theta
            .or_else(|| {
                self.rope_parameters
                    .as_ref()
                    .and_then(|r| r.rope_theta.map(f64::from))
            })
            .or_else(|| {
                self.rope_scaling
                    .as_ref()
                    .and_then(|r| r.rope_theta.map(f64::from))
            })
            .unwrap_or(10_000.0)
    }

    pub fn effective_partial_rotary_factor(&self) -> f32 {
        self.partial_rotary_factor
            .or_else(|| {
                self.rope_parameters
                    .as_ref()
                    .and_then(|r| r.partial_rotary_factor)
            })
            .or_else(|| {
                self.rope_scaling
                    .as_ref()
                    .and_then(|r| r.partial_rotary_factor)
            })
            .unwrap_or(0.5)
    }

    fn rope(&self) -> Result<RopeKind> {
        let params = self.rope_parameters.as_ref().or(self.rope_scaling.as_ref());
        let params = RopeParameters {
            rope_theta: Some(self.effective_rope_theta() as f32),
            partial_rotary_factor: Some(self.effective_partial_rotary_factor()),
            ..params.cloned().unwrap_or_default()
        };
        let shape = RopeShape {
            theta: self.effective_rope_theta() as f32,
            head_dim: self.head_dim(),
            max_position_embeddings: self.max_position_embeddings,
        };
        RopeParameters::kind(Some(&params), shape)
    }

    pub fn mrope_section(&self) -> Option<Vec<usize>> {
        self.rope_parameters
            .as_ref()
            .and_then(|r| r.mrope_section.clone())
            .or_else(|| {
                self.rope_scaling
                    .as_ref()
                    .and_then(|r| r.mrope_section.clone())
            })
    }

    pub fn family(&self) -> Result<FamilyConfig<Glm4MoeAttnConfig>> {
        self.family_with_mrope(None)
    }

    pub fn family_with_mrope(
        &self,
        mrope_section: Option<Vec<usize>>,
    ) -> Result<FamilyConfig<Glm4MoeAttnConfig>> {
        let rope = match mrope_section {
            Some(sections) => RopeKind::MRope {
                theta: self.effective_rope_theta() as f32,
                sections,
                interleaved: false,
                rotary_dim: Some(
                    (self.effective_partial_rotary_factor() * self.head_dim() as f32) as usize,
                ),
                is_gpt_neox: None,
            },
            None => self.rope()?,
        };
        Ok(FamilyConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            mtp_layers: 0,
            num_attention_heads: self.num_attention_heads,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: None,
            logit_scale: None,
            streams: None,
            mtp_names: None,
            hidden_act: self.hidden_act,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                n_routed_experts: self.n_routed_experts,
                num_experts_per_tok: Some(self.num_experts_per_tok),
                moe_intermediate_size: self.moe_intermediate_size,
                first_k_dense_replace: self.first_k_dense_replace,
                moe_layer_freq: None,
                shared_expert: (self.n_shared_experts > 0).then_some(SharedExpert::Replicated(
                    self.moe_intermediate_size * self.n_shared_experts,
                )),
                router: self.router_config(),
                expert_proj_names: crate::moe::ExpertProjNames::DEFAULT,
                latent_hidden_size: None,
                selection_bias: crate::moe::CORRECTION_BIAS,
                layer_acts: Vec::new(),
            }),
            window: None,
            windowed: None,
            attn: Glm4MoeAttnConfig {
                num_key_value_heads: self.num_key_value_heads,
                head_dim: self.head_dim(),
                use_qk_norm: self.use_qk_norm,
                attention_bias: self.attention_bias,
                rope,
            },
        })
    }
}

#[derive(Clone, Debug)]
pub struct Glm4MoeAttnConfig {
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub use_qk_norm: bool,
    pub attention_bias: bool,
    pub rope: RopeKind,
}

pub enum Glm4MoeRope {
    Standard(RotaryEmbedding),
    MRope(crate::layers::Qwen2VLRotaryEmbedding),
}

pub struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
    is_gpt_neox: bool,
}

impl RotaryEmbedding {
    fn new(
        rope: &RopeKind,
        head_dim: usize,
        max_seq_len: usize,
        dev: &Device,
        dtype: DType,
        is_gpt_neox: bool,
    ) -> Result<Self> {
        let unscaled = |theta: f32, rotary_dim: usize| -> Result<(Tensor, f32)> {
            let inv_freq: Vec<_> = (0..rotary_dim)
                .step_by(2)
                .map(|i| 1f32 / theta.powf(i as f32 / rotary_dim as f32))
                .collect();
            let pairs = inv_freq.len();
            Ok((Tensor::from_vec(inv_freq, pairs, dev)?, 1.0))
        };
        let (inv_freq, scale) = match rope {
            RopeKind::Default { theta } => unscaled(*theta, head_dim)?,
            RopeKind::Partial {
                theta, rotary_dim, ..
            } => unscaled(*theta, *rotary_dim)?,
            RopeKind::Yarn(yarn) => yarn_inv_freq_and_attention_factor(yarn, dev)?,
            other => inference_tensor::bail!("GLM-4 MoE has no RoPE of the kind {other:?}"),
        };
        let inv_freq = inv_freq.unsqueeze(0)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: (freqs.sin()? * f64::from(scale))?.to_dtype(dtype)?,
            cos: (freqs.cos()? * f64::from(scale))?.to_dtype(dtype)?,
            is_gpt_neox,
        })
    }

    fn apply_rotary_emb_positions(&self, xs: &Tensor, positions: &Tensor) -> Result<Tensor> {
        apply_rotary_q(xs, &self.cos, &self.sin, positions, self.is_gpt_neox)
    }

    fn forward_qk_norm(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_norm: &RmsNorm,
        k_norm: &RmsNorm,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        crate::layers::qk_rms_norm_rope(
            q,
            k,
            q_norm.weight(),
            k_norm.weight(),
            q_norm.eps(),
            k_norm.eps(),
            &self.cos,
            &self.sin,
            self.is_gpt_neox,
            positions,
        )
    }
}

/// GQA attention with partial rotary and optional QK norm.
pub struct Glm4MoeAttention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_emb: Arc<Glm4MoeRope>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
}

impl Glm4MoeAttention {
    pub fn mrope_cos_sin(
        &self,
        position_ids: &Tensor,
        dtype: DType,
    ) -> Option<Result<(Tensor, Tensor)>> {
        match self.rotary_emb.as_ref() {
            Glm4MoeRope::MRope(rope) => Some(rope.compute_cos_sin(position_ids, dtype)),
            Glm4MoeRope::Standard(_) => None,
        }
    }
}

impl LayerAttention for Glm4MoeAttention {
    const CUDA_DECODE_GRAPHS: bool = true;

    fn needs_cache(&self) -> bool {
        true
    }

    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: &AttentionMask,
        kv_cache: Option<&mut KvCache>,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
        _flash: Option<&crate::attention::FlashParams>,
    ) -> Result<Tensor> {
        let Some(kv_cache) = kv_cache else {
            inference_tensor::bail!("Glm4MoeAttention needs a KV cache")
        };
        let (b_sz, q_len, _) = xs.dims3()?;

        let (mut q, mut k, mut v) =
            crate::ops::qkv_projections(xs, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;
        (q, k, v) = if q_len != 1 {
            let q = q
                .reshape((b_sz, q_len, self.num_heads, self.head_dim))?
                .transpose(1, 2)?;
            let k = k
                .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
                .transpose(1, 2)?;
            let v = v
                .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
                .transpose(1, 2)?;
            (q, k, v)
        } else {
            let q = q.reshape((b_sz, self.num_heads, q_len, self.head_dim))?;
            let k = k.reshape((b_sz, self.num_kv_heads, q_len, self.head_dim))?;
            let v = v.reshape((b_sz, self.num_kv_heads, q_len, self.head_dim))?;
            (q, k, v)
        };

        match self.rotary_emb.as_ref() {
            Glm4MoeRope::MRope(mrope) => {
                if let (Some(q_norm), Some(k_norm)) = (&self.q_norm, &self.k_norm) {
                    q = q_norm.forward(&q)?;
                    k = k_norm.forward(&k)?;
                }
                let tables = ctx.rope_tables(q.device())?;
                mrope.forward(tables, &mut q, &mut k)?;
            }
            Glm4MoeRope::Standard(rope) => {
                let positions = ctx
                    .text_positions(q.device(), q.dim(2)?)?
                    .ok_or_else(|| inference_tensor::Error::msg("missing RoPE positions"))?;
                if let (Some(q_norm), Some(k_norm)) = (&self.q_norm, &self.k_norm) {
                    (q, k) = rope.forward_qk_norm(&q, &k, q_norm, k_norm, positions)?;
                } else {
                    q = rope.apply_rotary_emb_positions(&q, positions)?;
                    k = rope.apply_rotary_emb_positions(&k, positions)?;
                }
            }
        }

        let metadata = ctx.paged_layer(layer_idx);
        let flash_params = ctx.flash_params();
        let mut attn_output = AttentionDispatch {
            paged_attn: self.paged_attn.as_ref(),
            paged_layer: metadata,
            kv_cache,
            sdpa_params: &self.sdpa_params,
            flash_params,
        }
        .run(&q, &k, &v, attention_mask)?;

        attn_output = if !matches!(attention_mask, AttentionMask::None) {
            attn_output.transpose(1, 2)?.reshape((b_sz, q_len, ()))?
        } else {
            attn_output.reshape((b_sz, q_len, ()))?
        };
        let res = self.o_proj.forward(&attn_output)?;
        Ok(res)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        if let Some(ref q_norm) = self.q_norm {
            uvb.pp("q_norm").add(q_norm);
        }
        if let Some(ref k_norm) = self.k_norm {
            uvb.pp("k_norm").add(k_norm);
        }
    }

    fn add_projections(&self, uvb: &UnVarBuilder) {
        uvb.pp("q_proj").add(&self.q_proj);
        uvb.pp("k_proj").add(&self.k_proj);
        uvb.pp("v_proj").add(&self.v_proj);
        uvb.pp("o_proj").add(&self.o_proj);
    }
}

impl FamilyAttention for Glm4MoeAttention {
    type Config = Glm4MoeAttnConfig;
    type Rope = Glm4MoeRope;

    fn rope(
        cfg: &FamilyConfig<Glm4MoeAttnConfig>,
        dtype: DType,
        device: &Device,
        is_gptx: bool,
    ) -> Result<Glm4MoeRope> {
        if let RopeKind::MRope {
            theta,
            sections,
            rotary_dim,
            ..
        } = &cfg.attn.rope
        {
            return Ok(Glm4MoeRope::MRope(
                crate::layers::Qwen2VLRotaryEmbedding::new_with_layout(
                    *theta,
                    rotary_dim.unwrap_or(cfg.attn.head_dim),
                    device,
                    sections.clone(),
                    is_gptx,
                )?,
            ));
        }
        Ok(Glm4MoeRope::Standard(RotaryEmbedding::new(
            &cfg.attn.rope,
            cfg.attn.head_dim,
            cfg.max_position_embeddings,
            device,
            dtype,
            is_gptx,
        )?))
    }

    fn paged_head_dim(cfg: &FamilyConfig<Glm4MoeAttnConfig>) -> usize {
        cfg.attn.head_dim
    }

    fn new(
        ctx: &LayerCtx<'_, Glm4MoeAttnConfig>,
        rotary_emb: Arc<Glm4MoeRope>,
        vb: ShardedVarBuilder,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self> {
        let LayerCtx {
            cfg,
            mapper,
            layer_idx,
            loading_isq,
            comm,
            ..
        } = *ctx;
        let attn = &cfg.attn;
        let hidden_sz = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = attn.num_key_value_heads;
        let head_dim = attn.head_dim;

        let q_proj = ColumnParallelLayer::new(
            hidden_sz,
            num_heads * head_dim,
            &cfg.quantization_config,
            attn.attention_bias,
            comm,
            mapper.set_device(layer_idx, vb.pp("q_proj"), loading_isq),
        )?;
        let kv_shard = inference_quant::compute_kv_shard(attn.num_key_value_heads, head_dim, comm)?;
        let k_proj = ColumnParallelLayer::new_with_shard(
            hidden_sz,
            num_kv_heads * head_dim,
            &cfg.quantization_config,
            attn.attention_bias,
            comm,
            kv_shard,
            mapper.set_device(layer_idx, vb.pp("k_proj"), loading_isq),
        )?;
        let v_proj = ColumnParallelLayer::new_with_shard(
            hidden_sz,
            num_kv_heads * head_dim,
            &cfg.quantization_config,
            attn.attention_bias,
            comm,
            kv_shard,
            mapper.set_device(layer_idx, vb.pp("v_proj"), loading_isq),
        )?;
        let o_proj = RowParallelLayer::new(
            num_heads * head_dim,
            hidden_sz,
            &cfg.quantization_config,
            false,
            comm,
            mapper.set_device(layer_idx, vb.pp("o_proj"), loading_isq),
        )?;

        let (q_norm, k_norm) = if attn.use_qk_norm {
            let q_norm = RmsNorm::new(
                head_dim,
                cfg.rms_norm_eps,
                mapper.set_device(layer_idx, vb.pp("q_norm"), false),
            )?;
            let k_norm = RmsNorm::new(
                head_dim,
                cfg.rms_norm_eps,
                mapper.set_device(layer_idx, vb.pp("k_norm"), false),
            )?;
            (Some(q_norm), Some(k_norm))
        } else {
            (None, None)
        };

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads: num_heads / comm.world_size(),
            num_kv_heads: (num_kv_heads / comm.world_size()).max(1),
            head_dim,
            rotary_emb,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: inference_quant::compute_n_kv_groups(
                    attn.num_key_value_heads,
                    cfg.num_attention_heads,
                    comm,
                )?,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
        })
    }

    fn model_metadata(
        cfg: &FamilyConfig<Glm4MoeAttnConfig>,
        _attention_mechanism: &AttentionImplementation,
        _real_device: &Device,
        world_size: usize,
    ) -> ModelConfigMetadata {
        ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.num_hidden_layers,
            hidden_size: cfg.hidden_size,
            num_kv_heads: (cfg.attn.num_key_value_heads / world_size).max(1),
            num_attn_heads: (cfg.num_attention_heads / world_size).max(1),
            sliding_window: None,
            k_head_dim: cfg.attn.head_dim,
            v_head_dim: cfg.attn.head_dim,
            kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
        }
    }
}

pub type Glm4Moe = FamilyModel<Glm4MoeAttention>;

#[cfg(test)]
#[path = "deepseek_family_tests/glm4_moe.rs"]
mod family_tests;
