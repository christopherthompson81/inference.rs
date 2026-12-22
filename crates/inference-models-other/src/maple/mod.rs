//! Maple (`MapleForCausalLM`, deepgrove): 20B-A1B ternary-weight MoE with 3:1
//! sliding-window RoPE (partial factor 0.5) to full NoPE attention, RMS Q/K norm
//! after projection, and SwiGLU clamped at 7.0 inside normalized top-k experts.

use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{
    D, DType, Device, Module, Result, Tensor,
    nn::{Embedding, ops},
};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    device_map::DeviceMapper,
    kv_cache::{EitherCache, NormalCache},
    layers::{RmsNorm, RotaryEmbedding},
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, KvCacheLayout, ModelConfigMetadata},
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(f32, default_partial_rotary, 0.5);
serde_default_fn!(f32, default_swiglu_clamp, 7.0);
serde_default_fn!(usize, default_max_pos, 32_768);
serde_default_fn!(bool, default_false, false);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MapleConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default = "default_swiglu_clamp")]
    pub swiglu_limit: f32,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl MapleConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn moe_inter(&self) -> usize {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }

    /// 3:1 sliding-window RoPE to full NoPE attention (`layer_idx % 4 == 3` is full NoPE).
    pub fn is_full_nope(&self, layer_idx: usize) -> bool {
        (layer_idx + 1).is_multiple_of(4)
    }

    pub fn rope_dim(&self) -> usize {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let raw = (self.head_dim() as f32 * self.partial_rotary_factor).round() as usize;
        let even = (raw / 2) * 2;
        even.clamp(2, self.head_dim())
    }
}

struct ClampedSwiGlu {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
    limit: f32,
}

impl ClampedSwiGlu {
    fn load(
        hidden: usize,
        inter: usize,
        limit: f32,
        qcfg: &Option<QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            gate: linear_no_bias(hidden, inter, qcfg, vb.pp("gate_proj"))?,
            up: linear_no_bias(hidden, inter, qcfg, vb.pp("up_proj"))?,
            down: linear_no_bias(inter, hidden, qcfg, vb.pp("down_proj"))?,
            limit,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let g = self
            .gate
            .forward(xs)?
            .clamp(-self.limit, self.limit)?
            .silu()?;
        let u = self.up.forward(xs)?.clamp(-self.limit, self.limit)?;
        self.down.forward(&(g * u)?)
    }
}

struct MapleLayer {
    input_layernorm: RmsNorm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    o_proj: Arc<dyn QuantMethod>,
    post_attention_layernorm: RmsNorm,
    router: Arc<dyn QuantMethod>,
    experts: Vec<ClampedSwiGlu>,
    top_k: usize,
    rotary_emb: Arc<RotaryEmbedding>,
    is_full_nope: bool,
    rope_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl MapleLayer {
    fn load(
        cfg: &MapleConfig,
        layer_idx: usize,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let q_dim = cfg.num_attention_heads * cfg.head_dim();
        let kv_dim = cfg.kv_heads() * cfg.head_dim();
        let qcfg = &cfg.quantization_config;
        let attn = vb.pp("self_attn");
        let mlp = vb.pp("mlp");
        let inter = cfg.moe_inter();
        let experts_vb = mlp.pp("experts");
        let mut experts = Vec::with_capacity(cfg.num_experts);
        if let (Ok(g_all), Ok(u_all), Ok(d_all)) = (
            experts_vb
                .pp("gate_proj")
                .get((cfg.num_experts, inter, cfg.hidden_size), "weight"),
            experts_vb
                .pp("up_proj")
                .get((cfg.num_experts, inter, cfg.hidden_size), "weight"),
            experts_vb
                .pp("down_proj")
                .get((cfg.num_experts, cfg.hidden_size, inter), "weight"),
        ) {
            for e in 0..cfg.num_experts {
                let g_w = g_all.narrow(0, e, 1)?.squeeze(0)?.contiguous()?;
                let u_w = u_all.narrow(0, e, 1)?.squeeze(0)?.contiguous()?;
                let d_w = d_all.narrow(0, e, 1)?.squeeze(0)?.contiguous()?;
                experts.push(ClampedSwiGlu {
                    gate: Arc::new(inference_quant::UnquantLinear::new(
                        inference_quant::QuantMethodConfig::Unquantized(
                            inference_tensor::nn::Linear::new(g_w, None),
                        ),
                    )?),
                    up: Arc::new(inference_quant::UnquantLinear::new(
                        inference_quant::QuantMethodConfig::Unquantized(
                            inference_tensor::nn::Linear::new(u_w, None),
                        ),
                    )?),
                    down: Arc::new(inference_quant::UnquantLinear::new(
                        inference_quant::QuantMethodConfig::Unquantized(
                            inference_tensor::nn::Linear::new(d_w, None),
                        ),
                    )?),
                    limit: cfg.swiglu_limit,
                });
            }
        } else {
            for e in 0..cfg.num_experts {
                experts.push(ClampedSwiGlu::load(
                    cfg.hidden_size,
                    inter,
                    cfg.swiglu_limit,
                    qcfg,
                    experts_vb.pp(e),
                )?);
            }
        }
        let is_full_nope = cfg.is_full_nope(layer_idx);
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            q_proj: linear_no_bias(cfg.hidden_size, q_dim, qcfg, attn.pp("q_proj"))?,
            k_proj: linear_no_bias(cfg.hidden_size, kv_dim, qcfg, attn.pp("k_proj"))?,
            v_proj: linear_no_bias(cfg.hidden_size, kv_dim, qcfg, attn.pp("v_proj"))?,
            q_norm: RmsNorm::new(cfg.head_dim(), cfg.rms_norm_eps, attn.pp("q_norm"))?,
            k_norm: RmsNorm::new(cfg.head_dim(), cfg.rms_norm_eps, attn.pp("k_norm"))?,
            o_proj: linear_no_bias(q_dim, cfg.hidden_size, qcfg, attn.pp("o_proj"))?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            router: linear_no_bias(cfg.hidden_size, cfg.num_experts, qcfg, mlp.pp("gate"))?,
            experts,
            top_k: cfg.num_experts_per_tok,
            rotary_emb,
            is_full_nope,
            rope_dim: cfg.rope_dim(),
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.kv_heads(),
            head_dim: cfg.head_dim(),
            sdpa_params: SdpaParams {
                n_kv_groups: cfg.num_attention_heads / cfg.kv_heads(),
                softcap: None,
                #[allow(clippy::cast_precision_loss)]
                softmax_scale: 1.0 / (cfg.head_dim() as f32).sqrt(),
                sliding_window: if is_full_nope {
                    None
                } else {
                    cfg.sliding_window
                },
                sinks: None,
                chunk: None,
            },
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut crate::kv_cache::KvCache,
        ctx: &ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let (bs, seq_len, hidden) = xs.dims3()?;
        let h = self.input_layernorm.forward(xs)?;
        let q = self
            .q_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?;
        let k =
            self.k_proj
                .forward(&h)?
                .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let mut q = self.q_norm.forward(&q)?.transpose(1, 2)?;
        let mut k = self.k_norm.forward(&k)?.transpose(1, 2)?;

        if !self.is_full_nope {
            let offset = ctx.seqlen_offsets()[0];
            #[allow(clippy::cast_possible_truncation)]
            let positions = Tensor::arange(offset as u32, (offset + seq_len) as u32, xs.device())?
                .unsqueeze(0)?
                .expand((bs, seq_len))?
                .to_dtype(DType::U32)?;
            if self.rope_dim < self.head_dim {
                let q_rot = q.narrow(3, 0, self.rope_dim)?;
                let q_pass = q.narrow(3, self.rope_dim, self.head_dim - self.rope_dim)?;
                let k_rot = k.narrow(3, 0, self.rope_dim)?;
                let k_pass = k.narrow(3, self.rope_dim, self.head_dim - self.rope_dim)?;
                let (qr, kr) = self.rotary_emb.forward(&q_rot, &k_rot, &positions)?;
                q = Tensor::cat(&[qr, q_pass], 3)?;
                k = Tensor::cat(&[kr, k_pass], 3)?;
            } else {
                let (qr, kr) = self.rotary_emb.forward(&q, &k, &positions)?;
                q = qr;
                k = kr;
            }
        }

        let (k, v) = kv_cache.append(&k.contiguous()?, &v.contiguous()?)?;
        let attn = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::CausalFlash,
            Some(ctx.flash_params()),
            &self.sdpa_params,
        )?;
        let attn = attn.transpose(1, 2)?.contiguous()?.reshape((
            bs,
            seq_len,
            self.num_heads * self.head_dim,
        ))?;
        let xs = (xs + self.o_proj.forward(&attn)?)?;

        let h = self.post_attention_layernorm.forward(&xs)?;
        let flat = h.reshape((bs * seq_len, hidden))?;
        let probs = ops::softmax(
            &self.router.forward(&flat)?.to_dtype(DType::F32)?,
            D::Minus1,
        )?
        .to_vec2::<f32>()?;
        let k_top = self.top_k.min(self.experts.len());
        let mut rows = Vec::with_capacity(bs * seq_len);
        for (ti, row) in probs.iter().enumerate() {
            let mut ranked: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let denom: f32 = ranked
                .iter()
                .take(k_top)
                .map(|(_, w)| *w)
                .sum::<f32>()
                .max(1e-8);
            let tok = flat.narrow(0, ti, 1)?;
            let mut acc = Tensor::zeros((1, hidden), xs.dtype(), xs.device())?;
            for &(ei, w) in ranked.iter().take(k_top) {
                acc = (acc + (self.experts[ei].forward(&tok)? * f64::from(w / denom))?)?;
            }
            rows.push(acc);
        }
        xs + Tensor::cat(&rows, 0)?.reshape((bs, seq_len, hidden))?
    }
}

pub struct MapleModel {
    embed_tokens: Embedding,
    layers: Vec<MapleLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    kv_cache: EitherCache,
    device: Device,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
    max_seq_len: usize,
    model_config: ModelConfigMetadata,
}

impl MapleModel {
    pub fn new(
        cfg: &MapleConfig,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let model_vb = vb.pp("model");
        let emb_w = model_vb
            .pp("embed_tokens")
            .get((cfg.vocab_size, cfg.hidden_size), "weight")?;
        let dtype = emb_w.dtype();
        let embed_tokens = Embedding::new(emb_w.clone(), cfg.hidden_size);
        let rotary_emb = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta,
            cfg.rope_dim(),
            cfg.max_position_embeddings,
            &normal_loading_metadata.real_device,
            true,
            dtype,
        )?);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(MapleLayer::load(
                cfg,
                i,
                model_vb.pp("layers").pp(i),
                Arc::clone(&rotary_emb),
            )?);
        }
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, model_vb.pp("norm"))?;
        let lm_head: Arc<dyn QuantMethod> = if cfg.tie_word_embeddings {
            Arc::new(inference_quant::UnquantLinear::new(
                inference_quant::QuantMethodConfig::Unquantized(inference_tensor::nn::Linear::new(
                    emb_w, None,
                )),
            )?)
        } else {
            linear_no_bias(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                vb.pp("lm_head"),
            )?
        };
        let model_config = ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.num_hidden_layers,
            hidden_size: cfg.hidden_size,
            num_kv_heads: cfg.kv_heads(),
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: cfg.sliding_window,
            k_head_dim: cfg.head_dim(),
            v_head_dim: cfg.head_dim(),
            kv_cache_layout: KvCacheLayout::Standard,
        };
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            kv_cache: EitherCache::Normal(NormalCache::new(
                cfg.num_hidden_layers,
                cfg.max_position_embeddings,
            )),
            device: normal_loading_metadata.real_device,
            _mapper: normal_loading_metadata.mapper,
            max_seq_len: cfg.max_position_embeddings,
            model_config,
        })
    }
}

impl IsqModel for MapleModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        vec![]
    }
}

impl NormalModel for MapleModel {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let mut xs = self.embed_tokens.forward(input_ids)?;
        let cache = &mut self.kv_cache.normal().0;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &mut cache[i], ctx)?;
        }
        let xs = self.norm.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        self.lm_head.forward(&xs)
    }

    fn cache(&self) -> &EitherCache {
        &self.kv_cache
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.model_config
    }
}

impl AnyMoeBaseModelMixin for MapleModel {}
impl SpeculativeTargetMixin for MapleModel {}
