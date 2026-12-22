//! PLaMo 2 (`Plamo2ForCausalLM`): hybrid decoder interleaving selective-SSM Mamba
//! layers (causal depthwise conv1d + dt/A/D scan) and RoPE attention layers.

use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{DType, Device, IndexOp, Module, Result, Tensor, nn::Embedding};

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
serde_default_fn!(usize, default_max_pos, 4096);
serde_default_fn!(usize, default_d_state, 16);
serde_default_fn!(usize, default_d_conv, 4);
serde_default_fn!(bool, default_false, false);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Plamo2Config {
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
    #[serde(default = "default_d_state")]
    pub mamba_d_state: usize,
    #[serde(default = "default_d_conv")]
    pub mamba_d_conv: usize,
    #[serde(default)]
    pub mamba_num_heads: Option<usize>,
    #[serde(default)]
    pub attn_layer_idxs: Vec<usize>,
    #[serde(default)]
    pub mamba_enabled_mask: Vec<bool>,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Plamo2Config {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn mamba_heads(&self) -> usize {
        self.mamba_num_heads.unwrap_or(self.hidden_size)
    }

    pub fn is_mamba(&self, layer_idx: usize) -> bool {
        if let Some(&enabled) = self.mamba_enabled_mask.get(layer_idx) {
            enabled
        } else if !self.attn_layer_idxs.is_empty() {
            !self.attn_layer_idxs.contains(&layer_idx)
        } else {
            layer_idx.is_multiple_of(2)
        }
    }
}

struct MambaMixer {
    in_proj: Arc<dyn QuantMethod>,
    conv_weight: Tensor,
    conv_bias: Tensor,
    dt_proj: Arc<dyn QuantMethod>,
    a_log: Tensor,
    d_skip: Tensor,
    out_proj: Arc<dyn QuantMethod>,
    d_inner: usize,
    d_state: usize,
    d_conv: usize,
}

impl MambaMixer {
    fn load(cfg: &Plamo2Config, vb: ShardedVarBuilder) -> Result<Self> {
        let d_inner = cfg.mamba_heads();
        let d_state = cfg.mamba_d_state;
        let d_conv = cfg.mamba_d_conv;
        let qcfg = &cfg.quantization_config;
        Ok(Self {
            in_proj: linear_no_bias(cfg.hidden_size, d_inner * 2, qcfg, vb.pp("in_proj"))?,
            conv_weight: vb.get((d_inner, d_conv), "conv1d.weight")?,
            conv_bias: vb.get(d_inner, "conv1d.bias")?,
            dt_proj: linear_no_bias(d_inner, d_inner, qcfg, vb.pp("dt_proj"))?,
            a_log: vb.get((d_inner, d_state), "A_log")?,
            d_skip: vb.get(d_inner, "D")?,
            out_proj: linear_no_bias(d_inner, cfg.hidden_size, qcfg, vb.pp("out_proj"))?,
            d_inner,
            d_state,
            d_conv,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let orig = xs.dtype();
        let (bs, seq_len, _) = xs.dims3()?;
        let proj = self.in_proj.forward(xs)?;
        let x = proj.narrow(2, 0, self.d_inner)?.to_dtype(DType::F32)?;
        let gate = proj
            .narrow(2, self.d_inner, self.d_inner)?
            .to_dtype(DType::F32)?
            .silu()?;

        // Causal depthwise conv1d over the time axis.
        let cw = self.conv_weight.to_dtype(DType::F32)?;
        let cb = self.conv_bias.to_dtype(DType::F32)?;
        let mut conv_steps = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let mut acc = Tensor::zeros((bs, self.d_inner), DType::F32, xs.device())?;
            acc = acc.broadcast_add(&cb)?;
            for k in 0..self.d_conv {
                if let Some(src_t) = (t + 1).checked_sub(self.d_conv - k) {
                    let xk = x.i((.., src_t, ..))?;
                    let wk = cw.i((.., k))?;
                    acc = (acc + xk.broadcast_mul(&wk)?)?;
                }
            }
            conv_steps.push(acc.silu()?.unsqueeze(1)?);
        }
        let x_conv = Tensor::cat(&conv_steps, 1)?;

        // Selective scan with learned dt_proj, A_log, and skip D.
        let dt = self
            .dt_proj
            .forward(&x_conv.to_dtype(orig)?)?
            .to_dtype(DType::F32)?;
        let dt = (dt.exp()? + 1.0)?.log()?; // softplus
        let a_neg = self.a_log.to_dtype(DType::F32)?.exp()?.neg()?;
        let d_skip = self.d_skip.to_dtype(DType::F32)?;

        let mut h = Tensor::zeros((bs, self.d_inner, self.d_state), DType::F32, xs.device())?;
        let mut outs = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let xt = x_conv.i((.., t, ..))?; // (bs, d_inner)
            let dtt = dt.i((.., t, ..))?.unsqueeze(2)?; // (bs, d_inner, 1)
            let decay = dtt.broadcast_mul(&a_neg)?.exp()?; // (bs, d_inner, d_state)
            let drive = dtt.broadcast_mul(&xt.unsqueeze(2)?)?;
            h = (h * decay)?.broadcast_add(&drive)?;
            let yt = (h.sum(2)? + xt.broadcast_mul(&d_skip)?)?;
            let gt = gate.i((.., t, ..))?;
            outs.push((yt * gt)?.unsqueeze(1)?);
        }
        let y = Tensor::cat(&outs, 1)?.to_dtype(orig)?;
        self.out_proj.forward(&y)
    }
}

enum MixerKind {
    Mamba(MambaMixer),
    Attn {
        q_proj: Arc<dyn QuantMethod>,
        k_proj: Arc<dyn QuantMethod>,
        v_proj: Arc<dyn QuantMethod>,
        o_proj: Arc<dyn QuantMethod>,
        rotary_emb: Arc<RotaryEmbedding>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        sdpa_params: SdpaParams,
    },
}

struct Plamo2Layer {
    input_layernorm: RmsNorm,
    mixer: MixerKind,
    post_attention_layernorm: RmsNorm,
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl Plamo2Layer {
    fn load(
        cfg: &Plamo2Config,
        layer_idx: usize,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let qcfg = &cfg.quantization_config;
        let mixer = if cfg.is_mamba(layer_idx) {
            MixerKind::Mamba(MambaMixer::load(cfg, vb.pp("mamba"))?)
        } else {
            let attn_vb = vb.pp("self_attn");
            let q_dim = cfg.num_attention_heads * cfg.head_dim();
            let kv_dim = cfg.kv_heads() * cfg.head_dim();
            MixerKind::Attn {
                q_proj: linear_no_bias(cfg.hidden_size, q_dim, qcfg, attn_vb.pp("q_proj"))?,
                k_proj: linear_no_bias(cfg.hidden_size, kv_dim, qcfg, attn_vb.pp("k_proj"))?,
                v_proj: linear_no_bias(cfg.hidden_size, kv_dim, qcfg, attn_vb.pp("v_proj"))?,
                o_proj: linear_no_bias(q_dim, cfg.hidden_size, qcfg, attn_vb.pp("o_proj"))?,
                rotary_emb,
                num_heads: cfg.num_attention_heads,
                num_kv_heads: cfg.kv_heads(),
                head_dim: cfg.head_dim(),
                sdpa_params: SdpaParams {
                    n_kv_groups: cfg.num_attention_heads / cfg.kv_heads(),
                    softcap: None,
                    #[allow(clippy::cast_precision_loss)]
                    softmax_scale: 1.0 / (cfg.head_dim() as f32).sqrt(),
                    sliding_window: None,
                    sinks: None,
                    chunk: None,
                },
            }
        };
        let mlp_vb = vb.pp("mlp");
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            mixer,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            gate_proj: linear_no_bias(
                cfg.hidden_size,
                cfg.intermediate_size,
                qcfg,
                mlp_vb.pp("gate_proj"),
            )?,
            up_proj: linear_no_bias(
                cfg.hidden_size,
                cfg.intermediate_size,
                qcfg,
                mlp_vb.pp("up_proj"),
            )?,
            down_proj: linear_no_bias(
                cfg.intermediate_size,
                cfg.hidden_size,
                qcfg,
                mlp_vb.pp("down_proj"),
            )?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut crate::kv_cache::KvCache,
        ctx: &ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let h = self.input_layernorm.forward(xs)?;
        let mixed = match &self.mixer {
            MixerKind::Mamba(mamba) => mamba.forward(&h)?,
            MixerKind::Attn {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                rotary_emb,
                num_heads,
                num_kv_heads,
                head_dim,
                sdpa_params,
            } => {
                let (bs, seq_len, _) = h.dims3()?;
                let q = q_proj
                    .forward(&h)?
                    .reshape((bs, seq_len, *num_heads, *head_dim))?
                    .transpose(1, 2)?;
                let k = k_proj
                    .forward(&h)?
                    .reshape((bs, seq_len, *num_kv_heads, *head_dim))?
                    .transpose(1, 2)?;
                let v = v_proj
                    .forward(&h)?
                    .reshape((bs, seq_len, *num_kv_heads, *head_dim))?
                    .transpose(1, 2)?;
                let offset = ctx.seqlen_offsets()[0];
                #[allow(clippy::cast_possible_truncation)]
                let positions =
                    Tensor::arange(offset as u32, (offset + seq_len) as u32, h.device())?
                        .unsqueeze(0)?
                        .expand((bs, seq_len))?
                        .to_dtype(DType::U32)?;
                let (q, k) = rotary_emb.forward(&q, &k, &positions)?;
                let (k, v) = kv_cache.append(&k.contiguous()?, &v.contiguous()?)?;
                let attn = Sdpa.run_attention(
                    &q,
                    &k,
                    &v,
                    &AttentionMask::CausalFlash,
                    Some(ctx.flash_params()),
                    sdpa_params,
                )?;
                let attn = attn.transpose(1, 2)?.contiguous()?.reshape((
                    bs,
                    seq_len,
                    num_heads * head_dim,
                ))?;
                o_proj.forward(&attn)?
            }
        };
        let xs = (xs + mixed)?;
        let h = self.post_attention_layernorm.forward(&xs)?;
        let g = self.gate_proj.forward(&h)?.silu()?;
        let u = self.up_proj.forward(&h)?;
        let mlp = self.down_proj.forward(&(g * u)?)?;
        xs + mlp
    }
}

pub struct Plamo2Model {
    embed_tokens: Embedding,
    layers: Vec<Plamo2Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    kv_cache: EitherCache,
    device: Device,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
    max_seq_len: usize,
    model_config: ModelConfigMetadata,
}

impl Plamo2Model {
    pub fn new(
        cfg: &Plamo2Config,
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
            cfg.head_dim(),
            cfg.max_position_embeddings,
            &normal_loading_metadata.real_device,
            true,
            dtype,
        )?);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let layers_vb = model_vb.pp("layers");
        for i in 0..cfg.num_hidden_layers {
            layers.push(Plamo2Layer::load(
                cfg,
                i,
                layers_vb.pp(i),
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
            sliding_window: None,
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

impl IsqModel for Plamo2Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        vec![]
    }
}

impl NormalModel for Plamo2Model {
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

impl AnyMoeBaseModelMixin for Plamo2Model {}
impl SpeculativeTargetMixin for Plamo2Model {}
