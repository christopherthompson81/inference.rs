//! Jais 1 (`JAISLMHeadModel`): GPT-2 layout (LayerNorm with bias, fused `c_attn`
//! and `c_proj` with bias), biased SwiGLU (`c_fc`/`c_fc2`/`c_proj`), ALiBi positional
//! slopes in attention, and muP embedding/output scaling.

use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder, linear};
use inference_tensor::{
    D, DType, Device, Module, Result, Tensor,
    nn::{Embedding, LayerNorm, ops},
};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    device_map::DeviceMapper,
    kv_cache::{EitherCache, NormalCache},
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, KvCacheLayout, ModelConfigMetadata},
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
};

serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
serde_default_fn!(f64, default_one_f64, 1.0);
serde_default_fn!(usize, default_max_pos, 2048);
serde_default_fn!(bool, default_false, false);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct JaisConfig {
    pub vocab_size: usize,
    #[serde(alias = "n_embd")]
    pub hidden_size: usize,
    #[serde(alias = "n_inner")]
    pub intermediate_size: Option<usize>,
    #[serde(alias = "n_layer")]
    pub num_hidden_layers: usize,
    #[serde(alias = "n_head")]
    pub num_attention_heads: usize,
    #[serde(default = "default_max_pos", alias = "n_positions")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_layer_norm_eps", alias = "layer_norm_epsilon")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_one_f64", alias = "embeddings_scale")]
    pub mup_embeddings_scale: f64,
    #[serde(default = "default_one_f64")]
    pub mup_output_alpha: f64,
    #[serde(default = "default_one_f64", alias = "width_scale")]
    pub mup_width_scale: f64,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl JaisConfig {
    pub fn inter(&self) -> usize {
        self.intermediate_size.unwrap_or(self.hidden_size * 4)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn output_scale(&self) -> f64 {
        self.mup_output_alpha * self.mup_width_scale
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn alibi_slopes(num_heads: usize) -> Vec<f32> {
    let ratio = 2.0_f64.powf(-8.0 / num_heads as f64);
    (1..=num_heads)
        .map(|h| ratio.powi(h as i32) as f32)
        .collect()
}

struct JaisLayer {
    ln_1: LayerNorm,
    c_attn: Arc<dyn QuantMethod>,
    c_proj_attn: Arc<dyn QuantMethod>,
    ln_2: LayerNorm,
    c_fc: Arc<dyn QuantMethod>,
    c_fc2: Arc<dyn QuantMethod>,
    c_proj_mlp: Arc<dyn QuantMethod>,
    num_heads: usize,
    head_dim: usize,
    slopes: Tensor,
}

impl JaisLayer {
    fn load(cfg: &JaisConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let qcfg = &cfg.quantization_config;
        let attn_vb = vb.pp("attn");
        let mlp_vb = vb.pp("mlp");
        let slopes = Tensor::from_vec(
            alibi_slopes(cfg.num_attention_heads),
            (1, cfg.num_attention_heads, 1, 1),
            vb.device(),
        )?;
        Ok(Self {
            ln_1: LayerNorm::new(
                vb.pp("ln_1").get(cfg.hidden_size, "weight")?,
                vb.pp("ln_1").get(cfg.hidden_size, "bias")?,
                cfg.layer_norm_eps,
            ),
            c_attn: linear(
                cfg.hidden_size,
                cfg.hidden_size * 3,
                qcfg,
                attn_vb.pp("c_attn"),
            )?,
            c_proj_attn: linear(cfg.hidden_size, cfg.hidden_size, qcfg, attn_vb.pp("c_proj"))?,
            ln_2: LayerNorm::new(
                vb.pp("ln_2").get(cfg.hidden_size, "weight")?,
                vb.pp("ln_2").get(cfg.hidden_size, "bias")?,
                cfg.layer_norm_eps,
            ),
            c_fc: linear(cfg.hidden_size, cfg.inter(), qcfg, mlp_vb.pp("c_fc"))?,
            c_fc2: linear(cfg.hidden_size, cfg.inter(), qcfg, mlp_vb.pp("c_fc2"))?,
            c_proj_mlp: linear(cfg.inter(), cfg.hidden_size, qcfg, mlp_vb.pp("c_proj"))?,
            num_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim(),
            slopes,
        })
    }

    fn forward(&self, xs: &Tensor, kv_cache: &mut crate::kv_cache::KvCache) -> Result<Tensor> {
        let orig = xs.dtype();
        let (bs, seq_len, hidden) = xs.dims3()?;
        let h = self.ln_1.forward(xs)?;
        let qkv = self.c_attn.forward(&h)?;
        let q = qkv
            .narrow(2, 0, hidden)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = qkv
            .narrow(2, hidden, hidden)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = qkv
            .narrow(2, hidden * 2, hidden)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let (k, v) = kv_cache.append(&k, &v)?;
        let kv_len = k.dim(2)?;
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut scores = (q
            .to_dtype(DType::F32)?
            .matmul(&k.to_dtype(DType::F32)?.transpose(2, 3)?)?
            * scale)?;

        // ALiBi relative position bias: slopes[h] * (k_pos - q_pos), with causal mask.
        let past = kv_len - seq_len;
        let mut bias = vec![0.0_f32; seq_len * kv_len];
        for i in 0..seq_len {
            let q_pos = past + i;
            for j in 0..kv_len {
                bias[i * kv_len + j] = if j > q_pos {
                    f32::NEG_INFINITY
                } else {
                    #[allow(clippy::cast_precision_loss, clippy::cast_possible_wrap)]
                    let d = (j as isize - q_pos as isize) as f32;
                    d
                };
            }
        }
        let rel = Tensor::from_vec(bias, (1, 1, seq_len, kv_len), xs.device())?;
        let alibi = self.slopes.broadcast_mul(&rel)?;
        scores = scores.broadcast_add(&alibi)?;

        let probs = ops::softmax(&scores, D::Minus1)?;
        let attn = probs
            .matmul(&v.to_dtype(DType::F32)?)?
            .to_dtype(orig)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bs, seq_len, hidden))?;
        let xs = (xs + self.c_proj_attn.forward(&attn)?)?;

        let h = self.ln_2.forward(&xs)?;
        let g = self.c_fc.forward(&h)?.silu()?;
        let u = self.c_fc2.forward(&h)?;
        let mlp = self.c_proj_mlp.forward(&(g * u)?)?;
        xs + mlp
    }
}

pub struct JaisModel {
    wte: Embedding,
    layers: Vec<JaisLayer>,
    ln_f: LayerNorm,
    lm_head: Arc<dyn QuantMethod>,
    embed_scale: f64,
    output_scale: f64,
    kv_cache: EitherCache,
    device: Device,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
    max_seq_len: usize,
    model_config: ModelConfigMetadata,
}

impl JaisModel {
    pub fn new(
        cfg: &JaisConfig,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let model_vb = vb.pp("transformer");
        let wte_w = model_vb
            .pp("wte")
            .get((cfg.vocab_size, cfg.hidden_size), "weight")?;
        let wte = Embedding::new(wte_w.clone(), cfg.hidden_size);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let h_vb = model_vb.pp("h");
        for i in 0..cfg.num_hidden_layers {
            layers.push(JaisLayer::load(cfg, h_vb.pp(i))?);
        }
        let ln_f = LayerNorm::new(
            model_vb.pp("ln_f").get(cfg.hidden_size, "weight")?,
            model_vb.pp("ln_f").get(cfg.hidden_size, "bias")?,
            cfg.layer_norm_eps,
        );
        let lm_head: Arc<dyn QuantMethod> = if cfg.tie_word_embeddings {
            Arc::new(inference_quant::UnquantLinear::new(
                inference_quant::QuantMethodConfig::Unquantized(inference_tensor::nn::Linear::new(
                    wte_w, None,
                )),
            )?)
        } else {
            inference_quant::linear_no_bias(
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
            num_kv_heads: cfg.num_attention_heads,
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: None,
            k_head_dim: cfg.head_dim(),
            v_head_dim: cfg.head_dim(),
            kv_cache_layout: KvCacheLayout::Standard,
        };
        Ok(Self {
            wte,
            layers,
            ln_f,
            lm_head,
            embed_scale: cfg.mup_embeddings_scale,
            output_scale: cfg.output_scale(),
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

impl IsqModel for JaisModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        vec![]
    }
}

impl NormalModel for JaisModel {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let mut xs = (self.wte.forward(input_ids)? * self.embed_scale)?;
        let cache = &mut self.kv_cache.normal().0;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &mut cache[i])?;
        }
        let xs = self.ln_f.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        self.lm_head.forward(&xs)? * self.output_scale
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

impl AnyMoeBaseModelMixin for JaisModel {}
impl SpeculativeTargetMixin for JaisModel {}
