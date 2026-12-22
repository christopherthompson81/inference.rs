//! LLaDA (8B) masked-diffusion text model (`LLaDAModelLM`).
//!
//! Uses an OLMo-style checkpoint layout (`model.transformer.wte`, `blocks.{i}`,
//! `ln_f`, `ff_out`) with RMSNorm, SwiGLU, RoPE (theta 5e5), bidirectional
//! uncached attention, and no logit shift (`shift_logits = false`).

use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use inference_quant::{
    QuantMethod, QuantMethodConfig, QuantizedConfig, ShardedVarBuilder, UnquantLinear, linear,
    linear_no_bias,
};
use inference_tensor::{
    DType, Device, Module, Result, Tensor,
    nn::{Embedding, Linear},
};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    kv_cache::{EitherCache, NormalCache},
    layers::{Activation, RmsNorm, RotaryEmbedding},
    masked_diffusion::{MaskedDiffusionParams, MaskedDiffusionSpec, denoise_sequence},
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, ModelConfigMetadata},
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
};

pub const LLADA_MASK_TOKEN_ID: u32 = 126_336;

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f32, default_rope_theta, 500_000.0);
serde_default_fn!(u32, default_mask_token_id, LLADA_MASK_TOKEN_ID);
serde_default_fn!(usize, default_max_seq_len, 4096);
serde_default_fn!(bool, default_false, false);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct LladaConfig {
    pub d_model: usize,
    pub n_heads: usize,
    #[serde(default)]
    pub n_kv_heads: Option<usize>,
    pub n_layers: usize,
    #[serde(default)]
    pub mlp_hidden_size: Option<usize>,
    #[serde(default)]
    pub mlp_ratio: Option<usize>,
    pub vocab_size: usize,
    #[serde(default)]
    pub embedding_size: Option<usize>,
    #[serde(default = "default_max_seq_len")]
    pub max_sequence_length: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_mask_token_id")]
    pub mask_token_id: u32,
    #[serde(default)]
    pub shift_logits: Option<bool>,
    #[serde(default = "default_false")]
    pub weight_tying: bool,
    #[serde(default = "default_false")]
    pub include_qkv_bias: bool,
    #[serde(default)]
    pub activation_type: Activation,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl LladaConfig {
    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads.unwrap_or(self.n_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn vocab_size(&self) -> usize {
        self.embedding_size.unwrap_or(self.vocab_size)
    }

    pub fn mlp_hidden_size(&self) -> usize {
        if let Some(h) = self.mlp_hidden_size {
            h
        } else {
            let ratio = self.mlp_ratio.unwrap_or(4);
            let raw = (ratio * self.d_model) * 2 / 3;
            raw.div_ceil(256) * 256
        }
    }
}

struct LladaBlock {
    attn_norm: RmsNorm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    attn_out: Arc<dyn QuantMethod>,
    ff_norm: RmsNorm,
    ff_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    ff_out: Arc<dyn QuantMethod>,
    rotary_emb: Arc<RotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
    act: Activation,
}

impl LladaBlock {
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn load(
        cfg: &LladaConfig,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let n_kv_heads = cfg.n_kv_heads();
        let kv_dim = n_kv_heads * head_dim;
        let qcfg = &cfg.quantization_config;
        let make_proj = |in_d, out_d, name| {
            if cfg.include_qkv_bias {
                linear(in_d, out_d, qcfg, vb.pp(name))
            } else {
                linear_no_bias(in_d, out_d, qcfg, vb.pp(name))
            }
        };
        let mlp_dim = cfg.mlp_hidden_size();
        Ok(Self {
            attn_norm: RmsNorm::new(cfg.d_model, cfg.rms_norm_eps, vb.pp("attn_norm"))?,
            q_proj: make_proj(cfg.d_model, cfg.d_model, "q_proj")?,
            k_proj: make_proj(cfg.d_model, kv_dim, "k_proj")?,
            v_proj: make_proj(cfg.d_model, kv_dim, "v_proj")?,
            attn_out: linear_no_bias(cfg.d_model, cfg.d_model, qcfg, vb.pp("attn_out"))?,
            ff_norm: RmsNorm::new(cfg.d_model, cfg.rms_norm_eps, vb.pp("ff_norm"))?,
            ff_proj: linear_no_bias(cfg.d_model, mlp_dim, qcfg, vb.pp("ff_proj"))?,
            up_proj: linear_no_bias(cfg.d_model, mlp_dim, qcfg, vb.pp("up_proj"))?,
            ff_out: linear_no_bias(mlp_dim, cfg.d_model, qcfg, vb.pp("ff_out"))?,
            rotary_emb,
            num_heads: cfg.n_heads,
            num_kv_heads: n_kv_heads,
            head_dim,
            sdpa_params: SdpaParams {
                n_kv_groups: cfg.n_heads / n_kv_heads,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
            act: cfg.activation_type,
        })
    }

    fn forward(&self, xs: &Tensor, flash: &FlashParams) -> Result<Tensor> {
        let (bs, seq_len, _) = xs.dims3()?;
        let h = self.attn_norm.forward(xs)?;
        let q = self
            .q_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        #[allow(clippy::cast_possible_truncation)]
        let positions = Tensor::arange(0u32, seq_len as u32, xs.device())?
            .unsqueeze(0)?
            .expand((bs, seq_len))?
            .to_dtype(DType::U32)?;
        let (q, k) = self.rotary_emb.forward(&q, &k, &positions)?;
        let attn = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::None,
            Some(flash),
            &self.sdpa_params,
        )?;
        let attn = attn.transpose(1, 2)?.contiguous()?.reshape((
            bs,
            seq_len,
            self.num_heads * self.head_dim,
        ))?;
        let xs = (xs + self.attn_out.forward(&attn)?)?;

        let h = self.ff_norm.forward(&xs)?;
        let gate = self.act.forward(&self.ff_proj.forward(&h)?)?;
        let up = self.up_proj.forward(&h)?;
        let mlp = self.ff_out.forward(&(gate * up)?)?;
        xs + mlp
    }
}

pub struct LladaModel {
    wte: Embedding,
    blocks: Vec<LladaBlock>,
    ln_f: RmsNorm,
    ff_out: Arc<dyn QuantMethod>,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    meta: ModelConfigMetadata,
    spec: MaskedDiffusionSpec,
    params: RwLock<MaskedDiffusionParams>,
    last_denoise_time: Mutex<Option<Duration>>,
}

impl LladaModel {
    pub fn new(
        cfg: &LladaConfig,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let device = normal_loading_metadata.real_device;
        let tr = vb.pp("model").pp("transformer");
        let vocab_size = cfg.vocab_size();
        let wte_vb = tr.pp("wte");
        let wte_weight = wte_vb.get((vocab_size, cfg.d_model), "weight")?;
        let wte = Embedding::new(wte_weight, cfg.d_model);
        let rotary_emb = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta,
            cfg.head_dim(),
            cfg.max_sequence_length,
            &device,
            true,
            wte.embeddings().dtype(),
        )?);
        let blocks_vb = tr.pp("blocks");
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            blocks.push(LladaBlock::load(cfg, blocks_vb.pp(i), rotary_emb.clone())?);
        }
        let ln_f = RmsNorm::new(cfg.d_model, cfg.rms_norm_eps, tr.pp("ln_f"))?;
        let ff_out: Arc<dyn QuantMethod> = if cfg.weight_tying {
            Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(wte.embeddings().clone(), None),
            ))?)
        } else {
            linear_no_bias(
                cfg.d_model,
                vocab_size,
                &cfg.quantization_config,
                tr.pp("ff_out"),
            )?
        };
        let meta = ModelConfigMetadata {
            max_seq_len: cfg.max_sequence_length,
            num_layers: cfg.n_layers,
            hidden_size: cfg.d_model,
            num_kv_heads: cfg.n_kv_heads(),
            num_attn_heads: cfg.n_heads,
            sliding_window: None,
            k_head_dim: cfg.head_dim(),
            v_head_dim: cfg.head_dim(),
            kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
        };
        Ok(Self {
            wte,
            blocks,
            ln_f,
            ff_out,
            device,
            cache: EitherCache::Normal(NormalCache::new(cfg.n_layers, cfg.max_sequence_length)),
            max_seq_len: cfg.max_sequence_length,
            meta,
            spec: MaskedDiffusionSpec {
                mask_token_id: cfg.mask_token_id,
                shift_logits: cfg.shift_logits.unwrap_or(false),
            },
            params: RwLock::new(MaskedDiffusionParams::default()),
            last_denoise_time: Mutex::new(None),
        })
    }

    pub fn forward_bidirectional(&self, input_ids: &Tensor) -> Result<Tensor> {
        let mut xs = self.wte.forward(input_ids)?;
        let flash = FlashParams::empty(false);
        for block in &self.blocks {
            xs = block.forward(&xs, &flash)?;
        }
        let h = self.ln_f.forward(&xs)?;
        self.ff_out.forward(&h)
    }
}

impl IsqModel for LladaModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
}

impl AnyMoeBaseModelMixin for LladaModel {}

impl SpeculativeTargetMixin for LladaModel {}

impl NormalModel for LladaModel {
    fn forward(&self, input_ids: &Tensor, _ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let params = self
            .params
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let (tokens, elapsed) =
            denoise_sequence(input_ids, &params, self.spec, &self.device, |seq| {
                self.forward_bidirectional(seq)
            })?;
        *self
            .last_denoise_time
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(elapsed);
        Ok(tokens)
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn cache(&self) -> &EitherCache {
        &self.cache
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.meta
    }

    fn bidirectional_prompt(&self) -> bool {
        true
    }

    fn is_block_diffusion(&self) -> bool {
        true
    }

    fn configure_block_diffusion(&self, generation_config_json: &str) {
        let parsed = MaskedDiffusionParams::from_generation_config(generation_config_json);
        *self
            .params
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = parsed;
    }

    fn take_block_denoise_time(&self) -> Option<Duration> {
        self.last_denoise_time
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }
}
