//! Google T5 / FLAN-T5 / mT5 / UMT5 (`T5ForConditionalGeneration`, `T5WithLMHeadModel`,
//! `MT5ForConditionalGeneration`, `UMT5ForConditionalGeneration`, `UMT5Model`, `T5EncoderModel`):
//! - Encoder-decoder with relative position bias (shared block-0 for T5/mT5, per-layer for UMT5)
//! - Dense (`wi`/`wo`) and gated (`wi_0`/`wi_1`/`wo`) FFN (`relu`, `gated-gelu`, `gated-silu`)
//! - Tied or untied LM head (mT5/UMT5 untie)
//! - Standalone `T5EncoderModel` implementing `EmbeddingModel`

pub mod config;

use std::sync::Arc;

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{DType, Device, Module, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::FlashParams,
    embedding::EmbeddingExtras,
    kv_cache::{EitherCache, NormalCache},
    layers::{RmsNorm, contains_tensor_or_weight_source, embedding},
    model::{EmbeddingModel, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, ModelConfigMetadata},
    utils::unvarbuilder::UnVarBuilder,
};

pub use config::T5Config;

fn relative_position_bucket(
    relative_position: isize,
    bidirectional: bool,
    num_buckets: usize,
    max_distance: usize,
) -> usize {
    let mut bucket = 0usize;
    let mut num_b = num_buckets;
    let mut rel = relative_position;
    if bidirectional {
        num_b /= 2;
        if rel > 0 {
            bucket += num_b;
        }
        rel = rel.abs();
    } else {
        rel = (-rel).max(0);
    }
    let rel_u = usize::try_from(rel).unwrap_or(0);
    let max_exact = num_b / 2;
    if rel_u < max_exact {
        bucket + rel_u
    } else {
        let rel_f = f64::from(u32::try_from(rel_u).unwrap_or(u32::MAX));
        let me_f = f64::from(u32::try_from(max_exact).unwrap_or(1));
        let md_f = f64::from(u32::try_from(max_distance).unwrap_or(1));
        let num_b_f = f64::from(u32::try_from(num_b).unwrap_or(1));
        let val = me_f + (rel_f / me_f).ln() / (md_f / me_f).ln() * (num_b_f - me_f);
        #[allow(clippy::cast_possible_truncation)]
        let idx = val as usize;
        bucket + idx.min(num_b - 1)
    }
}

struct T5RelativeBias {
    table: Tensor,
    bidirectional: bool,
    num_buckets: usize,
    max_distance: usize,
}

impl T5RelativeBias {
    fn new(cfg: &T5Config, bidirectional: bool, vb: ShardedVarBuilder) -> Result<Self> {
        let table = vb.pp("relative_attention_bias").get(
            (cfg.relative_attention_num_buckets, cfg.num_heads),
            "weight",
        )?;
        Ok(Self {
            table,
            bidirectional,
            num_buckets: cfg.relative_attention_num_buckets,
            max_distance: cfg.relative_attention_max_distance,
        })
    }

    /// Returns `[1, num_heads, q_len, k_len]`.
    fn compute_bias(&self, q_len: usize, k_len: usize, dtype: DType) -> Result<Tensor> {
        let num_heads = self.table.dim(1)?;
        let weights = self.table.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let mut out = vec![0.0f32; num_heads * q_len * k_len];
        for q in 0..q_len {
            let qi = isize::try_from(q).unwrap_or(0);
            for k in 0..k_len {
                let ki = isize::try_from(k).unwrap_or(0);
                let bucket = relative_position_bucket(
                    ki - qi,
                    self.bidirectional,
                    self.num_buckets,
                    self.max_distance,
                );
                let row = &weights[bucket];
                for (h, &v) in row.iter().enumerate() {
                    out[(h * q_len + q) * k_len + k] = v;
                }
            }
        }
        Tensor::from_vec(out, (1, num_heads, q_len, k_len), self.table.device())?.to_dtype(dtype)
    }
}

struct T5Attention {
    q: Arc<dyn QuantMethod>,
    k: Arc<dyn QuantMethod>,
    v: Arc<dyn QuantMethod>,
    o: Arc<dyn QuantMethod>,
    rel_bias: Option<T5RelativeBias>,
    num_heads: usize,
    d_kv: usize,
    is_causal: bool,
}

impl T5Attention {
    fn new(
        cfg: &T5Config,
        has_rel_bias: bool,
        bidirectional: bool,
        is_causal: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let inner = cfg.num_heads * cfg.d_kv();
        let rel_bias = if has_rel_bias {
            Some(T5RelativeBias::new(cfg, bidirectional, vb.clone())?)
        } else {
            None
        };
        Ok(Self {
            q: ReplicatedLayer::new(
                cfg.d_model,
                inner,
                &cfg.quantization_config,
                false,
                vb.pp("q"),
            )?,
            k: ReplicatedLayer::new(
                cfg.d_model,
                inner,
                &cfg.quantization_config,
                false,
                vb.pp("k"),
            )?,
            v: ReplicatedLayer::new(
                cfg.d_model,
                inner,
                &cfg.quantization_config,
                false,
                vb.pp("v"),
            )?,
            o: ReplicatedLayer::new(
                inner,
                cfg.d_model,
                &cfg.quantization_config,
                false,
                vb.pp("o"),
            )?,
            rel_bias,
            num_heads: cfg.num_heads,
            d_kv: cfg.d_kv(),
            is_causal,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_source: Option<&Tensor>,
        shared_bias: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (b, q_len, _) = xs.dims3()?;
        let kv_in = kv_source.unwrap_or(xs);
        let k_len = kv_in.dim(1)?;
        let q = self
            .q
            .forward(xs)?
            .reshape((b, q_len, self.num_heads, self.d_kv))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k
            .forward(kv_in)?
            .reshape((b, k_len, self.num_heads, self.d_kv))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v
            .forward(kv_in)?
            .reshape((b, k_len, self.num_heads, self.d_kv))?
            .transpose(1, 2)?
            .contiguous()?;

        // T5 uses unscaled dot-product attention plus relative position bias.
        let mut scores = q.matmul(&k.transpose(2, 3)?)?;
        let owned_bias = match &self.rel_bias {
            Some(rb) => Some(rb.compute_bias(q_len, k_len, scores.dtype())?),
            None => None,
        };
        if let Some(bias) = owned_bias.as_ref().or(shared_bias) {
            scores = scores.broadcast_add(bias)?;
        }
        if self.is_causal {
            let mut m = vec![0.0f32; q_len * k_len];
            for r in 0..q_len {
                for c in (r + 1)..k_len {
                    m[r * k_len + c] = f32::NEG_INFINITY;
                }
            }
            let mask = Tensor::from_vec(m, (1, 1, q_len, k_len), scores.device())?
                .to_dtype(scores.dtype())?;
            scores = scores.broadcast_add(&mask)?;
        }
        let probs = inference_tensor::nn::ops::softmax_last_dim(&scores)?;
        let out = probs.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((
            b,
            q_len,
            self.num_heads * self.d_kv,
        ))?;
        Ok((self.o.forward(&out)?, owned_bias))
    }
}

enum T5Ffn {
    Dense {
        wi: Arc<dyn QuantMethod>,
        wo: Arc<dyn QuantMethod>,
        use_gelu: bool,
        use_silu: bool,
    },
    Gated {
        wi_0: Arc<dyn QuantMethod>,
        wi_1: Arc<dyn QuantMethod>,
        wo: Arc<dyn QuantMethod>,
        use_gelu: bool,
        use_silu: bool,
    },
}

impl T5Ffn {
    fn new(cfg: &T5Config, vb: ShardedVarBuilder) -> Result<Self> {
        let dr = vb.pp("DenseReluDense");
        let use_gelu = cfg.use_gelu();
        let use_silu = cfg.use_silu();
        if cfg.is_gated_ffn() {
            Ok(Self::Gated {
                wi_0: ReplicatedLayer::new(
                    cfg.d_model,
                    cfg.d_ff,
                    &cfg.quantization_config,
                    false,
                    dr.pp("wi_0"),
                )?,
                wi_1: ReplicatedLayer::new(
                    cfg.d_model,
                    cfg.d_ff,
                    &cfg.quantization_config,
                    false,
                    dr.pp("wi_1"),
                )?,
                wo: ReplicatedLayer::new(
                    cfg.d_ff,
                    cfg.d_model,
                    &cfg.quantization_config,
                    false,
                    dr.pp("wo"),
                )?,
                use_gelu,
                use_silu,
            })
        } else {
            Ok(Self::Dense {
                wi: ReplicatedLayer::new(
                    cfg.d_model,
                    cfg.d_ff,
                    &cfg.quantization_config,
                    false,
                    dr.pp("wi"),
                )?,
                wo: ReplicatedLayer::new(
                    cfg.d_ff,
                    cfg.d_model,
                    &cfg.quantization_config,
                    false,
                    dr.pp("wo"),
                )?,
                use_gelu,
                use_silu,
            })
        }
    }

    fn act(xs: Tensor, use_gelu: bool, use_silu: bool) -> Result<Tensor> {
        if use_silu {
            xs.silu()
        } else if use_gelu {
            xs.gelu()
        } else {
            xs.relu()
        }
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense {
                wi,
                wo,
                use_gelu,
                use_silu,
            } => wo.forward(&Self::act(wi.forward(xs)?, *use_gelu, *use_silu)?),
            Self::Gated {
                wi_0,
                wi_1,
                wo,
                use_gelu,
                use_silu,
            } => {
                let h =
                    (Self::act(wi_0.forward(xs)?, *use_gelu, *use_silu)? * wi_1.forward(xs)?)?;
                wo.forward(&h)
            }
        }
    }
}

struct T5EncoderBlock {
    ln0: RmsNorm,
    attn: T5Attention,
    ln1: RmsNorm,
    ffn: T5Ffn,
}

impl T5EncoderBlock {
    fn new(cfg: &T5Config, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let has_bias = cfg.per_layer_rel_bias || layer_idx == 0;
        let l0 = vb.pp("layer").pp(0);
        let l1 = vb.pp("layer").pp(1);
        Ok(Self {
            ln0: RmsNorm::new(cfg.d_model, cfg.layer_norm_epsilon, l0.pp("layer_norm"))?,
            attn: T5Attention::new(cfg, has_bias, true, false, l0.pp("SelfAttention"))?,
            ln1: RmsNorm::new(cfg.d_model, cfg.layer_norm_epsilon, l1.pp("layer_norm"))?,
            ffn: T5Ffn::new(cfg, l1)?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        shared_bias: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (a, bias) = self
            .attn
            .forward(&self.ln0.forward(xs)?, None, shared_bias)?;
        let h = (xs + a)?;
        let m = self.ffn.forward(&self.ln1.forward(&h)?)?;
        Ok(((h + m)?, bias))
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("layer").pp(0).pp("layer_norm").add(&self.ln0);
        uvb.pp("layer").pp(1).pp("layer_norm").add(&self.ln1);
    }
}

struct T5DecoderBlock {
    ln0: RmsNorm,
    self_attn: T5Attention,
    ln1: RmsNorm,
    cross_attn: T5Attention,
    ln2: RmsNorm,
    ffn: T5Ffn,
}

impl T5DecoderBlock {
    fn new(cfg: &T5Config, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let has_bias = cfg.per_layer_rel_bias || layer_idx == 0;
        let l0 = vb.pp("layer").pp(0);
        let l1 = vb.pp("layer").pp(1);
        let l2 = vb.pp("layer").pp(2);
        Ok(Self {
            ln0: RmsNorm::new(cfg.d_model, cfg.layer_norm_epsilon, l0.pp("layer_norm"))?,
            self_attn: T5Attention::new(cfg, has_bias, false, true, l0.pp("SelfAttention"))?,
            ln1: RmsNorm::new(cfg.d_model, cfg.layer_norm_epsilon, l1.pp("layer_norm"))?,
            cross_attn: T5Attention::new(cfg, false, true, false, l1.pp("EncDecAttention"))?,
            ln2: RmsNorm::new(cfg.d_model, cfg.layer_norm_epsilon, l2.pp("layer_norm"))?,
            ffn: T5Ffn::new(cfg, l2)?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        enc_hidden: &Tensor,
        shared_bias: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (sa, bias) = self
            .self_attn
            .forward(&self.ln0.forward(xs)?, None, shared_bias)?;
        let h = (xs + sa)?;
        let (ca, _) = self
            .cross_attn
            .forward(&self.ln1.forward(&h)?, Some(enc_hidden), None)?;
        let h = (h + ca)?;
        let m = self.ffn.forward(&self.ln2.forward(&h)?)?;
        Ok(((h + m)?, bias))
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("layer").pp(0).pp("layer_norm").add(&self.ln0);
        uvb.pp("layer").pp(1).pp("layer_norm").add(&self.ln1);
        uvb.pp("layer").pp(2).pp("layer_norm").add(&self.ln2);
    }
}

/// Standalone T5 / mT5 / UMT5 encoder (`T5EncoderModel`).
pub struct T5EncoderModel {
    shared: Arc<dyn QuantMethod>,
    blocks: Vec<T5EncoderBlock>,
    final_ln: RmsNorm,
    dtype: DType,
    device: Device,
}

impl T5EncoderModel {
    pub fn new(
        cfg: &T5Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let shared = if contains_tensor_or_weight_source(&vb.pp("shared"), "weight") {
            embedding(
                cfg.vocab_size,
                cfg.d_model,
                vb.pp("shared"),
                &cfg.quantization_config,
            )?
        } else {
            embedding(
                cfg.vocab_size,
                cfg.d_model,
                vb.pp("encoder").pp("embed_tokens"),
                &cfg.quantization_config,
            )?
        };
        let vb_e = vb.pp("encoder");
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(T5EncoderBlock::new(cfg, i, vb_e.pp("block").pp(i))?);
        }
        let final_ln = RmsNorm::new(
            cfg.d_model,
            cfg.layer_norm_epsilon,
            vb_e.pp("final_layer_norm"),
        )?;
        Ok(Self {
            shared,
            blocks,
            final_ln,
            dtype: vb.dtype(),
            device: normal_loading_metadata.real_device,
        })
    }

    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let mut xs = self.shared.embedding_forward(input_ids, self.dtype)?;
        let mut shared_bias: Option<Tensor> = None;
        for (i, block) in self.blocks.iter().enumerate() {
            let (out, b) = block.forward(&xs, shared_bias.as_ref())?;
            xs = out;
            if i == 0 && b.is_some() {
                shared_bias = b;
            }
        }
        self.final_ln.forward(&xs)
    }
}

impl EmbeddingModel for T5EncoderModel {
    fn forward(
        &self,
        input_ids: &Tensor,
        _extras: &EmbeddingExtras,
        _flash_params: &FlashParams,
    ) -> Result<Tensor> {
        self.forward(input_ids)
    }

    fn device(&self) -> &Device {
        &self.device
    }
}

impl IsqModel for T5EncoderModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_e = uvb.pp("encoder");
        uvb_e.pp("final_layer_norm").add(&self.final_ln);
        for (i, block) in self.blocks.iter().enumerate() {
            block.residual_tensors(uvb_e.pp("block").pp(i));
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for T5EncoderModel {}

/// Encoder-decoder T5 / FLAN-T5 / mT5 / UMT5 for conditional generation.
pub struct T5ForConditionalGeneration {
    shared: Arc<dyn QuantMethod>,
    enc_blocks: Vec<T5EncoderBlock>,
    enc_final_ln: RmsNorm,
    dec_blocks: Vec<T5DecoderBlock>,
    dec_final_ln: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    decoder_start_token_id: u32,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl T5ForConditionalGeneration {
    pub fn new(
        cfg: &T5Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let shared = embedding(
            cfg.vocab_size,
            cfg.d_model,
            vb.pp("shared"),
            &cfg.quantization_config,
        )?;
        let vb_e = vb.pp("encoder");
        let mut enc_blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            enc_blocks.push(T5EncoderBlock::new(cfg, i, vb_e.pp("block").pp(i))?);
        }
        let enc_final_ln = RmsNorm::new(
            cfg.d_model,
            cfg.layer_norm_epsilon,
            vb_e.pp("final_layer_norm"),
        )?;

        let vb_d = vb.pp("decoder");
        let n_dec = cfg.decoder_layers();
        let mut dec_blocks = Vec::with_capacity(n_dec);
        for i in 0..n_dec {
            dec_blocks.push(T5DecoderBlock::new(cfg, i, vb_d.pp("block").pp(i))?);
        }
        let dec_final_ln = RmsNorm::new(
            cfg.d_model,
            cfg.layer_norm_epsilon,
            vb_d.pp("final_layer_norm"),
        )?;

        let lm_head = if cfg.tie_word_embeddings {
            shared.clone()
        } else {
            ReplicatedLayer::new(
                cfg.d_model,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                vb.pp("lm_head"),
            )?
        };
        Ok(Self {
            shared,
            enc_blocks,
            enc_final_ln,
            dec_blocks,
            dec_final_ln,
            lm_head,
            decoder_start_token_id: u32::try_from(cfg.decoder_start_token_id)
                .map_err(inference_tensor::Error::wrap)?,
            dtype: vb.dtype(),
            device: normal_loading_metadata.real_device,
            cache: EitherCache::Normal(NormalCache::new(n_dec, cfg.max_position_embeddings)),
            max_seq_len: cfg.max_position_embeddings,
            cfg: ModelConfigMetadata {
                max_seq_len: cfg.max_position_embeddings,
                num_layers: n_dec,
                hidden_size: cfg.d_model,
                num_kv_heads: cfg.num_heads,
                num_attn_heads: cfg.num_heads,
                sliding_window: None,
                k_head_dim: cfg.d_kv(),
                v_head_dim: cfg.d_kv(),
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
        })
    }

    pub fn encode(&self, input_ids: &Tensor) -> Result<Tensor> {
        let mut xs = self.shared.embedding_forward(input_ids, self.dtype)?;
        let mut shared_bias: Option<Tensor> = None;
        for (i, block) in self.enc_blocks.iter().enumerate() {
            let (out, b) = block.forward(&xs, shared_bias.as_ref())?;
            xs = out;
            if i == 0 && b.is_some() {
                shared_bias = b;
            }
        }
        self.enc_final_ln.forward(&xs)
    }

    pub fn decode(
        &self,
        decoder_input_ids: &Tensor,
        enc_hidden: &Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut xs = self
            .shared
            .embedding_forward(decoder_input_ids, self.dtype)?;
        let mut shared_bias: Option<Tensor> = None;
        for (i, block) in self.dec_blocks.iter().enumerate() {
            let (out, b) = block.forward(&xs, enc_hidden, shared_bias.as_ref())?;
            xs = out;
            if i == 0 && b.is_some() {
                shared_bias = b;
            }
        }
        let xs = self.dec_final_ln.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        ctx.lm_head(&*self.lm_head, &xs)
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let enc_hidden = self.encode(input_ids)?;
        let b = input_ids.dim(0)?;
        let start = Tensor::full(self.decoder_start_token_id, (b, 1), input_ids.device())?;
        self.decode(&start, &enc_hidden, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for T5ForConditionalGeneration {}
impl crate::model::BlockDiffusionMixin for T5ForConditionalGeneration {}

impl NormalModel for T5ForConditionalGeneration {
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
}

impl IsqModel for T5ForConditionalGeneration {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_e = uvb.pp("encoder");
        uvb_e.pp("final_layer_norm").add(&self.enc_final_ln);
        for (i, block) in self.enc_blocks.iter().enumerate() {
            block.residual_tensors(uvb_e.pp("block").pp(i));
        }
        let uvb_d = uvb.pp("decoder");
        uvb_d.pp("final_layer_norm").add(&self.dec_final_ln);
        for (i, block) in self.dec_blocks.iter().enumerate() {
            block.residual_tensors(uvb_d.pp("block").pp(i));
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for T5ForConditionalGeneration {}
