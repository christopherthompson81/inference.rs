//! Google EmbeddingGemma 2 (`EmbeddingGemma2Model`, `model_type: embedding_gemma2`):
//! bidirectional Gemma 4 style text encoder with Q/K RMSNorms (attention scale 1.0),
//! per-layer input embeddings (PLE), per-layer `out_scale`, per-layer head shapes
//! (sliding vs full), symmetric bidirectional sliding-window attention, dual RoPE theta
//! (10k sliding / 1M full), built-in output projection (`hidden_size -> embedding_dim`),
//! and optional Gemma 4 vision/audio tower adapters (loaded without the `model.` prefix).

pub mod config;

use std::sync::Arc;

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    embedding::EmbeddingExtras,
    layers::{RmsNorm, contains_tensor_or_weight_source, embedding},
    model::{EmbeddingModel, IsqModel, NormalLoadingMetadata},
    paged_attention::AttentionImplementation,
    utils::unvarbuilder::UnVarBuilder,
};

pub use config::{EmbeddingGemma2Config, EmbeddingGemma2TextConfig, EmbeddingGemma2TowerConfig};

/// Symmetric bidirectional sliding-window mask: token `r` attends to `[r - w, r + w]`.
fn symmetric_sliding_mask(
    seq_len: usize,
    window: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let mut data = vec![f32::NEG_INFINITY; seq_len * seq_len];
    for r in 0..seq_len {
        for c in 0..seq_len {
            if r.abs_diff(c) <= window {
                data[r * seq_len + c] = 0.0;
            }
        }
    }
    Tensor::from_vec(data, (1, 1, seq_len, seq_len), device)?.to_dtype(dtype)
}

fn apply_rope(xs: &Tensor, rope_theta: f64) -> Result<Tensor> {
    let (_, _, s, d) = xs.dims4()?;
    let half = d / 2;
    let d_f64 = f64::from(u32::try_from(d).map_err(inference_tensor::Error::wrap)?);
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let idx = f64::from(u32::try_from(i * 2).expect("head_dim fits u32"));
            #[allow(clippy::cast_possible_truncation)]
            {
                (1.0 / rope_theta.powf(idx / d_f64)) as f32
            }
        })
        .collect();
    let mut cos = Vec::with_capacity(s * half);
    let mut sin = Vec::with_capacity(s * half);
    for pos in 0..s {
        let p = f64::from(u32::try_from(pos).map_err(inference_tensor::Error::wrap)?);
        for &f in &inv_freq {
            let angle = p * f64::from(f);
            #[allow(clippy::cast_possible_truncation)]
            {
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
    }
    let cos = Tensor::from_vec(cos, (1, 1, s, half), xs.device())?.to_dtype(xs.dtype())?;
    let sin = Tensor::from_vec(sin, (1, 1, s, half), xs.device())?.to_dtype(xs.dtype())?;
    let x1 = xs.narrow(D::Minus1, 0, half)?;
    let x2 = xs.narrow(D::Minus1, half, half)?;
    let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
    Tensor::cat(&[r1, r2], D::Minus1)
}

struct Gemma4BidirAttn {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
    rope_theta: f64,
}

impl Gemma4BidirAttn {
    fn new(
        cfg: &EmbeddingGemma2TextConfig,
        layer_idx: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let nq = cfg.num_attention_heads;
        let nkv = cfg.kv_heads_for_layer(layer_idx);
        let hd = cfg.head_dim_for_layer(layer_idx);
        Ok(Self {
            q_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                nq * hd,
                &cfg.quantization_config,
                false,
                vb.pp("q_proj"),
            )?,
            k_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                nkv * hd,
                &cfg.quantization_config,
                false,
                vb.pp("k_proj"),
            )?,
            v_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                nkv * hd,
                &cfg.quantization_config,
                false,
                vb.pp("v_proj"),
            )?,
            o_proj: ReplicatedLayer::new(
                nq * hd,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("o_proj"),
            )?,
            q_norm: RmsNorm::new(hd, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::new(hd, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            num_q_heads: nq,
            num_kv_heads: nkv,
            head_dim: hd,
            window: cfg.window_for_layer(layer_idx),
            rope_theta: cfg.rope_theta_for_layer(layer_idx),
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, s, self.num_q_heads, self.head_dim))?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = self.q_norm.forward(&q)?.transpose(1, 2)?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?;
        let q = apply_rope(&q, self.rope_theta)?.contiguous()?;
        let k = apply_rope(&k, self.rope_theta)?.contiguous()?;

        let mask = match self.window {
            Some(w) => AttentionMask::Custom(symmetric_sliding_mask(s, w, q.dtype(), q.device())?),
            None => AttentionMask::None,
        };
        // Gemma 4 uses fixed attention scale 1.0 with Q/K RMSNorms.
        let params = SdpaParams {
            n_kv_groups: (self.num_q_heads / self.num_kv_heads).max(1),
            softcap: None,
            softmax_scale: 1.0,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(&q, &k, &v, &mask, Some(&FlashParams::empty(false)), &params)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_q_heads * self.head_dim))?;
        self.o_proj.forward(&attn)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("q_norm").add(&self.q_norm);
        uvb.pp("k_norm").add(&self.k_norm);
    }
}

struct PerLayerInput {
    gate: Arc<dyn QuantMethod>,
    proj: Arc<dyn QuantMethod>,
    norm: RmsNorm,
}

impl PerLayerInput {
    fn new(cfg: &EmbeddingGemma2TextConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let p = cfg.hidden_size_per_layer_input;
        Ok(Self {
            gate: ReplicatedLayer::new(
                cfg.hidden_size,
                p,
                &cfg.quantization_config,
                false,
                vb.pp("per_layer_input_gate"),
            )?,
            proj: ReplicatedLayer::new(
                p,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("per_layer_projection"),
            )?,
            norm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_per_layer_input_norm"),
            )?,
        })
    }

    fn forward(&self, xs: &Tensor, ple_slice: &Tensor) -> Result<Tensor> {
        let gated = (self.gate.forward(xs)?.gelu_erf()? * ple_slice)?;
        let projected = self.proj.forward(&gated)?;
        xs + self.norm.forward(&projected)?
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("post_per_layer_input_norm").add(&self.norm);
    }
}

struct EmbeddingGemma2Layer {
    input_layernorm: RmsNorm,
    attn: Gemma4BidirAttn,
    post_attention_layernorm: RmsNorm,
    pre_feedforward_layernorm: RmsNorm,
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    post_feedforward_layernorm: RmsNorm,
    ple: Option<PerLayerInput>,
    out_scale: f64,
}

impl EmbeddingGemma2Layer {
    fn new(
        cfg: &EmbeddingGemma2TextConfig,
        layer_idx: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let mlp = vb.pp("mlp");
        let ple = if cfg.hidden_size_per_layer_input > 0 {
            Some(PerLayerInput::new(cfg, vb.clone())?)
        } else {
            None
        };
        let out_scale = if contains_tensor_or_weight_source(&vb, "layer_scalar") {
            let v = vb
                .clone()
                .set_dtype(DType::F32)
                .get(1, "layer_scalar")?
                .to_vec1::<f32>()?;
            f64::from(v[0])
        } else {
            1.0
        };
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            attn: Gemma4BidirAttn::new(cfg, layer_idx, vb.pp("self_attn"))?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            pre_feedforward_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("pre_feedforward_layernorm"),
            )?,
            gate_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                false,
                mlp.pp("gate_proj"),
            )?,
            up_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                false,
                mlp.pp("up_proj"),
            )?,
            down_proj: ReplicatedLayer::new(
                cfg.intermediate_size,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                mlp.pp("down_proj"),
            )?,
            post_feedforward_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_feedforward_layernorm"),
            )?,
            ple,
            out_scale,
        })
    }

    fn forward(&self, xs: &Tensor, ple_slice: Option<&Tensor>) -> Result<Tensor> {
        let a = self.attn.forward(&self.input_layernorm.forward(xs)?)?;
        let mut h = (xs + self.post_attention_layernorm.forward(&a)?)?;
        let m_in = self.pre_feedforward_layernorm.forward(&h)?;
        let m = self.down_proj.forward(
            &(self.gate_proj.forward(&m_in)?.gelu_erf()? * self.up_proj.forward(&m_in)?)?,
        )?;
        h = (h + self.post_feedforward_layernorm.forward(&m)?)?;
        if let (Some(ple), Some(slice)) = (&self.ple, ple_slice) {
            h = ple.forward(&h, slice)?;
        }
        if (self.out_scale - 1.0).abs() > 1e-12 {
            h = (h * self.out_scale)?;
        }
        Ok(h)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("input_layernorm").add(&self.input_layernorm);
        self.attn.residual_tensors(uvb.pp("self_attn"));
        uvb.pp("post_attention_layernorm")
            .add(&self.post_attention_layernorm);
        uvb.pp("pre_feedforward_layernorm")
            .add(&self.pre_feedforward_layernorm);
        uvb.pp("post_feedforward_layernorm")
            .add(&self.post_feedforward_layernorm);
        if let Some(ple) = &self.ple {
            ple.residual_tensors(uvb);
        }
    }
}

struct TowerAdapter {
    proj: Arc<dyn QuantMethod>,
    norm: RmsNorm,
}

impl TowerAdapter {
    fn new(
        cfg: &EmbeddingGemma2TowerConfig,
        text_hidden: usize,
        qcfg: &Option<inference_quant::QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            proj: ReplicatedLayer::new(cfg.input_dim, text_hidden, qcfg, false, vb.pp("proj"))?,
            norm: RmsNorm::new(text_hidden, cfg.rms_norm_eps, vb.pp("norm"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.norm.forward(&self.proj.forward(xs)?)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("norm").add(&self.norm);
    }
}

pub struct EmbeddingGemma2Model {
    embed_tokens: Arc<dyn QuantMethod>,
    embed_tokens_per_layer: Option<Arc<dyn QuantMethod>>,
    per_layer_model_projection: Option<Arc<dyn QuantMethod>>,
    per_layer_projection_norm: Option<RmsNorm>,
    ple_dim: usize,
    layers: Vec<EmbeddingGemma2Layer>,
    norm: RmsNorm,
    embedding_proj: Option<Arc<dyn QuantMethod>>,
    vision_tower: Option<TowerAdapter>,
    audio_tower: Option<TowerAdapter>,
    dtype: DType,
    device: Device,
}

impl EmbeddingGemma2Model {
    pub fn new(
        cfg: &EmbeddingGemma2Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        cfg.propagate_quantization_config();
        let tc = &cfg.text_config;
        let embed_tokens = embedding(
            tc.vocab_size,
            tc.hidden_size,
            vb.pp("embed_tokens"),
            &tc.quantization_config,
        )?;
        let ple_dim = tc.hidden_size_per_layer_input;
        let (embed_tokens_per_layer, per_layer_model_projection, per_layer_projection_norm) =
            if ple_dim > 0 {
                let total_ple = tc.num_hidden_layers * ple_dim;
                (
                    Some(embedding(
                        tc.vocab_size,
                        total_ple,
                        vb.pp("embed_tokens_per_layer"),
                        &tc.quantization_config,
                    )?),
                    Some(ReplicatedLayer::new(
                        tc.hidden_size,
                        total_ple,
                        &tc.quantization_config,
                        false,
                        vb.pp("per_layer_model_projection"),
                    )?),
                    Some(RmsNorm::new(
                        ple_dim,
                        tc.rms_norm_eps,
                        vb.pp("per_layer_projection_norm"),
                    )?),
                )
            } else {
                (None, None, None)
            };
        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            layers.push(EmbeddingGemma2Layer::new(tc, i, vb.pp("layers").pp(i))?);
        }
        let norm = RmsNorm::new(tc.hidden_size, tc.rms_norm_eps, vb.pp("norm"))?;
        let embedding_proj = match tc.embedding_dim {
            Some(out_dim)
                if contains_tensor_or_weight_source(&vb.pp("embedding_proj"), "weight") =>
            {
                Some(ReplicatedLayer::new(
                    tc.hidden_size,
                    out_dim,
                    &tc.quantization_config,
                    false,
                    vb.pp("embedding_proj"),
                )?)
            }
            _ => None,
        };
        // Towers drop the `model.` prefix (loaded from root `vision_tower.*` / `audio_tower.*`).
        let vision_tower = match &cfg.vision_config {
            Some(vc) => Some(TowerAdapter::new(
                vc,
                tc.hidden_size,
                &tc.quantization_config,
                vb.pp("vision_tower"),
            )?),
            None => None,
        };
        let audio_tower = match &cfg.audio_config {
            Some(ac) => Some(TowerAdapter::new(
                ac,
                tc.hidden_size,
                &tc.quantization_config,
                vb.pp("audio_tower"),
            )?),
            None => None,
        };
        Ok(Self {
            embed_tokens,
            embed_tokens_per_layer,
            per_layer_model_projection,
            per_layer_projection_norm,
            ple_dim,
            layers,
            norm,
            embedding_proj,
            vision_tower,
            audio_tower,
            dtype: vb.dtype(),
            device: normal_loading_metadata.real_device,
        })
    }

    pub fn forward_embeds(&self, mut xs: Tensor, input_ids: &Tensor) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let ple_all = match (
            &self.embed_tokens_per_layer,
            &self.per_layer_model_projection,
            &self.per_layer_projection_norm,
        ) {
            (Some(emb), Some(proj), Some(norm)) => {
                let tok_ple = emb.embedding_forward(input_ids, self.dtype)?.reshape((
                    b,
                    s,
                    self.layers.len(),
                    self.ple_dim,
                ))?;
                let model_ple =
                    proj.forward(&xs)?
                        .reshape((b, s, self.layers.len(), self.ple_dim))?;
                let normed = norm.forward(&model_ple)?;
                Some(((tok_ple + normed)? * std::f64::consts::FRAC_1_SQRT_2)?)
            }
            _ => None,
        };
        for (i, layer) in self.layers.iter().enumerate() {
            let slice = match &ple_all {
                Some(p) => Some(p.narrow(2, i, 1)?.squeeze(2)?),
                None => None,
            };
            xs = layer.forward(&xs, slice.as_ref())?;
        }
        let xs = self.norm.forward(&xs)?;
        match &self.embedding_proj {
            Some(proj) => proj.forward(&xs),
            None => Ok(xs),
        }
    }

    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let xs = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        self.forward_embeds(xs, input_ids)
    }

    pub fn encode_vision(&self, feats: &Tensor) -> Result<Option<Tensor>> {
        match &self.vision_tower {
            Some(v) => Ok(Some(v.forward(feats)?)),
            None => Ok(None),
        }
    }

    pub fn encode_audio(&self, feats: &Tensor) -> Result<Option<Tensor>> {
        match &self.audio_tower {
            Some(a) => Ok(Some(a.forward(feats)?)),
            None => Ok(None),
        }
    }
}

impl EmbeddingModel for EmbeddingGemma2Model {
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

impl IsqModel for EmbeddingGemma2Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp("norm").add(&self.norm);
        if let Some(norm) = &self.per_layer_projection_norm {
            uvb.pp("per_layer_projection_norm").add(norm);
        }
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(uvb.pp("layers").pp(i));
        }
        if let Some(v) = &self.vision_tower {
            v.residual_tensors(uvb.pp("vision_tower"));
        }
        if let Some(a) = &self.audio_tower {
            a.residual_tensors(uvb.pp("audio_tower"));
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for EmbeddingGemma2Model {}
