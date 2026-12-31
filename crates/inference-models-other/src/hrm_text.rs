//! HRM-Text (`HrmTextForCausalLM`): alternating low/high transformer stacks with weightless RMSNorm,
//! sigmoid-gated self-attention, learned `z_L_init`, and per-cycle KV cache slots.

use std::sync::Arc;

use inference_json::FromJson;
use inference_nn::{
    amoe::{AnyMoeBaseModelMixin, MlpLayer},
    attention::{AttentionDispatch, AttentionMask, SdpaParams},
    device_map::DeviceMapper,
    kv_cache::{EitherCache, KvCache, NormalCache},
    layers::{
        Activation, CausalMasker, FusedGateUpMlp, Mlp, RmsNorm, RotaryEmbedding, embedding,
        masker::CausalMaskConfig,
    },
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, KvCacheLayout, ModelConfigMetadata, PagedAttention,
    },
    utils::unvarbuilder::UnVarBuilder,
};
use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

fn default_rms_norm_eps() -> f64 {
    1e-6
}
fn default_hidden_act() -> Activation {
    Activation::Silu
}
fn default_h_cycles() -> usize {
    2
}
fn default_l_cycles() -> usize {
    3
}

#[derive(Debug, Clone, FromJson)]
pub struct HrmRopeParameters {
    pub rope_theta: Option<f32>,
}

#[derive(Debug, Clone, FromJson)]
pub struct HrmTextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_layers_per_stack: Option<usize>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    #[serde(rename = "H_cycles", default = "default_h_cycles")]
    pub h_cycles: usize,
    #[serde(rename = "L_cycles", default = "default_l_cycles")]
    pub l_cycles: usize,
    pub embedding_scale: Option<f64>,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub rope_theta: Option<f32>,
    pub rope_parameters: Option<HrmRopeParameters>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl HrmTextConfig {
    pub fn layers_per_stack(&self) -> usize {
        self.num_layers_per_stack.unwrap_or(self.num_hidden_layers)
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn total_cache_slots(&self) -> usize {
        self.layers_per_stack() * self.h_cycles * (self.l_cycles + 1)
    }

    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .and_then(|p| p.rope_theta)
            .or(self.rope_theta)
            .unwrap_or(10_000.0)
    }

    #[allow(clippy::cast_precision_loss)]
    pub fn embedding_scale(&self) -> f64 {
        self.embedding_scale
            .unwrap_or_else(|| (self.hidden_size as f64).sqrt())
    }
}

enum GqkvProj {
    Fused(Arc<dyn QuantMethod>),
    Split {
        gate: Arc<dyn QuantMethod>,
        q: Arc<dyn QuantMethod>,
        k: Arc<dyn QuantMethod>,
        v: Arc<dyn QuantMethod>,
    },
}

struct HrmAttention {
    gqkv: GqkvProj,
    o_proj: Arc<dyn QuantMethod>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_emb: Arc<RotaryEmbedding>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
}

impl HrmAttention {
    fn new(
        cfg: &HrmTextConfig,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<RotaryEmbedding>,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_kv_heads();
        let head_dim = cfg.head_dim();
        let q_size = num_heads * head_dim;
        let kv_size = num_kv_heads * head_dim;
        let qc = &cfg.quantization_config;
        let linear =
            |in_d, out_d, name| inference_quant::linear_b(in_d, out_d, false, qc, vb.pp(name));
        let has_fused =
            inference_nn::layers::contains_tensor_or_weight_source(&vb.pp("gqkv_proj"), "weight");
        let gqkv = if has_fused {
            GqkvProj::Fused(linear(hidden, 2 * q_size + 2 * kv_size, "gqkv_proj")?)
        } else {
            GqkvProj::Split {
                gate: linear(hidden, q_size, "gate_proj")?,
                q: linear(hidden, q_size, "q_proj")?,
                k: linear(hidden, kv_size, "k_proj")?,
                v: linear(hidden, kv_size, "v_proj")?,
            }
        };
        let o_proj = linear(q_size, hidden, "o_proj")?;
        #[allow(clippy::cast_precision_loss)]
        let softmax_scale = 1.0 / (head_dim as f32).sqrt();
        Ok(Self {
            gqkv,
            o_proj,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_emb,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: num_heads / num_kv_heads,
                softcap: None,
                softmax_scale,
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: &AttentionMask,
        kv_cache: &mut KvCache,
        ctx: &mut ModelForwardContext<'_>,
        slot: usize,
    ) -> Result<Tensor> {
        let (b_sz, q_len, _) = xs.dims3()?;
        let q_size = self.num_heads * self.head_dim;
        let kv_size = self.num_kv_heads * self.head_dim;
        let (gate, q, k, v) = match &self.gqkv {
            GqkvProj::Fused(proj) => {
                let gqkv = proj.forward(xs)?;
                (
                    gqkv.narrow(D::Minus1, 0, q_size)?,
                    gqkv.narrow(D::Minus1, q_size, q_size)?,
                    gqkv.narrow(D::Minus1, 2 * q_size, kv_size)?,
                    gqkv.narrow(D::Minus1, 2 * q_size + kv_size, kv_size)?,
                )
            }
            GqkvProj::Split { gate, q, k, v } => (
                gate.forward(xs)?,
                q.forward(xs)?,
                k.forward(xs)?,
                v.forward(xs)?,
            ),
        };
        let heads = |t: Tensor, n: usize| -> Result<Tensor> {
            if q_len != 1 {
                t.reshape((b_sz, q_len, n, self.head_dim))?.transpose(1, 2)
            } else {
                t.reshape((b_sz, n, q_len, self.head_dim))
            }
        };
        let (q, k, v) = (
            heads(q, self.num_heads)?,
            heads(k, self.num_kv_heads)?,
            heads(v, self.num_kv_heads)?,
        );
        let positions = ctx
            .text_positions(q.device(), q_len)?
            .ok_or_else(|| inference_tensor::Error::msg("missing RoPE positions"))?;
        let (q, k) = self.rotary_emb.forward(&q, &k, positions)?;
        let tokens_first = matches!(attention_mask, AttentionMask::None)
            && (q_len == 1 || self.paged_attn.is_some());
        let attn_output = AttentionDispatch {
            paged_attn: self.paged_attn.as_ref(),
            paged_layer: ctx.paged_layer(slot),
            kv_cache,
            sdpa_params: &self.sdpa_params,
            flash_params: ctx.flash_params(),
        }
        .run(&q, &k, &v, attention_mask)?;
        let attn_output = if tokens_first {
            attn_output.reshape((b_sz, q_len, ()))?
        } else {
            attn_output.transpose(1, 2)?.reshape((b_sz, q_len, ()))?
        };
        let gate = inference_tensor::nn::ops::sigmoid(&gate.to_dtype(DType::F32)?)?
            .to_dtype(attn_output.dtype())?;
        self.o_proj.forward(&(attn_output * gate)?)
    }
}

enum HrmMlp {
    Fused(FusedGateUpMlp),
    Split(Mlp),
}

impl HrmMlp {
    fn new(
        cfg: &HrmTextConfig,
        vb: ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let has_fused = inference_nn::layers::contains_tensor_or_weight_source(
            &vb.pp("gate_up_proj"),
            "weight",
        );
        if has_fused {
            let qc = &cfg.quantization_config;
            Ok(Self::Fused(FusedGateUpMlp::new(
                vb,
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.hidden_act,
                |in_d, out_d, vb| inference_quant::linear_b(in_d, out_d, false, qc, vb),
            )?))
        } else {
            Ok(Self::Split(Mlp::new(
                vb,
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                cfg.hidden_act,
                comm,
            )?))
        }
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Fused(mlp) => mlp.forward(xs),
            Self::Split(mlp) => mlp.forward(xs),
        }
    }
}

struct HrmLayer {
    attn: HrmAttention,
    mlp: HrmMlp,
}

pub struct HrmTextModel {
    embed_tokens: Arc<dyn QuantMethod>,
    lm_head: Arc<dyn QuantMethod>,
    z_l_init: Tensor,
    embed_scale: f64,
    norm: RmsNorm,
    l_layers: Vec<HrmLayer>,
    h_layers: Vec<HrmLayer>,
    h_cycles: usize,
    l_cycles: usize,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl HrmTextModel {
    pub fn new(
        cfg: &HrmTextConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mapper = normal_loading_metadata.mapper;
        let device = normal_loading_metadata.real_device;
        let loading_isq = normal_loading_metadata.loading_isq;
        let dtype = vb.dtype();
        let lps = cfg.layers_per_stack();
        let total_slots = cfg.total_cache_slots();
        // Each physical layer serves multiple KV cache slots across cycles, so all slots must stay on one device.
        if (0..total_slots).any(|slot| {
            !mapper
                .device_for(slot, false)
                .unwrap_or(&device)
                .same_device(&device)
        }) {
            inference_tensor::bail!("a stack that loops over its layers runs on one device");
        }
        let vb_m = vb.pp("model");
        let embed_tokens = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(vb_m.pp("embed_tokens"), false),
            &cfg.quantization_config,
        )?;
        let lm_head = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            inference_quant::linear_b(
                cfg.hidden_size,
                cfg.vocab_size,
                false,
                &cfg.quantization_config,
                mapper.set_nm_device(vb.pp("lm_head"), loading_isq),
            )?
        };
        let z_l_init = mapper
            .set_nm_device(vb_m.clone(), false)
            .get_with_hints_dtype(cfg.hidden_size, "z_L_init", Default::default(), DType::F32)?;
        let norm = RmsNorm::from_w(
            Tensor::ones(cfg.hidden_size, dtype, &device)?,
            cfg.rms_norm_eps,
        )?;
        let rotary_emb = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta(),
            cfg.head_dim(),
            cfg.max_position_embeddings,
            &device,
            is_gptx,
            dtype,
        )?);
        let comm = mapper.get_comm_for(0)?;
        let build_stack = |stack_name: &str, base_idx: usize| -> Result<Vec<HrmLayer>> {
            let mut layers = Vec::with_capacity(lps);
            let vb_stack = vb_m.pp(stack_name).pp("layers");
            for i in 0..lps {
                let paged_attn = match attention_mechanism {
                    AttentionImplementation::Eager => None,
                    AttentionImplementation::PagedAttention => Some(PagedAttention::new(&device)?),
                };
                let vb_l = mapper.set_device(base_idx + i, vb_stack.pp(i), loading_isq);
                let attn = HrmAttention::new(cfg, vb_l.pp("attn"), rotary_emb.clone(), paged_attn)?;
                let mlp = HrmMlp::new(cfg, vb_l.pp("mlp"), &comm)?;
                layers.push(HrmLayer { attn, mlp });
            }
            Ok(layers)
        };
        let l_layers = build_stack("L_module", 0)?;
        let h_layers = build_stack("H_module", lps)?;
        let meta = ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: total_slots,
            hidden_size: cfg.hidden_size,
            num_kv_heads: cfg.num_kv_heads(),
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: None,
            k_head_dim: cfg.head_dim(),
            v_head_dim: cfg.head_dim(),
            kv_cache_layout: KvCacheLayout::Standard,
        };
        Ok(Self {
            embed_tokens,
            lm_head,
            z_l_init,
            embed_scale: cfg.embedding_scale(),
            norm,
            l_layers,
            h_layers,
            h_cycles: cfg.h_cycles,
            l_cycles: cfg.l_cycles,
            dtype,
            device,
            cache: EitherCache::Normal(NormalCache::new(total_slots, cfg.max_position_embeddings)),
            max_seq_len: cfg.max_position_embeddings,
            cfg: meta,
            _mapper: mapper,
        })
    }

    fn run_stack(
        &self,
        layers: &[HrmLayer],
        mut xs: Tensor,
        slot_base: usize,
        mask: &AttentionMask,
        cache: &mut [KvCache],
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        for (il, layer) in layers.iter().enumerate() {
            let slot = slot_base + il;
            let normed = self.norm.forward(&xs)?;
            let attn_out = layer
                .attn
                .forward(&normed, mask, &mut cache[slot], ctx, slot)?;
            xs = (xs + attn_out)?;
            let normed = self.norm.forward(&xs)?;
            let mlp_out = layer.mlp.forward(&normed)?;
            xs = (xs + mlp_out)?;
        }
        self.norm.forward(&xs)
    }
}

impl NormalModel for HrmTextModel {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let mut z_h =
            (self.embed_tokens.embedding_forward(input_ids, self.dtype)? * self.embed_scale)?;
        let mut z_l = self
            .z_l_init
            .to_device(z_h.device())?
            .to_dtype(self.dtype)?
            .broadcast_as(z_h.shape())?;
        let mut cache = self.cache.normal();
        let mask = CausalMasker.make_causal_mask(
            input_ids,
            &ctx.mask_cache(&cache.0),
            self.dtype,
            &CausalMaskConfig::default(),
        )?;
        let lps = self.l_layers.len();
        for h in 0..self.h_cycles {
            for l in 0..self.l_cycles {
                let slot_base = (h * (self.l_cycles + 1) + l) * lps;
                z_l = self.run_stack(
                    &self.l_layers,
                    (&z_h + &z_l)?,
                    slot_base,
                    &mask,
                    &mut cache.0,
                    ctx,
                )?;
            }
            let slot_base = (h * (self.l_cycles + 1) + self.l_cycles) * lps;
            z_h = self.run_stack(
                &self.h_layers,
                (&z_h + &z_l)?,
                slot_base,
                &mask,
                &mut cache.0,
                ctx,
            )?;
        }
        let xs = ctx.logits(&z_h)?;
        ctx.lm_head(&*self.lm_head, &xs)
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

impl IsqModel for HrmTextModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp("model").pp("embed_tokens").add(&self.embed_tokens);
        uvb.pp("model")
            .add_tensor("z_L_init", self.z_l_init.clone());
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for HrmTextModel {}
impl inference_nn::speculative::SpeculativeTargetMixin for HrmTextModel {}
