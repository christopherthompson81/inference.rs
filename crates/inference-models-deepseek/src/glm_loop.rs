//! GLM-5.4 (`GlmLoopForConditionalGeneration` / `glm-loop`): GLM-MoE-DSA with a 2-cycle looped
//! middle region (`loop_prelude_layers`, `loop_layers`, `loop_coda_layers`), learned `loop_gate`
//! residual blending per cycle, and two-bank (Pass 1 sparse-indexed MLA + Pass 2 SWA) attention.

use std::collections::HashMap;
use std::sync::Arc;

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, DeviceLocation, Module, Result, Tensor};

use crate::amoe::{AnyMoeBaseModelMixin, AnyMoeLoraTarget, MlpLayer};
use crate::attention::AttentionMask;
use crate::decoder::{LayerAttention, LayerFfn};
use crate::deepseek_family::{FamilyAttention, LayerCtx, MlaAttention, Moe, MoeOrMlp};
use crate::device_map::{DeviceMappedMask, DeviceMapper};
use crate::dsa::DsaSharedState;
use crate::glm_moe_dsa::GlmMoeDsaConfig;
use crate::kv_cache::{EitherCache, KvCache, NormalCache};
use crate::layers::{
    CausalMaskConfig, CausalMasker, DeepSeekV2RopeConfig, DeepSeekV2RotaryEmbedding, Mlp, RmsNorm,
    embedding,
};
use crate::model::{
    BlockDiffusionMixin, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel,
};
use crate::paged_attention::{
    AttentionImplementation, AuxiliaryPagedKvCacheConfig, ModelConfigLike, ModelConfigMetadata,
    PagedAttention,
};
use crate::speculative::SpeculativeTargetMixin;
use crate::utils::progress::NiceProgressBar;
use crate::utils::unvarbuilder::UnVarBuilder;

#[derive(inference_json::FromJson, Clone, Debug)]
struct GlmLoopFields {
    pub loop_prelude_layers: usize,
    pub loop_layers: usize,
    pub loop_coda_layers: usize,
    #[serde(default = "default_loop_cycles")]
    pub loop_cycles: usize,
    pub loop_swa_window: usize,
}

fn default_loop_cycles() -> usize {
    2
}

#[derive(Clone, Debug)]
pub struct GlmLoopConfig {
    pub text: GlmMoeDsaConfig,
    pub loop_prelude_layers: usize,
    pub loop_layers: usize,
    pub loop_coda_layers: usize,
    pub loop_cycles: usize,
    pub loop_swa_window: usize,
}

impl GlmLoopConfig {
    /// Parses either a flat GLM-Loop config or a conditional-generation wrapper with `text_config`.
    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        let raw: serde_json::Value = serde_json::from_str(json)?;
        let merged_text = match raw
            .get("text_config")
            .and_then(serde_json::Value::as_object)
        {
            Some(tc) => {
                let mut map = tc.clone();
                if let Some(root) = raw.as_object() {
                    for (k, v) in root {
                        if k != "text_config" && !map.contains_key(k) {
                            map.insert(k.clone(), v.clone());
                        }
                    }
                }
                serde_json::Value::Object(map)
            }
            None => raw.clone(),
        };
        let text_str = serde_json::to_string(&merged_text)?;
        let text = GlmMoeDsaConfig::from_json(&text_str)?;
        let fields: GlmLoopFields =
            inference_json::from_str(&text_str).map_err(serde::de::Error::custom)?;

        let n_phys = text.num_hidden_layers;
        if fields.loop_cycles != 2 {
            return Err(serde::de::Error::custom(format!(
                "GLM-Loop requires loop_cycles == 2, got {}",
                fields.loop_cycles
            )));
        }
        if fields.loop_layers == 0
            || fields.loop_prelude_layers + fields.loop_layers + fields.loop_coda_layers != n_phys
        {
            return Err(serde::de::Error::custom(format!(
                "Inconsistent GLM-Loop layer counts: prelude={} + loop={} + coda={} != {}",
                fields.loop_prelude_layers, fields.loop_layers, fields.loop_coda_layers, n_phys
            )));
        }
        if fields.loop_swa_window == 0 {
            return Err(serde::de::Error::custom(
                "GLM-Loop requires loop_swa_window > 0",
            ));
        }
        Ok(Self {
            text,
            loop_prelude_layers: fields.loop_prelude_layers,
            loop_layers: fields.loop_layers,
            loop_coda_layers: fields.loop_coda_layers,
            loop_cycles: fields.loop_cycles,
            loop_swa_window: fields.loop_swa_window,
        })
    }

    pub fn loop_start(&self) -> usize {
        self.loop_prelude_layers
    }

    pub fn loop_end(&self) -> usize {
        self.loop_prelude_layers + self.loop_layers
    }

    pub fn total_kv_layers(&self) -> usize {
        self.text.num_hidden_layers + self.loop_layers
    }
}

struct LoopGate {
    weight: Tensor,
    bias: Tensor,
}

impl LoopGate {
    fn load(vb: &ShardedVarBuilder, hidden_size: usize, name: &str) -> Result<Self> {
        let vb_gate = if vb.pp("model").pp(name).contains_tensor("weight") {
            vb.pp("model").pp(name)
        } else {
            vb.pp(name)
        };
        let weight = vb_gate.get((1, hidden_size), "weight")?;
        let bias = vb_gate.get(1, "bias")?;
        Ok(Self { weight, bias })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let x_f32 = xs.to_dtype(DType::F32)?;
        let variance = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_rms = (variance + f64::from(f32::EPSILON))?.sqrt()?.recip()?;
        let norm = x_f32.broadcast_mul(&inv_rms)?;
        let w = self.weight.to_device(xs.device())?.to_dtype(DType::F32)?;
        let b = self.bias.to_device(xs.device())?.to_dtype(DType::F32)?;
        let logits = norm.broadcast_matmul(&w.t()?)?.broadcast_add(&b)?;
        inference_tensor::nn::ops::sigmoid(&logits)?.to_dtype(xs.dtype())
    }
}

struct GlmLoopLayer {
    input_layernorm: RmsNorm,
    self_attn: MlaAttention,
    post_attention_layernorm: RmsNorm,
    mlp: MoeOrMlp,
}

impl GlmLoopLayer {
    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: &AttentionMask,
        kv_cache: &mut KvCache,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let residual = xs;
        let hidden = self.input_layernorm.forward(xs)?;
        let attn = self.self_attn.forward(
            &hidden,
            attention_mask,
            Some(kv_cache),
            ctx,
            layer_idx,
            None,
        )?;
        let xs = (residual + attn)?;
        let residual = &xs;
        let hidden = self.post_attention_layernorm.forward(&xs)?;
        let mlp = self.mlp.forward(&hidden)?;
        residual + mlp
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_second_pass(
        &self,
        xs: &Tensor,
        full_mask: &AttentionMask,
        base_kv_cache: &KvCache,
        swa_kv_cache: &mut KvCache,
        ctx: &mut ModelForwardContext<'_>,
        base_layer_idx: usize,
        swa_layer_idx: usize,
        saved_selection: &crate::dsa::DsaSharedSelection,
        swa_window: usize,
    ) -> Result<Tensor> {
        let residual = xs;
        let hidden = self.input_layernorm.forward(xs)?;
        let attn = self.self_attn.forward_loop_second_pass(
            &hidden,
            full_mask,
            base_kv_cache,
            swa_kv_cache,
            ctx,
            base_layer_idx,
            swa_layer_idx,
            saved_selection,
            swa_window,
        )?;
        let xs = (residual + attn)?;
        let residual = &xs;
        let hidden = self.post_attention_layernorm.forward(&xs)?;
        let mlp = self.mlp.forward(&hidden)?;
        residual + mlp
    }
}

pub struct GlmLoopModel {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<GlmLoopLayer>,
    loop_gates: [LoopGate; 2],
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    cache: EitherCache,
    dsa_shared: Arc<DsaSharedState>,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    cfg: ModelConfigMetadata,
    model_config: Arc<dyn ModelConfigLike + Send + Sync>,
    loop_start: usize,
    loop_end: usize,
    loop_swa_window: usize,
    max_seq_len: usize,
    device: Device,
    dtype: DType,
}

impl GlmLoopModel {
    pub fn new(
        cfg: &GlmLoopConfig,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let family = cfg.text.family();
        let real_device = normal_loading_metadata.real_device.clone();
        let dtype = vb.dtype();
        let mapper = normal_loading_metadata.mapper;
        let loading_isq = normal_loading_metadata.loading_isq;
        let n_phys = family.num_hidden_layers;
        let total_kv_layers = cfg.total_kv_layers();

        let vb_m = if vb.pp("model").pp("embed_tokens").contains_tensor("weight") {
            vb.pp("model")
        } else {
            vb.clone()
        };

        let embed_tokens = embedding(
            family.vocab_size,
            family.hidden_size,
            mapper.set_nm_device(vb_m.pp("embed_tokens"), false),
            &family.quantization_config,
        )?;
        let norm = RmsNorm::new(
            family.hidden_size,
            family.rms_norm_eps,
            mapper.set_nm_device(vb_m.pp("norm"), false),
        )?;
        let lm_head = if !family.tie_word_embeddings {
            ReplicatedLayer::new(
                family.hidden_size,
                family.vocab_size,
                &family.quantization_config,
                false,
                mapper.set_nm_device(vb.pp("lm_head"), loading_isq),
            )?
        } else {
            embed_tokens.clone()
        };

        let loop_gate_0 = LoopGate::load(
            &mapper.set_nm_device(vb.clone(), false),
            family.hidden_size,
            "loop_region_gate_1_0",
        )?;
        let loop_gate_1 = LoopGate::load(
            &mapper.set_nm_device(vb.clone(), false),
            family.hidden_size,
            "loop_region_gate_1_1",
        )?;

        let mut ropes: HashMap<DeviceLocation, Arc<DeepSeekV2RotaryEmbedding>> = HashMap::new();
        let rope_cfg = DeepSeekV2RopeConfig {
            rope_scaling: family.attn.rope_scaling.clone(),
            max_position_embeddings: family.max_position_embeddings,
            rope_theta: family.attn.rope_theta,
            qk_rope_head_dim: family.attn.qk_rope_head_dim,
            half_split: family.attn.half_split_rope,
        };
        for layer_idx in 0..n_phys {
            let dev = mapper.device_for(layer_idx, false).unwrap_or(&real_device);
            if let std::collections::hash_map::Entry::Vacant(e) = ropes.entry(dev.location()) {
                e.insert(Arc::new(DeepSeekV2RotaryEmbedding::new(
                    &rope_cfg, dtype, dev,
                )?));
            }
        }

        let dsa_shared = Arc::new(DsaSharedState::default());
        let dsa_full = &family.attn.dsa_full_layers;
        let vb_l = vb_m.pp("layers");
        let mut layers = Vec::with_capacity(n_phys);
        let mut full_seen = 0usize;
        for layer_idx in NiceProgressBar::<_, 'b'>(
            0..n_phys,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        ) {
            let dev = mapper.device_for(layer_idx, false).unwrap_or(&real_device);
            let comm = mapper.get_comm_for(layer_idx)?;
            let vb_layer = vb_l.pp(layer_idx);
            let is_full = dsa_full.get(layer_idx).copied().unwrap_or(true);
            let aux_idx = if is_full {
                let idx = total_kv_layers + full_seen;
                full_seen += 1;
                Some(idx)
            } else {
                None
            };
            let ctx = LayerCtx {
                cfg: &family,
                mapper: &*mapper,
                layer_idx,
                loading_isq,
                comm: &comm,
                dsa_shared: Some(&dsa_shared),
                dsa_aux_layer_idx: aux_idx,
            };
            let rotary_emb = ropes
                .get(&dev.location())
                .expect("No RoPE for device location")
                .clone();
            let paged_attn = match attention_mechanism {
                AttentionImplementation::Eager => None,
                AttentionImplementation::PagedAttention => Some(PagedAttention::new(dev)?),
            };
            let self_attn =
                MlaAttention::load(&ctx, Some(rotary_emb), vb_layer.pp("self_attn"), paged_attn)?;
            let input_layernorm = RmsNorm::new(
                family.hidden_size,
                family.rms_norm_eps,
                mapper.set_device(layer_idx, vb_layer.pp("input_layernorm"), false),
            )?;
            let post_attention_layernorm = RmsNorm::new(
                family.hidden_size,
                family.rms_norm_eps,
                mapper.set_device(layer_idx, vb_layer.pp("post_attention_layernorm"), false),
            )?;
            let mlp = if family.is_moe_layer(layer_idx) {
                MoeOrMlp::Moe(Box::new(Moe::new(
                    &ctx,
                    vb_layer.pp("mlp"),
                    real_device.clone(),
                )?))
            } else {
                MoeOrMlp::Mlp(Mlp::new(
                    mapper.set_device(layer_idx, vb_layer.pp("mlp"), loading_isq),
                    family.hidden_size,
                    family.intermediate_size,
                    &family.quantization_config,
                    family.hidden_act,
                    &comm,
                )?)
            };
            layers.push(GlmLoopLayer {
                input_layernorm,
                self_attn,
                post_attention_layernorm,
                mlp,
            });
        }

        let world_size = mapper.get_comm_for(0)?.world_size();
        let mut metadata =
            MlaAttention::model_metadata(&family, &attention_mechanism, &real_device, world_size);
        metadata.num_layers = total_kv_layers;
        let model_config: Arc<dyn ModelConfigLike + Send + Sync> =
            match MlaAttention::auxiliary_paged_layers(&family) {
                Some(aux) => Arc::new(AuxiliaryPagedKvCacheConfig::new(
                    Arc::new(metadata.clone()),
                    aux,
                )),
                None => Arc::new(metadata.clone()),
            };

        let cache = EitherCache::Normal(NormalCache::new(
            total_kv_layers,
            family.max_position_embeddings,
        ));

        Ok(Self {
            embed_tokens,
            layers,
            loop_gates: [loop_gate_0, loop_gate_1],
            norm,
            lm_head,
            cache,
            dsa_shared,
            mapper,
            cfg: metadata,
            model_config,
            loop_start: cfg.loop_start(),
            loop_end: cfg.loop_end(),
            loop_swa_window: cfg.loop_swa_window,
            max_seq_len: family.max_position_embeddings,
            device: real_device,
            dtype,
        })
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let mut x = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        let n_phys = self.layers.len();
        let mut cache = self.cache.normal();
        let mask_cache = ctx.mask_cache(&cache.0);
        let full_mask = CausalMasker.make_causal_mask(
            input_ids,
            &mask_cache,
            x.dtype(),
            &CausalMaskConfig::default(),
        )?;
        let full_mapped = DeviceMappedMask::new(full_mask, &*self.mapper)?;

        // 1. Prelude layers (0..loop_start)
        for il in 0..self.loop_start {
            x = self.mapper.map(x, il)?;
            let mask = full_mapped.get(x.device());
            x = self.layers[il].forward(&x, &mask, &mut cache.0[il], ctx, il)?;
        }

        // 2. Looped region — Pass 1 (loop_start..loop_end)
        let width = self.loop_end - self.loop_start;
        let cycle0_input = x.clone();
        let beta0 = self.loop_gates[0].forward(&cycle0_input)?;
        let mut loop_selections = Vec::with_capacity(width);
        for il in self.loop_start..self.loop_end {
            x = self.mapper.map(x, il)?;
            let mask = full_mapped.get(x.device());
            x = self.layers[il].forward(&x, &mask, &mut cache.0[il], ctx, il)?;
            loop_selections.push(self.dsa_shared.get()?);
        }
        let c0 = cycle0_input.to_device(x.device())?;
        let b0 = beta0.to_device(x.device())?;
        x = (&c0 + (&x - &c0)?.broadcast_mul(&b0)?)?;

        // 3. Looped region — Pass 2 (reusing weights + Pass 1 top-k, writing SWA bank at n_phys + offset)
        let cycle1_input = x.clone();
        let beta1 = self.loop_gates[1].forward(&cycle1_input)?;
        for (offset, il) in (self.loop_start..self.loop_end).enumerate() {
            let swa_slot = n_phys + offset;
            x = self.mapper.map(x, il)?;
            let mask = full_mapped.get(x.device());
            let (first_bank, second_bank) = cache.0.split_at_mut(n_phys);
            let base_kv = &first_bank[il];
            let swa_kv = &mut second_bank[offset];
            x = self.layers[il].forward_second_pass(
                &x,
                &mask,
                base_kv,
                swa_kv,
                ctx,
                il,
                swa_slot,
                &loop_selections[offset],
                self.loop_swa_window,
            )?;
        }
        let c1 = cycle1_input.to_device(x.device())?;
        let b1 = beta1.to_device(x.device())?;
        x = (&c1 + (&x - &c1)?.broadcast_mul(&b1)?)?;

        // 4. Coda layers (loop_end..n_phys)
        for il in self.loop_end..n_phys {
            x = self.mapper.map(x, il)?;
            let mask = full_mapped.get(x.device());
            x = self.layers[il].forward(&x, &mask, &mut cache.0[il], ctx, il)?;
        }

        let x = self.mapper.cast_nm_device(&x, false)?;
        let x = self.norm.forward(&x)?;
        let x = ctx.logits(&x)?;
        ctx.lm_head(&*self.lm_head, &x)
    }
}

impl IsqModel for GlmLoopModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");
        uvb_m.pp("embed_tokens").add(&self.embed_tokens);
        uvb_m.pp("norm").add(&self.norm);
        uvb_m
            .pp("loop_region_gate_1_0")
            .add_tensor("weight", self.loop_gates[0].weight.clone());
        uvb_m
            .pp("loop_region_gate_1_0")
            .add_tensor("bias", self.loop_gates[0].bias.clone());
        uvb_m
            .pp("loop_region_gate_1_1")
            .add_tensor("weight", self.loop_gates[1].weight.clone());
        uvb_m
            .pp("loop_region_gate_1_1")
            .add_tensor("bias", self.loop_gates[1].bias.clone());
        for (idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_m.pp("layers").pp(idx);
            uvb_l.pp("input_layernorm").add(&layer.input_layernorm);
            uvb_l
                .pp("post_attention_layernorm")
                .add(&layer.post_attention_layernorm);
            layer.self_attn.add_residual(&uvb_l.pp("self_attn"));
            layer.mlp.add_residual(&uvb_l.pp("mlp"));
        }
        uvb.to_safetensors()
    }
}

impl NormalModel for GlmLoopModel {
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
        self.model_config.clone()
    }

    fn supports_packed_prefill(&self) -> bool {
        false
    }
}

impl SpeculativeTargetMixin for GlmLoopModel {}
impl BlockDiffusionMixin for GlmLoopModel {}

impl AnyMoeBaseModelMixin for GlmLoopModel {
    fn get_mlps(&self) -> Vec<&dyn MlpLayer> {
        Vec::new()
    }

    fn get_mlps_mut(&mut self) -> Vec<&mut Box<dyn MlpLayer>> {
        Vec::new()
    }

    fn amoe_lora_targets(&self) -> &'static [AnyMoeLoraTarget] {
        &[]
    }

    fn amoe_fine_tuned_expert(
        &self,
        _layer: usize,
        _base: &dyn MlpLayer,
        _vb: ShardedVarBuilder,
    ) -> Result<Box<dyn MlpLayer>> {
        inference_tensor::bail!("AnyMoE is not supported for GlmLoopModel")
    }

    fn amoe_supported(&self) -> bool {
        false
    }
}
