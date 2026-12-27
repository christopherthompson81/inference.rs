//! ISQ patterns, weight sizing and paged metadata shared by the DeepSeek-V2/V3 and GLM4-MoE(-Lite) loaders.

use super::*;

pub(super) const LM_HEAD: &str = r"lm_head\.(weight|bias)$";
pub(super) const STACKED_EXPERTS: &str =
    r"layers\.(\d+)\.mlp\.experts\.(gate_proj|up_proj|down_proj)\.weight$";
pub(super) const O_PROJ: &str = r"layers\.(\d+)\.self_attn\.o_proj\.(weight|bias)$";
pub(super) const MLA_ATTENTION: [&str; 3] = [
    r"layers\.(\d+)\.self_attn\.kv_a_proj_with_mqa\.(weight|bias)$",
    r"layers\.(\d+)\.self_attn\.(kv_b|k_b|v_b)_proj\.(weight|bias)$",
    O_PROJ,
];
pub(super) const Q_LORA: [&str; 2] = [
    r"layers\.(\d+)\.self_attn\.q_a_proj\.(weight|bias)$",
    r"layers\.(\d+)\.self_attn\.q_b_proj\.(weight|bias)$",
];
pub(super) const DSA_INDEXER: [&str; 3] = [
    r"layers\.(\d+)\.self_attn\.indexer\.wq_b\.(weight|bias)$",
    r"layers\.(\d+)\.self_attn\.indexer\.wk\.(weight|bias)$",
    r"layers\.(\d+)\.self_attn\.indexer\.weights_proj\.(weight|bias)$",
];
pub(super) const EH_PROJ: &str = r"layers\.(\d+)\.eh_proj\.(weight|bias)$";
pub(super) const Q_PROJ: &str = r"layers\.(\d+)\.self_attn\.q_proj\.(weight|bias)$";
const PROMOTED: [&str; 2] = [
    r"^model\.embed_tokens\.weight$",
    r"^lm_head\.(weight|bias)$",
];
const MOQE: [&str; 2] = [
    r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|bias)$",
    r"layers\.(\d+)\.mlp\.experts\.(gate_proj|up_proj|down_proj)\.weight$",
];

#[allow(clippy::large_enum_variant)]
pub(super) enum AttentionSizing {
    Mla {
        q_lora_rank: Option<usize>,
        q_head_dim: usize,
        kv_lora_rank: usize,
        qk_rope_head_dim: usize,
        v_head_dim: usize,
        attention_bias: bool,
        dsa: Option<crate::dsa::DsaConfig>,
        dsa_full_layers: Vec<bool>,
    },
    Gqa {
        num_kv_heads: usize,
        head_dim: usize,
        attention_bias: bool,
        qk_norm: bool,
    },
}

pub(super) struct MoeSizing {
    pub n_routed_experts: usize,
    pub moe_intermediate_size: usize,
    pub first_k_dense_replace: usize,
    pub moe_layer_freq: Option<usize>,
    pub shared_intermediate: Option<usize>,
    pub correction_bias: bool,
}

/// The layers that attend over a window, in a geometry of their own.
pub(super) struct WindowedSizing {
    pub layers: Vec<bool>,
    pub window: usize,
    /// The draft layer has a dense MLP and token embeddings of its own.
    pub standalone_draft: bool,
    pub num_attention_heads: usize,
    pub attention: AttentionSizing,
}

/// What the shared loader helpers read from one family config.
pub(super) struct FamilyLoaderSpec {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub mtp_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub num_kv_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    pub attention: AttentionSizing,
    pub windowed: Option<WindowedSizing>,
    /// Elements of every layer, at the weights' packing, that the other fields do not count.
    pub layer_extras: usize,
    pub moe: Option<MoeSizing>,
    // in order, ahead of the per-layer MLP patterns
    pub isq_head: Vec<&'static str>,
}

impl FamilyLoaderSpec {
    fn standalone_draft(&self) -> bool {
        self.windowed
            .as_ref()
            .is_some_and(|windowed| windowed.standalone_draft)
    }

    // The same rule as the model's is_moe_layer; config parsing rejects a zero frequency.
    fn moe_layer(&self, layer_idx: usize) -> Option<&MoeSizing> {
        let dense_draft = layer_idx >= self.num_hidden_layers && self.standalone_draft();
        self.moe.as_ref().filter(|moe| {
            !dense_draft
                && layer_idx >= moe.first_k_dense_replace
                && moe
                    .moe_layer_freq
                    .is_none_or(|freq| layer_idx.is_multiple_of(freq))
        })
    }

    pub fn promoted_isq_predicates() -> Result<Vec<Regex>> {
        isq_regexes(&PROMOTED)
    }

    pub fn isq_layer_regexes_moqe() -> Result<Vec<Regex>> {
        isq_regexes(&MOQE)
    }

    pub fn isq_layer_regexes(&self) -> Result<Vec<Regex>> {
        let mut data = isq_regexes(&self.isq_head)?;
        for layer_idx in 0..(self.num_hidden_layers + self.mtp_layers) {
            if let Some(moe) = self.moe_layer(layer_idx) {
                for i in 0..moe.n_routed_experts {
                    data.extend(isq_regexes(&[
                        format!(
                            r"layers\.{layer_idx}\.mlp\.experts\.{i}\.gate_proj\.(weight|bias)$"
                        ),
                        format!(r"layers\.{layer_idx}\.mlp\.experts\.{i}\.up_proj\.(weight|bias)$"),
                        format!(
                            r"layers\.{layer_idx}\.mlp\.experts\.{i}\.down_proj\.(weight|bias)$"
                        ),
                    ])?);
                }
                if moe.shared_intermediate.is_some() {
                    data.extend(isq_regexes(&[
                        format!(
                            r"layers\.{layer_idx}\.mlp\.shared_experts\.gate_proj\.(weight|bias)$"
                        ),
                        format!(
                            r"layers\.{layer_idx}\.mlp\.shared_experts\.up_proj\.(weight|bias)$"
                        ),
                        format!(
                            r"layers\.{layer_idx}\.mlp\.shared_experts\.down_proj\.(weight|bias)$"
                        ),
                    ])?);
                }
            } else {
                data.extend(isq_regexes(&[
                    format!(r"layers\.{layer_idx}\.mlp\.gate_proj\.(weight|bias)$"),
                    format!(r"layers\.{layer_idx}\.mlp\.up_proj\.(weight|bias)$"),
                    format!(r"layers\.{layer_idx}\.mlp\.down_proj\.(weight|bias)$"),
                ])?);
            }
        }
        Ok(data)
    }

    pub fn non_mapped_size_in_bytes(
        &self,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
    ) -> Result<usize> {
        let ends = standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: self.hidden_size,
                vocab_size: self.vocab_size,
                tie_word_embeddings: self.tie_word_embeddings,
            },
            quantization,
            dtype,
            weight_pack_factor,
        )?;
        Ok(ends + self.draft_bytes(dtype, weight_pack_factor))
    }

    fn draft_bytes(&self, dtype: DType, weight_pack_factor: inference_quant::PackFactor) -> usize {
        let h = self.hidden_size;
        let mtp_idx = self.num_hidden_layers;
        let mtp_elems =
            self.attention_elems_with_dsa(mtp_idx, self.draft_has_indexer(), weight_pack_factor)
                + self.layer_extras / weight_pack_factor
                + self.mlp_elems(mtp_idx, weight_pack_factor)
                + 2 * h * h / weight_pack_factor
                + 5 * h
                + self.vocab_size * h * usize::from(self.standalone_draft());
        self.mtp_layers * mtp_elems * dtype.size_in_bytes()
    }

    // the DSA schedule goes past the stack only for a draft layer with an indexer of its own
    fn draft_has_indexer(&self) -> bool {
        matches!(&self.attention, AttentionSizing::Mla { dsa_full_layers, .. }
            if dsa_full_layers.get(self.num_hidden_layers) == Some(&true))
    }

    pub(super) fn attention_elems(
        &self,
        layer_idx: usize,
        weight_pack_factor: inference_quant::PackFactor,
    ) -> usize {
        self.attention_elems_with_dsa(layer_idx, true, weight_pack_factor)
    }

    fn attention_elems_with_dsa(
        &self,
        layer_idx: usize,
        include_dsa: bool,
        weight_pack_factor: inference_quant::PackFactor,
    ) -> usize {
        let h = self.hidden_size;
        let (heads, attention) = match &self.windowed {
            Some(windowed) if windowed.layers.get(layer_idx) == Some(&true) => {
                (windowed.num_attention_heads, &windowed.attention)
            }
            _ => (self.num_attention_heads, &self.attention),
        };
        match attention {
            AttentionSizing::Mla {
                q_lora_rank,
                q_head_dim,
                kv_lora_rank,
                qk_rope_head_dim,
                v_head_dim,
                attention_bias,
                dsa,
                dsa_full_layers,
            } => {
                let q_proj = match *q_lora_rank {
                    Some(lora_rank) => {
                        let a = h * lora_rank / weight_pack_factor;
                        let norm = lora_rank;
                        let b = (heads * q_head_dim) * lora_rank / weight_pack_factor;
                        a + norm + b
                    }
                    None => (heads * q_head_dim) * h / weight_pack_factor,
                };
                let kv_a_proj_with_mqa = h * (kv_lora_rank + qk_rope_head_dim) / weight_pack_factor
                    + bias_if!(*attention_bias, kv_lora_rank + qk_rope_head_dim);
                let kv_a_layernorm = *kv_lora_rank;
                let kv_b_proj = kv_lora_rank * heads * (q_head_dim - qk_rope_head_dim + v_head_dim)
                    / weight_pack_factor;
                let o_proj =
                    heads * v_head_dim * h / weight_pack_factor + bias_if!(*attention_bias, h);
                let layer_is_full =
                    include_dsa && dsa_full_layers.get(layer_idx).copied().unwrap_or(true);
                let dsa_elems = dsa.filter(|_| layer_is_full).map_or(0, |dsa| {
                    let wq_b = q_lora_rank.unwrap_or(0) * dsa.index_n_heads * dsa.index_head_dim
                        / weight_pack_factor;
                    let wk = h * dsa.index_head_dim / weight_pack_factor;
                    let k_norm = 2 * dsa.index_head_dim;
                    let weights_proj = h * dsa.index_n_heads / weight_pack_factor;
                    let kpool = if dsa.uses_kpool() {
                        h * dsa.index_head_dim / weight_pack_factor
                            + dsa.index_kpool * dsa.index_head_dim
                    } else {
                        0
                    };
                    wq_b + wk + k_norm + weights_proj + kpool
                });
                q_proj + kv_a_layernorm + kv_a_proj_with_mqa + kv_b_proj + o_proj + dsa_elems
            }
            AttentionSizing::Gqa {
                num_kv_heads,
                head_dim,
                attention_bias,
                qk_norm,
            } => {
                let q_proj = h * heads * head_dim / weight_pack_factor
                    + bias_if!(*attention_bias, heads * head_dim);
                let k_proj = h * num_kv_heads * head_dim / weight_pack_factor
                    + bias_if!(*attention_bias, num_kv_heads * head_dim);
                let v_proj = h * num_kv_heads * head_dim / weight_pack_factor
                    + bias_if!(*attention_bias, num_kv_heads * head_dim);
                let o_proj = heads * head_dim * h / weight_pack_factor;
                let qk_norm = if *qk_norm { head_dim * 2 } else { 0 };
                q_proj + k_proj + v_proj + o_proj + qk_norm
            }
        }
    }

    pub(super) fn mlp_elems(
        &self,
        layer_idx: usize,
        weight_pack_factor: inference_quant::PackFactor,
    ) -> usize {
        let h = self.hidden_size;
        match self.moe_layer(layer_idx) {
            Some(moe) => {
                let n = moe.n_routed_experts;
                let i = moe.moe_intermediate_size;
                let gate_proj = h * i / weight_pack_factor * n;
                let up_proj = h * i / weight_pack_factor * n;
                let down_proj = i * h / weight_pack_factor * n;
                let shared_experts = moe.shared_intermediate.map_or(0, |s| {
                    h * s / weight_pack_factor
                        + h * s / weight_pack_factor
                        + s * h / weight_pack_factor
                });
                let gate_weight = n * h;
                let e_score_correction_bias = if moe.correction_bias { n } else { 0 };
                gate_proj
                    + up_proj
                    + down_proj
                    + shared_experts
                    + gate_weight
                    + e_score_correction_bias
            }
            None => {
                let i = self.intermediate_size;
                h * i / weight_pack_factor + h * i / weight_pack_factor + i * h / weight_pack_factor
            }
        }
    }

    pub fn layer_sizes_in_bytes(
        &self,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
    ) -> Vec<usize> {
        (0..self.num_hidden_layers)
            .map(|layer| self.layer_elems(layer, weight_pack_factor) * dtype.size_in_bytes())
            .collect()
    }

    /// KV planning sizes a paged cache, so MLA reports what the model does under paged attention on CUDA.
    pub fn model_config(&self) -> Box<dyn ModelConfigLike> {
        let metadata = self.metadata();
        let base: Arc<dyn ModelConfigLike + Send + Sync> = match &self.windowed {
            Some(windowed) => Arc::new(self.windowed_metadata(windowed, metadata)),
            None => Arc::new(metadata),
        };
        if let AttentionSizing::Mla {
            dsa: Some(dsa),
            dsa_full_layers,
            ..
        } = &self.attention
        {
            let full_count = if dsa_full_layers.is_empty() {
                self.num_hidden_layers
            } else {
                (0..self.num_hidden_layers.max(dsa_full_layers.len()))
                    .filter(|&i| dsa_full_layers.get(i).copied().unwrap_or(true))
                    .count()
            };
            if full_count > 0 {
                return Box::new(
                    inference_nn::paged_attention::AuxiliaryPagedKvCacheConfig::new(
                        base,
                        dsa.auxiliary_paged_layers(full_count),
                    ),
                );
            }
        }
        match &self.windowed {
            Some(windowed) => Box::new(self.windowed_metadata(windowed, self.metadata())),
            None => Box::new(self.metadata()),
        }
    }

    // a windowed layer keeps the K/V of its window, not latents
    fn windowed_metadata(
        &self,
        windowed: &WindowedSizing,
        base: ModelConfigMetadata,
    ) -> crate::paged_attention::WindowedModelConfig {
        let head_dim = match windowed.attention {
            AttentionSizing::Mla { q_head_dim, .. } => q_head_dim,
            AttentionSizing::Gqa { head_dim, .. } => head_dim,
        };
        let window = Some(windowed.window);
        let own = ModelConfigMetadata {
            num_kv_heads: windowed.num_attention_heads,
            num_attn_heads: windowed.num_attention_heads,
            sliding_window: window,
            k_head_dim: head_dim,
            v_head_dim: head_dim,
            kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            ..base.clone()
        };
        let layers = windowed.layers.iter().take(self.num_hidden_layers);
        crate::paged_attention::WindowedModelConfig {
            base: ModelConfigMetadata {
                sliding_window: window,
                ..base
            },
            windowed: Some(own),
            windowed_tail: self.mtp_layers > 0
                && windowed.layers.get(self.num_hidden_layers) == Some(&true),
            layer_windows: layers.map(|&slides| window.filter(|_| slides)).collect(),
            prefix_features: None,
        }
    }

    pub(super) fn metadata(&self) -> ModelConfigMetadata {
        let (v_head_dim, kv_cache_layout) = match self.attention {
            AttentionSizing::Mla {
                q_head_dim,
                kv_lora_rank,
                qk_rope_head_dim,
                ..
            } => (
                q_head_dim,
                if qk_rope_head_dim > 0 && crate::mla::uses_mla_paged_cache(true, true) {
                    crate::paged_attention::KvCacheLayout::Mla {
                        kv_lora_rank,
                        kpe_head_dim: qk_rope_head_dim,
                    }
                } else {
                    crate::paged_attention::KvCacheLayout::Standard
                },
            ),
            AttentionSizing::Gqa { .. } => (
                self.v_head_dim,
                crate::paged_attention::KvCacheLayout::Standard,
            ),
        };
        ModelConfigMetadata {
            max_seq_len: self.max_position_embeddings,
            num_layers: self.num_hidden_layers + self.mtp_layers,
            hidden_size: self.hidden_size,
            num_kv_heads: self.num_kv_heads,
            num_attn_heads: self.num_attention_heads,
            sliding_window: None,
            k_head_dim: self.k_head_dim,
            v_head_dim,
            kv_cache_layout,
        }
    }
}

impl TextLayerShape for FamilyLoaderSpec {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn elems(&self, weight_pack_factor: inference_quant::PackFactor) -> usize {
        self.layer_elems(0, weight_pack_factor)
    }

    fn layer_elems(&self, layer: usize, weight_pack_factor: inference_quant::PackFactor) -> usize {
        2 * self.hidden_size
            + self.attention_elems(layer, weight_pack_factor)
            + self.mlp_elems(layer, weight_pack_factor)
            + self.layer_extras / weight_pack_factor
    }

    fn beside_bytes(&self, dtype: DType, weight_pack_factor: inference_quant::PackFactor) -> usize {
        self.draft_bytes(dtype, weight_pack_factor)
    }

    fn projections(&self) -> Vec<String> {
        let mut projections = vec![
            format!(r"self_attn\.({})", self.attention_projections()),
            format!(r"mlp\.({})", self.mlp_projections()),
        ];
        if self.mtp_layers > 0 {
            projections.push("eh_proj".to_string());
        }
        projections
    }

    fn attention_projections(&self) -> &'static str {
        match self.attention {
            AttentionSizing::Mla { .. } => {
                "q_proj|q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|k_b_proj|v_b_proj|o_proj|g_proj|\
                 indexer\\.wq_b|indexer\\.wk|indexer\\.weights_proj"
            }
            AttentionSizing::Gqa { .. } => "q_proj|k_proj|v_proj|o_proj",
        }
    }

    fn mlp_projections(&self) -> &'static str {
        r"(?:(?:shared_experts|experts|experts\.\d+)\.)?(?:gate_proj|up_proj|down_proj)"
    }

    fn model_config(&self, _num_layers: usize, _max_seq_len: usize) -> ModelConfigMetadata {
        self.metadata()
    }

    fn paged_config(&self, _num_layers: usize, _max_seq_len: usize) -> Box<dyn ModelConfigLike> {
        self.model_config()
    }
}

/// Implements `IsqModelLoader` and `DeviceMappedModelLoader` for a loader with a `spec(config)` function.
macro_rules! family_loader {
    ($loader:ty) => {
        impl IsqModelLoader for $loader {
            fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
                FamilyLoaderSpec::promoted_isq_predicates()
            }
            fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
                Self::spec(config)?.isq_layer_regexes()
            }
            fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
                self.isq_layer_regexes(config)
            }
            fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
                FamilyLoaderSpec::isq_layer_regexes_moqe()
            }
            fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
                self.isq_layer_regexes_moqe(config)
            }
        }

        impl DeviceMappedModelLoader for $loader {
            fn non_mapped_size_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
                quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
                _matformer_config: Option<&MatformerSliceConfig>,
            ) -> Result<usize> {
                Self::spec(config)?.non_mapped_size_in_bytes(
                    dtype,
                    weight_pack_factor,
                    quantization,
                )
            }
            fn layer_sizes_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
                _matformer_config: Option<&MatformerSliceConfig>,
            ) -> Result<Vec<usize>> {
                Ok(Self::spec(config)?.layer_sizes_in_bytes(dtype, weight_pack_factor))
            }
            fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
                Ok(Self::spec(config)?.model_config())
            }
        }
    };
}
pub(super) use family_loader;

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    // shared experts are moe_intermediate_size * n_shared_experts wide, as in HF
    const DS2_PLAIN_Q: [usize; 5] = [22336, 44864, 44864, 44864, 44864];
    const DS3_LORA_Q: [usize; 5] = [21376, 43904, 43904, 43904, 43904];
    // noaux_tc loads an `e_score_correction_bias` of n_routed_experts floats per MoE layer
    const DS3_NOAUX_TC: [usize; 5] = [21376, 43936, 43936, 43936, 43936];
    const LITE: [usize; 5] = [21376, 43936, 43936, 43936, 43936];
    const GLM: [usize; 5] = [15936, 38496, 38496, 38496, 38496];
    const PACK_FACTOR: inference_quant::PackFactor = inference_quant::PackFactor::new(2, 1);

    fn deepseek(q_lora_rank: Option<usize>) -> Value {
        json!({
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "moe_intermediate_size": 16,
            "num_hidden_layers": 5, "num_attention_heads": 4, "n_shared_experts": 2,
            "n_routed_experts": 8, "routed_scaling_factor": 2.5, "num_experts_per_tok": 2,
            "moe_layer_freq": 1, "first_k_dense_replace": 1, "hidden_act": "silu",
            "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "tie_word_embeddings": false,
            "rope_theta": 10000.0, "rope_scaling": null, "attention_bias": false,
            "q_lora_rank": q_lora_rank, "qk_rope_head_dim": 8, "kv_lora_rank": 16, "v_head_dim": 16,
            "qk_nope_head_dim": 8, "n_group": 4, "topk_group": 2,
        })
    }

    fn glm() -> Value {
        json!({
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "moe_intermediate_size": 16,
            "num_hidden_layers": 5, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
            "partial_rotary_factor": 0.5, "use_qk_norm": true, "attention_bias": true,
            "q_lora_rank": 16, "kv_lora_rank": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8,
            "v_head_dim": 16, "n_routed_experts": 8, "n_shared_experts": 2, "num_experts_per_tok": 2,
            "first_k_dense_replace": 1, "routed_scaling_factor": 2.5, "n_group": 4, "topk_group": 2,
            "moe_layer_freq": 1, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "max_position_embeddings": 64, "hidden_act": "silu", "tie_word_embeddings": false,
        })
    }

    fn sizes(loader: &dyn DeviceMappedModelLoader, config: &Value) -> Result<Vec<usize>> {
        loader.layer_sizes_in_bytes(&config.to_string(), DType::F32, PACK_FACTOR, None)
    }

    #[test]
    fn layer_sizes_are_pinned() -> Result<()> {
        assert_eq!(sizes(&DeepSeekV2Loader, &deepseek(None))?, DS2_PLAIN_Q);
        assert_eq!(sizes(&DeepSeekV3Loader, &deepseek(Some(16)))?, DS3_LORA_Q);
        let mut noaux_tc = deepseek(Some(16));
        noaux_tc["topk_method"] = json!("noaux_tc");
        assert_eq!(sizes(&DeepSeekV3Loader, &noaux_tc)?, DS3_NOAUX_TC);
        assert_eq!(sizes(&GLM4MoeLiteLoader, &glm())?, LITE);
        assert_eq!(sizes(&GLM4MoeLoader, &glm())?, GLM);
        Ok(())
    }

    // paged KV planning reads the loader's metadata, which must describe the latent cache the model keeps on CUDA
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    #[test]
    fn mla_loader_metadata_describes_the_paged_latent_cache() -> Result<()> {
        let meta = DeepSeekV3Loader.model_config(&deepseek(Some(16)).to_string())?;
        assert!(matches!(
            meta.kv_cache_layout(),
            crate::paged_attention::KvCacheLayout::Mla {
                kv_lora_rank: 16,
                kpe_head_dim: 8
            }
        ));
        assert_eq!(meta.v_head_dim(), meta.k_head_dim());
        Ok(())
    }

    // the latent cache needs the CUDA MLA kernels, so a model on a CPU device keeps per-head K/V even when paged
    #[test]
    fn mla_paged_layout_needs_a_cuda_device() -> Result<()> {
        use crate::deepseek_family::{FamilyAttention, MlaAttention};
        let cfg = crate::deepseek::DeepSeekConfig::from_json(&deepseek(Some(16)).to_string())?;
        let meta = MlaAttention::model_metadata(
            &cfg.family(crate::deepseek::DeepSeekVersion::V3),
            &AttentionImplementation::PagedAttention,
            &inference_tensor::Device::Cpu,
            1,
        );
        assert!(matches!(
            meta.kv_cache_layout,
            crate::paged_attention::KvCacheLayout::Standard
        ));
        Ok(())
    }
}
