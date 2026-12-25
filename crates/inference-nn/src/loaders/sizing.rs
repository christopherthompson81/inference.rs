use anyhow::Result;
use inference_quant::{IsqType, QuantizedWeightSource};
use inference_tensor::DType;

use crate::topology::Topology;

// Bytes a prompt token takes in an MoE prefill chunk, per input or intermediate value of each routed expert and per
// hidden value of the residual stream's temporaries: fit to peak memory over 512-8192 token chunks of Qwen3.6-35B-A3B
// and Qwen3.8-Flash-Next with offloaded experts; Nemotron 3 Super (latent experts) lands within 3% of it
const PROMPT_ROUTED_INPUT_BYTES: usize = 6;
const PROMPT_ROUTED_INTERMEDIATE_BYTES: usize = 16;
const PROMPT_RESIDUAL_HIDDEN_BYTES: usize = 40;

#[macro_export]
macro_rules! bias_if {
    ($cond:expr, $size:expr) => {
        if $cond { $size } else { 0 }
    };
}

#[derive(Clone, Copy)]
pub struct AutoDeviceMapQuantization<'a> {
    source: AutoDeviceMapQuantizationSource<'a>,
    topology: Option<&'a Topology>,
}

#[derive(Clone, Copy)]
enum AutoDeviceMapQuantizationSource<'a> {
    Isq(Option<IsqType>),
    WeightSource(&'a dyn QuantizedWeightSource),
}

impl<'a> AutoDeviceMapQuantization<'a> {
    pub fn isq(isq: Option<IsqType>, topology: Option<&'a Topology>) -> Self {
        Self {
            source: AutoDeviceMapQuantizationSource::Isq(isq),
            topology,
        }
    }

    pub fn weight_source(source: &'a dyn QuantizedWeightSource) -> Self {
        Self {
            source: AutoDeviceMapQuantizationSource::WeightSource(source),
            topology: None,
        }
    }

    pub fn weight_source_with_topology(
        source: &'a dyn QuantizedWeightSource,
        topology: Option<&'a Topology>,
    ) -> Self {
        Self {
            source: AutoDeviceMapQuantizationSource::WeightSource(source),
            topology,
        }
    }

    /// Whether the weights come quantized from a GGUF or UQFF file.
    pub fn reads_a_source(&self) -> bool {
        matches!(
            self.source,
            AutoDeviceMapQuantizationSource::WeightSource(_)
        )
    }

    #[cfg(test)]
    fn unpromoted_pack_factor_for(
        &self,
        name: &str,
        dtype: DType,
        fallback: inference_quant::PackFactor,
    ) -> Result<inference_quant::PackFactor> {
        self.pack_factor_for_candidates(&[name], dtype, fallback, false)
    }

    pub fn promoted_pack_factor_for(
        &self,
        name: &str,
        dtype: DType,
        fallback: inference_quant::PackFactor,
    ) -> Result<inference_quant::PackFactor> {
        self.pack_factor_for_candidates(&[name], dtype, fallback, true)
    }

    pub fn conservative_pack_factor(
        &self,
        dtype: DType,
        fallback: inference_quant::PackFactor,
    ) -> inference_quant::PackFactor {
        let topology_pack_factors = self.topology.into_iter().flat_map(|topology| {
            topology
                .layers
                .iter()
                .filter_map(|entry| entry.as_ref().and_then(|entry| entry.isq))
                .chain(topology.patterns.iter().filter_map(|(_, entry)| entry.isq))
        });
        topology_pack_factors.fold(fallback, |factor, ty| factor.min(ty.pack_factor(dtype)))
    }

    pub fn conservative_moqe_pack_factor(
        &self,
        dtype: DType,
        source_pack_factor: inference_quant::PackFactor,
        target: IsqType,
    ) -> inference_quant::PackFactor {
        self.conservative_pack_factor(dtype, source_pack_factor.min(target.pack_factor(dtype)))
    }

    fn pack_factor_for_candidates(
        &self,
        names: &[&str],
        dtype: DType,
        fallback: inference_quant::PackFactor,
        promote_default: bool,
    ) -> Result<inference_quant::PackFactor> {
        let topology_ty = names.iter().find_map(|name| {
            self.topology
                .and_then(|topology| topology.match_for_name(name))
                .and_then(|topology| topology.isq)
        });
        match self.source {
            AutoDeviceMapQuantizationSource::WeightSource(source) => {
                if let Some(ty) = topology_ty {
                    return Ok(ty.pack_factor(dtype));
                }
                for name in names {
                    if let Some(pack_factor) = source.pack_factor_for(name, dtype)? {
                        return Ok(pack_factor);
                    }
                }
                Ok(inference_quant::PackFactor::ONE)
            }
            AutoDeviceMapQuantizationSource::Isq(default) => {
                let ty = topology_ty.or_else(|| {
                    default.map(|ty| {
                        if promote_default {
                            ty.promote_for_sensitive_tensor()
                        } else {
                            ty
                        }
                    })
                });
                Ok(ty.map(|ty| ty.pack_factor(dtype)).unwrap_or(fallback))
            }
        }
    }
}

pub fn promoted_tensor_pack_factor(
    quantization: Option<&AutoDeviceMapQuantization<'_>>,
    name: &str,
    dtype: DType,
    fallback: inference_quant::PackFactor,
) -> Result<inference_quant::PackFactor> {
    quantization.map_or(Ok(fallback), |quantization| {
        quantization.promoted_pack_factor_for(name, dtype, fallback)
    })
}

pub fn tied_promoted_tensor_pack_factor(
    quantization: Option<&AutoDeviceMapQuantization<'_>>,
    embedding_name: &str,
    legacy_head_name: &str,
    dtype: DType,
    fallback: inference_quant::PackFactor,
) -> Result<inference_quant::PackFactor> {
    quantization.map_or(Ok(fallback), |quantization| match quantization.source {
        AutoDeviceMapQuantizationSource::WeightSource(_) => quantization
            .pack_factor_for_candidates(&[embedding_name, legacy_head_name], dtype, fallback, true),
        AutoDeviceMapQuantizationSource::Isq(_) => {
            quantization.promoted_pack_factor_for(embedding_name, dtype, fallback)
        }
    })
}

pub struct LanguageModelEnds {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub tie_word_embeddings: bool,
}

/// Embeddings, untied LM head and final norm, the non-mapped weights of a plain decoder.
pub fn standard_non_mapped_size_in_bytes(
    ends: LanguageModelEnds,
    quantization: Option<&AutoDeviceMapQuantization<'_>>,
    dtype: DType,
    weight_pack_factor: inference_quant::PackFactor,
) -> Result<usize> {
    let LanguageModelEnds {
        hidden_size,
        vocab_size,
        tie_word_embeddings,
    } = ends;
    let (embed_tokens_pack_factor, lm_head_pack_factor) = language_model_pack_factors(
        quantization,
        "model.embed_tokens.weight",
        "lm_head.weight",
        tie_word_embeddings,
        dtype,
        weight_pack_factor,
    )?;
    let embed_tokens = hidden_size * vocab_size / embed_tokens_pack_factor;
    let lm_head = if tie_word_embeddings {
        0
    } else {
        hidden_size * vocab_size / lm_head_pack_factor
    };
    Ok((embed_tokens + lm_head + hidden_size) * dtype.size_in_bytes())
}

pub fn language_model_pack_factors(
    quantization: Option<&AutoDeviceMapQuantization<'_>>,
    embedding_name: &str,
    head_name: &str,
    tied: bool,
    dtype: DType,
    fallback: inference_quant::PackFactor,
) -> Result<(inference_quant::PackFactor, inference_quant::PackFactor)> {
    let embedding = if tied {
        tied_promoted_tensor_pack_factor(quantization, embedding_name, head_name, dtype, fallback)?
    } else {
        promoted_tensor_pack_factor(quantization, embedding_name, dtype, fallback)?
    };
    let head = promoted_tensor_pack_factor(quantization, head_name, dtype, fallback)?;
    Ok((embedding, head))
}

pub fn language_model_pack_factors_with_aliases(
    quantization: Option<&AutoDeviceMapQuantization<'_>>,
    embedding_names: &[&str],
    head_names: &[&str],
    tied: bool,
    dtype: DType,
    fallback: inference_quant::PackFactor,
) -> Result<(inference_quant::PackFactor, inference_quant::PackFactor)> {
    let embedding = quantization.map_or(Ok(fallback), |quantization| {
        if tied
            && matches!(
                quantization.source,
                AutoDeviceMapQuantizationSource::WeightSource(_)
            )
        {
            let mut candidates = embedding_names.to_vec();
            candidates.extend_from_slice(head_names);
            quantization.pack_factor_for_candidates(&candidates, dtype, fallback, true)
        } else {
            quantization.pack_factor_for_candidates(embedding_names, dtype, fallback, true)
        }
    })?;
    let head = quantization.map_or(Ok(fallback), |quantization| {
        quantization.pack_factor_for_candidates(head_names, dtype, fallback, true)
    })?;
    Ok((embedding, head))
}

/// A decoder layer's MLP, as the device map sizes it.
#[derive(Clone, Copy, Debug)]
pub enum MlpShape {
    /// gate, up and down projections (SwiGLU and friends), stored split or as one `gate_up_proj`.
    Gated { intermediate_size: usize },
    /// an up and a down projection (`c_fc`/`c_proj`, `fc1`/`fc2`).
    Plain {
        intermediate_size: usize,
        bias: bool,
    },
}

/// One standard decoder layer: hidden-size norms, q/k/v/o attention and an MLP, with the model's own head dim.
#[derive(Clone, Copy, Debug)]
pub struct DecoderLayerShape {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub qkv_bias: bool,
    pub o_bias: bool,
    pub qk_norm: bool,
    /// Hidden-size norm vectors per layer: 2 for pre-attention and pre-MLP, 4 with post-norms or LayerNorm biases.
    pub norms: usize,
    pub mlp: MlpShape,
}

impl DecoderLayerShape {
    /// Elements of one layer; matrices shrink by `weight_pack_factor`, biases and norms do not.
    pub fn elems(&self, weight_pack_factor: inference_quant::PackFactor) -> usize {
        let h = self.hidden_size;
        let q = self.num_attention_heads * self.head_dim;
        let kv = self.num_key_value_heads * self.head_dim;
        // each matrix packs on its own, as the layers are quantized one by one
        let packed = |rows: usize, cols: usize| rows * cols / weight_pack_factor;
        let attention = packed(h, q)
            + 2 * packed(h, kv)
            + packed(q, h)
            + bias_if!(self.qkv_bias, q + 2 * kv)
            + bias_if!(self.o_bias, h)
            + bias_if!(self.qk_norm, 2 * self.head_dim);
        let mlp = match self.mlp {
            MlpShape::Gated { intermediate_size } => 3 * packed(h, intermediate_size),
            MlpShape::Plain {
                intermediate_size,
                bias,
            } => 2 * packed(h, intermediate_size) + bias_if!(bias, intermediate_size + h),
        };
        self.norms * h + attention + mlp
    }

    pub fn layer_sizes_in_bytes(
        &self,
        num_layers: usize,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
    ) -> Vec<usize> {
        vec![self.elems(weight_pack_factor) * dtype.size_in_bytes(); num_layers]
    }

    /// The paged-KV metadata of a model made of these layers, so sizing and KV planning share one head dim.
    pub fn model_config(
        &self,
        num_layers: usize,
        max_seq_len: usize,
        sliding_window: Option<usize>,
    ) -> crate::paged_attention::ModelConfigMetadata {
        crate::paged_attention::ModelConfigMetadata {
            max_seq_len,
            num_layers,
            hidden_size: self.hidden_size,
            num_kv_heads: self.num_key_value_heads,
            num_attn_heads: self.num_attention_heads,
            sliding_window,
            k_head_dim: self.head_dim,
            v_head_dim: self.head_dim,
            kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
        }
    }

    /// [`Self::model_config`] with each layer's attention window, so the sliding ones can keep a window-sized pool.
    pub fn windowed_model_config(
        &self,
        num_layers: usize,
        max_seq_len: usize,
        layer_windows: Vec<Option<usize>>,
    ) -> crate::paged_attention::WindowedModelConfig {
        let sliding_window = layer_windows.iter().flatten().next().copied();
        crate::paged_attention::WindowedModelConfig {
            windowed: None,
            windowed_tail: false,
            base: self.model_config(num_layers, max_seq_len, sliding_window),
            layer_windows,
            prefix_features: None,
        }
    }
}

// A dense model's prefill bytes a token: the most peak memory a token took over 512-4096 token chunks of Qwen3.5 0.8B,
// 9B and 27B (135, 266 and 397 KB against intermediate sizes 3584, 12288 and 17408), covered by base plus slope
const PROMPT_DENSE_BASE_BYTES: usize = 66 * 1024;
const PROMPT_DENSE_INTERMEDIATE_BYTES: usize = 19;

/// Activation bytes a prompt token adds to a dense model's prefill chunk, for an MLP of `intermediate` values.
pub fn dense_prompt_activation_bytes_per_token(intermediate: usize) -> usize {
    PROMPT_DENSE_BASE_BYTES + PROMPT_DENSE_INTERMEDIATE_BYTES * intermediate
}

/// Activation bytes a prompt token adds to an MoE prefill chunk, for `top_k` routed experts that take `expert_input`
/// values (the hidden size, or a latent MoE's latent size) through `expert_intermediate`.
pub fn moe_prompt_activation_bytes_per_token(
    top_k: usize,
    expert_input: usize,
    expert_intermediate: usize,
    hidden: usize,
) -> usize {
    let routed = PROMPT_ROUTED_INPUT_BYTES * expert_input
        + PROMPT_ROUTED_INTERMEDIATE_BYTES * expert_intermediate;
    top_k * routed + PROMPT_RESIDUAL_HIDDEN_BYTES * hidden
}

#[cfg(test)]
mod tests {
    use inference_quant::QuantizedWeightSource;
    use inference_tensor::Device;

    use super::*;

    struct PackFactorWeightSource(inference_quant::PackFactor);

    impl QuantizedWeightSource for PackFactorWeightSource {
        fn contains(&self, _name: &str) -> bool {
            true
        }

        fn load_linear(
            &self,
            _key: &str,
            _device: &Device,
            _shard: inference_quant::Shard,
        ) -> inference_tensor::Result<Option<std::sync::Arc<dyn inference_quant::QuantMethod>>>
        {
            unreachable!()
        }

        fn load_optional_tensor(
            &self,
            _name: &str,
            _device: &Device,
        ) -> inference_tensor::Result<Option<inference_tensor::Tensor>> {
            unreachable!()
        }

        fn shard_alignment(&self, _key: &str) -> inference_tensor::Result<usize> {
            Ok(1)
        }

        fn pack_factor(
            &self,
            _dtype: DType,
        ) -> inference_tensor::Result<inference_quant::PackFactor> {
            Ok(self.0)
        }

        fn pack_factor_for(
            &self,
            _key: &str,
            _dtype: DType,
        ) -> inference_tensor::Result<Option<inference_quant::PackFactor>> {
            Ok(Some(self.0))
        }
    }

    const EMBEDDING: &str = "model.embed_tokens.weight";
    const HEAD: &str = "lm_head.weight";

    #[test]
    fn explicit_promotion_and_topology_overrides_resolve_in_estimates() -> Result<()> {
        let dtype = DType::BF16;
        for (default, sensitive) in [
            (IsqType::AFQ4, IsqType::AFQ6),
            (IsqType::Q4K, IsqType::Q6K),
            (IsqType::Q5K, IsqType::Q8_0),
            (IsqType::Q6K, IsqType::Q8_0),
        ] {
            let automatic = AutoDeviceMapQuantization::isq(Some(default), None);
            assert_eq!(
                automatic.promoted_pack_factor_for(
                    EMBEDDING,
                    dtype,
                    inference_quant::PackFactor::ONE
                )?,
                sensitive.pack_factor(dtype),
                "{default}"
            );
            assert_eq!(
                automatic.unpromoted_pack_factor_for(
                    EMBEDDING,
                    dtype,
                    inference_quant::PackFactor::ONE
                )?,
                default.pack_factor(dtype),
                "{default}"
            );
            assert_eq!(
                automatic.unpromoted_pack_factor_for(
                    "model.layers.0.mlp.down_proj.weight",
                    dtype,
                    inference_quant::PackFactor::ONE,
                )?,
                default.pack_factor(dtype),
                "{default}"
            );
        }

        let topology = Topology::from_str(
            "'/^model\\.embed_tokens\\.weight$/':\n  isq: Q2K\n'/^lm_head\\.weight$/':\n  isq: Q8_0\n",
        )?;
        let overridden = AutoDeviceMapQuantization::isq(Some(IsqType::Q4K), Some(&topology));
        assert_eq!(
            overridden.unpromoted_pack_factor_for(
                EMBEDDING,
                dtype,
                inference_quant::PackFactor::ONE
            )?,
            IsqType::Q2K.pack_factor(dtype)
        );
        assert_eq!(
            overridden.unpromoted_pack_factor_for(HEAD, dtype, inference_quant::PackFactor::ONE)?,
            IsqType::Q8_0.pack_factor(dtype)
        );
        assert_eq!(
            tied_promoted_tensor_pack_factor(
                Some(&overridden),
                EMBEDDING,
                HEAD,
                dtype,
                inference_quant::PackFactor::ONE,
            )?,
            IsqType::Q2K.pack_factor(dtype)
        );
        Ok(())
    }

    #[test]
    fn topology_only_quantization_uses_fallback_for_unmatched_tensors() -> Result<()> {
        let dtype = DType::BF16;
        let topology = Topology::from_str("'/^model\\.embed_tokens\\.weight$/':\n  isq: AFQ8\n")?;
        let quantization = AutoDeviceMapQuantization::isq(None, Some(&topology));
        assert_eq!(
            quantization.unpromoted_pack_factor_for(
                EMBEDDING,
                dtype,
                inference_quant::PackFactor::ONE
            )?,
            IsqType::AFQ8.pack_factor(dtype)
        );
        assert_eq!(
            quantization.unpromoted_pack_factor_for(
                HEAD,
                dtype,
                inference_quant::PackFactor::from(3)
            )?,
            inference_quant::PackFactor::from(3)
        );
        Ok(())
    }

    #[test]
    fn topology_pack_factor_is_conservative_for_mapped_layers() -> Result<()> {
        let dtype = DType::BF16;
        let topology = Topology::from_str("'0':\n  isq: Q8_0\n")?;
        let quantization = AutoDeviceMapQuantization::isq(Some(IsqType::Q2K), Some(&topology));
        assert_eq!(
            quantization.conservative_pack_factor(dtype, IsqType::Q2K.pack_factor(dtype)),
            IsqType::Q8_0.pack_factor(dtype)
        );
        Ok(())
    }

    #[test]
    fn topology_isq_overlays_prepared_weight_source_sizing() -> Result<()> {
        let dtype = DType::BF16;
        let source = PackFactorWeightSource(IsqType::Q2K.pack_factor(dtype));
        let topology = Topology::from_str("'/^model\\.embed_tokens\\.weight$/':\n  isq: Q8_0\n")?;
        let quantization =
            AutoDeviceMapQuantization::weight_source_with_topology(&source, Some(&topology));

        assert_eq!(
            quantization.promoted_pack_factor_for(
                EMBEDDING,
                dtype,
                IsqType::Q2K.pack_factor(dtype),
            )?,
            IsqType::Q8_0.pack_factor(dtype)
        );
        assert_eq!(
            quantization.conservative_pack_factor(dtype, source.pack_factor(dtype)?),
            IsqType::Q8_0.pack_factor(dtype)
        );
        Ok(())
    }

    #[test]
    fn moqe_sizing_keeps_source_precision_for_the_unquantized_trunk() -> Result<()> {
        let dtype = DType::BF16;
        let source_factor = IsqType::Q4K.pack_factor(dtype);
        let source = PackFactorWeightSource(source_factor);
        let prepared = AutoDeviceMapQuantization::weight_source(&source);
        assert_eq!(
            prepared.conservative_moqe_pack_factor(dtype, source_factor, IsqType::Q2K),
            source_factor.min(IsqType::Q2K.pack_factor(dtype))
        );

        let checkpoint = AutoDeviceMapQuantization::isq(None, None);
        assert_eq!(
            checkpoint.conservative_moqe_pack_factor(
                dtype,
                inference_quant::PackFactor::ONE,
                IsqType::Q2K
            ),
            inference_quant::PackFactor::ONE
        );
        Ok(())
    }

    const HIDDEN: usize = 64;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 32;
    const INTERMEDIATE: usize = 96;

    fn llama_like() -> DecoderLayerShape {
        DecoderLayerShape {
            hidden_size: HIDDEN,
            num_attention_heads: HEADS,
            num_key_value_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            qkv_bias: false,
            o_bias: false,
            qk_norm: false,
            norms: 2,
            mlp: MlpShape::Gated {
                intermediate_size: INTERMEDIATE,
            },
        }
    }

    #[test]
    fn decoder_layer_elems_count_each_tensor_once() {
        let (q, kv) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
        let matrices = HIDDEN * q * 2 + HIDDEN * kv * 2 + 3 * HIDDEN * INTERMEDIATE;
        assert_eq!(
            llama_like().elems(inference_quant::PackFactor::ONE),
            2 * HIDDEN + matrices
        );
        assert_eq!(
            llama_like().elems(inference_quant::PackFactor::from(2)),
            2 * HIDDEN + matrices / 2
        );
        let biased = DecoderLayerShape {
            qkv_bias: true,
            o_bias: true,
            qk_norm: true,
            norms: 4,
            mlp: MlpShape::Plain {
                intermediate_size: INTERMEDIATE,
                bias: true,
            },
            ..llama_like()
        };
        let plain = HIDDEN * q * 2 + HIDDEN * kv * 2 + 2 * HIDDEN * INTERMEDIATE;
        let extras = (q + 2 * kv) + HIDDEN + 2 * HEAD_DIM + INTERMEDIATE + HIDDEN;
        assert_eq!(
            biased.elems(inference_quant::PackFactor::ONE),
            4 * HIDDEN + plain + extras
        );
    }

    #[test]
    fn decoder_model_config_reports_the_layer_head_dim() {
        let cfg = llama_like().model_config(3, 128, Some(16));
        assert_eq!((cfg.k_head_dim, cfg.v_head_dim), (HEAD_DIM, HEAD_DIM));
        assert_eq!(
            (cfg.num_kv_heads, cfg.num_attn_heads, cfg.num_layers),
            (KV_HEADS, HEADS, 3)
        );
    }
}
