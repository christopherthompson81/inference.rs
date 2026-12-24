//! Loader traits read off a [`DecoderSpec`], for a model whose config says no more than its spec.
//!
//! [`decoder_loader!`](crate::decoder_loader) implements them for a loader from its config's `from_json` and `decoder_spec`.

use anyhow::Result;
use inference_quant::PackFactor;
use inference_tensor::DType;
use regex::Regex;

use super::{
    AutoDeviceMapQuantization, DecoderLayerShape, MlpShape, isq_regexes,
    language_model_pack_factors, moe_prompt_activation_bytes_per_token,
};
use crate::{
    decoder::{DecoderSpec, MlpKind, MoeSpec},
    moe::ExpertProjNames,
    paged_attention::{ModelConfigMetadata, WindowedModelConfig},
};

const O_PROJ: &str = "o_proj";
const LM_HEAD: &str = "lm_head";

/// Implements the loader traits of `$loader` through `$config`'s `from_json` and `decoder_spec`.
#[macro_export]
macro_rules! decoder_loader {
    ($loader:ident, $config:ty) => {
        impl $loader {
            fn spec(config: &str) -> anyhow::Result<$crate::decoder::DecoderSpec> {
                Ok(<$config>::from_json(config)?.decoder_spec()?)
            }
        }

        impl $crate::loaders::NormalModelLoader for $loader {
            fn load(
                &self,
                config: &str,
                vb: inference_quant::ShardedVarBuilder,
                metadata: $crate::model::NormalLoadingMetadata,
                attention: $crate::paged_attention::AttentionImplementation,
            ) -> anyhow::Result<Box<dyn $crate::model::NormalModel + Send + Sync>> {
                let is_gptx = self.is_gptx_for(config, &metadata)?;
                Ok(Box::new(<$crate::decoder::CausalLm>::new(
                    &Self::spec(config)?,
                    vb,
                    is_gptx,
                    metadata,
                    attention,
                )?))
            }

            fn get_config_repr(&self, config: &str) -> anyhow::Result<Box<dyn std::fmt::Debug>> {
                Ok(Box::new(<$config>::from_json(config)?))
            }
        }

        impl $crate::loaders::IsqModelLoader for $loader {
            fn promoted_isq_predicates(&self, config: &str) -> anyhow::Result<Vec<regex::Regex>> {
                $crate::loaders::spec_promoted_isq(&Self::spec(config)?)
            }

            fn isq_layer_regexes(&self, config: &str) -> anyhow::Result<Vec<regex::Regex>> {
                $crate::loaders::spec_layer_isq(&Self::spec(config)?)
            }

            fn immediate_isq_predicates(&self, config: &str) -> anyhow::Result<Vec<regex::Regex>> {
                self.isq_layer_regexes(config)
            }

            fn isq_layer_regexes_moqe(&self, config: &str) -> anyhow::Result<Vec<regex::Regex>> {
                $crate::loaders::spec_expert_isq(&Self::spec(config)?)
            }

            fn immediate_isq_predicates_moqe(
                &self,
                config: &str,
            ) -> anyhow::Result<Vec<regex::Regex>> {
                self.isq_layer_regexes_moqe(config)
            }
        }

        impl $crate::loaders::DeviceMappedModelLoader for $loader {
            fn non_mapped_size_in_bytes(
                &self,
                config: &str,
                dtype: inference_tensor::DType,
                pack: inference_quant::PackFactor,
                quantization: Option<&$crate::loaders::AutoDeviceMapQuantization<'_>>,
                _matformer: Option<&$crate::matformer::MatformerSliceConfig>,
            ) -> anyhow::Result<usize> {
                $crate::loaders::spec_non_mapped_bytes(
                    &Self::spec(config)?,
                    dtype,
                    pack,
                    quantization,
                )
            }

            fn layer_sizes_in_bytes(
                &self,
                config: &str,
                dtype: inference_tensor::DType,
                pack: inference_quant::PackFactor,
                _matformer: Option<&$crate::matformer::MatformerSliceConfig>,
            ) -> anyhow::Result<Vec<usize>> {
                Ok($crate::loaders::spec_layer_bytes(
                    &Self::spec(config)?,
                    dtype,
                    pack,
                ))
            }

            fn prompt_activation_bytes_per_token(
                &self,
                config: &str,
            ) -> anyhow::Result<Option<usize>> {
                Ok($crate::loaders::spec_prompt_bytes_per_token(&Self::spec(
                    config,
                )?))
            }

            fn model_config(
                &self,
                config: &str,
            ) -> anyhow::Result<Box<dyn $crate::paged_attention::ModelConfigLike>> {
                Ok(Box::new($crate::loaders::spec_model_config(&Self::spec(
                    config,
                )?)))
            }
        }
    };
}

fn embeddings(spec: &DecoderSpec) -> String {
    let names = spec.module_names;
    format!("{}.{}", names.model, names.embed_tokens)
}

fn any_of(names: ExpertProjNames) -> String {
    format!("{}|{}|{}", names.gate, names.up, names.down)
}

pub fn spec_promoted_isq(spec: &DecoderSpec) -> Result<Vec<Regex>> {
    isq_regexes(&[
        format!(r"^{}\.weight$", regex::escape(&embeddings(spec))),
        format!(r"^{LM_HEAD}\.(weight|bias)$"),
    ])
}

fn expert_patterns(spec: &DecoderSpec) -> Vec<String> {
    let Some(moe) = &spec.moe else {
        return Vec::new();
    };
    let (ffn, names) = (moe.name, any_of(moe.expert_names));
    std::iter::once("experts")
        .chain(spec.group_experts.map(|group| group.name))
        .flat_map(|experts| {
            [
                format!(r"layers\.(\d+)\.{ffn}\.{experts}\.(\d+)\.({names})\.(weight|bias)$"),
                format!(
                    r"layers\.(\d+)\.{ffn}\.{experts}\.(gate_up_proj|gate_proj|up_proj|down_proj)(\.weight)?$"
                ),
            ]
        })
        .collect()
}

/// The expert stacks alone, for a MoE-experts-only ISQ.
pub fn spec_expert_isq(spec: &DecoderSpec) -> Result<Vec<Regex>> {
    isq_regexes(&expert_patterns(spec))
}

pub fn spec_layer_isq(spec: &DecoderSpec) -> Result<Vec<Regex>> {
    let names = spec.module_names;
    let mut attention = match spec.fused_qkv {
        true => vec![names.qkv_proj],
        false => vec!["q_proj", "k_proj", "v_proj"],
    };
    attention.push(spec.o_proj_name.unwrap_or(O_PROJ));
    attention.extend(spec.output_gate.map(|gate| gate.proj));
    let mut patterns = vec![
        format!(r"{LM_HEAD}\.(weight|bias)$"),
        format!(
            r"layers\.(\d+)\.{}\.({})\.(weight|bias)$",
            names.self_attn,
            attention.join("|")
        ),
        format!(
            r"layers\.(\d+)\.{}\.({})\.(weight|bias)$",
            names.ffn,
            any_of(names.mlp)
        ),
    ];
    if spec.value_experts.is_some() {
        patterns.push(format!(
            r"layers\.(\d+)\.{}\.v_experts(\.\d+)?\.weight$",
            names.self_attn
        ));
    }
    if let Some((moe, shared)) = spec
        .moe
        .as_ref()
        .and_then(|moe| Some((moe, moe.shared_expert?)))
    {
        patterns.push(format!(
            r"layers\.(\d+)\.{}\.{}\.({})\.(weight|bias)$",
            moe.name,
            shared.name,
            any_of(ExpertProjNames::DEFAULT)
        ));
    }
    patterns.extend(expert_patterns(spec));
    isq_regexes(&patterns)
}

pub fn spec_non_mapped_bytes(
    spec: &DecoderSpec,
    dtype: DType,
    pack: PackFactor,
    quantization: Option<&AutoDeviceMapQuantization<'_>>,
) -> Result<usize> {
    let tied = spec.tie_word_embeddings;
    let (embed_pack, head_pack) = language_model_pack_factors(
        quantization,
        &format!("{}.weight", embeddings(spec)),
        &format!("{LM_HEAD}.weight"),
        tied,
        dtype,
        pack,
    )?;
    let rows = spec.hidden_size * spec.vocab_size;
    let head = if tied { 0 } else { rows / head_pack };
    Ok((rows / embed_pack + head + spec.hidden_size) * dtype.size_in_bytes())
}

fn is_moe(spec: &DecoderSpec, layer: usize) -> Option<&MoeSpec> {
    spec.moe
        .as_ref()
        .filter(|moe| !moe.dense_layers.contains(&layer))
}

fn layer_shape(spec: &DecoderSpec, layer: usize) -> DecoderLayerShape {
    let intermediate_size = match is_moe(spec, layer) {
        Some(moe) => {
            moe.num_experts * moe.intermediate_size
                + moe
                    .shared_expert
                    .map_or(0, |shared| shared.intermediate_size)
        }
        None => spec.intermediate_size,
    };
    let names = spec.norm_names;
    DecoderLayerShape {
        hidden_size: spec.hidden_size,
        num_attention_heads: match spec.local_heads {
            Some(heads) if spec.layer_windows[layer].is_some() => heads,
            _ => spec.num_heads,
        },
        num_key_value_heads: spec.num_kv_heads,
        head_dim: spec.head_dim,
        qkv_bias: spec.qkv_bias,
        o_bias: spec.o_bias,
        qk_norm: spec.qk_norm.is_some(),
        norms: [names.input, names.pre_ffn, names.post_attn, names.post_ffn]
            .iter()
            .flatten()
            .count(),
        mlp: match spec.mlp {
            MlpKind::Plain { bias, .. } => MlpShape::Plain {
                intermediate_size,
                bias,
            },
            _ => MlpShape::Gated { intermediate_size },
        },
    }
}

pub fn spec_layer_bytes(spec: &DecoderSpec, dtype: DType, pack: PackFactor) -> Vec<usize> {
    let hidden = spec.hidden_size;
    (0..spec.num_layers())
        .map(|layer| {
            let shape = layer_shape(spec, layer);
            let mut elems = shape.elems(pack);
            let mut f32_elems = 0;
            if let Some(gate) = spec.output_gate {
                let width = match gate.per_head {
                    true => shape.num_attention_heads,
                    false => shape.num_attention_heads * shape.head_dim,
                };
                elems += hidden * width / pack;
            }
            if let Some(moe) = is_moe(spec, layer) {
                f32_elems += moe.num_experts * (hidden + 1);
                if let Some(group) = spec.group_experts {
                    let experts = moe.num_experts / group.group;
                    elems += 3 * experts * hidden * group.intermediate_size / pack;
                }
                if let Some(values) = spec.value_experts {
                    // one projection of them is in the shape already
                    let kv = spec.num_kv_heads * spec.head_dim;
                    elems += values.num_experts.saturating_sub(1) * hidden * kv / pack;
                    f32_elems += values.num_experts * (hidden + 1);
                }
            }
            elems * dtype.size_in_bytes() + f32_elems * DType::F32.size_in_bytes()
        })
        .collect()
}

pub fn spec_prompt_bytes_per_token(spec: &DecoderSpec) -> Option<usize> {
    let moe = spec.moe.as_ref()?;
    Some(moe_prompt_activation_bytes_per_token(
        moe.routing.experts_per_token(),
        spec.hidden_size,
        moe.intermediate_size,
        spec.hidden_size,
    ))
}

pub fn spec_model_config(spec: &DecoderSpec) -> WindowedModelConfig {
    let shape = DecoderLayerShape {
        num_attention_heads: spec.num_heads,
        ..layer_shape(spec, 0)
    };
    let mut config = shape.windowed_model_config(
        spec.num_layers(),
        spec.max_position_embeddings,
        spec.layer_windows.clone(),
    );
    config.windowed = spec.local_heads.map(|heads| ModelConfigMetadata {
        num_attn_heads: heads,
        ..config.base.clone()
    });
    config
}
