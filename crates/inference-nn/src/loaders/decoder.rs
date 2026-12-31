//! Loader traits read off a [`DecoderSpec`], for a model whose config says no more than its spec.
//!
//! [`decoder_loader!`](crate::decoder_loader) implements them for a loader from its config's `from_json` and `decoder_spec`.

use anyhow::Result;
use inference_quant::PackFactor;
use inference_tensor::DType;
use regex::Regex;

use super::{
    AutoDeviceMapQuantization, DecoderLayerShape, MlpShape, TextLayerShape, isq_regexes,
    language_model_pack_factors, moe_prompt_activation_bytes_per_token,
};
use crate::{
    decoder::{
        DecoderSpec, EXPERTS, LM_HEAD, MlpKind, ModuleNames, MoeSpec, MtpPlace, NormKind, QkNorm,
    },
    moe::ExpertProjNames,
    paged_attention::{ModelConfigLike, ModelConfigMetadata, WindowedModelConfig},
};

const O_PROJ: &str = "o_proj";
const MTP_NORMS: usize = 3;

/// Implements the loader traits of `$loader` through `$config`'s `from_json` and `decoder_spec`; `$place` takes them, the
/// spec and the weights, to the spec and weights as the checkpoint at hand has them.
#[macro_export]
macro_rules! decoder_loader {
    ($loader:ident, $config:ty) => {
        $crate::decoder_loader!($loader, $config, |_: &$config, spec, vb| (spec, vb));
    };
    ($loader:ident, $config:ty, $place:expr) => {
        $crate::decoder_loader!($loader, $config, $place, |model, _| model);
    };
    // `$drafters` attaches what an external drafter needs, given the paged cache's planned sequences
    ($loader:ident, $config:ty, $place:expr, $drafters:expr) => {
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
                let config = <$config>::from_json(config)?;
                let (spec, vb) = ($place)(&config, config.decoder_spec()?, vb);
                let serving = metadata.paged_kv.and_then(|layout| layout.serving_capacity);
                let model =
                    <$crate::decoder::CausalLm>::new(&spec, vb, is_gptx, metadata, attention)?;
                let drafters: fn(
                    $crate::decoder::CausalLm,
                    Option<usize>,
                ) -> $crate::decoder::CausalLm = $drafters;
                Ok(Box::new(drafters(model, serving)))
            }

            fn is_gptx(&self, config: &str) -> anyhow::Result<bool> {
                Ok(!Self::spec(config)?.adjacent_rope)
            }

            fn supports_paged_attention_on(
                &self,
                config: &str,
                device: &inference_tensor::Device,
            ) -> anyhow::Result<bool> {
                let spec = Self::spec(config)?;
                Ok(spec.has_uniform_attention()
                    && (spec.alibi.is_none() || $crate::attention::paged_alibi_runs_on(device)))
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

            fn f32_by_default(&self, config: &str) -> bool {
                Self::spec(config).is_ok_and(|spec| spec.f32_by_default)
            }

            fn model_config(
                &self,
                config: &str,
            ) -> anyhow::Result<Box<dyn $crate::paged_attention::ModelConfigLike>> {
                let spec = Self::spec(config)?;
                if !spec.layer_kv_heads.is_empty() {
                    return Ok(Box::new($crate::paged_attention::PerLayerKvConfig {
                        base: $crate::loaders::spec_model_config(&spec).base,
                        layer_kv_heads: spec.layer_kv_heads,
                    }));
                }
                Ok(Box::new($crate::loaders::spec_model_config(&spec)))
            }
        }
    };
}

fn embeddings(spec: &DecoderSpec) -> String {
    let names = spec.module_names;
    match names.model {
        "" => names.embed_tokens.to_string(),
        model => format!("{model}.{}", names.embed_tokens),
    }
}

fn head(spec: &DecoderSpec) -> &'static str {
    spec.lm_head_name.unwrap_or(LM_HEAD)
}

fn mlp_projections(spec: &DecoderSpec) -> String {
    match spec.mlp {
        MlpKind::Plain { projections, .. } => projections.each_ref().map(|to| to.name).join("|"),
        MlpKind::MergedGateUp | MlpKind::FusedGateUp => {
            let gate_up = if spec.module_names.mlp.gate == "gate_proj" {
                "gate_up_proj"
            } else {
                spec.module_names.mlp.gate
            };
            format!("{gate_up}|{}", spec.module_names.mlp.down)
        }
        MlpKind::Gated => any_of(spec.module_names.mlp),
    }
}

fn any_of(names: ExpertProjNames) -> String {
    format!("{}|{}|{}", names.gate, names.up, names.down)
}

pub fn spec_promoted_isq(spec: &DecoderSpec) -> Result<Vec<Regex>> {
    let names = spec.module_names;
    isq_regexes(&[
        // a base model's checkpoint may leave the stack's prefix out
        format!(
            r"^({}\.)?{}\.weight$",
            regex::escape(names.model),
            regex::escape(names.embed_tokens)
        ),
        format!(r"^{}\.(weight|bias)$", head(spec)),
    ])
}

fn expert_dir(moe: &MoeSpec, name: &str) -> String {
    match moe.name {
        // the experts are the layer's own modules
        "" => regex::escape(name),
        ffn => regex::escape(&format!("{ffn}.{name}")),
    }
}

// the routed experts of a layer, by their names within it
fn experts_within(spec: &DecoderSpec) -> Vec<String> {
    let Some(moe) = &spec.moe else {
        return Vec::new();
    };
    let names = any_of(moe.expert_names);
    std::iter::once(spec.experts_name.unwrap_or(EXPERTS))
        .chain(spec.group_experts.map(|group| group.name))
        .map(|experts| {
            let dir = expert_dir(moe, experts);
            format!(r"{dir}\.(?:\d+\.({names})|({names})|gate_up_proj|gate_proj|up_proj|down_proj)")
        })
        .collect()
}

// every other quantizable module of a layer, an MTP head's own included
fn modules_within(spec: &DecoderSpec) -> Vec<String> {
    let names = spec.module_names;
    let mut attention = match spec.fused_qkv {
        true => vec![names.qkv_proj, "q_proj", "k_proj", "v_proj"],
        false => vec!["q_proj", "k_proj", "v_proj"],
    };
    attention.push(spec.o_proj_name.unwrap_or(O_PROJ));
    attention.extend(spec.linear_attn_name);
    attention.extend(spec.output_gate.map(|gate| gate.proj));
    let mut modules = vec![
        format!(
            r"{}\.({})",
            regex::escape(names.self_attn),
            attention.join("|")
        ),
        format!(r"{}\.({})", regex::escape(names.ffn), mlp_projections(spec)),
    ];
    if spec.value_experts.is_some() {
        modules.push(format!(r"{}\.v_experts(\.\d+)?", names.self_attn));
    }
    if let Some(moe) = &spec.moe
        && let Some(latent) = spec.latent_experts
    {
        modules.extend([latent.down, latent.up].map(|name| expert_dir(moe, name)));
    }
    if let Some(moe) = &spec.moe
        && let Some(shared) = moe.shared_expert
    {
        modules.push(format!(
            r"{}\.({})",
            expert_dir(moe, shared.name),
            any_of(ExpertProjNames::DEFAULT)
        ));
    }
    if let Some(res) = spec.residual_mlp {
        modules.push(format!(r"{}\.({})", res.name, any_of(res.projections)));
    }
    if let Some(mtp) = &spec.mtp
        && let MtpPlace::LayersAfterStack | MtpPlace::Numbered(_) = mtp.place
    {
        modules.extend(
            mtp.lm_head
                .into_iter()
                .chain([mtp.projection])
                .map(regex::escape),
        );
    }
    modules
}

/// The expert stacks alone, for a MoE-experts-only ISQ.
pub fn spec_expert_isq(spec: &DecoderSpec) -> Result<Vec<Regex>> {
    // a stack of experts may be a tensor without `.weight`
    let within = experts_within(spec).into_iter();
    let layers = regex::escape(spec.module_names.layers);
    let patterns: Vec<_> = within
        .map(|name| format!(r"{layers}\.(\d+)\.{name}(\.(weight|bias))?$"))
        .collect();
    isq_regexes(&patterns)
}

pub fn spec_layer_isq(spec: &DecoderSpec) -> Result<Vec<Regex>> {
    let layers = regex::escape(spec.module_names.layers);
    let mut patterns = vec![format!(r"{}\.(weight|bias)$", head(spec))];
    let within = modules_within(spec).into_iter();
    patterns.extend(within.map(|name| format!(r"{layers}\.(\d+)\.{name}\.(weight|bias)$")));
    if let Some(mtp) = spec.mtp.filter(|mtp| mtp.place == MtpPlace::Root) {
        patterns.push(format!(r"^{}\.weight$", regex::escape(mtp.projection)));
    }
    let mut regexes = isq_regexes(&patterns)?;
    regexes.extend(spec_expert_isq(spec)?);
    Ok(regexes)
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
        &format!("{}.weight", head(spec)),
        tied,
        dtype,
        pack,
    )?;
    let rows = spec.hidden_size * spec.vocab_size;
    let head = if tied { 0 } else { rows / head_pack };
    let positions = match spec.learned_positions {
        Some(_) => spec.max_position_embeddings * spec.hidden_size,
        None => 0,
    };
    let norm = match spec.last_norm_kind.unwrap_or(spec.norm) {
        NormKind::RmsNoWeight | NormKind::LayerNoAffine | NormKind::Absent => 0,
        _ => spec.hidden_size + norm_bias(spec),
    };
    let embed_norm = match spec.embed_norm.map(|norm| norm.kind) {
        None | Some(NormKind::RmsNoWeight | NormKind::LayerNoAffine | NormKind::Absent) => 0,
        Some(NormKind::Layer | NormKind::Layer1p) => 2 * spec.hidden_size,
        Some(_) => spec.hidden_size,
    };
    let head_gain = usize::from(spec.lm_head_gain.is_some());
    let ends = (rows / embed_pack + head + positions + embed_norm + norm + head_gain)
        * dtype.size_in_bytes();
    Ok(ends + mtp_bytes(spec, dtype, pack))
}

fn norm_bias(spec: &DecoderSpec) -> usize {
    match spec.norm {
        NormKind::Layer | NormKind::Layer1p => spec.hidden_size,
        _ => 0,
    }
}

fn mtp_bytes(spec: &DecoderSpec, dtype: DType, pack: PackFactor) -> usize {
    let Some(mtp) = &spec.mtp else {
        return 0;
    };
    let hidden = spec.hidden_size;
    let heads = match spec.local_heads {
        Some(heads) if mtp.sliding => heads,
        _ => spec.num_heads,
    };
    let (head_dim, value_dim) = spec.head_dims_of(mtp.sliding);
    let heads = Heads {
        heads,
        kv_heads: spec.kv_heads_of(mtp.sliding),
        head_dim,
        value_dim,
    };
    let moe = spec.moe.as_ref().filter(|_| !mtp.dense_block);
    let head = mtp.lm_head.map_or(0, |_| hidden * spec.vocab_size / pack);
    let around = 2 * hidden * hidden / pack + MTP_NORMS * hidden + head;
    mtp.heads
        * (block_bytes(spec, heads, spec.intermediate_size, moe, dtype, pack)
            + around * dtype.size_in_bytes())
}

/// A layer's attention heads and their widths.
#[derive(Clone, Copy)]
struct Heads {
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    value_dim: usize,
}

fn block_shape(
    spec: &DecoderSpec,
    Heads {
        heads,
        kv_heads,
        head_dim,
        ..
    }: Heads,
    dense_intermediate: usize,
    moe: Option<&MoeSpec>,
) -> DecoderLayerShape {
    let intermediate_size = match moe {
        Some(moe) => {
            moe.num_experts * moe.intermediate_size
                + moe
                    .shared_expert
                    .map_or(0, |shared| shared.intermediate_size)
        }
        None => dense_intermediate,
    };
    let names = spec.norm_names;
    let norms = [
        names.input.filter(|_| heads > 0),
        names.pre_ffn.filter(|_| intermediate_size > 0),
        names.post_attn,
        names.post_ffn,
    ]
    .iter()
    .flatten()
    .count();
    DecoderLayerShape {
        hidden_size: spec.hidden_size,
        num_attention_heads: heads,
        num_key_value_heads: kv_heads,
        head_dim,
        qkv_bias: spec.qkv_bias,
        o_bias: spec.o_bias,
        qk_norm: spec.qk_norm.is_some() && kv_heads > 0,
        norms,
        mlp: match spec.mlp {
            MlpKind::Plain { bias, .. } => MlpShape::Plain {
                intermediate_size,
                bias,
            },
            _ => MlpShape::Gated { intermediate_size },
        },
    }
}

fn block_bytes(
    spec: &DecoderSpec,
    attention: Heads,
    dense_intermediate: usize,
    moe: Option<&MoeSpec>,
    dtype: DType,
    pack: PackFactor,
) -> usize {
    let hidden = spec.hidden_size;
    let Heads {
        heads,
        kv_heads,
        head_dim,
        value_dim,
    } = attention;
    // linear-attention layers (`heads > 0 && kv_heads == 0`) have one `hidden x hidden` projection instead of q/k/v/o
    let shape_heads = if heads > 0 && kv_heads == 0 {
        Heads {
            heads: 0,
            kv_heads: 0,
            ..attention
        }
    } else {
        attention
    };
    let mut shape = block_shape(spec, shape_heads, dense_intermediate, moe);
    if heads > 0 && kv_heads == 0 && spec.norm_names.input.is_some() {
        shape.norms += 1;
    }
    let mut elems = shape.elems(pack) + shape.norms * norm_bias(spec);
    if heads > 0 && kv_heads == 0 {
        elems += hidden * hidden / pack + usize::from(spec.o_bias) * hidden;
    }
    if matches!(
        spec.norm,
        NormKind::RmsNoWeight | NormKind::LayerNoAffine | NormKind::Absent
    ) {
        elems = elems.saturating_sub(shape.norms * hidden);
    }
    if spec.qk_norm.is_some() && kv_heads > 0 {
        let bare = spec.qk_norm_kinds();
        let bare = bare.iter().filter(|kind| **kind == NormKind::RmsNoWeight);
        elems = elems.saturating_sub(bare.count() * head_dim);
    }
    // the shape's v and output projections are as wide as `head_dim`
    if kv_heads > 0 {
        for heads in [heads, kv_heads] {
            elems -= hidden * heads * head_dim / pack - hidden * heads * value_dim / pack;
        }
    }
    elems += spec.sinks.map_or(0, |_| heads);
    let mut f32_elems = 0;
    if spec.q_head_gain.is_some() {
        f32_elems += heads;
    }
    if spec.layer_gains.is_some() {
        f32_elems += 3;
    }
    if let Some(res) = spec.residual_mlp {
        elems += 3 * hidden * res.intermediate_size / pack + hidden + norm_bias(spec);
    }
    let [_, qk_kind] = spec.qk_norm_kinds();
    let per_head = matches!(
        qk_kind,
        NormKind::LayerPerHead | NormKind::LayerPerHeadNoBias
    );
    let full_width = matches!(spec.qk_norm, Some(QkNorm::FullWidth { .. }));
    if kv_heads > 0 && (full_width || (per_head && spec.qk_norm.is_some())) {
        // the shape's norms are one head wide
        let bias = matches!(qk_kind, NormKind::Layer | NormKind::LayerPerHead);
        elems += (heads + kv_heads) * head_dim * (1 + usize::from(bias)) - 2 * head_dim;
    }
    if let Some(gate) = spec.output_gate
        && kv_heads > 0
    {
        let width = match gate.per_head {
            true => heads,
            false => heads * value_dim,
        };
        elems += hidden * width / pack + gate.bias.map_or(0, |_| heads);
    }
    if let Some(moe) = moe {
        f32_elems += moe.num_experts * (hidden + usize::from(moe.routing.is_biased()));
        if let Some(latent) = spec.latent_experts {
            // the shape has the experts as wide as the hidden states
            let stacks = 3 * moe.num_experts * moe.intermediate_size;
            let (projections, norms) = latent.elems(hidden);
            elems += projections / pack + norms;
            elems += stacks * latent.width / pack;
            elems -= stacks * hidden / pack;
        }
        if spec.gated_residuals.is_some() {
            f32_elems += 2 * hidden;
        }
        if let Some(group) = spec.group_experts {
            let experts = moe.num_experts / group.group;
            elems += 3 * experts * hidden * group.intermediate_size / pack;
        }
        if let Some(values) = spec.value_experts {
            // one projection of them is in the shape already
            let kv = kv_heads * value_dim;
            elems += values.num_experts.saturating_sub(1) * hidden * kv / pack;
            f32_elems += values.num_experts * (hidden + 1);
        }
    }
    elems * dtype.size_in_bytes() + f32_elems * DType::F32.size_in_bytes()
}

fn layer_bytes(spec: &DecoderSpec, layer: usize, dtype: DType, pack: PackFactor) -> usize {
    let moe = spec
        .moe
        .as_ref()
        .filter(|moe| !moe.dense_layers.contains(&layer));
    let (head_dim, value_dim) = spec.head_dims(layer);
    let heads = Heads {
        heads: spec.heads(layer),
        kv_heads: spec.kv_heads(layer),
        head_dim,
        value_dim,
    };
    block_bytes(spec, heads, spec.intermediate_size(layer), moe, dtype, pack)
}

pub fn spec_layer_bytes(spec: &DecoderSpec, dtype: DType, pack: PackFactor) -> Vec<usize> {
    (0..spec.num_layers())
        .map(|layer| layer_bytes(spec, layer, dtype, pack))
        .collect()
}

pub fn spec_prompt_bytes_per_token(spec: &DecoderSpec) -> Option<usize> {
    let moe = spec.moe.as_ref()?;
    let width = spec
        .latent_experts
        .map_or(spec.hidden_size, |latent| latent.width);
    Some(moe_prompt_activation_bytes_per_token(
        moe.routing.experts_per_token(),
        width,
        moe.intermediate_size,
        width,
    ))
}

/// The paged K/V metadata: the stack's layers for each of its passes, then one for each MTP head.
pub fn spec_model_config(spec: &DecoderSpec) -> WindowedModelConfig {
    let mut config = block_shape(
        spec,
        Heads {
            heads: spec.num_heads,
            kv_heads: spec.num_kv_heads,
            head_dim: spec.head_dim,
            value_dim: spec.value_width(),
        },
        spec.intermediate_size,
        None,
    )
    .windowed_model_config(
        spec.num_layers() * spec.loops.count + spec.mtp.map_or(0, |mtp| mtp.heads),
        spec.max_position_embeddings,
        spec.layer_windows.clone(),
    );
    config.base.v_head_dim = spec.value_width();
    config.windowed = spec.windowed_metadata(&config.base, 1);
    config.windowed_tail = spec.mtp.is_some_and(|mtp| mtp.sliding);
    config
}

/// The text stack of an image model.
impl TextLayerShape for DecoderSpec {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn elems(&self, pack: PackFactor) -> usize {
        layer_bytes(self, 0, DType::U8, pack)
    }

    fn layer_bytes(&self, layer: usize, dtype: DType, pack: PackFactor) -> usize {
        layer_bytes(self, layer, dtype, pack)
    }

    fn beside_bytes(&self, dtype: DType, pack: PackFactor) -> usize {
        mtp_bytes(self, dtype, pack)
    }

    fn module_names(&self) -> ModuleNames {
        self.module_names
    }

    fn layer_paths(&self) -> Vec<&'static str> {
        let mut paths = vec!["layers"];
        if let Some(MtpPlace::Numbered(heads)) = self.mtp.map(|mtp| mtp.place) {
            paths.push(heads);
        }
        paths
    }

    fn projections(&self) -> Vec<String> {
        let mut modules = modules_within(self);
        modules.extend(experts_within(self));
        modules
    }

    fn model_config(&self, _num_layers: usize, _max_seq_len: usize) -> ModelConfigMetadata {
        spec_model_config(self).base
    }

    fn paged_config(&self, _num_layers: usize, _max_seq_len: usize) -> Box<dyn ModelConfigLike> {
        Box::new(spec_model_config(self))
    }
}
