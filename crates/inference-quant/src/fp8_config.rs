use regex::Regex;
use serde::Serialize;
use serde_json::Value;
use std::{cmp::Ordering, sync::Arc};

use crate::QuantMethod;
use inference_tensor::nn::Linear;
use inference_tensor::{DType, Device, Result as CandleResult, Tensor};

const FP8_BITS: u64 = 8;
const NVFP4_BITS: u64 = 4;
const MXFP4_BITS: u64 = 4;
pub const NVFP4_BLOCK_SIZE: usize = 16;
const NVFP4_COMPRESSED_FORMAT: &str = "nvfp4-pack-quantized";
const MXFP4_COMPRESSED_FORMAT: &str = "mxfp4-pack-quantized";
const INT4_BITS: u64 = 4;
const INT_PACKED_COMPRESSED_FORMAT: &str = "pack-quantized";
const MODEL_OPT_BLOCK_SIZE: usize = 128;
const FP8_WEIGHT_SCALE_ALIASES: &[&str] = &["weight_scale", "weight_scale_inv", "scale"];
// a stored type this narrow holds codes, which mean nothing without their scales
const CODE_BITS: usize = 8;
const MODEL_OPT_LEGACY_VISION_EXCLUSIONS: &[&str] =
    &["vision_tower", "vision_model", "vit_large_projector"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointDialect {
    Native,
    CompressedTensors,
    ModelOpt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Fp8WeightScaleLayout {
    Tensor,
    Channel,
    Block([usize; 2]),
}

impl Fp8WeightScaleLayout {
    pub fn logical_shape(self, weight_shape: [usize; 2]) -> CandleResult<Vec<usize>> {
        let [out_dim, in_dim] = weight_shape;
        Ok(match self {
            Self::Tensor => Vec::new(),
            Self::Channel => vec![out_dim],
            Self::Block([rows, cols]) => {
                if rows == 0 || cols == 0 {
                    inference_tensor::bail!("FP8 block scale dimensions must be positive");
                }
                vec![out_dim.div_ceil(rows), in_dim.div_ceil(cols)]
            }
        })
    }

    pub fn normalize(self, scale: Tensor, weight_shape: [usize; 2]) -> CandleResult<Tensor> {
        let [out_dim, in_dim] = weight_shape;
        let accepted = match self {
            Self::Tensor => vec![Vec::new(), vec![1]],
            Self::Channel => vec![vec![out_dim], vec![out_dim, 1]],
            Self::Block([rows, cols]) => {
                if rows == 0 || cols == 0 {
                    inference_tensor::bail!("FP8 block scale dimensions must be positive");
                }
                let scale_rows = out_dim.div_ceil(rows);
                let scale_cols = in_dim.div_ceil(cols);
                vec![
                    vec![scale_rows, scale_cols],
                    vec![scale_rows, 1, scale_cols, 1],
                ]
            }
        };
        if !accepted.iter().any(|shape| scale.dims() == shape) {
            inference_tensor::bail!(
                "FP8 {:?} weight scale has shape {:?}, expected one of {:?}",
                self,
                scale.dims(),
                accepted
            );
        }
        scale.reshape(accepted[0].as_slice())?.to_dtype(DType::F32)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Fp8ActivationMode {
    None,
    StaticTensor,
    DynamicToken,
    DynamicBlock(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct Fp8ScaleNames {
    pub weight: &'static [&'static str],
    pub activation: &'static [&'static str],
}

impl Fp8ScaleNames {
    pub fn weight_name(&self, vb: &crate::ShardedVarBuilder) -> CandleResult<&'static str> {
        resolve_scale_name(vb, self.weight, "weight")?.ok_or_else(|| {
            inference_tensor::Error::msg(format!(
                "missing FP8 weight scale at prefix `{}`; expected one of {}",
                vb.prefix(),
                self.weight.join(", ")
            ))
        })
    }

    pub fn activation_name(
        &self,
        vb: &crate::ShardedVarBuilder,
    ) -> CandleResult<Option<&'static str>> {
        resolve_scale_name(vb, self.activation, "activation")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct Fp8LinearSpec {
    pub dialect: CheckpointDialect,
    pub weight_scale: Fp8WeightScaleLayout,
    pub activation: Fp8ActivationMode,
    pub scale_names: Fp8ScaleNames,
}

impl Fp8LinearSpec {
    fn new(
        dialect: CheckpointDialect,
        weight_scale: Fp8WeightScaleLayout,
        activation: Fp8ActivationMode,
    ) -> Self {
        let weight: &'static [&'static str] = match (dialect, weight_scale) {
            (CheckpointDialect::Native, Fp8WeightScaleLayout::Block(_)) => {
                &["weight_scale_inv", "weight_scale", "scale"]
            }
            (CheckpointDialect::Native, _)
            | (CheckpointDialect::CompressedTensors, _)
            | (CheckpointDialect::ModelOpt, _) => &["weight_scale", "weight_scale_inv"],
        };
        let scale_activation: &'static [&'static str] = match activation {
            Fp8ActivationMode::StaticTensor => match dialect {
                CheckpointDialect::Native => &["input_scale", "activation_scale"],
                CheckpointDialect::CompressedTensors | CheckpointDialect::ModelOpt => {
                    &["input_scale", "activation_scale"]
                }
            },
            Fp8ActivationMode::None
            | Fp8ActivationMode::DynamicToken
            | Fp8ActivationMode::DynamicBlock(_) => &[],
        };
        Self {
            dialect,
            weight_scale,
            activation,
            scale_names: Fp8ScaleNames {
                weight,
                activation: scale_activation,
            },
        }
    }

    pub fn normalize_activation_scale(&self, scale: Tensor) -> CandleResult<Tensor> {
        if self.activation != Fp8ActivationMode::StaticTensor {
            inference_tensor::bail!(
                "FP8 activation scale is only stored for static tensor activation"
            );
        }
        if !scale.dims().is_empty() && scale.dims() != [1] {
            inference_tensor::bail!(
                "FP8 static activation scale has shape {:?}, expected a scalar",
                scale.dims()
            );
        }
        scale.reshape(())?.to_dtype(DType::F32)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Nvfp4ActivationMode {
    None,
    DynamicBlock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleConvention {
    Dequantize,
    Quantize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct Nvfp4ScaleNames {
    pub weight: &'static str,
    pub block_scale: &'static str,
    pub global_scale: &'static str,
    pub activation_scale: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct Nvfp4LinearSpec {
    pub dialect: CheckpointDialect,
    pub activation: Nvfp4ActivationMode,
    pub scale_names: Nvfp4ScaleNames,
    pub global_scale: ScaleConvention,
}

impl Nvfp4LinearSpec {
    fn model_opt(activation: Nvfp4ActivationMode) -> Self {
        Self {
            dialect: CheckpointDialect::ModelOpt,
            activation,
            scale_names: Nvfp4ScaleNames {
                weight: "weight",
                block_scale: "weight_scale",
                global_scale: "weight_scale_2",
                activation_scale: (activation == Nvfp4ActivationMode::DynamicBlock)
                    .then_some("input_scale"),
            },
            global_scale: ScaleConvention::Dequantize,
        }
    }

    fn compressed_tensors(activation: Nvfp4ActivationMode) -> Self {
        Self {
            dialect: CheckpointDialect::CompressedTensors,
            activation,
            scale_names: Nvfp4ScaleNames {
                weight: "weight_packed",
                block_scale: "weight_scale",
                global_scale: "weight_global_scale",
                activation_scale: (activation == Nvfp4ActivationMode::DynamicBlock)
                    .then_some("input_global_scale"),
            },
            // compressed-tensors' ModelOpt converter reciprocates both global scales.
            global_scale: ScaleConvention::Quantize,
        }
    }
}

/// The tensors of an MXFP4 module: codes packed two to a byte, the first in the low nibble, and an E8M0 scale for each
/// 32 of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct Mxfp4TensorNames {
    pub codes: &'static str,
    pub scale: &'static str,
}

impl Mxfp4TensorNames {
    pub const COMPRESSED_TENSORS: Self = Self {
        codes: "weight_packed",
        scale: "weight_scale",
    };
    /// DeepSeek V4's own files.
    pub const NATIVE: Self = Self {
        codes: "weight",
        scale: "scale",
    };
    /// MiMo V2.6's.
    pub const SCALED_WEIGHT: Self = Self {
        codes: "weight",
        scale: "weight_scale",
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointLinearSpec {
    Fp8(Fp8LinearSpec),
    Nvfp4(Nvfp4LinearSpec),
    Mxfp4(Mxfp4TensorNames),
    PackedInt4,
}

// a target's pattern compiled once at parse: matching runs for every tensor prefix of every sizing pass
#[derive(Clone, Debug)]
struct TargetPattern(Regex);

impl TargetPattern {
    fn new(pattern: &str) -> Result<Self, regex::Error> {
        Regex::new(pattern).map(Self)
    }
}

impl PartialEq for TargetPattern {
    fn eq(&self, other: &Self) -> bool {
        self.0.as_str() == other.0.as_str()
    }
}

impl Eq for TargetPattern {}

impl Serialize for TargetPattern {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0.as_str())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum CheckpointTarget {
    Linear,
    Exact(String),
    /// A module by its whole path or by the last of its components.
    PathEnd(String),
    Module(String),
    Contains(String),
    Regex(TargetPattern),
    Glob(TargetPattern),
}

/// Whether `path` is `end` or ends in its components.
pub(crate) fn path_ends_with(path: &str, end: &str) -> bool {
    path.strip_suffix(end)
        .is_some_and(|rest| rest.is_empty() || rest.ends_with('.'))
}

pub(crate) fn path_matches_exclusion(path: &str, pattern: &str) -> bool {
    let trimmed = pattern.trim_end_matches('$');
    if trimmed.contains(['*', '?', '[']) {
        return glob_regex(trimmed).is_ok_and(|re| re.0.is_match(path));
    }
    if pattern.ends_with('$') {
        return path == trimmed;
    }
    path_ends_with(path, pattern)
}

impl CheckpointTarget {
    fn compressed_tensors(raw: &str) -> Result<Self, String> {
        if raw == "Linear" {
            return Ok(Self::Linear);
        }
        if let Some(pattern) = raw.strip_prefix("re:") {
            let pattern = TargetPattern::new(pattern)
                .map_err(|err| format!("invalid compressed-tensors target regex `{raw}`: {err}"))?;
            return Ok(Self::Regex(pattern));
        }
        Ok(Self::Exact(raw.to_string()))
    }

    fn model_opt(raw: &str) -> Result<Self, String> {
        if raw.contains(['*', '?', '[']) {
            return Ok(Self::Glob(glob_regex(raw)?));
        }
        Ok(Self::Contains(raw.to_string()))
    }

    fn matches(&self, prefix: &str) -> bool {
        match self {
            Self::Linear => true,
            Self::Exact(target) => target == prefix,
            Self::PathEnd(target) => path_ends_with(prefix, target),
            Self::Module(target) => {
                target == prefix
                    || prefix
                        .strip_prefix(target)
                        .is_some_and(|suffix| suffix.starts_with('.'))
            }
            Self::Contains(target) => prefix.contains(target),
            Self::Regex(pattern) | Self::Glob(pattern) => pattern.0.is_match(prefix),
        }
    }

    fn priority(&self) -> usize {
        match self {
            Self::Exact(_) => 0,
            Self::PathEnd(_)
            | Self::Module(_)
            | Self::Contains(_)
            | Self::Regex(_)
            | Self::Glob(_) => 1,
            Self::Linear => 2,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct CheckpointConfigRule {
    targets: Vec<CheckpointTarget>,
    resolution: CheckpointRuleResolution,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
enum CheckpointRuleResolution {
    Quantized(CheckpointLinearSpec),
    Unquantized,
    Unsupported(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CheckpointDirectResolution {
    NoMatch,
    Resolved(Option<CheckpointLinearSpec>),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CheckpointQuantConfig {
    dialect: CheckpointDialect,
    rules: Vec<CheckpointConfigRule>,
    ignore: Vec<CheckpointTarget>,
}

impl CheckpointQuantConfig {
    pub fn dialect(&self) -> CheckpointDialect {
        self.dialect
    }

    pub fn resolve(&self, prefix: &str) -> Option<CheckpointLinearSpec> {
        self.resolve_checked(prefix).ok().flatten()
    }

    pub fn resolve_fp8(&self, prefix: &str) -> Result<Option<Fp8LinearSpec>, String> {
        match self.resolve_checked(prefix)? {
            Some(CheckpointLinearSpec::Fp8(spec)) => Ok(Some(spec)),
            Some(CheckpointLinearSpec::Nvfp4(_)) => Err(format!(
                "module `{prefix}` uses NVFP4, but an FP8 specification was requested"
            )),
            Some(CheckpointLinearSpec::Mxfp4(_)) => Err(format!(
                "module `{prefix}` uses MXFP4, but an FP8 specification was requested"
            )),
            Some(CheckpointLinearSpec::PackedInt4) => Err(format!(
                "module `{prefix}` uses packed int4, but an FP8 specification was requested"
            )),
            None => Ok(None),
        }
    }

    pub fn resolve_checked(&self, prefix: &str) -> Result<Option<CheckpointLinearSpec>, String> {
        match self.resolve_state_checked(prefix)? {
            CheckpointDirectResolution::NoMatch => Ok(None),
            CheckpointDirectResolution::Resolved(spec) => Ok(spec),
        }
    }

    fn resolve_state_checked(&self, prefix: &str) -> Result<CheckpointDirectResolution, String> {
        let prefixes = prefix_candidates(prefix);
        if self
            .ignore
            .iter()
            .any(|target| prefixes.iter().any(|prefix| target.matches(prefix)))
        {
            return Ok(CheckpointDirectResolution::Resolved(None));
        }
        let exact = self.resolve_rules_at_priority(prefix, &prefixes, 0)?;
        if exact != CheckpointDirectResolution::NoMatch {
            return Ok(exact);
        }
        if let Some(constituents) = fused_constituents(prefix) {
            let fused = self.resolve_fused_state(&constituents)?;
            if fused != CheckpointDirectResolution::NoMatch {
                return Ok(fused);
            }
        }
        for priority in 1..3 {
            let resolved = self.resolve_rules_at_priority(prefix, &prefixes, priority)?;
            if resolved != CheckpointDirectResolution::NoMatch {
                return Ok(resolved);
            }
        }
        Ok(CheckpointDirectResolution::NoMatch)
    }

    fn resolve_rules_at_priority(
        &self,
        prefix: &str,
        prefixes: &[String],
        priority: usize,
    ) -> Result<CheckpointDirectResolution, String> {
        for rule in &self.rules {
            if rule.targets.iter().any(|target| {
                target.priority() == priority
                    && prefixes.iter().any(|prefix| target.matches(prefix))
            }) {
                return match &rule.resolution {
                    CheckpointRuleResolution::Quantized(spec) => {
                        Ok(CheckpointDirectResolution::Resolved(Some(*spec)))
                    }
                    CheckpointRuleResolution::Unquantized => {
                        Ok(CheckpointDirectResolution::Resolved(None))
                    }
                    CheckpointRuleResolution::Unsupported(reason) => Err(format!(
                        "unsupported quantization scheme for `{prefix}`: {reason}"
                    )),
                };
            }
        }
        Ok(CheckpointDirectResolution::NoMatch)
    }

    fn resolve_fused_state<S: AsRef<str>>(
        &self,
        prefixes: &[S],
    ) -> Result<CheckpointDirectResolution, String> {
        let Some((first, rest)) = prefixes.split_first() else {
            return Ok(CheckpointDirectResolution::NoMatch);
        };
        let resolved = self.resolve_state_checked(first.as_ref())?;
        for prefix in rest {
            let next = self.resolve_state_checked(prefix.as_ref())?;
            if next != resolved {
                return Err(format!(
                    "fused quantized projection has different schemes for `{}` and `{}`",
                    first.as_ref(),
                    prefix.as_ref()
                ));
            }
        }
        Ok(resolved)
    }

    pub(crate) fn native(
        weight_block_size: Option<&[usize]>,
        activation_scheme: Option<crate::Fp8ActivationScheme>,
        format: Option<&str>,
        modules_to_not_convert: &[String],
    ) -> Result<Self, String> {
        validate_e4m3(format)?;
        let weight_scale = match weight_block_size {
            Some(size) => Fp8WeightScaleLayout::Block(block_size(size, "weight_block_size")?),
            None => Fp8WeightScaleLayout::Tensor,
        };
        let activation = match activation_scheme {
            Some(crate::Fp8ActivationScheme::Static) => Fp8ActivationMode::StaticTensor,
            Some(crate::Fp8ActivationScheme::Dynamic) => match weight_scale {
                Fp8WeightScaleLayout::Block([_, cols]) => Fp8ActivationMode::DynamicBlock(cols),
                Fp8WeightScaleLayout::Tensor | Fp8WeightScaleLayout::Channel => {
                    Fp8ActivationMode::DynamicToken
                }
            },
            None => Fp8ActivationMode::None,
        };
        Ok(Self {
            dialect: CheckpointDialect::Native,
            rules: vec![CheckpointConfigRule {
                targets: vec![CheckpointTarget::Linear],
                resolution: CheckpointRuleResolution::Quantized(CheckpointLinearSpec::Fp8(
                    Fp8LinearSpec::new(CheckpointDialect::Native, weight_scale, activation),
                )),
            }],
            ignore: modules_to_not_convert
                .iter()
                .map(|target| {
                    let trimmed = target.trim_end_matches('$');
                    if trimmed.contains(['*', '?', '[']) {
                        Ok(CheckpointTarget::Glob(glob_regex(trimmed)?))
                    } else if target.ends_with('$') {
                        Ok(CheckpointTarget::Exact(trimmed.to_string()))
                    } else {
                        Ok(CheckpointTarget::PathEnd(target.clone()))
                    }
                })
                .collect::<Result<Vec<_>, String>>()?,
        })
    }

    pub fn compressed_tensors(value: &Value) -> Result<Self, String> {
        let object = value.as_object().ok_or_else(|| {
            "compressed-tensors quantization config must be an object".to_string()
        })?;
        let groups = object
            .get("config_groups")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                "compressed-tensors quantization config requires `config_groups`".to_string()
            })?;
        let mut rules = Vec::new();
        let mut has_quantized = false;
        let mut groups = groups.iter().collect::<Vec<_>>();
        groups.sort_by(|(left, _), (right, _)| natural_group_cmp(left, right));
        for (name, group) in groups {
            let group = group.as_object().ok_or_else(|| {
                format!("compressed-tensors config group `{name}` must be an object")
            })?;
            let format = group.get("format").or_else(|| object.get("format"));
            let resolution = compressed_tensors_spec(group, name, format.and_then(Value::as_str))?;
            has_quantized |= matches!(&resolution, CheckpointRuleResolution::Quantized(_));
            let targets = string_array(
                group.get("targets"),
                &format!("config_groups.{name}.targets"),
            )?
            .into_iter()
            .map(|target| CheckpointTarget::compressed_tensors(&target))
            .collect::<Result<Vec<_>, _>>()?;
            if targets.is_empty() {
                return Err(format!(
                    "compressed-tensors config group `{name}` requires at least one target"
                ));
            }
            rules.push(CheckpointConfigRule {
                targets,
                resolution,
            });
        }
        if !has_quantized {
            let reasons = rules
                .iter()
                .filter_map(|rule| match &rule.resolution {
                    CheckpointRuleResolution::Unsupported(reason) => Some(format!(": {reason}")),
                    _ => None,
                })
                .collect::<String>();
            return Err(format!(
                "compressed-tensors config contains no supported FP8, NVFP4, MXFP4, or int4 groups{reasons}"
            ));
        }
        let ignore = optional_string_array(object.get("ignore"), "ignore")?
            .into_iter()
            .map(|target| CheckpointTarget::compressed_tensors(&target))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            dialect: CheckpointDialect::CompressedTensors,
            rules,
            ignore,
        })
    }

    pub fn model_opt(value: &Value) -> Result<Self, String> {
        let root = value
            .as_object()
            .ok_or_else(|| "ModelOpt quantization config must be an object".to_string())?;
        let config = root
            .get("quantization")
            .and_then(Value::as_object)
            .unwrap_or(root);
        let algorithm = config
            .get("quant_algo")
            .or_else(|| root.get("quant_algo"))
            .and_then(Value::as_str)
            .ok_or_else(|| "ModelOpt quantization config requires `quant_algo`".to_string())?
            .to_ascii_uppercase();
        let ignore_value = config.get("exclude_modules").or_else(|| root.get("ignore"));
        let mut ignore = optional_string_array(ignore_value, "exclude_modules or ignore")?
            .into_iter()
            .map(|target| CheckpointTarget::model_opt(&target))
            .collect::<Result<Vec<_>, _>>()?;
        ignore.extend(
            MODEL_OPT_LEGACY_VISION_EXCLUSIONS
                .iter()
                .map(|target| CheckpointTarget::Contains((*target).to_string())),
        );

        let rules = if algorithm == "MIXED_PRECISION" {
            let layers = config
                .get("quantized_layers")
                .or_else(|| root.get("quantized_layers"))
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    "ModelOpt MIXED_PRECISION config requires `quantized_layers`".to_string()
                })?;
            let mut rules = Vec::new();
            let mut has_quantized = false;
            for (prefix, layer) in layers {
                let layer = layer.as_object().ok_or_else(|| {
                    format!("ModelOpt quantized layer `{prefix}` must be an object")
                })?;
                let algorithm = layer
                    .get("quant_algo")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        format!("ModelOpt quantized layer `{prefix}` requires `quant_algo`")
                    })?
                    .to_ascii_uppercase();
                let target = if prefix.ends_with(".experts") {
                    CheckpointTarget::Module(prefix.clone())
                } else {
                    CheckpointTarget::Exact(prefix.clone())
                };
                match algorithm.as_str() {
                    "NONE" | "UNQUANTIZED" => rules.push(CheckpointConfigRule {
                        targets: vec![target],
                        resolution: CheckpointRuleResolution::Unquantized,
                    }),
                    _ => {
                        has_quantized = true;
                        rules.push(CheckpointConfigRule {
                            targets: vec![target],
                            resolution: CheckpointRuleResolution::Quantized(model_opt_spec(
                                &algorithm,
                                layer.get("group_size").or_else(|| config.get("group_size")),
                            )?),
                        });
                    }
                }
            }
            if !has_quantized {
                return Err(
                    "ModelOpt MIXED_PRECISION config contains no supported FP8 or NVFP4 layers"
                        .to_string(),
                );
            }
            rules
        } else {
            let spec = model_opt_spec(&algorithm, config.get("group_size"))?;
            vec![CheckpointConfigRule {
                targets: vec![CheckpointTarget::Linear],
                resolution: CheckpointRuleResolution::Quantized(spec),
            }]
        };
        Ok(Self {
            dialect: CheckpointDialect::ModelOpt,
            rules,
            ignore,
        })
    }

    pub fn model_opt_merged(embedded: Option<&Value>, external: &Value) -> Result<Self, String> {
        let merged = Self::model_opt_merged_value(embedded, external)?;
        Self::model_opt(&merged)
    }

    pub(crate) fn model_opt_merged_value(
        embedded: Option<&Value>,
        external: &Value,
    ) -> Result<Value, String> {
        let mut merged = model_opt_extra_fields(external)?;
        merged.extend(model_opt_fields(external)?);
        if let Some(embedded) = embedded {
            merged.extend(model_opt_extra_fields(embedded)?);
            merged.extend(model_opt_fields(embedded)?);
        }
        merged.insert(
            "quant_method".to_string(),
            Value::String("modelopt".to_string()),
        );
        Ok(Value::Object(merged))
    }
}

/// Refuses a module a native FP8 config excludes whose checkpoint has a scale all the same: its weight is not plain.
pub(crate) fn reject_excluded_scale(
    config: &crate::QuantizedConfig,
    vb: &crate::ShardedVarBuilder,
) -> CandleResult<()> {
    if matches!(config, crate::QuantizedConfig::Fp8 { .. })
        && resolve_scale_name(vb, FP8_WEIGHT_SCALE_ALIASES, "weight")?.is_some()
    {
        inference_tensor::bail!(
            "FP8-excluded module `{}` unexpectedly has a weight scale",
            vb.prefix()
        );
    }
    Ok(())
}

/// Whether a module's weight comes with an FP8 scale or is stored as codes, which only its scale explains.
pub fn has_fp8_codes(vb: &crate::ShardedVarBuilder) -> bool {
    FP8_WEIGHT_SCALE_ALIASES
        .iter()
        .any(|name| vb.contains_tensor(name))
        || require_plain_weight(vb).is_err()
}

/// Refuses a weight stored as codes where no scale says what they stand for: read plainly it would load as noise.
pub(crate) fn require_plain_weight(vb: &crate::ShardedVarBuilder) -> CandleResult<()> {
    if let Some(dtype) = vb.stored_dtype("weight")
        && dtype.bitsize() <= CODE_BITS
    {
        inference_tensor::bail!(
            "`{}.weight` is stored as {dtype} and has no scale (one of {})",
            vb.prefix(),
            FP8_WEIGHT_SCALE_ALIASES.join(", ")
        );
    }
    Ok(())
}

pub(crate) fn checkpoint_linear_b(
    in_dim: usize,
    out_dim: usize,
    config: &crate::QuantizedConfig,
    bias: bool,
    hints: crate::Shard,
    vb: crate::ShardedVarBuilder,
) -> CandleResult<Arc<dyn crate::QuantMethod>> {
    if let Some(CheckpointLinearSpec::Nvfp4(spec)) = config.resolve_checkpoint(&vb.prefix())? {
        return crate::nvfp4::Nvfp4Layer::linear_b(in_dim, out_dim, spec, bias, hints, vb);
    }
    if let Some(CheckpointLinearSpec::Mxfp4(names)) = config.resolve_checkpoint(&vb.prefix())? {
        return crate::mxfp4::MXFP4Layer::checkpoint_linear_b(
            in_dim, out_dim, names, bias, hints, vb,
        );
    }
    if let Some(CheckpointLinearSpec::PackedInt4) = config.resolve_checkpoint(&vb.prefix())? {
        return crate::packed_int4::linear_b(in_dim, out_dim, bias, hints, vb);
    }
    let Some(spec) = config.resolve_fp8(&vb.prefix())? else {
        reject_excluded_scale(config, &vb)?;
        return unquantized_linear_b(in_dim, out_dim, bias, hints, vb);
    };
    if !vb.contains_tensor("weight") {
        return crate::make_dummy_or_error("fp8_linear", &vb, &["weight"]);
    }
    let scale_name = match resolve_scale_name(&vb, spec.scale_names.weight, "weight")? {
        Some(name) => name,
        // a list of excluded modules may leave some out (MiMo V2's omits the output head)
        None if matches!(config, crate::QuantizedConfig::Fp8 { .. })
            && vb
                .stored_dtype("weight")
                .is_some_and(|dtype| dtype.bitsize() > CODE_BITS) =>
        {
            return unquantized_linear_b(in_dim, out_dim, bias, hints, vb);
        }
        None => {
            inference_tensor::bail!(
                "missing FP8 weight scale at prefix `{}`; expected one of {}",
                vb.prefix(),
                spec.scale_names.weight.join(", ")
            )
        }
    };
    let scale_shape = match vb.tensor_shape(scale_name) {
        Some(shape) => shape.to_vec(),
        None => spec.weight_scale.logical_shape([out_dim, in_dim])?,
    };
    let fused_partitions = fused_constituents(&vb.prefix()).map(|parts| parts.len());
    let scale_hints = scale_shard(
        spec.weight_scale,
        [out_dim, in_dim],
        &scale_shape,
        hints,
        fused_partitions,
    )?;
    let weight = vb.get_with_hints_dtype((out_dim, in_dim), "weight", hints, DType::F8E4M3)?;
    let weight_scale = if vb.stored_dtype(scale_name) == Some(DType::U8.into()) {
        let raw = vb.get_with_hints_dtype(scale_shape, scale_name, scale_hints, DType::U8)?;
        decode_e8m0_to_f32(&raw)?
    } else {
        vb.get_with_hints_dtype(scale_shape, scale_name, scale_hints, DType::F32)?
    };
    let weight_shape: [usize; 2] = weight.dims2().map(|(rows, cols)| [rows, cols])?;
    let weight_scale = spec.weight_scale.normalize(weight_scale, weight_shape)?;
    let activation_scale = if spec.activation == Fp8ActivationMode::StaticTensor {
        let name = spec.scale_names.activation_name(&vb)?.ok_or_else(|| {
            inference_tensor::Error::msg(format!(
                "missing FP8 static activation scale at prefix `{}`; expected one of {}",
                vb.prefix(),
                spec.scale_names.activation.join(", ")
            ))
        })?;
        let shape = vb
            .tensor_shape(name)
            .map(<[usize]>::to_vec)
            .unwrap_or_default();
        let scale_hints = tensor_scale_shard([out_dim, in_dim], &shape, hints, fused_partitions)?;
        Some(spec.normalize_activation_scale(vb.get_with_hints_dtype(
            shape,
            name,
            scale_hints,
            DType::F32,
        )?)?)
    } else {
        None
    };
    let bias = if bias {
        Some(vb.get((out_dim,), "bias")?)
    } else {
        None
    };
    let dequant_dtype = bias
        .as_ref()
        .map(Tensor::dtype)
        .filter(|dtype| matches!(dtype, DType::F16 | DType::BF16 | DType::F32))
        .unwrap_or_else(|| match vb.dtype() {
            DType::F16 | DType::BF16 | DType::F32 => vb.dtype(),
            _ => DType::BF16,
        });
    fp8_layer(Fp8Weights {
        spec,
        weight,
        weight_scale,
        activation_scale,
        bias,
        dequant_dtype,
    })
}

// MXFP8 E8M0 scale bytes: 0 is 2^-127 (subnormal), otherwise 2^(s - 127)
fn decode_e8m0_to_f32(scales: &Tensor) -> CandleResult<Tensor> {
    let shape = scales.shape().clone();
    let dev = scales.device().clone();
    let bytes: Vec<u8> = scales.flatten_all()?.to_vec1()?;
    let values: Vec<f32> = bytes
        .into_iter()
        .map(|s| {
            if s == 0 {
                2f32.powi(-127)
            } else {
                f32::from_bits(u32::from(s) << 23)
            }
        })
        .collect();
    Tensor::from_vec(values, shape, &dev)
}

struct Fp8Weights {
    spec: Fp8LinearSpec,
    weight: Tensor,
    weight_scale: Tensor,
    activation_scale: Option<Tensor>,
    bias: Option<Tensor>,
    dequant_dtype: DType,
}

fn fp8_layer(weights: Fp8Weights) -> CandleResult<Arc<dyn crate::QuantMethod>> {
    let Fp8Weights {
        spec,
        weight,
        weight_scale,
        activation_scale,
        bias,
        dequant_dtype,
    } = weights;
    // Vulkan reads the E4M3 bytes with 16-bit-or-wider activations whatever the checkpoint's activation scheme
    let vulkan_native = weight.device().is_vulkan()
        && Fp8Storage::for_device(weight.device(), weight.dim(1)?) == Fp8Storage::Native;
    let layer: Arc<dyn crate::QuantMethod> = match spec.activation {
        Fp8ActivationMode::DynamicBlock(_) if vulkan_native => {
            crate::fp8_w8a16_linear(weight, weight_scale, spec.weight_scale, bias, dequant_dtype)?
        }
        Fp8ActivationMode::DynamicBlock(_) => {
            let Fp8WeightScaleLayout::Block(block_size) = spec.weight_scale else {
                inference_tensor::bail!("blockwise FP8 activation requires blockwise weights");
            };
            Arc::new(crate::BlockwiseFP8Linear::new(
                crate::QuantMethodConfig::BlockwiseFP8 {
                    weight,
                    weight_scale_inv: weight_scale,
                    bias,
                    dequant_dtype,
                    weight_block_size: block_size.to_vec(),
                    activation_scheme: Some(crate::Fp8ActivationScheme::Dynamic),
                },
            )?)
        }
        Fp8ActivationMode::None => {
            crate::fp8_w8a16_linear(weight, weight_scale, spec.weight_scale, bias, dequant_dtype)?
        }
        Fp8ActivationMode::StaticTensor | Fp8ActivationMode::DynamicToken => {
            crate::fp8_w8a8_linear(crate::Fp8W8A8LinearArgs {
                weight,
                weight_scale,
                weight_scale_layout: spec.weight_scale,
                activation_mode: spec.activation,
                activation_scale,
                bias,
                dequant_dtype,
            })?
        }
    };
    Ok(layer)
}

/// The rows of a fused FP8 projection as a run over several ranks saved it: each rank's share of every part in turn, and
/// the scales of each rank's blocks after the last one's.
pub(crate) struct RankedRows {
    spec: Fp8LinearSpec,
    block: [usize; 2],
    weight: Tensor,
    scale: Tensor,
    // a rank's rows of each part
    shares: Vec<usize>,
    ranks: usize,
}

impl RankedRows {
    pub(crate) fn load(
        in_dim: usize,
        fusion: &crate::RankedFusion<'_>,
        config: &crate::QuantizedConfig,
        vb: &crate::ShardedVarBuilder,
    ) -> CandleResult<Option<Self>> {
        let Some(spec) = config.resolve_fp8(&vb.prefix())? else {
            return Ok(None);
        };
        let Fp8WeightScaleLayout::Block(block) = spec.weight_scale else {
            return Ok(None);
        };
        let Some(scale_name) = resolve_scale_name(vb, spec.scale_names.weight, "weight")? else {
            return Ok(None);
        };
        let ranks = fusion.ranks;
        if fusion.parts.iter().any(|(_, rows)| rows % ranks != 0) {
            inference_tensor::bail!(
                "the parts of `{}` do not divide over {ranks} ranks",
                vb.prefix()
            );
        }
        let shares: Vec<_> = fusion.parts.iter().map(|(_, rows)| rows / ranks).collect();
        let rank_rows: usize = shares.iter().sum();
        let scales = [
            ranks * rank_rows.div_ceil(block[0]),
            in_dim.div_ceil(block[1]),
        ];
        // assembled on the host: each part goes to its device once
        let vb = vb.clone().set_device(Device::Cpu);
        let hints = crate::Shard::default();
        let shape = (ranks * rank_rows, in_dim);
        Ok(Some(Self {
            spec,
            block,
            weight: vb.get_with_hints_dtype(shape, "weight", hints, DType::F8E4M3)?,
            scale: vb.get_with_hints_dtype(&scales, scale_name, hints, DType::F32)?,
            shares,
            ranks,
        }))
    }

    /// One part as a layer: its FP8 blocks where every rank's share is whole blocks, else its rows dequantized.
    pub(crate) fn part(
        &self,
        part: usize,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Arc<dyn crate::QuantMethod>> {
        let dtype = match dtype {
            DType::F16 | DType::BF16 | DType::F32 => dtype,
            _ => DType::BF16,
        };
        let rank_rows: usize = self.shares.iter().sum();
        let rank_blocks = rank_rows.div_ceil(self.block[0]);
        let start: usize = self.shares[..part].iter().sum();
        let rows = self.shares[part];
        let over_ranks = |share: &dyn Fn(usize) -> CandleResult<Tensor>| {
            Tensor::cat(
                &(0..self.ranks)
                    .map(share)
                    .collect::<CandleResult<Vec<_>>>()?,
                0,
            )
        };
        if start.is_multiple_of(self.block[0]) && rows.is_multiple_of(self.block[0]) {
            let weight = over_ranks(&|rank| self.weight.narrow(0, rank * rank_rows + start, rows))?;
            let weight_scale = over_ranks(&|rank| {
                let first = rank * rank_blocks + start / self.block[0];
                self.scale.narrow(0, first, rows / self.block[0])
            })?;
            return fp8_layer(Fp8Weights {
                spec: self.spec,
                weight: weight.to_device(device)?,
                weight_scale: weight_scale.to_device(device)?,
                activation_scale: None,
                bias: None,
                dequant_dtype: dtype,
            });
        }
        let weight = over_ranks(&|rank| {
            crate::blockwise_fp8::ops::fp8_blockwise_dequantize(
                &self
                    .weight
                    .narrow(0, rank * rank_rows, rank_rows)?
                    .contiguous()?
                    .copy()?,
                &self
                    .scale
                    .narrow(0, rank * rank_blocks, rank_blocks)?
                    .copy()?,
                self.block.to_vec(),
                dtype,
            )?
            .narrow(0, start, rows)
        })?;
        Ok(Arc::new(crate::UnquantLinear::new(
            crate::QuantMethodConfig::Unquantized(Linear::new(weight.to_device(device)?, None)),
        )?))
    }
}

// the W8A16 GEMVs (CUDA's, Vulkan's) read 16 weight bytes a lane a step
const FP8_NATIVE_COLS: usize = 16;

/// How a device keeps an FP8 checkpoint linear: CUDA and Vulkan read the E4M3 bytes (a W8A16 GEMV for decode,
/// dequantizing per prompt pass), anything else the weight dequantized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fp8Storage {
    Native,
    Dequantized,
}

impl Fp8Storage {
    pub fn on(cuda: bool, vulkan: bool, cols: usize) -> Self {
        let kernels = vulkan || (cuda && cfg!(has_blockwise_fp8_kernels));
        if kernels && cols.is_multiple_of(FP8_NATIVE_COLS) {
            Self::Native
        } else {
            Self::Dequantized
        }
    }

    pub fn for_device(device: &inference_tensor::Device, cols: usize) -> Self {
        Self::on(device.is_cuda(), device.is_vulkan(), cols)
    }

    /// The bytes of a `rows` x `cols` weight kept this way; `None` where it is dequantized to the model's dtype.
    pub fn bytes(self, rows: usize, cols: usize) -> Option<usize> {
        match self {
            Self::Native => Some(rows * cols),
            Self::Dequantized => None,
        }
    }
}

fn unquantized_linear_b(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    hints: crate::Shard,
    vb: crate::ShardedVarBuilder,
) -> CandleResult<Arc<dyn crate::QuantMethod>> {
    if !vb.contains_tensor("weight") {
        return crate::make_dummy_or_error("fp8_excluded_linear", &vb, &["weight"]);
    }
    require_plain_weight(&vb)?;
    let weight = vb.get_with_hints((out_dim, in_dim), "weight", hints)?;
    let bias = if bias {
        Some(vb.get((out_dim,), "bias")?)
    } else {
        None
    };
    Ok(Arc::new(crate::UnquantLinear::new(
        crate::QuantMethodConfig::Unquantized(Linear::new(weight, bias)),
    )?))
}

fn scale_shard(
    layout: Fp8WeightScaleLayout,
    weight_shape: [usize; 2],
    checkpoint_shape: &[usize],
    weight_shard: crate::Shard,
    fused_partitions: Option<usize>,
) -> CandleResult<crate::Shard> {
    match layout {
        Fp8WeightScaleLayout::Tensor => tensor_scale_shard(
            weight_shape,
            checkpoint_shape,
            weight_shard,
            fused_partitions,
        ),
        Fp8WeightScaleLayout::Channel => {
            let weight_dim = shard_dim(weight_shard);
            if weight_dim != 0 {
                return Ok(Default::default());
            }
            let axis = checkpoint_shape
                .iter()
                .position(|dim| *dim == weight_shape[0])
                .ok_or_else(|| {
                    inference_tensor::Error::msg(format!(
                        "FP8 channel scale shape {checkpoint_shape:?} does not contain output dimension {}",
                        weight_shape[0]
                    ))
                })?;
            remap_shard(weight_shard, axis)
        }
        Fp8WeightScaleLayout::Block(block_size) => {
            let canonical = crate::blockwise_fp8::scale_shard_from_weight_shard(
                weight_shape,
                block_size,
                weight_shard,
            )?;
            let axes = match checkpoint_shape {
                [_, _] => [0, 1],
                [_, 1, _, 1] => [0, 2],
                _ => inference_tensor::bail!(
                    "unsupported FP8 block scale checkpoint shape {checkpoint_shape:?}; expected rank 2 or ModelOpt rank 4"
                ),
            };
            remap_shard(canonical, axes[shard_dim(weight_shard)])
        }
    }
}

fn tensor_scale_shard(
    weight_shape: [usize; 2],
    checkpoint_shape: &[usize],
    weight_shard: crate::Shard,
    fused_partitions: Option<usize>,
) -> CandleResult<crate::Shard> {
    let [partitions] = checkpoint_shape else {
        return Ok(Default::default());
    };
    if *partitions <= 1 {
        return Ok(Default::default());
    }
    let expected = fused_partitions.ok_or_else(|| {
        inference_tensor::Error::msg(format!(
            "partitioned FP8 tensor scale {checkpoint_shape:?} requires a recognized fused projection"
        ))
    })?;
    if *partitions != expected {
        inference_tensor::bail!(
            "fused FP8 tensor scale has {partitions} partitions, expected {expected}"
        )
    }
    let partition = match weight_shard {
        crate::Shard::Simple {
            dim: 0,
            rank,
            world_size,
        } => {
            if world_size == 0 || rank >= world_size {
                inference_tensor::bail!(
                    "invalid fused FP8 weight shard rank {rank} for world size {world_size}"
                )
            }
            if world_size % expected != 0 {
                inference_tensor::bail!(
                    "fused FP8 tensor scale has {partitions} partitions but weight shard world size is {world_size}"
                )
            }
            rank / (world_size / expected)
        }
        crate::Shard::Offset {
            dim: 0,
            offset,
            len,
        } => {
            let rows = weight_shape[0] / *partitions;
            if rows == 0
                || !weight_shape[0].is_multiple_of(*partitions)
                || len != rows
                || !offset.is_multiple_of(rows)
            {
                inference_tensor::bail!(
                    "fused FP8 tensor scale partitions do not align with weight shard offset={offset} len={len}"
                )
            }
            offset / rows
        }
        _ => {
            inference_tensor::bail!("fused FP8 tensor scales require an output-sharded projection")
        }
    };
    if partition >= *partitions {
        inference_tensor::bail!(
            "fused FP8 tensor scale partition {partition} is outside {partitions} entries"
        )
    }
    Ok(crate::Shard::Offset {
        dim: 0,
        offset: partition,
        len: 1,
    })
}

fn shard_dim(shard: crate::Shard) -> usize {
    match shard {
        crate::Shard::Simple { dim, .. } | crate::Shard::Offset { dim, .. } => dim,
    }
}

fn remap_shard(shard: crate::Shard, dim: usize) -> CandleResult<crate::Shard> {
    match shard {
        crate::Shard::Simple {
            rank, world_size, ..
        } => Ok(crate::Shard::Simple {
            dim,
            rank,
            world_size,
        }),
        crate::Shard::Offset { offset, len, .. } => Ok(crate::Shard::Offset { dim, offset, len }),
    }
}

fn compressed_tensors_spec(
    group: &serde_json::Map<String, Value>,
    name: &str,
    format: Option<&str>,
) -> Result<CheckpointRuleResolution, String> {
    let weights = group
        .get("weights")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("compressed-tensors config group `{name}` requires `weights`"))?;
    if weights.get("type").and_then(Value::as_str) == Some("float")
        && weights.get("num_bits").and_then(Value::as_u64) == Some(NVFP4_BITS)
        && format == Some(NVFP4_COMPRESSED_FORMAT)
    {
        return compressed_tensors_nvfp4_spec(group, weights, name)
            .map(CheckpointLinearSpec::Nvfp4)
            .map(CheckpointRuleResolution::Quantized);
    }
    if weights.get("type").and_then(Value::as_str) == Some("float")
        && weights.get("num_bits").and_then(Value::as_u64) == Some(MXFP4_BITS)
        && format == Some(MXFP4_COMPRESSED_FORMAT)
    {
        compressed_tensors_mxfp4_spec(group, weights, name)?;
        return Ok(CheckpointRuleResolution::Quantized(
            CheckpointLinearSpec::Mxfp4(Mxfp4TensorNames::COMPRESSED_TENSORS),
        ));
    }
    if weights.get("type").and_then(Value::as_str) == Some("int")
        && weights.get("num_bits").and_then(Value::as_u64) == Some(INT4_BITS)
        && format == Some(INT_PACKED_COMPRESSED_FORMAT)
    {
        return Ok(match unsupported_int4(group, weights) {
            Some(reason) => CheckpointRuleResolution::Unsupported(format!(
                "compressed-tensors int4 group `{name}` {reason}"
            )),
            None => CheckpointRuleResolution::Quantized(CheckpointLinearSpec::PackedInt4),
        });
    }
    if weights.get("type").and_then(Value::as_str) != Some("float")
        || weights.get("num_bits").and_then(Value::as_u64) != Some(FP8_BITS)
    {
        let weight_type = weights
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("unspecified");
        let bits = weights
            .get("num_bits")
            .and_then(Value::as_u64)
            .map_or_else(|| "unspecified".to_string(), |bits| bits.to_string());
        return Ok(CheckpointRuleResolution::Unsupported(format!(
            "compressed-tensors group `{name}` uses {bits}-bit `{weight_type}` weights"
        )));
    }
    if group
        .get("output_activations")
        .is_some_and(|value| !value.is_null())
    {
        return Err(format!(
            "compressed-tensors FP8 group `{name}` uses unsupported output activation quantization"
        ));
    }
    if weights.get("dynamic").and_then(Value::as_bool) != Some(false) {
        return Err(format!(
            "compressed-tensors FP8 group `{name}` requires static weights"
        ));
    }
    if weights.get("symmetric").and_then(Value::as_bool) == Some(false) {
        return Err(format!(
            "compressed-tensors FP8 group `{name}` requires symmetric weights"
        ));
    }
    let weight_scale = match weights.get("strategy").and_then(Value::as_str) {
        Some("tensor") | None => Fp8WeightScaleLayout::Tensor,
        Some("channel") => Fp8WeightScaleLayout::Channel,
        Some("block") => {
            let size = weights
                .get("block_structure")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    format!(
                        "compressed-tensors FP8 block group `{name}` requires `block_structure`"
                    )
                })?;
            Fp8WeightScaleLayout::Block(block_size_values(size, "block_structure")?)
        }
        Some(strategy) => {
            return Err(format!(
                "unsupported compressed-tensors FP8 weight strategy `{strategy}` in group `{name}`"
            ));
        }
    };

    let activation = match group.get("input_activations") {
        None | Some(Value::Null) => Fp8ActivationMode::None,
        Some(value) => {
            let input = value.as_object().ok_or_else(|| {
                format!("compressed-tensors input activations in group `{name}` must be an object")
            })?;
            if input.get("type").and_then(Value::as_str) != Some("float")
                || input.get("num_bits").and_then(Value::as_u64) != Some(FP8_BITS)
            {
                return Err(format!(
                    "compressed-tensors FP8 group `{name}` requires 8-bit float activations"
                ));
            }
            if input.get("symmetric").and_then(Value::as_bool) == Some(false) {
                return Err(format!(
                    "compressed-tensors FP8 group `{name}` requires symmetric activations"
                ));
            }
            match (
                input.get("dynamic").and_then(Value::as_bool),
                input.get("strategy").and_then(Value::as_str),
            ) {
                (Some(false), Some("tensor") | None) => Fp8ActivationMode::StaticTensor,
                (Some(true), Some("token") | None) => Fp8ActivationMode::DynamicToken,
                (Some(true), Some("group")) => {
                    let size = input
                        .get("group_size")
                        .and_then(Value::as_u64)
                        .and_then(|size| usize::try_from(size).ok())
                        .filter(|size| *size > 0)
                        .ok_or_else(|| {
                            format!(
                                "compressed-tensors FP8 group `{name}` requires a positive activation group size"
                            )
                        })?;
                    Fp8ActivationMode::DynamicBlock(size)
                }
                (dynamic, strategy) => {
                    return Err(format!(
                        "unsupported compressed-tensors FP8 activation scheme in group `{name}`: dynamic={dynamic:?}, strategy={strategy:?}"
                    ));
                }
            }
        }
    };
    if activation == Fp8ActivationMode::DynamicToken
        && let Fp8WeightScaleLayout::Block([_, cols]) = weight_scale
    {
        return Err(format!(
            "compressed-tensors FP8 block group `{name}` requires blockwise activations of size {cols}"
        ));
    }
    if let (
        Fp8WeightScaleLayout::Block([_, cols]),
        Fp8ActivationMode::DynamicBlock(activation_cols),
    ) = (weight_scale, activation)
        && cols != activation_cols
    {
        return Err(format!(
            "compressed-tensors FP8 group `{name}` has weight block width {cols} but activation block width {activation_cols}"
        ));
    }
    if matches!(activation, Fp8ActivationMode::DynamicBlock(_))
        && !matches!(weight_scale, Fp8WeightScaleLayout::Block(_))
    {
        return Err(format!(
            "compressed-tensors FP8 group `{name}` requires blockwise weights for blockwise activations"
        ));
    }
    Ok(CheckpointRuleResolution::Quantized(
        CheckpointLinearSpec::Fp8(Fp8LinearSpec::new(
            CheckpointDialect::CompressedTensors,
            weight_scale,
            activation,
        )),
    ))
}

/// What keeps a `pack-quantized` int4 group from being read as Q4_0 blocks.
fn unsupported_int4(
    group: &serde_json::Map<String, Value>,
    weights: &serde_json::Map<String, Value>,
) -> Option<String> {
    let given = |object: &serde_json::Map<String, Value>, key: &str| {
        object.get(key).is_some_and(|value| !value.is_null())
    };
    let group_size = crate::packed_int4::GROUP_SIZE;
    let valid_group = weights
        .get("group_size")
        .and_then(Value::as_u64)
        .is_some_and(|g| g >= group_size as u64 && g.is_multiple_of(group_size as u64));
    if weights.get("strategy").and_then(Value::as_str) != Some("group") || !valid_group {
        return Some(format!(
            "is not in groups of a multiple of {group_size} values"
        ));
    }
    if weights.get("symmetric").and_then(Value::as_bool) == Some(false) {
        return Some("has asymmetric weights".to_string());
    }
    if weights.get("dynamic").and_then(Value::as_bool) == Some(true) {
        return Some("has dynamic weights".to_string());
    }
    if given(weights, "actorder") {
        return Some("uses activation ordering".to_string());
    }
    ["input_activations", "output_activations"]
        .into_iter()
        .find(|key| given(group, key))
        .map(|key| format!("quantizes {key}"))
}

fn compressed_tensors_mxfp4_spec(
    group: &serde_json::Map<String, Value>,
    weights: &serde_json::Map<String, Value>,
    name: &str,
) -> Result<(), String> {
    let block_size = crate::mxfp4::MXFP4_BLOCK_SIZE as u64;
    if weights.get("strategy").and_then(Value::as_str) != Some("group")
        || weights.get("group_size").and_then(Value::as_u64) != Some(block_size)
    {
        return Err(format!(
            "compressed-tensors MXFP4 group `{name}` requires group strategy and group_size={block_size}"
        ));
    }
    if weights.get("symmetric").and_then(Value::as_bool) == Some(false) {
        return Err(format!(
            "compressed-tensors MXFP4 group `{name}` requires symmetric weights"
        ));
    }
    if weights.get("dynamic").and_then(Value::as_bool) != Some(false) {
        return Err(format!(
            "compressed-tensors MXFP4 group `{name}` requires static weights"
        ));
    }
    if weights
        .get("actorder")
        .is_some_and(|value| !value.is_null())
    {
        return Err(format!(
            "compressed-tensors MXFP4 group `{name}` does not support activation ordering"
        ));
    }
    if let Some(dtype) = weights.get("scale_dtype").filter(|value| !value.is_null()) {
        let dtype = dtype.as_str().ok_or_else(|| {
            format!("MXFP4 weight scale_dtype in group `{name}` must be a string")
        })?;
        if !matches!(dtype.to_ascii_lowercase().as_str(), "torch.uint8" | "uint8") {
            return Err(format!(
                "compressed-tensors MXFP4 group `{name}` requires uint8 E8M0 weight scales, got `{dtype}`"
            ));
        }
    }
    if group
        .get("input_activations")
        .is_some_and(|value| !value.is_null())
    {
        return Err(format!(
            "compressed-tensors MXFP4 group `{name}` uses unsupported input activation quantization"
        ));
    }
    if group
        .get("output_activations")
        .is_some_and(|value| !value.is_null())
    {
        return Err(format!(
            "compressed-tensors MXFP4 group `{name}` uses unsupported output activation quantization"
        ));
    }
    Ok(())
}

fn compressed_tensors_nvfp4_spec(
    group: &serde_json::Map<String, Value>,
    weights: &serde_json::Map<String, Value>,
    name: &str,
) -> Result<Nvfp4LinearSpec, String> {
    validate_nvfp4_args(weights, name, "weight")?;
    if weights.get("dynamic").and_then(Value::as_bool) != Some(false) {
        return Err(format!(
            "compressed-tensors NVFP4 group `{name}` requires static weights"
        ));
    }
    if group
        .get("output_activations")
        .is_some_and(|value| !value.is_null())
    {
        return Err(format!(
            "compressed-tensors NVFP4 group `{name}` uses unsupported output activation quantization"
        ));
    }
    let activation = match group.get("input_activations") {
        None | Some(Value::Null) => Nvfp4ActivationMode::None,
        Some(value) => {
            let input = value.as_object().ok_or_else(|| {
                format!("compressed-tensors input activations in group `{name}` must be an object")
            })?;
            validate_nvfp4_args(input, name, "activation")?;
            if input.get("dynamic").and_then(Value::as_str) != Some("local") {
                return Err(format!(
                    "compressed-tensors NVFP4 group `{name}` requires dynamic=local activations with a calibrated global scale"
                ));
            }
            Nvfp4ActivationMode::DynamicBlock
        }
    };
    Ok(Nvfp4LinearSpec::compressed_tensors(activation))
}

fn validate_nvfp4_args(
    args: &serde_json::Map<String, Value>,
    name: &str,
    kind: &str,
) -> Result<(), String> {
    if args.get("type").and_then(Value::as_str) != Some("float")
        || args.get("num_bits").and_then(Value::as_u64) != Some(NVFP4_BITS)
        || args.get("strategy").and_then(Value::as_str) != Some("tensor_group")
        || args.get("group_size").and_then(Value::as_u64) != Some(NVFP4_BLOCK_SIZE as u64)
    {
        return Err(format!(
            "compressed-tensors NVFP4 group `{name}` requires 4-bit float {kind}s with tensor_group strategy and group_size={NVFP4_BLOCK_SIZE}"
        ));
    }
    if args.get("symmetric").and_then(Value::as_bool) == Some(false) {
        return Err(format!(
            "compressed-tensors NVFP4 group `{name}` requires symmetric {kind}s"
        ));
    }
    if let Some(dtype) = args.get("scale_dtype").filter(|value| !value.is_null()) {
        let dtype = dtype
            .as_str()
            .ok_or_else(|| format!("NVFP4 {kind} scale_dtype must be a string"))?;
        validate_e4m3(Some(dtype)).map_err(|_| {
            format!(
            "compressed-tensors NVFP4 group `{name}` requires E4M3FN {kind} scales, got `{dtype}`"
        )
        })?;
    }
    if args.get("actorder").is_some_and(|value| !value.is_null()) {
        return Err(format!(
            "compressed-tensors NVFP4 group `{name}` does not support activation ordering"
        ));
    }
    Ok(())
}

fn model_opt_spec(
    algorithm: &str,
    group_size: Option<&Value>,
) -> Result<CheckpointLinearSpec, String> {
    if matches!(algorithm, "NVFP4" | "W4A16_NVFP4") {
        if group_size.is_some_and(|value| value.as_u64() != Some(NVFP4_BLOCK_SIZE as u64)) {
            return Err(format!(
                "ModelOpt {algorithm} requires group_size={NVFP4_BLOCK_SIZE}"
            ));
        }
        let activation = if algorithm == "NVFP4" {
            Nvfp4ActivationMode::DynamicBlock
        } else {
            Nvfp4ActivationMode::None
        };
        return Ok(CheckpointLinearSpec::Nvfp4(Nvfp4LinearSpec::model_opt(
            activation,
        )));
    }
    let (weight_scale, activation) = match algorithm {
        "FP8" => (
            Fp8WeightScaleLayout::Tensor,
            Fp8ActivationMode::StaticTensor,
        ),
        "FP8_PER_CHANNEL_PER_TOKEN" => (
            Fp8WeightScaleLayout::Channel,
            Fp8ActivationMode::DynamicToken,
        ),
        "FP8_PB_WO" => (
            Fp8WeightScaleLayout::Block([MODEL_OPT_BLOCK_SIZE; 2]),
            Fp8ActivationMode::None,
        ),
        other => return Err(format!("unsupported ModelOpt mixed algorithm `{other}`")),
    };
    Ok(CheckpointLinearSpec::Fp8(Fp8LinearSpec::new(
        CheckpointDialect::ModelOpt,
        weight_scale,
        activation,
    )))
}

fn model_opt_fields(value: &Value) -> Result<serde_json::Map<String, Value>, String> {
    let root = value
        .as_object()
        .ok_or_else(|| "ModelOpt quantization config must be an object".to_string())?;
    let mut fields = root
        .get("quantization")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    for name in [
        "quant_algo",
        "kv_cache_quant_algo",
        "kv_cache_scheme",
        "group_size",
        "quantized_layers",
    ] {
        if let Some(value) = root.get(name) {
            fields.insert(name.to_string(), value.clone());
        }
    }
    let ignore = root
        .get("ignore")
        .or_else(|| root.get("exclude_modules"))
        .cloned()
        .or_else(|| fields.get("ignore").cloned())
        .or_else(|| fields.get("exclude_modules").cloned());
    fields.remove("exclude_modules");
    if let Some(ignore) = ignore {
        fields.insert("ignore".to_string(), ignore);
    }
    Ok(fields)
}

fn model_opt_extra_fields(value: &Value) -> Result<serde_json::Map<String, Value>, String> {
    let mut fields = value
        .as_object()
        .cloned()
        .ok_or_else(|| "ModelOpt quantization config must be an object".to_string())?;
    for name in [
        "quantization",
        "quant_method",
        "quant_algo",
        "kv_cache_quant_algo",
        "kv_cache_scheme",
        "group_size",
        "quantized_layers",
        "ignore",
        "exclude_modules",
    ] {
        fields.remove(name);
    }
    Ok(fields)
}

fn resolve_scale_name(
    vb: &crate::ShardedVarBuilder,
    candidates: &'static [&'static str],
    kind: &str,
) -> CandleResult<Option<&'static str>> {
    let matches = candidates
        .iter()
        .copied()
        .filter(|name| vb.contains_tensor(name))
        .collect::<Vec<_>>();
    match matches.as_slice() {
        [] => Ok(None),
        [name] => Ok(Some(*name)),
        _ => inference_tensor::bail!(
            "ambiguous FP8 {kind} scales at prefix `{}`: {}",
            vb.prefix(),
            matches.join(", ")
        ),
    }
}

fn prefix_candidates(prefix: &str) -> Vec<String> {
    let mut candidates = vec![prefix.to_string()];
    if let Some(suffix) = prefix.strip_prefix("model.language_model.") {
        candidates.push(format!("model.{suffix}"));
        candidates.push(format!("language_model.model.{suffix}"));
    } else if let Some(suffix) = prefix.strip_prefix("language_model.model.") {
        candidates.push(format!("model.{suffix}"));
        candidates.push(format!("model.language_model.{suffix}"));
    } else if let Some(suffix) = prefix.strip_prefix("model.") {
        candidates.push(format!("model.language_model.{suffix}"));
        candidates.push(format!("language_model.model.{suffix}"));
    }
    if prefix.ends_with(".lm_head") {
        candidates.push("lm_head".to_string());
    }
    candidates
}

fn fused_constituents(prefix: &str) -> Option<Vec<String>> {
    for (fused, constituents) in [
        ("gate_up_proj", &["gate_proj", "up_proj"][..]),
        ("qkv_proj", &["q_proj", "k_proj", "v_proj"][..]),
    ] {
        if let Some(base) = prefix.strip_suffix(fused) {
            return Some(
                constituents
                    .iter()
                    .map(|constituent| format!("{base}{constituent}"))
                    .collect(),
            );
        }
    }
    None
}

pub(crate) fn validate_e4m3(format: Option<&str>) -> Result<(), String> {
    let Some(format) = format else {
        return Ok(());
    };
    match format.to_ascii_lowercase().as_str() {
        "e4m3" | "e4m3fn" | "float8_e4m3fn" | "torch.float8_e4m3fn" => Ok(()),
        _ => Err(format!(
            "unsupported native FP8 format `{format}`; expected E4M3FN"
        )),
    }
}

fn natural_group_cmp(left: &str, right: &str) -> Ordering {
    match (numeric_suffix(left), numeric_suffix(right)) {
        (Some((left_prefix, left_number)), Some((right_prefix, right_number)))
            if left_prefix == right_prefix =>
        {
            left_number.cmp(&right_number).then_with(|| left.cmp(right))
        }
        _ => left.cmp(right),
    }
}

fn numeric_suffix(value: &str) -> Option<(&str, u64)> {
    let prefix = value.trim_end_matches(|ch: char| ch.is_ascii_digit());
    if prefix.len() == value.len() {
        return None;
    }
    value[prefix.len()..]
        .parse()
        .ok()
        .map(|number| (prefix, number))
}

fn block_size(values: &[usize], field: &str) -> Result<[usize; 2], String> {
    let [rows, cols]: [usize; 2] = values
        .try_into()
        .map_err(|_| format!("`{field}` must contain two dimensions"))?;
    if rows == 0 || cols == 0 {
        return Err(format!("`{field}` dimensions must be positive"));
    }
    Ok([rows, cols])
}

fn block_size_values(values: &[Value], field: &str) -> Result<[usize; 2], String> {
    let parsed = values
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| format!("`{field}` dimensions must be positive integers"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    block_size(&parsed, field)
}

fn string_array(value: Option<&Value>, field: &str) -> Result<Vec<String>, String> {
    value
        .and_then(Value::as_array)
        .ok_or_else(|| format!("`{field}` must be an array of strings"))?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("`{field}` must be an array of strings"))
        })
        .collect()
}

fn optional_string_array(value: Option<&Value>, field: &str) -> Result<Vec<String>, String> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(value) => string_array(Some(value), field),
    }
}

fn glob_regex(glob: &str) -> Result<TargetPattern, String> {
    let mut regex = String::from("^");
    let mut chars = glob.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '*' => regex.push_str(".*"),
            '?' => regex.push('.'),
            '[' => {
                regex.push('[');
                if chars.peek() == Some(&'!') {
                    chars.next();
                    regex.push('^');
                }
                let mut closed = false;
                for ch in chars.by_ref() {
                    regex.push(ch);
                    if ch == ']' {
                        closed = true;
                        break;
                    }
                }
                if !closed {
                    return Err(format!(
                        "invalid ModelOpt glob `{glob}`: unclosed character class"
                    ));
                }
            }
            other => regex.push_str(&regex::escape(&other.to_string())),
        }
    }
    regex.push('$');
    TargetPattern::new(&regex).map_err(|err| format!("invalid ModelOpt glob `{glob}`: {err}"))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use serde_json::json;

    fn ct_args(strategy: &str) -> Value {
        json!({
            "dynamic": false,
            "num_bits": 8,
            "strategy": strategy,
            "symmetric": true,
            "type": "float"
        })
    }

    fn ct_nvfp4_args(dynamic: Value) -> Value {
        json!({
            "dynamic": dynamic,
            "num_bits": 4,
            "strategy": "tensor_group",
            "group_size": 16,
            "symmetric": true,
            "type": "float",
            "scale_dtype": "torch.float8_e4m3fn"
        })
    }

    #[test]
    fn compressed_tensors_mxfp4_matches_kimi_k3_contract() {
        let config = CheckpointQuantConfig::compressed_tensors(&json!({
            "quant_method": "compressed-tensors",
            "format": "mxfp4-pack-quantized",
            "config_groups": {
                "group_0": {
                    "format": "mxfp4-pack-quantized",
                    "targets": ["Linear"],
                    "input_activations": null,
                    "output_activations": null,
                    "weights": {
                        "type": "float",
                        "num_bits": 4,
                        "strategy": "group",
                        "group_size": 32,
                        "symmetric": true,
                        "dynamic": false,
                        "scale_dtype": "torch.uint8",
                        "actorder": null,
                        "zp_dtype": null
                    }
                }
            },
            "ignore": [
                "re:.*self_attn.*",
                "re:.*shared_experts.*",
                "re:.*mlp\\.(gate|up|gate_up|down)_proj.*",
                "re:.*lm_head.*",
                "re:.*vision_tower.*",
                "re:.*mm_projector.*"
            ]
        }))
        .unwrap();
        assert_eq!(
            config
                .resolve_checked("language_model.model.layers.1.block_sparse_moe.experts.0.w1")
                .unwrap(),
            Some(CheckpointLinearSpec::Mxfp4(
                Mxfp4TensorNames::COMPRESSED_TENSORS
            ))
        );
        assert!(
            config
                .resolve_fp8("language_model.model.layers.1.block_sparse_moe.experts.0.w1")
                .unwrap_err()
                .contains("uses MXFP4")
        );
        for ignored in [
            "language_model.model.layers.0.self_attn.q_proj",
            "language_model.model.layers.1.block_sparse_moe.shared_experts.gate_proj",
            "language_model.model.layers.0.mlp.gate_proj",
            "language_model.lm_head",
            "vision_tower.encoder.blocks.0.wqkv",
            "mm_projector.proj.0",
        ] {
            assert_eq!(config.resolve_checked(ignored).unwrap(), None, "{ignored}");
        }
    }

    #[test]
    fn compressed_tensors_mxfp4_rejects_incompatible_contracts() {
        let base = json!({
            "format": "mxfp4-pack-quantized",
            "config_groups": {
                "group_0": {
                    "format": "mxfp4-pack-quantized",
                    "targets": ["Linear"],
                    "input_activations": null,
                    "output_activations": null,
                    "weights": {
                        "type": "float",
                        "num_bits": 4,
                        "strategy": "group",
                        "group_size": 32,
                        "symmetric": true,
                        "dynamic": false,
                        "scale_dtype": "torch.uint8"
                    }
                }
            }
        });
        for (path, value, expected) in [
            ("group_size", json!(16), "group_size=32"),
            ("symmetric", json!(false), "symmetric weights"),
            ("dynamic", json!(true), "static weights"),
            ("scale_dtype", json!("torch.float8_e4m3fn"), "uint8 E8M0"),
        ] {
            let mut bad = base.clone();
            bad["config_groups"]["group_0"]["weights"][path] = value;
            assert!(
                CheckpointQuantConfig::compressed_tensors(&bad)
                    .unwrap_err()
                    .contains(expected)
            );
        }
        let mut with_act = base;
        with_act["config_groups"]["group_0"]["input_activations"] = json!({"num_bits": 8});
        assert!(
            CheckpointQuantConfig::compressed_tensors(&with_act)
                .unwrap_err()
                .contains("input activation")
        );
    }

    #[test]
    fn compressed_tensors_int4_takes_symmetric_groups_of_multiples_of_32() {
        let base = json!({
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "input_activations": null,
                    "output_activations": null,
                    "weights": {
                        "actorder": null,
                        "dynamic": false,
                        "group_size": 32,
                        "num_bits": 4,
                        "strategy": "group",
                        "symmetric": true,
                        "type": "int"
                    }
                }
            },
            "ignore": ["re:.*self_attn.*"]
        });
        let resolve = |config: &Value, module: &str| {
            CheckpointQuantConfig::compressed_tensors(config)
                .and_then(|config| config.resolve_checked(module))
        };
        let expert = "language_model.model.layers.1.mlp.experts.0.up_proj";
        assert_eq!(
            resolve(&base, expert).unwrap(),
            Some(CheckpointLinearSpec::PackedInt4)
        );
        let attention = "language_model.model.layers.1.self_attn.q_a_proj";
        assert_eq!(resolve(&base, attention).unwrap(), None);
        let mut wide = base.clone();
        wide["config_groups"]["group_0"]["weights"]["group_size"] = json!(128);
        assert_eq!(
            resolve(&wide, expert).unwrap(),
            Some(CheckpointLinearSpec::PackedInt4)
        );
        for (key, value, expected) in [
            ("group_size", json!(16), "multiple of 32"),
            ("group_size", json!(48), "multiple of 32"),
            ("strategy", json!("channel"), "multiple of 32"),
            ("symmetric", json!(false), "asymmetric"),
            ("dynamic", json!(true), "dynamic"),
            ("actorder", json!("group"), "activation ordering"),
        ] {
            let mut bad = base.clone();
            bad["config_groups"]["group_0"]["weights"][key] = value;
            let error = resolve(&bad, expert).unwrap_err();
            assert!(error.contains(expected), "{key}: {error}");
        }
        let mut activations = base;
        activations["config_groups"]["group_0"]["input_activations"] = json!({"num_bits": 8});
        let error = resolve(&activations, expert).unwrap_err();
        assert!(error.contains("input_activations"), "{error}");
    }

    #[test]
    fn compressed_tensors_nvfp4_preserves_activation_contract_and_scale_convention() {
        for (input, activation, scale_name) in [
            (Value::Null, Nvfp4ActivationMode::None, None),
            (
                ct_nvfp4_args(json!("local")),
                Nvfp4ActivationMode::DynamicBlock,
                Some("input_global_scale"),
            ),
        ] {
            let config = CheckpointQuantConfig::compressed_tensors(&json!({
                "format": "nvfp4-pack-quantized",
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": ct_nvfp4_args(json!(false)),
                        "input_activations": input
                    }
                },
                "ignore": ["lm_head"]
            }))
            .unwrap();
            let Some(CheckpointLinearSpec::Nvfp4(spec)) = config.resolve_checked("layer").unwrap()
            else {
                panic!("expected NVFP4");
            };
            assert_eq!(spec.activation, activation);
            assert_eq!(spec.global_scale, ScaleConvention::Quantize);
            assert_eq!(spec.scale_names.weight, "weight_packed");
            assert_eq!(spec.scale_names.block_scale, "weight_scale");
            assert_eq!(spec.scale_names.global_scale, "weight_global_scale");
            assert_eq!(spec.scale_names.activation_scale, scale_name);
            assert!(
                config
                    .resolve_fp8("layer")
                    .unwrap_err()
                    .contains("uses NVFP4")
            );
            assert_eq!(config.resolve_checked("lm_head").unwrap(), None);
        }
    }

    #[test]
    fn compressed_tensors_mixed_fp8_nvfp4_targets_and_fused_conflicts() {
        let config = CheckpointQuantConfig::compressed_tensors(&json!({
            "format": "mixed-precision",
            "config_groups": {
                "group_0": {"targets": ["Linear"], "weights": ct_args("channel")},
                "group_1": {
                    "format": "nvfp4-pack-quantized",
                    "targets": ["re:.*mlp\\.(gate|up)_proj$"],
                    "weights": ct_nvfp4_args(json!(false))
                },
                "group_2": {
                    "targets": ["model.layers.1.mlp.up_proj"],
                    "weights": ct_args("tensor")
                }
            }
        }))
        .unwrap();
        assert!(matches!(
            config
                .resolve_checked("model.layers.0.mlp.gate_up_proj")
                .unwrap(),
            Some(CheckpointLinearSpec::Nvfp4(_))
        ));
        assert!(matches!(
            config
                .resolve_checked("model.layers.0.self_attn.q_proj")
                .unwrap(),
            Some(CheckpointLinearSpec::Fp8(_))
        ));
        assert!(
            config
                .resolve_checked("model.layers.1.mlp.gate_up_proj")
                .unwrap_err()
                .contains("different schemes")
        );
    }

    #[test]
    fn compressed_tensors_nvfp4_rejects_incompatible_quantization_contracts() {
        let base = json!({
            "format": "nvfp4-pack-quantized",
            "config_groups": {"group_0": {
                "targets": ["Linear"],
                "weights": ct_nvfp4_args(json!(false)),
                "input_activations": ct_nvfp4_args(json!("local"))
            }}
        });
        for (kind, field, value, expected) in [
            ("weights", "group_size", json!(32), "group_size=16"),
            ("weights", "dynamic", json!(true), "static weights"),
            (
                "weights",
                "scale_dtype",
                json!("torch.float8_e8m0fnu"),
                "E4M3FN",
            ),
            ("weights", "symmetric", json!(false), "symmetric weights"),
            (
                "input_activations",
                "dynamic",
                json!(true),
                "calibrated global scale",
            ),
            (
                "input_activations",
                "num_bits",
                json!(8),
                "4-bit float activations",
            ),
        ] {
            let mut value_config = base.clone();
            value_config["config_groups"]["group_0"][kind][field] = value;
            assert!(
                CheckpointQuantConfig::compressed_tensors(&value_config)
                    .unwrap_err()
                    .contains(expected)
            );
        }
    }

    #[test]
    fn model_opt_nvfp4_preserves_activation_contract_and_scale_convention() {
        for (algorithm, activation, scale_name) in [
            (
                "NVFP4",
                Nvfp4ActivationMode::DynamicBlock,
                Some("input_scale"),
            ),
            ("W4A16_NVFP4", Nvfp4ActivationMode::None, None),
        ] {
            let config = CheckpointQuantConfig::model_opt(&json!({
                "quantization": {
                    "quant_algo": algorithm,
                    "group_size": 16,
                    "exclude_modules": ["lm_head"]
                }
            }))
            .unwrap();
            let Some(CheckpointLinearSpec::Nvfp4(spec)) = config.resolve_checked("layer").unwrap()
            else {
                panic!("expected NVFP4");
            };
            assert_eq!(spec.activation, activation);
            assert_eq!(spec.global_scale, ScaleConvention::Dequantize);
            assert_eq!(spec.scale_names.weight, "weight");
            assert_eq!(spec.scale_names.global_scale, "weight_scale_2");
            assert_eq!(spec.scale_names.activation_scale, scale_name);
            assert_eq!(config.resolve_checked("lm_head").unwrap(), None);
        }
        assert!(
            CheckpointQuantConfig::model_opt(&json!({
                "quant_algo": "NVFP4", "group_size": 32
            }))
            .unwrap_err()
            .contains("group_size=16")
        );
    }

    #[test]
    fn model_opt_mixed_expert_container_targets_preserve_exact_overrides() {
        let config = CheckpointQuantConfig::model_opt(&json!({
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.language_model.layers.0.mlp.experts": {
                    "quant_algo": "W4A16_NVFP4", "group_size": 16
                },
                "model.language_model.layers.0.mlp.experts.1.up_proj": {"quant_algo": "FP8"},
                "model.language_model.layers.0.self_attn.q_proj": {"quant_algo": "FP8"}
            },
            "ignore": ["*.experts.2.*"]
        }))
        .unwrap();
        assert!(matches!(
            config
                .resolve_checked("model.layers.0.mlp.experts.0.gate_up_proj")
                .unwrap(),
            Some(CheckpointLinearSpec::Nvfp4(_))
        ));
        assert!(matches!(
            config
                .resolve_checked("model.layers.0.mlp.experts.1.up_proj")
                .unwrap(),
            Some(CheckpointLinearSpec::Fp8(_))
        ));
        assert!(
            config
                .resolve_checked("model.layers.0.mlp.experts.1.gate_up_proj")
                .unwrap_err()
                .contains("different schemes")
        );
        assert_eq!(
            config
                .resolve_checked("model.layers.0.mlp.experts.2.gate_proj")
                .unwrap(),
            None
        );
        assert_eq!(
            config
                .resolve_checked("model.layers.0.mlp.experts_extra.0.gate_proj")
                .unwrap(),
            None
        );
    }

    #[test]
    fn compressed_tensors_resolves_channel_dynamic_and_ignore() {
        let config = CheckpointQuantConfig::compressed_tensors(&json!({
            "format": "float-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": ct_args("channel"),
                    "input_activations": {
                        "dynamic": true,
                        "num_bits": 8,
                        "strategy": "token",
                        "symmetric": true,
                        "type": "float"
                    }
                }
            },
            "ignore": ["lm_head"]
        }))
        .unwrap();

        let spec = config
            .resolve_fp8("model.layers.0.self_attn.q_proj")
            .unwrap()
            .unwrap();
        assert_eq!(spec.weight_scale, Fp8WeightScaleLayout::Channel);
        assert_eq!(spec.activation, Fp8ActivationMode::DynamicToken);
        assert_eq!(spec.scale_names.weight[0], "weight_scale");
        assert_eq!(config.resolve_fp8("lm_head").unwrap(), None);
    }

    #[test]
    fn compressed_tensors_resolves_block_and_regex_targets() {
        let config = CheckpointQuantConfig::compressed_tensors(&json!({
            "format": "mixed-precision",
            "config_groups": {
                "group_0": {
                    "format": "float-quantized",
                    "targets": ["re:.*self_attn\\.(q|k|v|o)_proj$"],
                    "weights": {
                        "block_structure": [128, 128],
                        "dynamic": false,
                        "num_bits": 8,
                        "strategy": "block",
                        "symmetric": true,
                        "type": "float"
                    },
                    "input_activations": {
                        "dynamic": true,
                        "group_size": 128,
                        "num_bits": 8,
                        "strategy": "group",
                        "symmetric": true,
                        "type": "float"
                    }
                },
                "group_1": {
                    "targets": ["Linear"],
                    "weights": {"dynamic": false, "num_bits": 4, "type": "float"}
                }
            }
        }))
        .unwrap();

        let spec = config
            .resolve_fp8("model.layers.2.self_attn.q_proj")
            .unwrap()
            .unwrap();
        assert_eq!(spec.weight_scale, Fp8WeightScaleLayout::Block([128, 128]));
        assert_eq!(spec.activation, Fp8ActivationMode::DynamicBlock(128));
        assert!(config.resolve_fp8("model.layers.2.mlp.gate_proj").is_err());
    }

    #[test]
    fn compressed_tensors_resolves_w8a16() {
        let config = CheckpointQuantConfig::compressed_tensors(&json!({
            "format": "float-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": ct_args("tensor"),
                    "input_activations": null
                }
            }
        }))
        .unwrap();
        let spec = config
            .resolve_fp8("model.layers.0.mlp.down_proj")
            .unwrap()
            .unwrap();
        assert_eq!(spec.activation, Fp8ActivationMode::None);
        assert_eq!(spec.weight_scale, Fp8WeightScaleLayout::Tensor);
    }

    #[test]
    fn compressed_tensors_exact_target_precedes_linear_class() {
        let config = CheckpointQuantConfig::compressed_tensors(&json!({
            "format": "float-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": ct_args("tensor")
                },
                "group_1": {
                    "targets": ["model.layers.0.self_attn.q_proj"],
                    "weights": ct_args("channel")
                }
            }
        }))
        .unwrap();
        assert_eq!(
            config
                .resolve_fp8("model.layers.0.self_attn.q_proj")
                .unwrap()
                .unwrap()
                .weight_scale,
            Fp8WeightScaleLayout::Channel
        );
    }

    #[test]
    fn compressed_tensors_non_fp8_target_shadows_linear_fp8() {
        let config = CheckpointQuantConfig::compressed_tensors(&json!({
            "format": "mixed-precision",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": ct_args("channel")
                },
                "group_1": {
                    "targets": ["model.layers.0.mlp.down_proj"],
                    "output_activations": {
                        "dynamic": false,
                        "num_bits": 8,
                        "type": "int"
                    },
                    "weights": {
                        "dynamic": false,
                        "num_bits": 4,
                        "strategy": "group",
                        "symmetric": true,
                        "type": "int"
                    }
                }
            }
        }))
        .unwrap();
        assert!(config.resolve_fp8("model.layers.0.mlp.down_proj").is_err());
        assert!(
            config
                .resolve_fp8("model.layers.0.mlp.down_proj")
                .unwrap_err()
                .contains("4-bit `int` weights")
        );
        assert!(
            config
                .resolve_fp8("model.layers.0.mlp.up_proj")
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn compressed_tensors_uses_natural_group_order() {
        let config = CheckpointQuantConfig::compressed_tensors(&json!({
            "config_groups": {
                "group_10": {
                    "targets": ["re:.*q_proj$"],
                    "weights": ct_args("channel")
                },
                "group_2": {
                    "targets": ["re:.*q_proj$"],
                    "weights": ct_args("tensor")
                }
            }
        }))
        .unwrap();
        assert_eq!(
            config
                .resolve_fp8("model.layers.0.self_attn.q_proj")
                .unwrap()
                .unwrap()
                .weight_scale,
            Fp8WeightScaleLayout::Tensor
        );
    }

    #[test]
    fn compressed_tensors_fused_projection_propagates_unsupported_constituent() {
        let config = CheckpointQuantConfig::compressed_tensors(&json!({
            "config_groups": {
                "group_0": {
                    "targets": ["model.layers.0.mlp.gate_proj"],
                    "weights": ct_args("tensor")
                },
                "group_1": {
                    "targets": ["model.layers.0.mlp.up_proj"],
                    "weights": {
                        "dynamic": false,
                        "num_bits": 4,
                        "strategy": "tensor_group",
                        "symmetric": true,
                        "type": "float"
                    }
                }
            }
        }))
        .unwrap();
        let error = config
            .resolve_fp8("model.layers.0.mlp.gate_up_proj")
            .unwrap_err();
        assert!(error.contains("4-bit `float` weights"));
    }

    #[test]
    fn compressed_tensors_rejects_output_activation_quantization() {
        let error = CheckpointQuantConfig::compressed_tensors(&json!({
            "format": "float-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": ct_args("tensor"),
                    "output_activations": ct_args("tensor")
                }
            }
        }))
        .unwrap_err();
        assert!(error.contains("output activation"));
    }

    #[test]
    fn compressed_tensors_rejects_asymmetric_fp8_activations() {
        let error = CheckpointQuantConfig::compressed_tensors(&json!({
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": ct_args("tensor"),
                    "input_activations": {
                        "dynamic": true,
                        "num_bits": 8,
                        "strategy": "token",
                        "symmetric": false,
                        "type": "float"
                    }
                }
            }
        }))
        .unwrap_err();
        assert!(error.contains("symmetric activations"));
    }

    #[test]
    fn compressed_tensors_rejects_block_activations_with_non_block_weights() {
        let error = CheckpointQuantConfig::compressed_tensors(&json!({
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": ct_args("channel"),
                    "input_activations": {
                        "dynamic": true,
                        "group_size": 128,
                        "num_bits": 8,
                        "strategy": "group",
                        "symmetric": true,
                        "type": "float"
                    }
                }
            }
        }))
        .unwrap_err();
        assert!(error.contains("blockwise weights for blockwise activations"));
    }

    #[test]
    fn model_opt_resolves_all_fp8_algorithms() {
        for (algorithm, weight, activation) in [
            (
                "FP8",
                Fp8WeightScaleLayout::Tensor,
                Fp8ActivationMode::StaticTensor,
            ),
            (
                "FP8_PER_CHANNEL_PER_TOKEN",
                Fp8WeightScaleLayout::Channel,
                Fp8ActivationMode::DynamicToken,
            ),
            (
                "fp8_pb_wo",
                Fp8WeightScaleLayout::Block([128, 128]),
                Fp8ActivationMode::None,
            ),
        ] {
            let config = CheckpointQuantConfig::model_opt(&json!({
                "quant_method": "modelopt",
                "quant_algo": algorithm
            }))
            .unwrap();
            let spec = config
                .resolve_fp8("model.layers.0.mlp.gate_proj")
                .unwrap()
                .unwrap();
            assert_eq!(spec.weight_scale, weight);
            assert_eq!(spec.activation, activation);
            assert_eq!(spec.scale_names.weight[0], "weight_scale");
        }
    }

    #[test]
    fn model_opt_mixed_precision_resolves_per_layer() {
        let config = CheckpointQuantConfig::model_opt(&json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "ignore": ["mtp*"],
            "quantized_layers": {
                "model.layers.0.self_attn.q_proj": {"quant_algo": "FP8"},
                "model.layers.0.self_attn.k_proj": {
                    "quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"
                },
                "model.layers.0.mlp.gate_proj": {"quant_algo": "UNQUANTIZED"}
            }
        }))
        .unwrap();

        assert_eq!(
            config
                .resolve_fp8("model.layers.0.self_attn.q_proj")
                .unwrap()
                .unwrap()
                .weight_scale,
            Fp8WeightScaleLayout::Tensor
        );
        assert_eq!(
            config
                .resolve_fp8("model.layers.0.self_attn.k_proj")
                .unwrap()
                .unwrap()
                .weight_scale,
            Fp8WeightScaleLayout::Channel
        );
        assert_eq!(
            config.resolve_fp8("model.layers.0.mlp.gate_proj").unwrap(),
            None
        );
        assert_eq!(
            config.resolve_fp8("mtp.layers.0.self_attn.q_proj").unwrap(),
            None
        );
    }

    #[test]
    fn model_opt_mixed_precision_resolves_fused_projection_constituents() {
        let config = CheckpointQuantConfig::model_opt(&json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.0.mlp.gate_proj": {"quant_algo": "FP8"},
                "model.layers.0.mlp.up_proj": {"quant_algo": "FP8"},
                "model.layers.0.self_attn.q_proj": {
                    "quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"
                },
                "model.layers.0.self_attn.k_proj": {
                    "quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"
                },
                "model.layers.0.self_attn.v_proj": {
                    "quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"
                },
                "model.layers.1.mlp.gate_proj": {"quant_algo": "FP8"},
                "model.layers.1.mlp.up_proj": {
                    "quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"
                },
                "model.layers.2.mlp.gate_up_proj": {"quant_algo": "FP8_PB_WO"},
                "model.layers.2.mlp.gate_proj": {"quant_algo": "FP8"},
                "model.layers.2.mlp.up_proj": {
                    "quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"
                }
            }
        }))
        .unwrap();

        assert_eq!(
            config
                .resolve_fp8("model.layers.0.mlp.gate_up_proj")
                .unwrap()
                .unwrap()
                .activation,
            Fp8ActivationMode::StaticTensor
        );
        assert_eq!(
            config
                .resolve_fp8("model.layers.0.self_attn.qkv_proj")
                .unwrap()
                .unwrap()
                .activation,
            Fp8ActivationMode::DynamicToken
        );
        assert!(
            config
                .resolve_fp8("model.layers.1.mlp.gate_up_proj")
                .unwrap_err()
                .contains("different schemes")
        );
        assert_eq!(
            config
                .resolve_fp8("model.layers.2.mlp.gate_up_proj")
                .unwrap()
                .unwrap()
                .weight_scale,
            Fp8WeightScaleLayout::Block([128, 128])
        );
    }

    #[test]
    fn model_opt_mixed_precision_rejects_unsupported_algorithms() {
        let error = CheckpointQuantConfig::model_opt(&json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.0.mlp.gate_proj": {"quant_algo": "W4A8_NVFP4_FP8"}
            }
        }))
        .unwrap_err();
        assert!(error.contains("W4A8_NVFP4_FP8"));
    }

    #[test]
    fn model_opt_mixed_precision_requires_a_supported_layer() {
        let error = CheckpointQuantConfig::model_opt(&json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.0.mlp.gate_proj": {"quant_algo": "UNQUANTIZED"}
            }
        }))
        .unwrap_err();
        assert!(error.contains("no supported FP8 or NVFP4 layers"));
    }

    #[test]
    fn legacy_model_opt_quantization_object_is_supported() {
        let config = CheckpointQuantConfig::model_opt(&json!({
            "producer": {"name": "modelopt"},
            "quantization": {
                "quant_algo": "FP8_PER_CHANNEL_PER_TOKEN",
                "exclude_modules": ["lm_head"]
            }
        }))
        .unwrap();
        assert_eq!(config.resolve_fp8("lm_head").unwrap(), None);
        assert_eq!(
            config
                .resolve_fp8("model.layers.0.mlp.up_proj")
                .unwrap()
                .unwrap()
                .weight_scale,
            Fp8WeightScaleLayout::Channel
        );
        for prefix in [
            "model.vision_tower.encoder.layers.0.mlp.fc1",
            "model.vision_model.encoder.layers.0.mlp.fc1",
            "model.vit_large_projector.linear_1",
        ] {
            assert_eq!(config.resolve_fp8(prefix).unwrap(), None);
        }
    }

    #[test]
    fn embedded_model_opt_fields_override_legacy_file() {
        let external = json!({
            "producer": {"name": "modelopt"},
            "quantization": {
                "quant_algo": "FP8",
                "exclude_modules": ["old_head"]
            }
        });
        let embedded = json!({
            "quant_method": "modelopt",
            "quant_algo": "FP8_PER_CHANNEL_PER_TOKEN",
            "ignore": ["lm_head"]
        });
        let config = CheckpointQuantConfig::model_opt_merged(Some(&embedded), &external).unwrap();
        assert_eq!(config.resolve_fp8("lm_head").unwrap(), None);
        assert_eq!(
            config
                .resolve_fp8("model.layers.0.mlp.up_proj")
                .unwrap()
                .unwrap()
                .weight_scale,
            Fp8WeightScaleLayout::Channel
        );
    }

    #[test]
    fn scale_layout_normalizes_singleton_checkpoint_dimensions() {
        let device = inference_tensor::Device::Cpu;
        let tensor = Tensor::zeros(1, DType::F16, &device).unwrap();
        let tensor = Fp8WeightScaleLayout::Tensor
            .normalize(tensor, [896, 896])
            .unwrap();
        assert!(tensor.dims().is_empty());
        assert_eq!(tensor.dtype(), DType::F32);

        let channel = Tensor::zeros((896, 1), DType::BF16, &device).unwrap();
        let channel = Fp8WeightScaleLayout::Channel
            .normalize(channel, [896, 896])
            .unwrap();
        assert_eq!(channel.dims(), [896]);
        assert_eq!(channel.dtype(), DType::F32);

        let blocks = Tensor::zeros((7, 1, 7, 1), DType::F32, &device).unwrap();
        let blocks = Fp8WeightScaleLayout::Block([128, 128])
            .normalize(blocks, [896, 896])
            .unwrap();
        assert_eq!(blocks.dims(), [7, 7]);

        for degenerate in [
            Tensor::zeros((1, 1), DType::F32, &device).unwrap(),
            Tensor::zeros((1, 1, 1, 1), DType::F32, &device).unwrap(),
        ] {
            assert_eq!(
                Fp8WeightScaleLayout::Block([128, 128])
                    .normalize(degenerate, [64, 64])
                    .unwrap()
                    .dims(),
                [1, 1]
            );
        }

        assert!(
            Fp8WeightScaleLayout::Tensor
                .normalize(Tensor::zeros((1, 1), DType::F32, &device).unwrap(), [1, 1])
                .is_err()
        );
        assert!(
            Fp8WeightScaleLayout::Channel
                .normalize(
                    Tensor::zeros((1, 896, 1), DType::F32, &device).unwrap(),
                    [896, 896]
                )
                .is_err()
        );
        assert!(
            Fp8WeightScaleLayout::Block([128, 128])
                .normalize(
                    Tensor::zeros((1, 7, 7, 1), DType::F32, &device).unwrap(),
                    [896, 896]
                )
                .is_err()
        );
        assert!(
            Fp8WeightScaleLayout::Block([0, 128])
                .logical_shape([896, 896])
                .is_err()
        );

        let spec = Fp8LinearSpec::new(
            CheckpointDialect::ModelOpt,
            Fp8WeightScaleLayout::Tensor,
            Fp8ActivationMode::StaticTensor,
        );
        assert!(
            spec.normalize_activation_scale(Tensor::zeros(1, DType::F16, &device).unwrap())
                .unwrap()
                .dims()
                .is_empty()
        );
        assert!(
            spec.normalize_activation_scale(Tensor::zeros((1, 1), DType::F32, &device).unwrap())
                .is_err()
        );
    }

    #[test]
    fn native_config_canonicalizes_language_model_prefixes() {
        let config = CheckpointQuantConfig::native(
            None,
            None,
            Some("e4m3"),
            &["model.language_model.embed_tokens".to_string()],
        )
        .unwrap();
        assert_eq!(config.resolve_fp8("model.embed_tokens").unwrap(), None);
        assert!(
            config
                .resolve_fp8("model.layers.0.mlp.up_proj")
                .unwrap()
                .is_some()
        );
        assert!(CheckpointQuantConfig::native(None, None, Some("e5m2"), &[]).is_err());
    }

    #[test]
    fn duplicate_scale_aliases_are_rejected() {
        let scale = Tensor::zeros((), DType::F32, &inference_tensor::Device::Cpu).unwrap();
        let vb = crate::ShardedSafeTensors::wrap(
            HashMap::from([
                ("layer.weight_scale".to_string(), scale.clone()),
                ("layer.weight_scale_inv".to_string(), scale),
            ]),
            DType::BF16,
            inference_tensor::Device::Cpu,
        )
        .pp("layer");
        let config = CheckpointQuantConfig::native(None, None, None, &[]).unwrap();
        let spec = config.resolve_fp8("layer").unwrap().unwrap();
        assert!(spec.scale_names.weight_name(&vb).is_err());
    }

    #[test]
    fn native_missing_scale_falls_back_only_for_a_plain_weight() -> CandleResult<()> {
        let device = inference_tensor::Device::Cpu;
        let permissive = crate::QuantizedConfig::Fp8 {
            weight_block_size: None,
            activation_scheme: None,
            fmt: None,
            modules_to_not_convert: Vec::new(),
            mxfp4_experts: None,
        };
        let explicit = crate::QuantizedConfig::Fp8 {
            weight_block_size: None,
            activation_scheme: None,
            fmt: None,
            modules_to_not_convert: vec!["lm_head".to_string()],
            mxfp4_experts: None,
        };
        for config in [permissive, explicit] {
            let load = |dtype| {
                let weight = Tensor::ones((2, 2), DType::F32, &device)?.to_dtype(dtype)?;
                let tensors = HashMap::from([("layer.weight".to_string(), weight)]);
                let vb = crate::ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
                checkpoint_linear_b(2, 2, &config, false, Default::default(), vb.pp("layer"))
            };
            assert_eq!(load(DType::F32)?.dequantize_w()?.dtype(), DType::F32);
            let error = load(DType::F8E4M3).expect_err("codes mean nothing without their scale");
            assert!(error.to_string().contains("missing FP8 weight scale"));
        }
        Ok(())
    }

    #[test]
    fn native_excluded_module_rejects_a_stray_scale() -> CandleResult<()> {
        let device = inference_tensor::Device::Cpu;
        let vb = crate::ShardedSafeTensors::wrap(
            HashMap::from([
                (
                    "layer.weight".to_string(),
                    Tensor::ones((2, 2), DType::F32, &device)?,
                ),
                (
                    "layer.weight_scale".to_string(),
                    Tensor::ones((), DType::F32, &device)?,
                ),
            ]),
            DType::F32,
            device,
        )
        .pp("layer");
        let config = crate::QuantizedConfig::Fp8 {
            weight_block_size: None,
            activation_scheme: None,
            fmt: None,
            modules_to_not_convert: vec!["layer".to_string()],
            mxfp4_experts: None,
        };
        let error = checkpoint_linear_b(2, 2, &config, false, Default::default(), vb)
            .expect_err("an excluded native module must not retain a scale");
        assert!(
            error
                .to_string()
                .contains("unexpectedly has a weight scale")
        );
        Ok(())
    }

    #[test]
    fn compressed_tensors_target_requires_a_scale() -> CandleResult<()> {
        let device = inference_tensor::Device::Cpu;
        let vb = crate::ShardedSafeTensors::wrap(
            HashMap::from([(
                "layer.weight".to_string(),
                Tensor::ones((2, 2), DType::F32, &device)?,
            )]),
            DType::F32,
            device,
        )
        .pp("layer");
        let config: crate::QuantizedConfig = serde_json::from_value(json!({
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": ct_args("tensor")
                }
            }
        }))
        .unwrap();
        let error = checkpoint_linear_b(2, 2, &config, false, Default::default(), vb)
            .expect_err("a compressed-tensors FP8 target must have a scale");
        assert!(error.to_string().contains("missing FP8 weight scale"));
        Ok(())
    }

    #[test]
    fn model_opt_fused_tensor_scales_follow_projection_chunks() -> CandleResult<()> {
        use float8::F8E4M3;

        const N: usize = 8;
        const K: usize = 4;

        let device = inference_tensor::Device::Cpu;
        let weights = Tensor::from_vec(vec![F8E4M3::from_f32(1.0); N * K], (N, K), &device)?;
        let vb = crate::ShardedSafeTensors::wrap(
            HashMap::from([
                (
                    "model.layers.0.mlp.gate_up_proj.weight".to_string(),
                    weights,
                ),
                (
                    "model.layers.0.mlp.gate_up_proj.weight_scale".to_string(),
                    Tensor::from_vec(vec![2f32, 3.0], 2, &device)?,
                ),
                (
                    "model.layers.0.mlp.gate_up_proj.input_scale".to_string(),
                    Tensor::from_vec(vec![0.5f32, 0.75], 2, &device)?,
                ),
            ]),
            DType::BF16,
            device,
        )
        .pp("model.layers.0.mlp.gate_up_proj");
        let config: crate::QuantizedConfig = serde_json::from_value(json!({
            "quant_method": "modelopt",
            "quant_algo": "FP8"
        }))
        .unwrap();

        for (rank, expected) in [(0, 2f32), (1, 2f32), (2, 3f32), (3, 3f32)] {
            let layer = checkpoint_linear_b(
                K,
                N,
                &config,
                false,
                crate::Shard::Simple {
                    dim: 0,
                    rank,
                    world_size: 4,
                },
                vb.clone(),
            )?;
            let weight = layer
                .dequantize_w()?
                .to_dtype(DType::F32)?
                .to_vec2::<f32>()?;
            assert_eq!(weight.len(), N / 4);
            assert!(weight.iter().flatten().all(|value| *value == expected));
        }
        Ok(())
    }

    #[test]
    fn fused_tensor_scale_shards_require_exact_aligned_partitions() -> CandleResult<()> {
        for rank in 0..6 {
            assert_eq!(
                tensor_scale_shard(
                    [12, 4],
                    &[3],
                    crate::Shard::Simple {
                        dim: 0,
                        rank,
                        world_size: 6,
                    },
                    Some(3),
                )?,
                crate::Shard::Offset {
                    dim: 0,
                    offset: rank / 2,
                    len: 1,
                }
            );
        }
        assert_eq!(
            tensor_scale_shard(
                [12, 4],
                &[3],
                crate::Shard::Offset {
                    dim: 0,
                    offset: 8,
                    len: 4,
                },
                Some(3),
            )?,
            crate::Shard::Offset {
                dim: 0,
                offset: 2,
                len: 1,
            }
        );
        assert!(tensor_scale_shard([12, 4], &[2], Default::default(), Some(3)).is_err());
        assert!(tensor_scale_shard([12, 4], &[3], Default::default(), Some(3)).is_err());
        assert!(tensor_scale_shard([12, 4], &[3], Default::default(), None).is_err());
        assert!(
            tensor_scale_shard(
                [12, 4],
                &[3],
                crate::Shard::Simple {
                    dim: 0,
                    rank: 0,
                    world_size: 0,
                },
                Some(3),
            )
            .is_err()
        );
        assert!(
            tensor_scale_shard(
                [12, 4],
                &[3],
                crate::Shard::Offset {
                    dim: 0,
                    offset: 2,
                    len: 4,
                },
                Some(3),
            )
            .is_err()
        );
        Ok(())
    }
}
