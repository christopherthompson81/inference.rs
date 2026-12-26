use std::collections::{BTreeSet, HashMap};

use anyhow::{Context, Result, bail};
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use inference_tensor::quantized::gguf_file::Value;

pub(super) const PROJECTOR_TYPE: &str = "clip.projector_type";
const AUDIO_PROJECTOR_TYPE: &str = "clip.audio.projector_type";
pub(super) const VISION_PROJECTOR_TYPE: &str = "clip.vision.projector_type";

pub(super) struct TensorInventory<'a> {
    shapes: HashMap<&'a str, &'a [usize]>,
}

impl<'a> TensorInventory<'a> {
    pub(super) fn from_archive(archive: &'a GgufArchive) -> Self {
        Self::new(
            archive
                .tensors()
                .iter()
                .map(|(name, info)| (name.as_str(), info.shape())),
        )
    }

    pub(super) fn new(tensors: impl IntoIterator<Item = (&'a str, &'a [usize])>) -> Self {
        Self {
            shapes: tensors.into_iter().collect(),
        }
    }

    pub(super) fn contains(&self, name: &str) -> bool {
        self.shapes.contains_key(name)
    }

    pub(super) fn shape(&self, name: &str) -> Result<&[usize]> {
        self.shapes
            .get(name)
            .copied()
            .with_context(|| format!("cannot find GGUF tensor `{name}`"))
    }

    pub(super) fn layer_indices(&self, prefix: &str) -> BTreeSet<usize> {
        self.shapes
            .keys()
            .filter_map(|name| {
                name.strip_prefix(prefix)?
                    .split_once('.')?
                    .0
                    .parse::<usize>()
                    .ok()
            })
            .collect()
    }

    pub(super) fn require_layers(&self, prefix: &str, family: &str) -> Result<BTreeSet<usize>> {
        let layers = self.layer_indices(prefix);
        let Some(last) = layers.last().copied() else {
            bail!("{family} GGUF has no `{prefix}<layer>` tensors");
        };
        if layers.len() != last + 1 {
            bail!("{family} GGUF has a non-contiguous `{prefix}<layer>` tensor inventory");
        }
        Ok(layers)
    }
}

pub(super) fn validate_architecture(archive: &GgufArchive, expected: &str) -> Result<()> {
    let architecture = required_metadata_string(archive, "general.architecture")?;
    if architecture != expected {
        bail!("expected `{expected}` GGUF architecture, found `{architecture}`");
    }
    Ok(())
}

pub(super) fn validate_projector(archive: &GgufArchive, expected: &str) -> Result<()> {
    let projector = projector_type(archive)?
        .with_context(|| "GGUF vision projector metadata is required".to_string())?;
    if projector != expected {
        bail!("expected `{expected}` vision projector, found `{projector}`");
    }
    Ok(())
}

pub(super) fn projector_type(archive: &GgufArchive) -> Result<Option<&str>> {
    let standalone = metadata_string(archive, PROJECTOR_TYPE)?;
    let mixed = metadata_string(archive, VISION_PROJECTOR_TYPE)?;
    match (standalone, mixed) {
        (Some(left), Some(right)) if left != right => bail!(
            "GGUF projector metadata conflicts: `{PROJECTOR_TYPE}` is `{left}`, \
             `{VISION_PROJECTOR_TYPE}` is `{right}`"
        ),
        (Some(value), _) | (_, Some(value)) => Ok(Some(value)),
        (None, None) => metadata_string(archive, AUDIO_PROJECTOR_TYPE),
    }
}

pub(super) fn metadata_string<'a>(archive: &'a GgufArchive, key: &str) -> Result<Option<&'a str>> {
    match archive.metadata_value(key) {
        Some(Value::String(value)) => Ok(Some(value)),
        Some(_) => bail!("GGUF metadata `{key}` must be a string"),
        None => Ok(None),
    }
}

pub(crate) fn required_metadata_string<'a>(archive: &'a GgufArchive, key: &str) -> Result<&'a str> {
    metadata_string(archive, key)?.with_context(|| format!("GGUF metadata `{key}` is required"))
}

pub(super) fn metadata_usize(archive: &GgufArchive, key: &str) -> Result<usize> {
    map_usize(archive.metadata(), key)
}

pub(super) fn map_usize(metadata: &HashMap<String, Value>, key: &str) -> Result<usize> {
    let value = metadata
        .get(key)
        .with_context(|| format!("GGUF metadata `{key}` is required"))?;
    let value = match value {
        Value::U8(value) => *value as u64,
        Value::U16(value) => *value as u64,
        Value::U32(value) => *value as u64,
        Value::U64(value) => *value,
        Value::I8(value) if *value >= 0 => *value as u64,
        Value::I16(value) if *value >= 0 => *value as u64,
        Value::I32(value) if *value >= 0 => *value as u64,
        Value::I64(value) if *value >= 0 => *value as u64,
        _ => bail!("GGUF metadata `{key}` must be a nonnegative integer"),
    };
    usize::try_from(value).with_context(|| format!("GGUF metadata `{key}` does not fit usize"))
}

pub(super) fn bind(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    native: impl Into<String>,
    source: impl Into<String>,
) {
    let source = source.into();
    if inventory.contains(&source) {
        bindings.insert(native, GgufTensorBinding::tensor(source));
    }
}

pub(super) fn bind_required(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    native: impl Into<String>,
    source: impl Into<String>,
) -> Result<()> {
    let source = source.into();
    inventory.shape(&source)?;
    bindings.insert(native, GgufTensorBinding::tensor(source));
    Ok(())
}

pub(super) fn bind_required_with(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    native: impl Into<String>,
    source: impl Into<String>,
    make_binding: impl FnOnce(String, &[usize]) -> Result<GgufTensorBinding>,
) -> Result<()> {
    let source = source.into();
    let shape = inventory.shape(&source)?;
    bindings.insert(native, make_binding(source, shape)?);
    Ok(())
}

pub(super) fn bind_required_linear(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    native: &str,
    source: &str,
) -> Result<()> {
    bind_required(
        inventory,
        bindings,
        format!("{native}.weight"),
        format!("{source}.weight"),
    )?;
    if inventory.contains(&format!("{source}.bias")) {
        bind_required(
            inventory,
            bindings,
            format!("{native}.bias"),
            format!("{source}.bias"),
        )?;
    }
    Ok(())
}

/// Binds each `{native}.{target}` linear from `{source}.{role}`.
pub(super) fn bind_required_linears(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    native: &str,
    source: &str,
    pairs: &[(&str, &str)],
) -> Result<()> {
    for (target, role) in pairs {
        bind_required_linear(
            inventory,
            bindings,
            &format!("{native}.{target}"),
            &format!("{source}.{role}"),
        )?;
    }
    Ok(())
}

/// A text model's bindings where Transformers keeps the text of a multimodal one: `model.language_model`.
pub(super) fn under_language_model(text: &GgufBindingMap) -> GgufBindingMap {
    text.iter()
        .map(|(native, binding)| {
            let native = match native.strip_prefix("model.") {
                Some(native) => format!("model.language_model.{native}"),
                None => native.to_string(),
            };
            (native, binding.clone())
        })
        .collect()
}

/// A text model's bindings with every name behind `prefix`.
pub(super) fn under_prefix(text: &GgufBindingMap, prefix: &str) -> GgufBindingMap {
    text.iter()
        .map(|(native, binding)| (format!("{prefix}.{native}"), binding.clone()))
        .collect()
}

/// A SigLIP vision tower under `root`, patch embedding included.
pub(super) fn bind_siglip_vision(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    root: &str,
    family: &str,
) -> Result<()> {
    bind_required_linear(
        inventory,
        bindings,
        &format!("{root}.embeddings.patch_embedding"),
        "v.patch_embd",
    )?;
    bind_siglip_encoder(inventory, bindings, root, family)
}

/// A SigLIP vision tower under `root` apart from its patch embedding.
pub(super) fn bind_siglip_encoder(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    root: &str,
    family: &str,
) -> Result<()> {
    bind_required(
        inventory,
        bindings,
        format!("{root}.embeddings.position_embedding.weight"),
        "v.position_embd.weight",
    )?;
    bind_siglip_layers(inventory, bindings, root, family)
}

/// SigLIP 2's linear over flattened patches, which llama.cpp stores as a convolution's `(out, channels, rows, columns)`.
pub(super) fn bind_flattened_patch_embedding(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    root: &str,
) -> Result<()> {
    let native = format!("{root}.embeddings.patch_embedding");
    bind_required_with(
        inventory,
        bindings,
        format!("{native}.weight"),
        "v.patch_embd.weight",
        flattened_patch_layout,
    )?;
    bind(
        inventory,
        bindings,
        format!("{native}.bias"),
        "v.patch_embd.bias",
    );
    Ok(())
}

fn flattened_patch_layout(source: String, shape: &[usize]) -> Result<GgufTensorBinding> {
    if shape.len() != 4 {
        bail!("GGUF patch embedding `{source}` must have rank 4, found {shape:?}");
    }
    let flattened = shape[1..].iter().product();
    Ok(GgufTensorBinding::tensor(source)
        .permute(vec![0, 2, 3, 1])
        .reshape(vec![shape[0], flattened]))
}

/// A SigLIP vision tower's layers and final norm under `root`.
pub(super) fn bind_siglip_layers(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    root: &str,
    family: &str,
) -> Result<()> {
    bind_required_linear(
        inventory,
        bindings,
        &format!("{root}.post_layernorm"),
        "v.post_ln",
    )?;
    bind_siglip_blocks(inventory, bindings, root, family)
}

/// A SigLIP vision tower's layers under `root`, for a model that reads them before the final norm.
pub(super) fn bind_siglip_blocks(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    root: &str,
    family: &str,
) -> Result<()> {
    for layer in inventory.require_layers("v.blk.", family)? {
        let (fc1, fc2) = siglip_mlp_roles(inventory, layer)?;
        bind_required_linears(
            inventory,
            bindings,
            &format!("{root}.encoder.layers.{layer}"),
            &format!("v.blk.{layer}"),
            &[
                ("self_attn.q_proj", "attn_q"),
                ("self_attn.k_proj", "attn_k"),
                ("self_attn.v_proj", "attn_v"),
                ("self_attn.out_proj", "attn_out"),
                ("mlp.fc1", fc1),
                ("mlp.fc2", fc2),
                ("layer_norm1", "ln1"),
                ("layer_norm2", "ln2"),
            ],
        )?;
    }
    Ok(())
}

// fc1 widens to the intermediate size; some converters (SmolVLM's mmproj) name it ffn_down and fc2 ffn_up
fn siglip_mlp_roles(
    inventory: &TensorInventory<'_>,
    layer: usize,
) -> Result<(&'static str, &'static str)> {
    let width = |role: &str| -> Result<usize> {
        Ok(inventory
            .shape(&format!("v.blk.{layer}.{role}.bias"))?
            .iter()
            .product())
    };
    Ok(if width("ffn_down")? > width("ffn_up")? {
        ("ffn_down", "ffn_up")
    } else {
        ("ffn_up", "ffn_down")
    })
}

pub(super) fn bind_llama_text(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    model_prefix: &str,
    lm_head: &str,
    family: &str,
) -> Result<()> {
    bind_required(
        inventory,
        bindings,
        format!("{model_prefix}.embed_tokens.weight"),
        "token_embd.weight",
    )?;
    bind_required(
        inventory,
        bindings,
        format!("{model_prefix}.norm.weight"),
        "output_norm.weight",
    )?;
    bind(
        inventory,
        bindings,
        format!("{lm_head}.weight"),
        "output.weight",
    );
    bind(
        inventory,
        bindings,
        format!("{model_prefix}.rope_freqs.weight"),
        "rope_freqs.weight",
    );

    for layer in inventory.require_layers("blk.", family)? {
        let native = format!("{model_prefix}.layers.{layer}");
        let source = format!("blk.{layer}");
        bind_required_linears(
            inventory,
            bindings,
            &native,
            &source,
            &[
                ("self_attn.q_proj", "attn_q"),
                ("self_attn.k_proj", "attn_k"),
                ("self_attn.v_proj", "attn_v"),
                ("self_attn.o_proj", "attn_output"),
                ("mlp.gate_proj", "ffn_gate"),
                ("mlp.up_proj", "ffn_up"),
                ("mlp.down_proj", "ffn_down"),
            ],
        )?;
        bind_required(
            inventory,
            bindings,
            format!("{native}.input_layernorm.weight"),
            format!("{source}.attn_norm.weight"),
        )?;
        bind_required(
            inventory,
            bindings,
            format!("{native}.post_attention_layernorm.weight"),
            format!("{source}.ffn_norm.weight"),
        )?;
    }
    Ok(())
}

pub(super) fn inverse_llama_permute(
    source: String,
    shape: &[usize],
    heads: usize,
) -> Result<GgufTensorBinding> {
    if shape.is_empty() || heads == 0 || !shape[0].is_multiple_of(heads * 2) {
        bail!(
            "GGUF tensor `{source}` with shape {shape:?} cannot be inverse-permuted across {heads} heads"
        );
    }
    let pair_width = shape[0] / heads / 2;
    let mut reshaped = vec![heads, pair_width, 2];
    reshaped.extend_from_slice(&shape[1..]);
    let mut permutation = vec![0, 2, 1];
    permutation.extend(3..reshaped.len());
    Ok(GgufTensorBinding::tensor(source)
        .reshape(reshaped)
        .permute(permutation)
        .reshape(shape.to_vec()))
}

/// Rows (the first dim) of `heads` heads whose first `dims` are interleaved rotary pairs, back to half-split order;
/// the rest of each head stays as it is.
pub(super) fn inverse_partial_rotary_permute(
    source: String,
    shape: &[usize],
    heads: usize,
    dims: usize,
) -> Result<GgufTensorBinding> {
    let Some(&rows) = shape.first() else {
        bail!("GGUF tensor `{source}` has no rows to permute");
    };
    if heads == 0 || !rows.is_multiple_of(heads) || !dims.is_multiple_of(2) || dims > rows / heads {
        bail!(
            "GGUF tensor `{source}` with shape {shape:?} cannot un-interleave {dims} rotary dims across {heads} heads"
        );
    }
    let head_dim = rows / heads;
    let rest = &shape[1..];
    let mut per_head = vec![heads, head_dim];
    per_head.extend_from_slice(rest);
    let mut pairs = vec![heads, dims / 2, 2];
    pairs.extend_from_slice(rest);
    let mut permutation = vec![0, 2, 1];
    permutation.extend(3..pairs.len());
    let mut rotary = vec![heads, dims];
    rotary.extend_from_slice(rest);
    let head = GgufTensorBinding::tensor(source).reshape(per_head);
    let rotated = head
        .clone()
        .slice(1, 0, dims)
        .reshape(pairs)
        .permute(permutation)
        .reshape(rotary);
    let parts = if dims == head_dim {
        vec![rotated]
    } else {
        vec![rotated, head.slice(1, dims, head_dim - dims)]
    };
    Ok(GgufTensorBinding::concat(parts, 1).reshape(shape.to_vec()))
}

/// One-layer SigLIP vision tower tensors for binding tests.
#[cfg(test)]
pub(super) fn siglip_test_tensors() -> Vec<(String, Vec<usize>)> {
    let mut tensors = vec![
        ("v.patch_embd.weight".to_string(), vec![8, 3, 2, 2]),
        ("v.patch_embd.bias".to_string(), vec![8]),
        ("v.position_embd.weight".to_string(), vec![16, 8]),
        ("v.post_ln.weight".to_string(), vec![8]),
        ("v.post_ln.bias".to_string(), vec![8]),
    ];
    for role in [
        "attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down", "ln1", "ln2",
    ] {
        tensors.push((format!("v.blk.0.{role}.weight"), vec![8, 8]));
        tensors.push((format!("v.blk.0.{role}.bias"), vec![8]));
    }
    tensors
}

#[cfg(test)]
pub(super) fn binding_sources(bindings: &GgufBindingMap) -> BTreeSet<String> {
    fn collect(binding: &GgufTensorBinding, sources: &mut BTreeSet<String>) {
        match binding {
            GgufTensorBinding::Tensor(name)
            | GgufTensorBinding::Mxfp4Blocks(name)
            | GgufTensorBinding::Mxfp4Scales(name) => {
                sources.insert(name.clone());
            }
            GgufTensorBinding::Slice { input, .. }
            | GgufTensorBinding::Transpose { input, .. }
            | GgufTensorBinding::Permute { input, .. }
            | GgufTensorBinding::Reshape { input, .. }
            | GgufTensorBinding::Affine { input, .. }
            | GgufTensorBinding::Log { input }
            | GgufTensorBinding::InverseSoftplus { input }
            | GgufTensorBinding::Cast { input, .. } => collect(input, sources),
            GgufTensorBinding::Concat { inputs, .. }
            | GgufTensorBinding::Stack { inputs, .. }
            | GgufTensorBinding::Interleave { inputs, .. } => {
                for input in inputs {
                    collect(input, sources);
                }
            }
        }
    }

    let mut sources = BTreeSet::new();
    for (_, binding) in bindings.iter() {
        collect(binding, &mut sources);
    }
    sources
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_names_move_under_the_language_model() {
        let tensor = |name: &str| GgufTensorBinding::Tensor(name.to_string());
        let text = GgufBindingMap::from_iter([
            (
                "model.norm.weight".to_string(),
                tensor("output_norm.weight"),
            ),
            ("lm_head.weight".to_string(), tensor("output.weight")),
        ]);
        let moved = under_language_model(&text);
        assert_eq!(
            moved.get("model.language_model.norm.weight"),
            Some(&tensor("output_norm.weight"))
        );
        assert_eq!(moved.get("lm_head.weight"), Some(&tensor("output.weight")));
    }
}
