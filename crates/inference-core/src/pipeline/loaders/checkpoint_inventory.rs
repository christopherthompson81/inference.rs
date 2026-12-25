use std::path::PathBuf;

use anyhow::{Context, Result};
use inference_quant::safetensors::MmapedSafetensors;
use inference_tensor::DType;
use safetensors::{tensor::Dtype as SafeDtype, tensor::TensorView};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CheckpointDeviceMapSizes {
    pub(crate) layer_sizes_in_bytes: Vec<usize>,
    pub(crate) non_mapped_size_in_bytes: usize,
    pub(crate) total_model_size_in_bytes: usize,
    // each layer's per-expert MoE tensors (`experts.<e>.`) and how many experts they hold, for an expert cache
    pub(crate) layer_expert_bytes: Vec<usize>,
    pub(crate) layer_experts: Vec<usize>,
}

// a hashed n-gram table (Qwen3.8-Flash-Next's PLE) loads into host memory whatever the checkpoint
const HOST_TABLE: &str = ".ngram_embedding.";
const EXPERTS: &str = ".experts.";
// EXL3 experts (trellis-coded) have a host-memory path on CUDA alone
const HOST_EXPERT_TENSOR: &str = ".trellis";
// an NVFP4 expert's second level (ModelOpt's, compressed-tensors'): experts CUDA and Vulkan keep in host memory
const NVFP4_EXPERT_GLOBALS: [&str; 2] = [".weight_scale_2", ".weight_global_scale"];
const EXPERT_STACK_DIMS: usize = 3;
const BLOCK_SCALE: &str = "weight_scale";
const PACKED_CODES: &str = "weight_packed";
const PACKED_SCALE: &str = "weight_scale";
// DeepSeek V4's own names, its codes in I8
const NATIVE_CODES: &str = "weight";
const NATIVE_SCALE: &str = "scale";
const TOKEN_TABLE: &str = "embed_tokens";

// the expert index of a per-expert tensor name (`...experts.<e>.<proj>...`)
fn expert_index(name: &str) -> Option<usize> {
    let rest = &name[name.find(EXPERTS)? + EXPERTS.len()..];
    rest.split('.').next()?.parse().ok()
}

fn is_float(dtype: SafeDtype) -> bool {
    matches!(
        dtype,
        SafeDtype::F4
            | SafeDtype::F6_E2M3
            | SafeDtype::F6_E3M2
            | SafeDtype::F8_E4M3
            | SafeDtype::F8_E4M3FNUZ
            | SafeDtype::F8_E5M2
            | SafeDtype::F8_E5M2FNUZ
            | SafeDtype::F8_E8M0
            | SafeDtype::F16
            | SafeDtype::BF16
            | SafeDtype::F32
            | SafeDtype::F64
    )
}

fn is_sub_byte(dtype: SafeDtype) -> bool {
    matches!(
        dtype,
        SafeDtype::F4 | SafeDtype::F6_E2M3 | SafeDtype::F6_E3M2
    )
}

fn is_runtime_f32_scale(name: &str) -> bool {
    matches!(
        name.rsplit('.').next(),
        Some("weight_scale" | "weight_scale_inv" | "input_scale" | "activation_scale")
    )
}

fn runtime_tensor_bytes(
    name: &str,
    view: &TensorView<'_>,
    target_dtype: DType,
    cuda: bool,
    vulkan: bool,
) -> Result<usize> {
    let stored_bytes = view.data().len();
    let e4m3 = view.dtype() == SafeDtype::F8_E4M3;
    // NVFP4's E4M3 block scales stay a byte each, inside the blocks the kernels read
    let block_scale = e4m3 && name.rsplit('.').next() == Some(BLOCK_SCALE);
    if is_sub_byte(view.dtype()) || !is_float(view.dtype()) || block_scale {
        return Ok(stored_bytes);
    }
    // stacked experts keep their codes on every device
    if e4m3 && view.shape().len() == EXPERT_STACK_DIMS {
        return Ok(stored_bytes);
    }
    let elements = view
        .shape()
        .iter()
        .try_fold(1usize, |elements, dim| elements.checked_mul(*dim))
        .context("checkpoint tensor element count overflow")?;
    if let [rows, cols] = *view.shape()
        && e4m3
        && let Some(bytes) = inference_quant::Fp8Storage::on(cuda, vulkan, cols).bytes(rows, cols)
    {
        return Ok(bytes);
    }
    if vulkan
        && target_dtype == DType::F32
        && name.contains(TOKEN_TABLE)
        && inference_nn::layers::vulkan_embedding_reads_f16(elements)
    {
        return Ok(elements * DType::F16.size_in_bytes());
    }
    let runtime_element_bytes = if is_runtime_f32_scale(name) {
        DType::F32.size_in_bytes()
    } else {
        target_dtype.size_in_bytes()
    };
    let runtime_bytes = elements
        .checked_mul(runtime_element_bytes)
        .context("checkpoint tensor runtime size overflow")?;
    Ok(stored_bytes.max(runtime_bytes))
}

// the scales of 4-bit codes stay as wide as stored, inside the blocks the kernels read
fn is_packed_scale(safetensors: &MmapedSafetensors, name: &str) -> bool {
    let Some((module, tensor)) = name.rsplit_once('.') else {
        return false;
    };
    let codes = |codes: &str| safetensors.get(&format!("{module}.{codes}"));
    match tensor {
        PACKED_SCALE => codes(PACKED_CODES).is_ok(),
        NATIVE_SCALE => codes(NATIVE_CODES).is_ok_and(|view| view.dtype() == SafeDtype::I8),
        _ => false,
    }
}

pub(crate) fn checkpoint_runtime_size(
    paths: &[PathBuf],
    target_dtype: DType,
) -> Result<Option<usize>> {
    checkpoint_runtime_size_where(paths, target_dtype, |_| true)
}

/// As [`checkpoint_runtime_size`], over the tensors `keep` names only.
pub(crate) fn checkpoint_runtime_size_where(
    paths: &[PathBuf],
    target_dtype: DType,
    keep: impl Fn(&str) -> bool,
) -> Result<Option<usize>> {
    if paths.is_empty()
        || paths
            .iter()
            .any(|path| path.extension().and_then(|ext| ext.to_str()) != Some("safetensors"))
    {
        return Ok(None);
    }

    let safetensors = unsafe {
        MmapedSafetensors::multi_unique(paths).context("reading checkpoint tensor inventory")?
    };
    safetensors
        .tensors()
        .into_iter()
        .filter(|(name, _)| keep(name))
        .try_fold(0usize, |total, (name, view)| {
            let bytes = if is_packed_scale(&safetensors, &name) {
                view.data().len()
            } else {
                runtime_tensor_bytes(&name, &view, target_dtype, false, false)?
            };
            total
                .checked_add(bytes)
                .context("checkpoint runtime size overflow")
        })
        .map(Some)
}

pub(crate) fn checkpoint_device_map_sizes(
    paths: &[PathBuf],
    num_layers: usize,
    target_dtype: DType,
    vulkan: bool,
    cuda: bool,
    layer_index: impl Fn(&str) -> Option<usize>,
    tensor_bytes: impl Fn(&str, &str, usize) -> Option<usize>,
) -> Result<Option<CheckpointDeviceMapSizes>> {
    if paths.is_empty()
        || paths
            .iter()
            .any(|path| path.extension().and_then(|ext| ext.to_str()) != Some("safetensors"))
    {
        return Ok(None);
    }

    let safetensors = unsafe {
        MmapedSafetensors::multi_unique(paths).context("reading checkpoint tensor inventory")?
    };
    let mut layer_sizes_in_bytes = vec![0usize; num_layers];
    let mut non_mapped_size_in_bytes = 0usize;
    let (mut layer_expert_bytes, mut layer_experts) =
        (vec![0usize; num_layers], vec![0usize; num_layers]);
    let mut host_experts = false;

    for (name, view) in safetensors.tensors() {
        if name.contains(HOST_TABLE) {
            continue;
        }
        let bytes = match tensor_bytes(&name, &format!("{:?}", view.dtype()), view.data().len()) {
            Some(bytes) => bytes,
            None if is_packed_scale(&safetensors, &name) => view.data().len(),
            None => runtime_tensor_bytes(&name, &view, target_dtype, cuda, vulkan)?,
        };
        if let Some(layer_idx) = layer_index(&name)
            && let Some(expert) = expert_index(&name)
            && layer_idx < num_layers
        {
            layer_expert_bytes[layer_idx] += bytes;
            layer_experts[layer_idx] = layer_experts[layer_idx].max(expert + 1);
            // int4 codes come packed in I32 words, the other packed formats in bytes
            let int4 = name.ends_with(PACKED_CODES) && view.dtype() == SafeDtype::I32;
            host_experts |= int4
                || NVFP4_EXPERT_GLOBALS.iter().any(|g| name.ends_with(g))
                || (cuda
                    && (name.ends_with(HOST_EXPERT_TENSOR) || view.dtype() == SafeDtype::F8_E8M0));
        }
        if let Some(layer_idx) = layer_index(&name) {
            let Some(layer_size) = layer_sizes_in_bytes.get_mut(layer_idx) else {
                return Ok(None);
            };
            *layer_size = layer_size
                .checked_add(bytes)
                .context("checkpoint layer size overflow")?;
        } else {
            non_mapped_size_in_bytes = non_mapped_size_in_bytes
                .checked_add(bytes)
                .context("checkpoint non-mapped size overflow")?;
        }
    }

    if layer_sizes_in_bytes.contains(&0) {
        return Ok(None);
    }
    if !host_experts {
        layer_expert_bytes.fill(0);
        layer_experts.fill(0);
    }
    let mapped_size = layer_sizes_in_bytes
        .iter()
        .try_fold(0usize, |total, size| total.checked_add(*size))
        .context("checkpoint mapped size overflow")?;
    let total_model_size_in_bytes = mapped_size
        .checked_add(non_mapped_size_in_bytes)
        .context("checkpoint total size overflow")?;
    Ok(Some(CheckpointDeviceMapSizes {
        layer_sizes_in_bytes,
        non_mapped_size_in_bytes,
        total_model_size_in_bytes,
        layer_expert_bytes,
        layer_experts,
    }))
}

#[cfg(test)]
mod tests {
    use inference_nn::loaders::standard_layer_index;
    use std::collections::HashMap;

    use safetensors::{serialize_to_file, tensor::TensorView};
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn standard_layers_exclude_auxiliary_models() {
        assert_eq!(
            standard_layer_index("model.language_model.layers.63.mlp.up_proj.weight"),
            Some(63)
        );
        assert_eq!(
            standard_layer_index("model.vision_model.encoder.layers.0.self_attn.weight"),
            None
        );
        assert_eq!(standard_layer_index("mtp.layers.0.mlp.weight"), None);
    }

    #[test]
    fn host_cacheable_experts_count_for_an_expert_cache() -> Result<()> {
        let dir = tempdir()?;
        let words = vec![0u8; 8];
        let signs = vec![0u8; 4];
        let inventory =
            |vulkan: bool, names: &[(&str, SafeDtype, Vec<usize>, &[u8])]| -> Result<_> {
                let path = dir.path().join("weights.safetensors");
                let tensors = names
                    .iter()
                    .map(|(name, dtype, shape, data)| {
                        Ok((*name, TensorView::new(*dtype, shape.clone(), data)?))
                    })
                    .collect::<Result<HashMap<_, _>>>()?;
                serialize_to_file(tensors, None, &path)?;
                Ok(checkpoint_device_map_sizes(
                    &[path],
                    1,
                    DType::BF16,
                    vulkan,
                    !vulkan,
                    standard_layer_index,
                    |_, _, _| None,
                )?
                .unwrap())
            };
        let exl3_tensors: [(&str, SafeDtype, Vec<usize>, &[u8]); 5] = [
            (
                "model.layers.0.mlp.experts.0.up_proj.trellis",
                SafeDtype::I16,
                vec![2, 2],
                &words,
            ),
            (
                "model.layers.0.mlp.experts.0.up_proj.suh",
                SafeDtype::F16,
                vec![2],
                &signs,
            ),
            (
                "model.layers.0.mlp.experts.1.up_proj.trellis",
                SafeDtype::I16,
                vec![2, 2],
                &words,
            ),
            (
                "model.layers.0.mlp.experts.1.up_proj.suh",
                SafeDtype::F16,
                vec![2],
                &signs,
            ),
            (
                "model.layers.0.norm.weight",
                SafeDtype::BF16,
                vec![2],
                &signs,
            ),
        ];
        let exl3 = inventory(false, &exl3_tensors)?;
        assert_eq!(exl3.layer_experts, [2]);
        assert_eq!(exl3.layer_expert_bytes, [24]);
        // trellis experts stay resident on Vulkan; NVFP4 checkpoint ones (their second level) offload on both
        assert_eq!(inventory(true, &exl3_tensors)?.layer_experts, [0]);
        let nvfp4 = [
            (
                "model.layers.0.mlp.experts.0.up_proj.weight",
                SafeDtype::U8,
                vec![8],
                &words[..],
            ),
            (
                "model.layers.0.mlp.experts.0.up_proj.weight_scale_2",
                SafeDtype::F32,
                vec![1],
                &signs[..],
            ),
            (
                "model.layers.0.mlp.experts.1.up_proj.weight",
                SafeDtype::U8,
                vec![8],
                &words[..],
            ),
            (
                "model.layers.0.mlp.experts.1.up_proj.weight_scale_2",
                SafeDtype::F32,
                vec![1],
                &signs[..],
            ),
        ];
        let on_vulkan = inventory(true, &nvfp4)?;
        assert_eq!(on_vulkan.layer_experts, [2]);
        assert_eq!(on_vulkan.layer_expert_bytes, [24]);
        assert_eq!(inventory(false, &nvfp4)?.layer_experts, [2]);
        // int4 codes with the BF16 scales that stay two bytes in their blocks
        let int4 = [
            (
                "model.layers.0.mlp.experts.0.up_proj.weight_packed",
                SafeDtype::I32,
                vec![1, 2],
                &words[..],
            ),
            (
                "model.layers.0.mlp.experts.0.up_proj.weight_scale",
                SafeDtype::BF16,
                vec![1, 2],
                &signs[..],
            ),
        ];
        for vulkan in [false, true] {
            let sizes = inventory(vulkan, &int4)?;
            assert_eq!(sizes.layer_experts, [1]);
            assert_eq!(sizes.layer_expert_bytes, [12]);
        }
        // DeepSeek V4's MXFP4 experts, whose E8M0 scales stay a byte each, offload on CUDA only
        let fp4 = [
            (
                "model.layers.0.mlp.experts.0.w1.weight",
                SafeDtype::I8,
                vec![1, 8],
                &words[..],
            ),
            (
                "model.layers.0.mlp.experts.0.w1.scale",
                SafeDtype::F8_E8M0,
                vec![1, 4],
                &signs[..],
            ),
        ];
        let sizes = inventory(false, &fp4)?;
        assert_eq!(sizes.layer_sizes_in_bytes, [12]);
        assert_eq!(sizes.layer_experts, [1]);
        assert_eq!(sizes.layer_expert_bytes, [12]);
        assert_eq!(inventory(true, &fp4)?.layer_experts, [0]);
        let dense = inventory(
            false,
            &[
                (
                    "model.layers.0.mlp.experts.0.up_proj.weight",
                    SafeDtype::BF16,
                    vec![4],
                    &words,
                ),
                (
                    "model.layers.0.mlp.experts.1.up_proj.weight",
                    SafeDtype::BF16,
                    vec![4],
                    &words,
                ),
            ],
        )?;
        assert_eq!(dense.layer_experts, [0]);
        assert_eq!(dense.layer_expert_bytes, [0]);
        Ok(())
    }

    #[test]
    fn mixed_fp8_checkpoint_inventory_accounts_runtime_scales() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("weights.safetensors");
        let fp8 = vec![0u8; 16];
        let scale = vec![0u8; 2];
        let norm = vec![0u8; 4];
        let vision = vec![0u8; 8];
        let tensors = HashMap::from([
            (
                "model.layers.0.proj.weight",
                TensorView::new(SafeDtype::F8_E4M3, vec![4, 4], &fp8)?,
            ),
            (
                "model.layers.0.proj.weight_scale_inv",
                TensorView::new(SafeDtype::BF16, vec![1], &scale)?,
            ),
            (
                "model.layers.0.norm.weight",
                TensorView::new(SafeDtype::BF16, vec![2], &norm)?,
            ),
            (
                "model.layers.1.proj.weight",
                TensorView::new(SafeDtype::F8_E4M3, vec![4, 4], &fp8)?,
            ),
            (
                "model.layers.1.proj.weight_scale_inv",
                TensorView::new(SafeDtype::BF16, vec![1], &scale)?,
            ),
            (
                "model.layers.1.norm.weight",
                TensorView::new(SafeDtype::BF16, vec![2], &norm)?,
            ),
            (
                "model.visual.proj.weight",
                TensorView::new(SafeDtype::BF16, vec![4], &vision)?,
            ),
        ]);
        serialize_to_file(tensors, None, &path)?;

        let sizes = checkpoint_device_map_sizes(
            std::slice::from_ref(&path),
            2,
            DType::BF16,
            false,
            false,
            standard_layer_index,
            |_, _, _| None,
        )?
        .unwrap();
        assert_eq!(sizes.layer_sizes_in_bytes, [40, 40]);
        assert_eq!(sizes.non_mapped_size_in_bytes, 8);
        assert_eq!(sizes.total_model_size_in_bytes, 88);
        assert_eq!(
            checkpoint_runtime_size(std::slice::from_ref(&path), DType::BF16)?,
            Some(88)
        );
        Ok(())
    }

    #[test]
    fn incomplete_layer_inventory_falls_back() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("weights.safetensors");
        let bytes = vec![0u8; 16];
        let tensors = HashMap::from([(
            "model.layers.0.proj.weight",
            TensorView::new(SafeDtype::F8_E4M3, vec![4, 4], &bytes)?,
        )]);
        serialize_to_file(tensors, None, &path)?;

        assert!(
            checkpoint_device_map_sizes(
                &[path],
                2,
                DType::BF16,
                false,
                false,
                standard_layer_index,
                |_, _, _| None
            )?
            .is_none()
        );
        Ok(())
    }

    // ModelOpt's mixed checkpoints (NVFP4 MLP blocks, per-tensor FP8 attention) beside a blockwise FP8 linear
    #[test]
    fn block_scales_stay_bytes_and_fp8_sizes_by_its_storage() -> Result<()> {
        use inference_quant::Fp8Storage;
        const ROWS: usize = 4;
        const COLS: usize = 64;
        const NVFP4_GROUP: usize = 16;
        let dir = tempdir()?;
        let path = dir.path().join("weights.safetensors");
        let (nibbles, scales) = (
            vec![0u8; ROWS * COLS / 2],
            vec![0u8; ROWS * COLS / NVFP4_GROUP],
        );
        const COL_BLOCKS: usize = 2;
        let stack = vec![0u8; 2 * ROWS * COLS];
        let (fp8, tensor_scale, block_scales) = (
            vec![0u8; ROWS * COLS],
            vec![0u8; DType::F32.size_in_bytes()],
            vec![0u8; COL_BLOCKS * DType::F32.size_in_bytes()],
        );
        let tensors = HashMap::from([
            (
                "model.layers.0.mlp.up_proj.weight",
                TensorView::new(SafeDtype::U8, vec![ROWS, COLS / 2], &nibbles)?,
            ),
            (
                "model.layers.0.mlp.up_proj.weight_scale",
                TensorView::new(SafeDtype::F8_E4M3, vec![ROWS, COLS / NVFP4_GROUP], &scales)?,
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                TensorView::new(SafeDtype::F8_E4M3, vec![ROWS, COLS], &fp8)?,
            ),
            (
                "model.layers.0.self_attn.q_proj.weight_scale",
                TensorView::new(SafeDtype::F32, vec![], &tensor_scale)?,
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                TensorView::new(SafeDtype::F8_E4M3, vec![ROWS, COLS], &fp8)?,
            ),
            (
                "model.layers.0.self_attn.k_proj.weight_scale_inv",
                TensorView::new(SafeDtype::F32, vec![1, COL_BLOCKS], &block_scales)?,
            ),
            (
                "model.layers.0.mlp.experts.down_proj",
                TensorView::new(SafeDtype::F8_E4M3, vec![2, ROWS, COLS], &stack)?,
            ),
        ]);
        serialize_to_file(tensors, None, &path)?;
        let layer_bytes = |dtype, cuda, vulkan| -> Result<usize> {
            let sizes = checkpoint_device_map_sizes(
                std::slice::from_ref(&path),
                1,
                dtype,
                vulkan,
                cuda,
                standard_layer_index,
                |_, _, _| None,
            )?;
            Ok(sizes.unwrap().layer_sizes_in_bytes[0])
        };
        // and what every device keeps as stored
        let nvfp4 = nibbles.len() + scales.len() + stack.len();
        let scales = tensor_scale.len() + block_scales.len();
        let fp8_bf16 = fp8.len() * DType::BF16.size_in_bytes();
        // CUDA keeps both layouts' E4M3 bytes where its kernels are built, Vulkan always
        let cuda = Fp8Storage::on(true, false, COLS)
            .bytes(ROWS, COLS)
            .unwrap_or(fp8_bf16);
        assert_eq!(
            layer_bytes(DType::BF16, true, false)?,
            nvfp4 + 2 * cuda + scales
        );
        assert_eq!(
            layer_bytes(DType::F32, false, true)?,
            nvfp4 + 2 * fp8.len() + scales
        );
        assert_eq!(
            layer_bytes(DType::BF16, false, false)?,
            nvfp4 + 2 * fp8_bf16 + scales
        );
        Ok(())
    }
}
