//! Memory-mapped shard-streaming safetensors store for MAGI-2.
//!
//! Full MAGI-2 weights are ~965 GB in BF16 and ~215 GB in `AtomicChat/MAGI-2-W3A8` (41 shards).
//! `Magi2ShardStore` keeps all shards memory-mapped on disk, parses headers once, and supports:
//! - loading a single layer's dense weights on demand and dropping them immediately after the layer;
//! - slicing a **single routed expert** `[1, ...]` directly out of a 3D MoE bank (`[4096, ...]`)
//!   from the mmap without ever materializing all 4,096 experts in RAM or VRAM.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use float8::F8E4M3;
use half::{bf16, f16};
use inference_tensor::{DType, Device, Result, Tensor};
use memmap2::Mmap;
use serde::Deserialize;

use crate::magi2::w3a8::{ComfyQuantMeta, Magi2Linear, dequantize_weight_tensor};

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

#[derive(Clone, Debug)]
struct TensorEntry {
    shard_idx: usize,
    dtype: safetensors::Dtype,
    shape: Vec<usize>,
    /// Absolute byte offset in the mmap'd shard file (already includes the 8 + header_len prefix).
    data_start: usize,
    data_end: usize,
}

/// Memory-mapped multi-shard safetensors store with O(1) tensor and dim-0 expert-slice access.
pub struct Magi2ShardStore {
    shards: Vec<Arc<Mmap>>,
    entries: HashMap<String, TensorEntry>,
}

impl Magi2ShardStore {
    /// Open a MAGI-2 checkpoint directory (containing `model.safetensors.index.json` or a single
    /// `model.safetensors`) or a direct `.safetensors` file path.
    pub fn open(path: &Path) -> Result<Self> {
        let shard_paths: Vec<PathBuf> = if path.is_file() {
            vec![path.to_path_buf()]
        } else {
            let index_path = path.join("model.safetensors.index.json");
            if index_path.exists() {
                let text = std::fs::read_to_string(&index_path).map_err(|e| {
                    inference_tensor::Error::Msg(format!(
                        "failed to read {}: {e}",
                        index_path.display()
                    ))
                })?;
                let index: SafetensorsIndex = serde_json::from_str(&text).map_err(|e| {
                    inference_tensor::Error::Msg(format!(
                        "failed to parse {}: {e}",
                        index_path.display()
                    ))
                })?;
                let mut unique: Vec<String> = index.weight_map.into_values().collect();
                unique.sort();
                unique.dedup();
                unique.into_iter().map(|rel| path.join(rel)).collect()
            } else {
                let single = path.join("model.safetensors");
                if single.exists() {
                    vec![single]
                } else {
                    let mut found: Vec<PathBuf> = std::fs::read_dir(path)
                        .map_err(|e| {
                            inference_tensor::Error::Msg(format!(
                                "failed to list {}: {e}",
                                path.display()
                            ))
                        })?
                        .filter_map(|e| e.ok().map(|e| e.path()))
                        .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
                        .collect();
                    found.sort();
                    if found.is_empty() {
                        inference_tensor::bail!(
                            "no .safetensors shards found in {}",
                            path.display()
                        );
                    }
                    found
                }
            }
        };

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut entries = HashMap::new();
        for (shard_idx, shard_path) in shard_paths.iter().enumerate() {
            let file = File::open(shard_path).map_err(|e| {
                inference_tensor::Error::Msg(format!(
                    "failed to open {}: {e}",
                    shard_path.display()
                ))
            })?;
            // SAFETY: safetensors checkpoint files are immutable on disk during inference.
            let mmap = unsafe { Mmap::map(&file) }.map_err(|e| {
                inference_tensor::Error::Msg(format!(
                    "failed to mmap {}: {e}",
                    shard_path.display()
                ))
            })?;
            let (header_len, meta) =
                safetensors::SafeTensors::read_metadata(&mmap).map_err(|e| {
                    inference_tensor::Error::Msg(format!(
                        "failed to parse safetensors header {}: {e}",
                        shard_path.display()
                    ))
                })?;
            let base = 8 + header_len;
            for (name, info) in meta.tensors() {
                let (off0, off1) = info.data_offsets;
                entries.insert(
                    name,
                    TensorEntry {
                        shard_idx,
                        dtype: info.dtype,
                        shape: info.shape.clone(),
                        data_start: base + off0,
                        data_end: base + off1,
                    },
                );
            }
            shards.push(Arc::new(mmap));
        }

        Ok(Self { shards, entries })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.entries.get(name).map(|e| e.shape.as_slice())
    }

    pub fn num_tensors(&self) -> usize {
        self.entries.len()
    }

    fn entry(&self, name: &str) -> Result<&TensorEntry> {
        self.entries.get(name).ok_or_else(|| {
            inference_tensor::Error::Msg(format!("MAGI-2 tensor `{name}` not found in checkpoint"))
        })
    }

    /// Raw bytes of tensor `name` directly from its mmap'd shard.
    pub fn raw_bytes(&self, name: &str) -> Result<&[u8]> {
        let e = self.entry(name)?;
        Ok(&self.shards[e.shard_idx][e.data_start..e.data_end])
    }

    /// Raw bytes of a single dim-0 slice `tensor[index]` directly from its mmap'd shard.
    pub fn raw_slice_dim0(
        &self,
        name: &str,
        index: usize,
    ) -> Result<(&[u8], safetensors::Dtype, Vec<usize>)> {
        let e = self.entry(name)?;
        if e.shape.is_empty() || index >= e.shape[0] {
            inference_tensor::bail!(
                "MAGI-2 tensor `{name}` shape {:?} cannot slice dim0={index}",
                e.shape
            );
        }
        let total_bytes = e.data_end - e.data_start;
        let slice_bytes = total_bytes / e.shape[0];
        let start = e.data_start + index * slice_bytes;
        let end = start + slice_bytes;
        Ok((
            &self.shards[e.shard_idx][start..end],
            e.dtype,
            e.shape[1..].to_vec(),
        ))
    }

    /// Read a `comfy_quant` JSON metadata tensor if `{prefix}.comfy_quant` exists.
    pub fn read_comfy_quant(&self, prefix: &str) -> Result<Option<ComfyQuantMeta>> {
        let key = format!("{prefix}.comfy_quant");
        if !self.contains(&key) {
            return Ok(None);
        }
        let bytes = self.raw_bytes(&key)?;
        let meta: ComfyQuantMeta = serde_json::from_slice(bytes).map_err(|e| {
            inference_tensor::Error::Msg(format!("failed to parse `{key}` JSON: {e}"))
        })?;
        Ok(Some(meta))
    }

    /// Load a tensor onto `device`, converting to `target_dtype`.
    pub fn load_tensor(&self, name: &str, device: &Device, target_dtype: DType) -> Result<Tensor> {
        let e = self.entry(name)?;
        let bytes = &self.shards[e.shard_idx][e.data_start..e.data_end];
        bytes_to_tensor(bytes, e.dtype, &e.shape, device, target_dtype)
    }

    /// Load a single dim-0 slice `tensor[index]` onto `device`, converting to `target_dtype`.
    pub fn load_tensor_slice_dim0(
        &self,
        name: &str,
        index: usize,
        device: &Device,
        target_dtype: DType,
    ) -> Result<Tensor> {
        let (bytes, dtype, shape) = self.raw_slice_dim0(name, index)?;
        bytes_to_tensor(bytes, dtype, &shape, device, target_dtype)
    }

    /// Load a linear weight at `{prefix}.weight` — automatically handling both plain dense tensors
    /// and `comfy_quant` W3A8/W4A8/W5A8/W6A8 quantized tensors.
    pub fn load_linear(
        &self,
        prefix: &str,
        num_modality: usize,
        device: &Device,
        compute_dtype: DType,
    ) -> Result<Magi2Linear> {
        if let Some(meta) = self.read_comfy_quant(prefix)? {
            let w_name = format!("{prefix}.weight");
            let sr_name = format!("{prefix}.weight_s_rel");
            let sc_name = format!("{prefix}.weight_s_channel");
            let cb_name = format!("{prefix}.weight_codebook");

            let w_entry = self.entry(&w_name)?;
            let sr_entry = self.entry(&sr_name)?;
            if w_entry.shape.len() != 2 || sr_entry.shape.len() != 2 {
                inference_tensor::bail!(
                    "expected 2D quantized linear at `{prefix}`, got {:?} and {:?}",
                    w_entry.shape,
                    sr_entry.shape
                );
            }
            let n_rows = w_entry.shape[0];
            let k = sr_entry.shape[1] * meta.group_size;
            let qbytes = self.raw_bytes(&w_name)?;
            let s_rel = decode_f32_slice(self.raw_bytes(&sr_name)?, sr_entry.dtype)?;
            let sc_entry = self.entry(&sc_name)?;
            let s_channel = decode_f32_slice(self.raw_bytes(&sc_name)?, sc_entry.dtype)?;
            let codebook = if self.contains(&cb_name) {
                let cb_entry = self.entry(&cb_name)?;
                Some(decode_f32_slice(self.raw_bytes(&cb_name)?, cb_entry.dtype)?)
            } else {
                None
            };
            // Keep weight in rotated basis and rotate activations once during forward().
            let weight = dequantize_weight_tensor(
                qbytes,
                &s_rel,
                &s_channel,
                codebook.as_deref(),
                n_rows,
                k,
                &meta,
                false,
                compute_dtype,
                device,
            )?;
            return Magi2Linear::from_weight(weight, num_modality, meta.convrot_groupsize);
        }

        let weight = self.load_tensor(&format!("{prefix}.weight"), device, compute_dtype)?;
        Magi2Linear::from_weight(weight, num_modality, 0)
    }

    /// Load a **single expert** `expert_idx` from a 3D MoE bank `{prefix}.weight` (`[num_total_experts, out, in]`),
    /// returning `(weight_2d [out, in], convrot_groupsize)`.
    ///
    /// Only the bytes of that single expert are read from the memory-mapped shard!
    pub fn load_expert_slice(
        &self,
        prefix: &str,
        expert_idx: usize,
        device: &Device,
        compute_dtype: DType,
    ) -> Result<(Tensor, usize)> {
        if let Some(meta) = self.read_comfy_quant(prefix)? {
            let w_name = format!("{prefix}.weight");
            let sr_name = format!("{prefix}.weight_s_rel");
            let sc_name = format!("{prefix}.weight_s_channel");
            let cb_name = format!("{prefix}.weight_codebook");

            let (qbytes, _qdt, qshape) = self.raw_slice_dim0(&w_name, expert_idx)?;
            let (sr_bytes, srdt, sr_shape) = self.raw_slice_dim0(&sr_name, expert_idx)?;
            let (sc_bytes, scdt, _sc_shape) = self.raw_slice_dim0(&sc_name, expert_idx)?;
            if qshape.len() != 2 || sr_shape.len() != 2 {
                inference_tensor::bail!(
                    "expected 3D MoE bank at `{prefix}`, got slice shapes {:?} and {:?}",
                    qshape,
                    sr_shape
                );
            }
            let n_rows = qshape[0];
            let k = sr_shape[1] * meta.group_size;
            let s_rel = decode_f32_slice(sr_bytes, srdt)?;
            let s_channel = decode_f32_slice(sc_bytes, scdt)?;
            let codebook = if self.contains(&cb_name) {
                let cb_entry = self.entry(&cb_name)?;
                Some(decode_f32_slice(self.raw_bytes(&cb_name)?, cb_entry.dtype)?)
            } else {
                None
            };
            let weight = dequantize_weight_tensor(
                qbytes,
                &s_rel,
                &s_channel,
                codebook.as_deref(),
                n_rows,
                k,
                &meta,
                false,
                compute_dtype,
                device,
            )?;
            return Ok((weight, meta.convrot_groupsize));
        }

        let weight = self.load_tensor_slice_dim0(
            &format!("{prefix}.weight"),
            expert_idx,
            device,
            compute_dtype,
        )?;
        Ok((weight, 0))
    }
}

/// Decode raw safetensors bytes (F32, BF16, F16, or F8_E4M3) into a host `Vec<f32>`.
pub fn decode_f32_slice(bytes: &[u8], dtype: safetensors::Dtype) -> Result<Vec<f32>> {
    match dtype {
        safetensors::Dtype::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        safetensors::Dtype::BF16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect()),
        safetensors::Dtype::F16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect()),
        safetensors::Dtype::F8_E4M3 => Ok(bytes
            .iter()
            .map(|&b| F8E4M3::from_bits(b).to_f32())
            .collect()),
        other => inference_tensor::bail!("unsupported scale dtype {other:?} in MAGI-2 shard"),
    }
}

fn bytes_to_tensor(
    bytes: &[u8],
    dtype: safetensors::Dtype,
    shape: &[usize],
    device: &Device,
    target_dtype: DType,
) -> Result<Tensor> {
    let t = match dtype {
        safetensors::Dtype::F32 => {
            let vals = decode_f32_slice(bytes, dtype)?;
            Tensor::from_vec(vals, shape, device)?
        }
        safetensors::Dtype::BF16 => {
            let vals: Vec<bf16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c))
                .collect();
            Tensor::from_vec(vals, shape, device)?
        }
        safetensors::Dtype::F16 => {
            let vals: Vec<f16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c))
                .collect();
            Tensor::from_vec(vals, shape, device)?
        }
        safetensors::Dtype::F8_E4M3 => {
            let vals = decode_f32_slice(bytes, dtype)?;
            Tensor::from_vec(vals, shape, device)?
        }
        safetensors::Dtype::U8 => Tensor::from_vec(bytes.to_vec(), shape, device)?,
        safetensors::Dtype::U32 => {
            let vals: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            Tensor::from_vec(vals, shape, device)?
        }
        other => inference_tensor::bail!("unsupported safetensors dtype {other:?}"),
    };
    if t.dtype() == target_dtype {
        Ok(t)
    } else {
        t.to_dtype(target_dtype)
    }
}
