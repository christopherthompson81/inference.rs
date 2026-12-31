//! A float GGUF to a quantized one: each tensor's type from the first rule whose pattern matches its name, the
//! imatrix (llama.cpp's, keyed by GGUF names) weighing the encoders that take one. Streamed a slice at a time (an
//! expert, or a bounded run of rows), so memory stays at one slice whatever the model's size.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use half::{bf16, f16};
pub use inference_tensor::quantized::Quantizer;
use inference_tensor::quantized::gguf_file::{
    self, Header, TensorEntry, write_header, write_tensor_padding,
};
use inference_tensor::quantized::{GgmlDType, QTensor, quantize_blocks};
use inference_tensor::{Device, Result, Tensor, profile};
use rayon::prelude::*;
use regex::Regex;

use super::archive::{GgufDType, OVERLAY_GGUF_TYPE};
use super::iq_quantize;
use super::kernel::GgufType;

// ggml's F32 tensor type
const GGML_F32: u32 = 0;

// rows a parallel task quantizes through `QTensor`
const ROWS_PER_TASK: usize = 64;
// the source bytes read at once: one expert of an expert stack, else rows up to this
const SLICE_BYTES: usize = 64 << 20;
// set, each GPTQ tensor logs its reconstruction error and its Hessians' off-diagonal share (a diagnostic)
const GPTQ_REPORT_ENV: &str = "INFERENCE_GPTQ_REPORT";
// the stacked factors and rows one batched GPTQ pass over a stack's experts takes at most
const GPTQ_BATCH_BYTES: usize = 2 << 30;
// GPTQ inputs read ahead of the pass (each a tensor's bytes and Hessians, an expert stack ~0.8 GB)
const GPTQ_PREFETCH_DEPTH: usize = 3;
const GPTQ_LOADER_THREAD: &str = "gptq-loader";
/// The share of a Hessian's mean diagonal GPTQ adds to it by default (its `percdamp`): 0.01 fit the calibration's
/// domain and lost on other text, 0.1 held up across held-out text (quant_allocation_investigation Run 9).
pub const DEFAULT_GPTQ_DAMP: f64 = 0.1;
// f32 bytes of rows the GPU quantizes in one call (its scratch takes about three times this)
const GPU_CHUNK_BYTES: usize = 1 << 30;
// source slices a non-GPTQ tensor's reader keeps ready ahead of its quantizing
const SLICE_READ_AHEAD: usize = 2;
// the writer thread: chunks queued ahead of it, the size small writes gather to, and its name
const WRITE_AHEAD: usize = 4;
const WRITE_GATHER_BYTES: usize = 8 << 20;
const WRITER_THREAD: &str = "gguf-writer";
// direct reads: the block size O_DIRECT offsets and buffers align to, a reader's piece, the readers side by side, and
// the smallest read worth it (a smaller one takes the page cache)
#[cfg(target_os = "linux")]
const DIRECT_ALIGN: usize = 4096;
#[cfg(target_os = "linux")]
const DIRECT_PIECE: usize = 8 << 20;
#[cfg(target_os = "linux")]
const DIRECT_READERS: usize = 4;
#[cfg(target_os = "linux")]
const DIRECT_MIN_BYTES: usize = 32 << 20;
const GGUF_ALIGNMENT: u64 = 32;
const GENERAL_ARCHITECTURE: &str = "general.architecture";
const GENERAL_TYPE: &str = "general.type";
const TOKEN_EMBEDDING: &str = "token_embd.weight";
const F8E4M3_MAX: f32 = 448.0;

// the formats `QTensor` encodes, each matching llama.cpp's encoder byte for byte
const CANDLE_WRITABLE: [GgmlDType; 13] = [
    GgmlDType::F32,
    GgmlDType::F16,
    GgmlDType::BF16,
    GgmlDType::Q4_0,
    GgmlDType::Q4_1,
    GgmlDType::Q5_0,
    GgmlDType::Q5_1,
    GgmlDType::Q8_0,
    GgmlDType::Q2K,
    GgmlDType::Q3K,
    GgmlDType::Q4K,
    GgmlDType::Q5K,
    GgmlDType::Q6K,
];

/// The types this module writes whose blocks hold all of a tensor; `f8_e4m3` is the one that takes a second.
pub fn writable_types() -> impl Iterator<Item = GgufType> {
    let raw = GgufType::RAW_BLOCKS
        .into_iter()
        .filter(|ty| iq_quantize::can_quantize(*ty));
    CANDLE_WRITABLE
        .into_iter()
        .map(GgufType::from)
        .chain(raw)
        .chain([GgufType::Pq2_0])
}

/// A tensor type by its llama.cpp name (`q4_k`, `iq4_ks`), if this module writes it.
pub fn writable_type(name: &str) -> Result<GgufType> {
    let types = || writable_types().chain([GgufType::F8E4M3]);
    types()
        .find(|ty| GgufDType::new(ty.id()).name().eq_ignore_ascii_case(name))
        .ok_or_else(|| {
            let known = types()
                .map(|ty| GgufDType::new(ty.id()).name().to_ascii_lowercase())
                .collect::<Vec<_>>();
            inference_tensor::Error::Msg(format!("`{name}` is not one of {known:?}"))
        })
}

/// Rows of `cols` floats as `ty`, each `rows_per_slice` rows weighed by the next `cols` of `imatrix` (an expert
/// stack has one slice per expert).
pub fn quantize_matrix(
    ty: GgufType,
    cols: usize,
    values: &[f32],
    imatrix: Option<&[f32]>,
    rows_per_slice: usize,
    quantizer: Quantizer,
) -> Result<Vec<u8>> {
    let slice_values = rows_per_slice * cols;
    if let Some(w) = imatrix
        && w.len() * rows_per_slice != values.len()
    {
        inference_tensor::bail!(
            "an imatrix of {} for {} rows of {cols} in slices of {rows_per_slice}",
            w.len(),
            values.len() / cols
        );
    }
    let mut out = Vec::new();
    for (i, slice) in values.chunks(slice_values).enumerate() {
        let w = imatrix.map(|w| &w[i * cols..(i + 1) * cols]);
        out.extend(quantize_slice(ty, cols, slice, w, quantizer)?);
    }
    Ok(out)
}

pub(super) fn quantize_slice(
    ty: GgufType,
    cols: usize,
    values: &[f32],
    imatrix: Option<&[f32]>,
    quantizer: Quantizer,
) -> Result<Vec<u8>> {
    if iq_quantize::can_quantize(ty) {
        return iq_quantize::quantize_rows(ty, cols, values, imatrix, quantizer);
    }
    let Some(dtype) = ty.candle() else {
        inference_tensor::bail!("{ty:?} has no quantizer");
    };
    if !matches!(dtype, GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16) {
        return quantize_blocks(dtype, values, imatrix, cols, quantizer);
    }
    let chunks = values
        .par_chunks(ROWS_PER_TASK * cols)
        .map(|chunk| {
            let t = Tensor::from_slice(chunk, (chunk.len() / cols, cols), &Device::Cpu)?;
            Ok(QTensor::quantize(&t, dtype)?.data()?.into_owned())
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(chunks.concat())
}

/// Rows of `cols` floats as E4M3 bytes and the F32 each row's are multiplied by.
fn quantize_fp8_rows(cols: usize, values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut codes = vec![0u8; values.len()];
    let scales = values
        .par_chunks(cols)
        .zip(codes.par_chunks_mut(cols))
        .map(|(row, codes)| {
            let largest = row.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = if largest > 0.0 {
                largest / F8E4M3_MAX
            } else {
                1.0
            };
            for (code, value) in codes.iter_mut().zip(row) {
                let value = (value / scale).clamp(-F8E4M3_MAX, F8E4M3_MAX);
                *code = float8::F8E4M3::from_f32(value).to_bits();
            }
            scale
        })
        .collect();
    (codes, scales)
}

/// Where `quantize gguf --hessians` finds a tensor's input Hessian (`X^T X / n`, `[cols, cols]` f32 row-major).
pub trait HessianSource: Send + Sync {
    /// The Hessian of tensor `name` (by GGUF name), or of expert `expert` of a stack (None where the stack has one
    /// for all its experts or none).
    fn hessian(&self, name: &str, expert: Option<usize>) -> Result<Option<Vec<f32>>>;

    /// GPTAQ's cross moment beside the Hessian [`Self::hessian`] gives for the same `name` and `expert`
    /// (`(X_fp - X_q)^T X_q / n`, `[cols, cols]`), where that was collected over a quantized model's inputs paired with
    /// the full-precision model's.
    fn cross(&self, _name: &str, _expert: Option<usize>) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    /// Whether any Hessian is held for tensor `name`, its own or its experts'.
    fn covers(&self, name: &str) -> bool;
}

/// A safetensors file of Hessians keyed by GGUF tensor name.
pub struct HessianFile(inference_tensor::safetensors::MmapedSafetensors);

impl HessianFile {
    pub fn open(path: &Path) -> Result<Self> {
        // SAFETY: the file is only read while it is open here
        Ok(Self(unsafe {
            inference_tensor::safetensors::MmapedSafetensors::new(path)?
        }))
    }
}

impl HessianSource for HessianFile {
    fn hessian(&self, name: &str, expert: Option<usize>) -> Result<Option<Vec<f32>>> {
        if expert.is_some() {
            return Ok(None);
        }
        let Ok(h) = self.0.load(name, &Device::Cpu) else {
            return Ok(None);
        };
        Ok(Some(
            h.to_dtype(inference_tensor::DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        ))
    }

    fn covers(&self, name: &str) -> bool {
        self.0.get(name).is_ok()
    }
}

/// Hessians held in memory by GGUF tensor name, each with its cross moment where the tensor has one.
#[derive(Default)]
pub struct HeldStatistics(HashMap<String, (Vec<f32>, Option<Vec<f32>>)>);

impl HeldStatistics {
    pub fn insert(&mut self, name: &str, hessian: Vec<f32>, cross: Option<Vec<f32>>) {
        self.0.insert(name.to_string(), (hessian, cross));
    }

    fn held(&self, name: &str, expert: Option<usize>) -> Option<&(Vec<f32>, Option<Vec<f32>>)> {
        self.0.get(name).filter(|_| expert.is_none())
    }
}

impl HessianSource for HeldStatistics {
    fn hessian(&self, name: &str, expert: Option<usize>) -> Result<Option<Vec<f32>>> {
        Ok(self.held(name, expert).map(|(hessian, _)| hessian.clone()))
    }

    fn cross(&self, name: &str, expert: Option<usize>) -> Result<Option<Vec<f32>>> {
        Ok(self.held(name, expert).and_then(|(_, cross)| cross.clone()))
    }

    fn covers(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }
}

/// A checkpoint the GGUF was made from, read in place of the GGUF's tensors where it holds them: its NVFP4 stacks
/// written as stored, in llama.cpp's NVFP4 blocks with their experts' second-level scales beside them as
/// `<weight>.scale` (`[experts]` F32) unless a rule names another type, and those and tensors it stores in other formats
/// (MXFP8) quantized by the rules from its values instead of from the GGUF's.
pub trait CheckpointSource: Send + Sync {
    /// Whether the checkpoint stores the GGUF tensor `tensor` as NVFP4.
    fn holds_nvfp4(&self, tensor: &str) -> bool;
    /// `tensor`'s NVFP4 blocks and its experts' scales.
    fn read_nvfp4(&self, tensor: &str) -> Result<(Vec<u8>, Vec<f32>)>;
    /// Whether the checkpoint holds `tensor`'s values in a format with no GGUF counterpart.
    fn holds_values(&self, tensor: &str) -> bool;
    /// `tensor`'s values, in the GGUF's layout.
    fn values(&self, tensor: &str) -> Result<Vec<f32>>;
}

/// Whether a tensor with a Hessian can be written as `ty`: with GPTQ's error feedback, or a float type that needs none.
pub fn takes_hessians(ty: GgufType) -> bool {
    // F8_E4M3 rounds each value alone, so nothing it could feed back is lost
    let float = matches!(
        ty,
        GgufType::F32 | GgufType::F16 | GgufType::BF16 | GgufType::F8E4M3
    );
    float || super::gptq::supports(ty)
}

/// The rules for which tensors become which type, in order: the first pattern matching a name wins, and a tensor
/// no pattern matches is copied as it is.
pub struct RequantizePlan {
    pub rules: Vec<(Regex, GgufType)>,
    /// llama.cpp's per-tensor importances (mean squared activations, an expert stack's experts one after another).
    pub imatrix: Option<HashMap<String, Vec<f32>>>,
    pub quantizer: Quantizer,
    /// Earlier outputs from the same source, imatrix and quantizer: a tensor one of them holds at its planned type is
    /// copied from it instead of quantized again.
    pub reuse: Vec<PathBuf>,
    /// Writes only the tensors this matches, as an overlay the source's quantized model loads beside it.
    pub only: Option<Regex>,
    /// The device whose quantizers write the types they cover (the same bytes as the CPU's, sooner).
    pub gpu: Option<Device>,
    /// Input Hessians: a tensor with one (each expert of a stack with its own or the stack's), of a type GPTQ covers,
    /// is quantized with GPTQ-style error feedback, on `gpu` where that is CUDA, else on the host.
    pub hessians: Option<Box<dyn HessianSource>>,
    /// With `hessians`, only their diagonals weigh the quantizer (the baseline the feedback is measured against).
    pub hessian_weights_only: bool,
    /// The share of a Hessian's mean diagonal added to it before the feedback.
    pub gptq_damp: f64,
    /// Hessians GPTQ's diagnostic report measures the encodings' error over in place of `hessians` (out of sample).
    pub report_hessians: Option<Box<dyn HessianSource>>,
    /// The checkpoint the source was made from, read in place of its tensors where it holds them.
    pub checkpoint: Option<Box<dyn CheckpointSource>>,
}

impl RequantizePlan {
    /// Fails where a rule names a type a tensor of `header` cannot be, as writing it would.
    pub fn check(&self, header: &Header) -> Result<()> {
        for name in &header.tensor_order {
            plan_tensor(name, header, self)?;
        }
        Ok(())
    }

    /// The block type a rule gives tensor `name`, None where it stays as it is or a float; a type without error feedback
    /// is an error.
    pub fn feedback_type(&self, name: &str, header: &Header) -> Result<Option<GgufType>> {
        let ty = plan_tensor(name, header, self)?.target;
        if let Some(ty) = ty.filter(|ty| !takes_hessians(*ty)) {
            return Err(no_feedback(name, ty));
        }
        Ok(ty.filter(|ty| super::gptq::supports(*ty)))
    }
}

fn no_feedback(name: &str, ty: GgufType) -> inference_tensor::Error {
    inference_tensor::Error::Msg(format!(
        "{name}: {ty:?} has no GPTQ error feedback: name another type for it, or leave its Hessian out"
    ))
}

/// `<regex>=<type>` rules, the first a tensor's name matches setting its type.
pub fn tensor_rules(rules: &[String]) -> Result<Vec<(Regex, GgufType)>> {
    let parse = |rule: &String| {
        let (pattern, ty) = rule.rsplit_once('=').ok_or_else(|| {
            inference_tensor::Error::Msg(format!("`{rule}` is not `<regex>=<type>`"))
        })?;
        Ok((
            Regex::new(pattern).map_err(inference_tensor::Error::wrap)?,
            writable_type(ty)?,
        ))
    };
    rules.iter().map(parse).collect()
}

#[derive(Debug, Default)]
pub struct RequantizeSummary {
    pub tensors: usize,
    pub quantized: usize,
    /// Of the quantized, the ones copied from a `reuse` file.
    pub reused: usize,
    /// Of the quantized, the ones written with GPTQ-style error feedback (or, weights only, their Hessian diagonals).
    pub gptq: usize,
    /// Quantized tensors the imatrix had no entry for.
    pub without_imatrix: Vec<String>,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub by_type: Vec<(String, usize, u64)>,
}

fn to_f32(ggml_dtype: u32, bytes: &[u8]) -> Result<Vec<f32>> {
    let halves = || bytes.as_chunks::<2>().0.par_iter();
    Ok(match ggml_dtype {
        0 => bytes
            .as_chunks::<4>()
            .0
            .par_iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        1 => halves().map(|c| f16::from_le_bytes(*c).to_f32()).collect(),
        30 => halves().map(|c| bf16::from_le_bytes(*c).to_f32()).collect(),
        other => inference_tensor::bail!(
            "only float tensors are requantized, not {}",
            GgufDType::new(other).name()
        ),
    })
}

struct Planned<'a> {
    name: &'a str,
    dims: Vec<usize>,
    source_type: u32,
    source_bytes: usize,
    // the source GGUF's bytes, where the checkpoint's values stand in for them
    input_bytes: usize,
    target: Option<GgufType>,
    size: usize,
    // the checkpoint's NVFP4 blocks in place of the source's
    from_nvfp4: bool,
    // the `<weight>.scale` entry after it: one an expert of an NVFP4 stack, one a row of an FP8 matrix or expert
    scale_dims: Option<Vec<usize>>,
    // quantized from the checkpoint's values (F32 in memory) in place of the source's
    from_values: bool,
}

fn plan_tensor<'a>(name: &'a str, header: &Header, plan: &RequantizePlan) -> Result<Planned<'a>> {
    let info = &header.tensor_infos[name];
    let dims = info.shape.dims().to_vec();
    let cols = *dims.last().unwrap_or(&1);
    let rows = info.shape.elem_count() / cols.max(1);
    let checkpoint = plan.checkpoint.as_ref();
    let holds_nvfp4 = checkpoint.is_some_and(|c| c.holds_nvfp4(name));
    let rule = plan
        .rules
        .iter()
        .find(|(re, _)| re.is_match(name))
        .map(|(_, ty)| *ty);
    // an NVFP4 stack is written as stored unless a rule names another type, which quantizes its values
    let nvfp4_requantized = holds_nvfp4 && rule.is_some_and(|ty| ty != GgufType::Nvfp4);
    let from_nvfp4 = holds_nvfp4 && !nvfp4_requantized;
    // the checkpoint's values stand in for the source's only where a rule quantizes them
    let from_values = !from_nvfp4
        && dims.len() >= 2
        && rule.is_some()
        && (nvfp4_requantized || checkpoint.is_some_and(|c| c.holds_values(name)));
    let source_type = if from_values {
        GGML_F32
    } else {
        info.ggml_dtype
    };
    let source = GgufDType::new(source_type);
    let source_bytes = rows
        * source.row_size(cols).ok_or_else(|| {
            inference_tensor::Error::Msg(format!(
                "{name}: rows of {cols} are not whole {} blocks",
                source.name()
            ))
        })?;
    let target = if from_nvfp4 {
        Some(GgufType::Nvfp4)
    } else if from_values {
        rule
    } else if dims.len() < 2 {
        None
    } else {
        rule.filter(|ty| ty.id() != info.ggml_dtype)
    };
    let input_bytes = rows
        * GgufDType::new(info.ggml_dtype)
            .row_size(cols)
            .expect("the source's rows are whole blocks");
    let size = match target {
        Some(ty) => {
            rows * ty.row_bytes(cols).ok_or_else(|| {
                inference_tensor::Error::Msg(format!("{name}: rows of {cols} cannot be {ty:?}"))
            })?
        }
        None => source_bytes,
    };
    let scale_dims = match target {
        _ if from_nvfp4 => Some(vec![dims[0]]),
        Some(GgufType::F8E4M3) if name == TOKEN_EMBEDDING => {
            inference_tensor::bail!("{name}: llama.cpp reads F8_E4M3 in matmuls only")
        }
        Some(GgufType::F8E4M3) => Some(dims[..dims.len() - 1].to_vec()),
        _ => None,
    };
    Ok(Planned {
        name,
        scale_dims,
        dims,
        source_type,
        source_bytes,
        input_bytes,
        target,
        size,
        from_nvfp4,
        from_values,
    })
}

// a stack's values from the checkpoint: an NVFP4 one's blocks dequantized, each expert times its scale
fn checkpoint_values(source: &dyn CheckpointSource, name: &str, cols: usize) -> Result<Vec<f32>> {
    if !source.holds_nvfp4(name) {
        return source.values(name);
    }
    let (blocks, scales) = source.read_nvfp4(name)?;
    let mut values = super::raw::dequantize_rows(GgufType::Nvfp4, cols, &blocks)?;
    let per_expert = values.len() / scales.len().max(1);
    for (expert, scale) in values.chunks_exact_mut(per_expert).zip(&scales) {
        expert.iter_mut().for_each(|v| *v *= scale);
    }
    Ok(values)
}

// a `<weight>.scale` tensor's bytes, padded, and how many they are
fn write_scales(writer: &mut impl Write, scales: &[f32]) -> Result<usize> {
    let bytes = scales
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect::<Vec<_>>();
    writer.write_all(&bytes)?;
    write_tensor_padding(writer, bytes.len())?;
    Ok(bytes.len())
}

fn scale_name(weight: &str) -> String {
    format!("{}.scale", weight.strip_suffix(".weight").unwrap_or(weight))
}

// what GPTQ reads for a tensor before its pass: its Hessians and its values, on the pass's device as stored and widened
// to f32 there (rows of the last dimension)
struct GptqInput {
    shared: Option<Vec<f32>>,
    cross: Option<Vec<f32>>,
    per_expert: Vec<Option<Vec<f32>>>,
    // each expert's, beside its own Hessian
    per_expert_cross: Vec<Option<Vec<f32>>>,
    values: Tensor,
}

// `t`'s GPTQ input, or None when no Hessian covers it; `checkpoint` where a tensor planned from the checkpoint's values
// reads them
fn load_gptq(
    t: &Planned<'_>,
    hessians: &dyn HessianSource,
    checkpoint: Option<&dyn CheckpointSource>,
    source: &dyn RequantizeSource,
    device: &Device,
) -> Result<Option<GptqInput>> {
    let experts = if t.dims.len() == 3 { t.dims[0] } else { 1 };
    let span = profile::span("gptq.hessians", None);
    let shared = hessians.hessian(t.name, None)?;
    let cross = hessians.cross(t.name, None)?;
    let stacked = if t.dims.len() == 3 { experts } else { 0 };
    // each expert's file read and unpacked side by side (a stack's are GBs)
    let (per_expert, per_expert_cross) = (0..stacked)
        .into_par_iter()
        .map(|e| {
            Ok((
                hessians.hessian(t.name, Some(e))?,
                hessians.cross(t.name, Some(e))?,
            ))
        })
        .collect::<Result<(Vec<_>, Vec<_>)>>()?;
    drop(span);
    if shared.is_none() && per_expert.iter().all(Option::is_none) {
        return Ok(None);
    }
    let cols = *t.dims.last().unwrap_or(&1);
    if let Some(source) = checkpoint {
        let values = checkpoint_values(source, t.name, cols)?;
        let rows = values.len() / cols;
        let values = Tensor::from_vec(values, (rows, cols), device)?;
        device.synchronize()?;
        return Ok(Some(GptqInput {
            shared,
            cross,
            per_expert,
            per_expert_cross,
            values,
        }));
    }
    let span = profile::span("gptq.read", None);
    let mut bytes = vec![0u8; t.source_bytes];
    source.read(t.name, 0, &mut bytes)?;
    drop(span);
    let dtype = match t.source_type {
        0 => inference_tensor::DType::F32,
        1 => inference_tensor::DType::F16,
        30 => inference_tensor::DType::BF16,
        other => inference_tensor::bail!(
            "only float tensors are requantized, not {}",
            GgufDType::new(other).name()
        ),
    };
    let rows = bytes.len() / dtype.size_in_bytes() / cols;
    let span = profile::span("gptq.upload", Some(device));
    let values = Tensor::from_raw_buffer(&bytes, dtype, &[rows, cols], device)?
        .to_dtype(inference_tensor::DType::F32)?;
    // the quantizer's thread reads it: this thread's stream (the per-thread default) done first
    device.synchronize()?;
    drop(span);
    Ok(Some(GptqInput {
        shared,
        cross,
        per_expert,
        per_expert_cross,
        values,
    }))
}

// `t` quantized with GPTQ feedback from its loaded input (a stack's experts each with their own Hessian, or the
// stack's for all)
fn gptq_tensor(
    t: &Planned<'_>,
    ty: GgufType,
    input: GptqInput,
    plan: &RequantizePlan,
    device: &Device,
) -> Result<Vec<u8>> {
    let GptqInput {
        shared,
        cross,
        per_expert,
        per_expert_cross,
        values,
    } = input;
    let cols = *t.dims.last().unwrap_or(&1);
    let experts = if t.dims.len() == 3 { t.dims[0] } else { 1 };
    let rows = values.dim(0)?;
    let per = rows * cols / experts;
    let expert_rows = rows / experts;
    // the diagnostic reads the values on the host
    let host = || values.flatten_all()?.to_vec1::<f32>();
    let named = |err| inference_tensor::Error::Msg(format!("{}: {err}", t.name));
    // the shared Hessian, with its cross moment where it has one
    let prepare = |h: &[f32]| {
        let feedback = !plan.hessian_weights_only;
        let prepared = super::gptq::prepare(h, cols, feedback, plan.gptq_damp, device)?;
        match &cross {
            Some(cross) => prepared.with_cross(cross, device),
            None => Ok(prepared),
        }
    };
    let quantize = |values: &Tensor, prepared: &super::gptq::Prepared| {
        super::gptq::quantize(
            ty,
            cols,
            values,
            prepared,
            plan.quantizer,
            device,
            quantize_slice,
            dequantize_any,
        )
        .map_err(|err| inference_tensor::Error::Msg(format!("{}: {err}", t.name)))
    };
    // experts sharing one Hessian are rows of one matrix to it (GPTQ treats rows alone): one pass over them all
    if per_expert.iter().all(Option::is_none) {
        let prepared = prepare(shared.as_deref().expect("a shared Hessian")).map_err(named)?;
        let out = quantize(&values, &prepared)?;
        if std::env::var_os(GPTQ_REPORT_ENV).is_some() {
            report(
                t,
                ty,
                cols,
                &host()?,
                &out,
                shared.as_deref(),
                &per_expert,
                plan,
                device,
            )?;
        }
        return Ok(out);
    }
    let shared_prepared = shared.as_deref().map(prepare).transpose().map_err(named)?;
    // the experts' own Hessians factored together
    let owned = per_expert
        .iter()
        .flatten()
        .map(Vec::as_slice)
        .collect::<Vec<_>>();
    let mut factored = super::gptq::prepare_all(
        &owned,
        cols,
        !plan.hessian_weights_only,
        plan.gptq_damp,
        device,
    )
    .map_err(|err| inference_tensor::Error::Msg(format!("{}: {err}", t.name)))?
    .into_iter();
    let own = per_expert
        .iter()
        .zip(&per_expert_cross)
        .map(|(h, cross)| {
            let prepared = h.as_ref().and_then(|_| factored.next());
            match (prepared, cross) {
                (Some(prepared), Some(cross)) => prepared.with_cross(cross, device).map(Some),
                (prepared, _) => Ok(prepared),
            }
        })
        .collect::<Result<Vec<_>>>()
        .map_err(named)?;
    let prepared = own
        .iter()
        .enumerate()
        .map(|(e, own)| {
            own.as_ref().or(shared_prepared.as_ref()).ok_or_else(|| {
                inference_tensor::Error::Msg(format!("{}: no Hessian for expert {e}", t.name))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    // experts with their own Hessians run together on the GPU, as many at once as their stacked factors and rows fit
    // GPTQ_BATCH_BYTES; elsewhere side by side, each factoring its own
    // (GPTAQ's drift map is a matrix the factor's size)
    let has_cross = cross.is_some() || per_expert_cross.iter().any(Option::is_some);
    let matrices = if has_cross { 2 } else { 1 };
    let batch = (GPTQ_BATCH_BYTES / (4 * (matrices * cols * cols + 3 * per))).clamp(1, experts);
    let mut parts = Vec::new();
    for e0 in (0..experts).step_by(batch) {
        let e1 = (e0 + batch).min(experts);
        let Some(part) = super::gptq::quantize_experts(
            ty,
            cols,
            &values.narrow(0, e0 * expert_rows, (e1 - e0) * expert_rows)?,
            &prepared[e0..e1],
            plan.quantizer,
            device,
        )
        .map_err(|err| inference_tensor::Error::Msg(format!("{}: {err}", t.name)))?
        else {
            let one = |e: usize| {
                quantize(
                    &values.narrow(0, e * expert_rows, expert_rows)?,
                    prepared[e],
                )
            };
            // on a GPU each expert's pass holds its own working set there, so they run one after another (each
            // encodes its rows in parallel); on the host side by side
            parts = match device {
                Device::Cuda(_) => (0..experts).map(one).collect::<Result<Vec<_>>>()?,
                _ => (0..experts)
                    .into_par_iter()
                    .map(one)
                    .collect::<Result<Vec<_>>>()?,
            };
            break;
        };
        parts.push(part);
    }
    let out = parts.concat();
    if std::env::var_os(GPTQ_REPORT_ENV).is_some() {
        report(
            t,
            ty,
            cols,
            &host()?,
            &out,
            shared.as_deref(),
            &per_expert,
            plan,
            device,
        )?;
    }
    Ok(out)
}

// the diagnostic report over the plan's report Hessians, or the ones the tensor was quantized with
#[allow(clippy::too_many_arguments)]
fn report(
    t: &Planned<'_>,
    ty: GgufType,
    cols: usize,
    values: &[f32],
    out: &[u8],
    shared: Option<&[f32]>,
    per_expert: &[Option<Vec<f32>>],
    plan: &RequantizePlan,
    device: &Device,
) -> Result<()> {
    let experts = if t.dims.len() == 3 { t.dims[0] } else { 1 };
    let (shared, per_expert) = match &plan.report_hessians {
        Some(source) => (
            source.hessian(t.name, None)?,
            (0..experts)
                .map(|e| source.hessian(t.name, (t.dims.len() == 3).then_some(e)))
                .collect::<Result<Vec<_>>>()?,
        ),
        None => (shared.map(<[f32]>::to_vec), per_expert.to_vec()),
    };
    let hs = (0..experts)
        .map(|e| {
            per_expert
                .get(e)
                .and_then(Option::as_deref)
                .or(shared.as_deref())
        })
        .collect::<Vec<_>>();
    report_reconstruction(t.name, ty, cols, values, out, &hs, device)
}

// a diagnostic line: the encoding's output error over the calibration inputs, `tr(dW H dW^T) / tr(W H W^T)` summed
// over the experts, and the Hessians' off-diagonal share of their Frobenius norm (what GPTQ's feedback works with)
fn report_reconstruction(
    name: &str,
    ty: GgufType,
    cols: usize,
    values: &[f32],
    out: &[u8],
    hessians: &[Option<&[f32]>],
    device: &Device,
) -> Result<()> {
    let decoded = dequantize_any(ty, cols, out)?;
    let per = values.len() / hessians.len();
    let (mut err, mut reference, mut off, mut total) = (0f64, 0f64, 0f64, 0f64);
    for (e, h) in hessians.iter().enumerate() {
        let Some(h) = h else { continue };
        let rows = per / cols;
        let w = Tensor::from_slice(&values[e * per..(e + 1) * per], (rows, cols), device)?;
        let q = Tensor::from_slice(&decoded[e * per..(e + 1) * per], (rows, cols), device)?;
        let ht = Tensor::from_slice(h, (cols, cols), device)?;
        let dw = (&w - &q)?;
        err += f64::from(dw.matmul(&ht)?.mul(&dw)?.sum_all()?.to_scalar::<f32>()?);
        reference += f64::from(w.matmul(&ht)?.mul(&w)?.sum_all()?.to_scalar::<f32>()?);
        let sq = ht.sqr()?.sum_all()?.to_scalar::<f32>()?;
        let diag = (0..cols)
            .map(|i| h[i * cols + i] * h[i * cols + i])
            .sum::<f32>();
        off += f64::from(sq - diag);
        total += f64::from(sq);
    }
    tracing::info!(
        "gptq-report {name} {ty:?} rel_err {:.6e} offdiag {:.4}",
        err / reference,
        (off / total).sqrt()
    );
    Ok(())
}

// rows of `cols` of `ty` back to f32: the raw types' dequantizers, or Candle's for the types it holds
pub(super) fn dequantize_any(ty: GgufType, cols: usize, bytes: &[u8]) -> Result<Vec<f32>> {
    if let Some(dtype) = ty.candle()
        && !matches!(dtype, GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
        && !matches!(ty, GgufType::Iq4Nl | GgufType::Iq4Xs)
    {
        let rows = bytes.len() / ty.row_bytes(cols).unwrap_or(1).max(1);
        let storage = inference_tensor::quantized::QStorage::from_data(
            std::borrow::Cow::Borrowed(bytes),
            &Device::Cpu,
            dtype,
        )?;
        return QTensor::new(storage, (rows, cols))?
            .dequantize(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>();
    }
    super::raw::dequantize_rows(ty, cols, bytes)
}

#[cfg(feature = "cuda")]
type GpuDevice = inference_tensor::CudaDevice;
#[cfg(not(feature = "cuda"))]
type GpuDevice = std::convert::Infallible;

// the plan's GPU, when its quantizer writes `ty` with the plan's search
fn gpu_for(plan: &RequantizePlan, ty: GgufType) -> Option<&GpuDevice> {
    #[cfg(feature = "cuda")]
    if let Some(Device::Cuda(dev)) = &plan.gpu
        && (plan.quantizer == Quantizer::IkLlama
            || matches!(ty, GgufType::Q8_0 | GgufType::Mxfp4 | GgufType::Nvfp4))
        && super::quantize_cuda::can_quantize(ty)
    {
        return Some(dev);
    }
    let _ = (plan, ty);
    None
}

fn gpu_quantize(
    dev: &GpuDevice,
    ty: GgufType,
    cols: usize,
    dtype: u32,
    source: &[u8],
    imatrix: Option<&[f32]>,
    rows_per_imatrix: usize,
) -> Result<Vec<u8>> {
    #[cfg(feature = "cuda")]
    return super::quantize_cuda::quantize_rows(
        dev,
        ty,
        cols,
        dtype,
        source,
        imatrix,
        rows_per_imatrix,
    );
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (ty, cols, dtype, source, imatrix, rows_per_imatrix);
        match *dev {}
    }
}

/// What `requantize_source` rewrites: a GGUF file, or a checkpoint laid out as one.
pub trait RequantizeSource: Sync {
    /// The tensors in order, each with its dims and the GGUF type it is stored at (the offsets unread).
    fn header(&self) -> &Header;
    /// The metadata entries as GGUF bytes, and how many.
    fn metadata(&self) -> Result<(Vec<u8>, usize)>;
    /// `buf.len()` bytes of tensor `name` as stored, from `offset` into it.
    fn read(&self, name: &str, offset: u64, buf: &mut [u8]) -> Result<()>;
}

/// A GGUF file as a [`RequantizeSource`].
pub struct GgufFileSource {
    header: Header,
    file: std::sync::Mutex<BufReader<File>>,
    // large tensors read around the page cache, which caps buffered reads of a file larger than memory well below the
    // drive; None where the filesystem refuses O_DIRECT
    #[cfg(target_os = "linux")]
    direct: Option<File>,
}

impl GgufFileSource {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = BufReader::new(File::open(path)?);
        let header = Header::read_summary(&mut file)?;
        if header
            .metadata
            .get("general.alignment")
            .is_some_and(|v| v.to_u32().ok() != Some(GGUF_ALIGNMENT as u32))
        {
            inference_tensor::bail!(
                "{}: only 32-byte aligned GGUFs are rewritten",
                path.display()
            );
        }
        Ok(Self {
            header,
            file: std::sync::Mutex::new(file),
            #[cfg(target_os = "linux")]
            direct: {
                use std::os::unix::fs::OpenOptionsExt;
                std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(path)
                    .ok()
            },
        })
    }
}

impl RequantizeSource for GgufFileSource {
    fn header(&self) -> &Header {
        &self.header
    }

    fn metadata(&self) -> Result<(Vec<u8>, usize)> {
        let mut file = self.file.lock().expect("source file poisoned");
        let span = &self.header.metadata_span;
        let mut kv_bytes = vec![0u8; (span.end - span.start) as usize];
        file.seek(SeekFrom::Start(span.start))?;
        file.read_exact(&mut kv_bytes)?;
        file.seek(SeekFrom::Start(16))?;
        let mut count = [0u8; 8];
        file.read_exact(&mut count)?;
        Ok((kv_bytes, u64::from_le_bytes(count) as usize))
    }

    fn read(&self, name: &str, offset: u64, buf: &mut [u8]) -> Result<()> {
        let start = self.header.tensor_data_offset + self.header.tensor_infos[name].offset;
        #[cfg(target_os = "linux")]
        if let Some(direct) = &self.direct
            && buf.len() >= DIRECT_MIN_BYTES
        {
            return read_direct(direct, start + offset, buf);
        }
        let mut file = self.file.lock().expect("source file poisoned");
        file.seek(SeekFrom::Start(start + offset))?;
        file.read_exact(buf)?;
        Ok(())
    }
}

// a buffer O_DIRECT reads into: `DIRECT_PIECE` bytes at a `DIRECT_ALIGN` boundary
#[cfg(target_os = "linux")]
struct AlignedPiece(std::ptr::NonNull<u8>);

#[cfg(target_os = "linux")]
impl AlignedPiece {
    fn layout() -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(DIRECT_PIECE, DIRECT_ALIGN).expect("a valid layout")
    }

    fn new() -> Self {
        // SAFETY: the layout has a non-zero size
        let ptr = unsafe { std::alloc::alloc(Self::layout()) };
        Self(
            std::ptr::NonNull::new(ptr)
                .unwrap_or_else(|| std::alloc::handle_alloc_error(Self::layout())),
        )
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the allocation holds DIRECT_PIECE bytes, owned by this value; O_DIRECT reads overwrite what it reads
        unsafe { std::slice::from_raw_parts_mut(self.0.as_ptr(), DIRECT_PIECE) }
    }
}

#[cfg(target_os = "linux")]
impl Drop for AlignedPiece {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout
        unsafe { std::alloc::dealloc(self.0.as_ptr(), Self::layout()) };
    }
}

// `buf.len()` bytes at `at`, read as aligned pieces on readers each taking a run of them
#[cfg(target_os = "linux")]
fn read_direct(file: &File, at: u64, buf: &mut [u8]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    let first = at - at % DIRECT_ALIGN as u64;
    let end = at + buf.len() as u64;
    // each piece's share of `buf`, in order
    let mut shares = Vec::new();
    let mut rest = buf;
    let mut piece_at = first;
    while piece_at < end {
        let from = piece_at.max(at);
        let to = (piece_at + DIRECT_PIECE as u64).min(end);
        let (share, tail) = std::mem::take(&mut rest).split_at_mut((to - from) as usize);
        shares.push((piece_at, from, share));
        rest = tail;
        piece_at += DIRECT_PIECE as u64;
    }
    let run = shares.len().div_ceil(DIRECT_READERS).max(1);
    std::thread::scope(|scope| {
        let readers = shares
            .chunks_mut(run)
            .map(|run| {
                scope.spawn(move || -> Result<()> {
                    let mut piece = AlignedPiece::new();
                    for (piece_at, from, share) in run.iter_mut() {
                        let skip = (*from - *piece_at) as usize;
                        let need = skip + share.len();
                        let want = need.next_multiple_of(DIRECT_ALIGN);
                        let bytes = &mut piece.bytes()[..want];
                        let mut filled = 0;
                        while filled < need {
                            // a read at the file's end returns what is left, at most
                            let n =
                                file.read_at(&mut bytes[filled..], *piece_at + filled as u64)?;
                            if n == 0 {
                                inference_tensor::bail!("the source ends inside a tensor");
                            }
                            filled += n;
                        }
                        share.copy_from_slice(&bytes[skip..need]);
                    }
                    Ok(())
                })
            })
            .collect::<Vec<_>>();
        readers
            .into_iter()
            .try_for_each(|reader| reader.join().expect("a direct reader panicked"))
    })
}

// the output written on a thread of its own, so the quantizing never waits on the file: small writes gathered into
// chunks, a tensor's bytes handed over whole
struct WriterThread {
    chunks: Option<std::sync::mpsc::SyncSender<Vec<u8>>>,
    pending: Vec<u8>,
    thread: Option<std::thread::JoinHandle<std::io::Result<File>>>,
}

impl WriterThread {
    fn new(mut file: File) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(WRITE_AHEAD);
        let thread = std::thread::Builder::new()
            .name(WRITER_THREAD.to_string())
            .spawn(move || {
                for chunk in rx {
                    file.write_all(&chunk)?;
                }
                Ok(file)
            })
            .expect("spawning the GGUF writer");
        Self {
            chunks: Some(tx),
            pending: Vec::with_capacity(WRITE_GATHER_BYTES),
            thread: Some(thread),
        }
    }

    fn send(&mut self, chunk: Vec<u8>) -> std::io::Result<()> {
        let sent = self.chunks.as_ref().map(|tx| tx.send(chunk));
        if matches!(sent, Some(Ok(()))) {
            return Ok(());
        }
        // the thread stopped on an error: report it
        Err(self
            .join()
            .err()
            .unwrap_or_else(|| std::io::Error::other("the GGUF writer stopped")))
    }

    fn join(&mut self) -> std::io::Result<File> {
        self.chunks = None;
        match self.thread.take() {
            Some(thread) => thread.join().expect("the GGUF writer panicked"),
            None => Err(std::io::Error::other("the GGUF writer already stopped")),
        }
    }

    fn write_owned(&mut self, bytes: Vec<u8>) -> std::io::Result<()> {
        self.flush()?;
        self.send(bytes)
    }

    fn finish(mut self) -> std::io::Result<File> {
        self.flush()?;
        self.join()
    }
}

impl Write for WriterThread {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.pending.extend_from_slice(buf);
        if self.pending.len() >= WRITE_GATHER_BYTES {
            self.flush()?;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let chunk = std::mem::replace(&mut self.pending, Vec::with_capacity(WRITE_GATHER_BYTES));
        self.send(chunk)
    }
}

/// `src` rewritten to `dst` under `plan`; its metadata copied as it is. `progress` hears each tensor's name as it
/// starts.
pub fn requantize_gguf(
    src: &Path,
    dst: &Path,
    plan: &RequantizePlan,
    mut progress: impl FnMut(usize, usize, &str),
) -> Result<RequantizeSummary> {
    requantize_source_inner(&GgufFileSource::open(src)?, dst, plan, &mut progress)
}

/// `source` written to `dst` under `plan`, its metadata as it gives it. `progress` hears each tensor's name as it
/// starts.
pub fn requantize_source(
    source: &dyn RequantizeSource,
    dst: &Path,
    plan: &RequantizePlan,
    mut progress: impl FnMut(usize, usize, &str),
) -> Result<RequantizeSummary> {
    requantize_source_inner(source, dst, plan, &mut progress)
}

fn requantize_source_inner(
    source: &dyn RequantizeSource,
    dst: &Path,
    plan: &RequantizePlan,
    progress: &mut dyn FnMut(usize, usize, &str),
) -> Result<RequantizeSummary> {
    let header = source.header();
    // a source's per-expert scales for a stack the checkpoint rewrites: dropped, the stack taking its own (or none)
    let rewritten_scales = plan.checkpoint.as_ref().map_or_else(HashSet::new, |c| {
        header
            .tensor_order
            .iter()
            .filter(|name| c.holds_nvfp4(name))
            .map(|name| scale_name(name))
            .collect::<HashSet<_>>()
    });
    let tensors = header
        .tensor_order
        .iter()
        .filter(|name| plan.only.as_ref().is_none_or(|only| only.is_match(name)))
        .filter(|name| !rewritten_scales.contains(name.as_str()))
        .map(|name| plan_tensor(name, header, plan))
        .collect::<Result<Vec<_>>>()?;

    let (mut kv_bytes, mut kv_count) = source.metadata()?;
    if plan.only.is_some() {
        let architecture = header
            .metadata
            .get(GENERAL_ARCHITECTURE)
            .ok_or_else(|| inference_tensor::Error::msg("the source has no architecture"))?;
        let overlay = gguf_file::Value::String(OVERLAY_GGUF_TYPE.to_string());
        let metadata = [
            (GENERAL_ARCHITECTURE, architecture),
            (GENERAL_TYPE, &overlay),
        ];
        kv_bytes = gguf_file::metadata_bytes(&metadata)?;
        kv_count = metadata.len();
    }
    let fed_nothing = tensors.iter().find_map(|t| {
        let ty = t.target.filter(|ty| !takes_hessians(*ty))?;
        let covered = plan.hessians.as_ref()?.covers(t.name);
        covered.then_some((t.name, ty))
    });
    if let Some((name, ty)) = fed_nothing {
        return Err(no_feedback(name, ty));
    }
    let mut reuse = plan
        .reuse
        .iter()
        .map(|path| -> Result<_> {
            let mut reader = BufReader::new(File::open(path)?);
            let header = Header::read_summary(&mut reader)?;
            Ok((reader, header))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut writer = WriterThread::new(File::create(dst)?);
    let scales = tensors
        .iter()
        .filter_map(|t| Some((scale_name(t.name), t.scale_dims.clone()?)))
        .collect::<Vec<_>>();
    let mut scale_entries = scales.iter();
    let mut entries = Vec::with_capacity(tensors.len() + scales.len());
    for t in &tensors {
        entries.push(TensorEntry {
            name: t.name,
            dims: &t.dims,
            ggml_dtype: t.target.map_or(t.source_type, |ty| ty.id()),
            size_in_bytes: t.size,
        });
        if t.scale_dims.is_some() {
            let (name, dims) = scale_entries.next().expect("one a scaled tensor");
            entries.push(TensorEntry {
                name,
                dims,
                ggml_dtype: GGML_F32,
                size_in_bytes: dims.iter().product::<usize>() * std::mem::size_of::<f32>(),
            });
        }
    }
    // the header pads itself to its own length, so it is laid out in memory from the file's start
    let mut header = std::io::Cursor::new(Vec::new());
    write_header(&mut header, kv_count, &kv_bytes, &entries)?;
    writer.write_owned(header.into_inner())?;

    let mut summary = RequantizeSummary {
        tensors: entries.len(),
        ..Default::default()
    };
    let mut by_type = HashMap::<u32, (usize, u64)>::new();
    // GPTQ runs on CUDA, or on the host beside any other device
    let gptq_device = match &plan.gpu {
        Some(gpu) if gpu.is_cuda() => gpu.clone(),
        _ => Device::Cpu,
    };
    // the tensors GPTQ takes (a type it covers, not reused, with Hessians given), whose Hessians and values a second
    // thread reads ahead while the one before is worked on
    let gptq_targets: std::collections::HashSet<usize> = tensors
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            plan.hessians.is_some()
                && t.target.is_some_and(super::gptq::supports)
                && !t.from_nvfp4
                && !t.target.is_some_and(|ty| {
                    reuse.iter().any(|(_, h)| {
                        h.tensor_infos.get(t.name).is_some_and(|info| {
                            info.ggml_dtype == ty.id() && info.shape.dims() == t.dims.as_slice()
                        })
                    })
                })
        })
        .map(|(i, _)| i)
        .collect();
    std::thread::scope(|scope| -> Result<()> {
        let prefetched = plan.hessians.as_deref().map(|hessians| {
            let (tx, rx) = std::sync::mpsc::sync_channel(GPTQ_PREFETCH_DEPTH);
            let mut order = gptq_targets.iter().copied().collect::<Vec<_>>();
            order.sort_unstable();
            let tensors = &tensors;
            let checkpoint = plan.checkpoint.as_deref();
            let loader = std::thread::Builder::new().name(GPTQ_LOADER_THREAD.into());
            let device = &gptq_device;
            let spawned = loader.spawn_scoped(scope, move || {
                for i in order {
                    let t = &tensors[i];
                    let span = profile::span("gptq.load", None);
                    let checkpoint = t.from_values.then_some(()).and(checkpoint);
                    let loaded = load_gptq(t, hessians, checkpoint, source, device);
                    drop(span);
                    // a send fails only once the loop has stopped, which ends this thread too
                    if tx.send((i, loaded)).is_err() {
                        return;
                    }
                }
            });
            spawned.map(|_| rx)
        });
        let prefetched = prefetched.transpose()?;
        for (i, t) in tensors.iter().enumerate() {
            progress(i, tensors.len(), t.name);
            let cols = *t.dims.last().unwrap_or(&1);
            let rows = t.dims.iter().product::<usize>() / cols.max(1);
            let source_row = t.source_bytes / rows.max(1);
            // no imatrix weighs an NVFP4 source's stack, written as stored, nor FP8's rounding
            let imatrix = t
                .target
                .filter(|_| t.scale_dims.is_none())
                .and(plan.imatrix.as_ref())
                .and_then(|m| m.get(t.name));
            if t.target.is_some() {
                if plan.imatrix.is_some() && imatrix.is_none() && t.scale_dims.is_none() {
                    summary.without_imatrix.push(t.name.to_string());
                }
                summary.quantized += 1;
            }
            // an expert stack's imatrix holds `cols` per expert, so its slices are whole experts
            let expert_rows = (t.dims.len() > 2).then(|| t.dims[t.dims.len() - 2]);
            if let Some(w) = imatrix
                && w.len() != cols * (rows / expert_rows.unwrap_or(rows))
            {
                inference_tensor::bail!("{}: an imatrix of {} for rows of {cols}", t.name, w.len());
            }
            if t.from_nvfp4 {
                let source = plan.checkpoint.as_ref().expect("planned from it");
                let (blocks, scales) = source
                    .read_nvfp4(t.name)
                    .map_err(|e| inference_tensor::Error::Msg(format!("{}: {e}", t.name)))?;
                if blocks.len() != t.size || scales.len() != t.dims[0] {
                    inference_tensor::bail!(
                        "{}: the NVFP4 source holds {} bytes and {} scales, planned {} and {}",
                        t.name,
                        blocks.len(),
                        scales.len(),
                        t.size,
                        t.dims[0]
                    );
                }
                writer.write_all(&blocks)?;
                write_tensor_padding(&mut writer, t.size)?;
                summary.bytes_in += t.input_bytes as u64;
                summary.bytes_out += (t.size + write_scales(&mut writer, &scales)?) as u64;
                let entry = by_type.entry(GgufType::Nvfp4.id()).or_default();
                entry.0 += 1;
                entry.1 += t.size as u64;
                continue;
            }
            let reused = t.target.filter(|_| t.scale_dims.is_none()).and_then(|ty| {
                reuse.iter_mut().find(|(_, h)| {
                    h.tensor_infos.get(t.name).is_some_and(|info| {
                        info.ggml_dtype == ty.id() && info.shape.dims() == t.dims.as_slice()
                    })
                })
            });
            if let Some((reader, h)) = reused {
                reader.seek(SeekFrom::Start(
                    h.tensor_data_offset + h.tensor_infos[t.name].offset,
                ))?;
                let copied = std::io::copy(&mut reader.by_ref().take(t.size as u64), &mut writer)?;
                if copied != t.size as u64 {
                    inference_tensor::bail!(
                        "{}: reused {copied} bytes, planned {}",
                        t.name,
                        t.size
                    );
                }
                write_tensor_padding(&mut writer, t.size)?;
                summary.reused += 1;
                summary.bytes_in += t.input_bytes as u64;
                summary.bytes_out += t.size as u64;
                let entry = by_type
                    .entry(t.target.map_or(t.source_type, |ty| ty.id()))
                    .or_default();
                entry.0 += 1;
                entry.1 += t.size as u64;
                continue;
            }
            // GPTQ takes the whole matrix (each expert's) at once, its Hessian beside it, read ahead by the prefetcher
            if let (Some(ty), Some(rx)) = (t.target, &prefetched)
                && gptq_targets.contains(&i)
                && let Some(input) = {
                    let span = profile::span("gptq.wait", None);
                    let received = rx.recv();
                    drop(span);
                    let (j, input) = received
                        .map_err(|_| inference_tensor::Error::msg("the GPTQ prefetcher stopped"))?;
                    debug_assert_eq!(i, j);
                    input?
                }
            {
                let span = profile::span("gptq.tensor", Some(&gptq_device));
                let out = gptq_tensor(t, ty, input, plan, &gptq_device)?;
                drop(span);
                if out.len() != t.size {
                    inference_tensor::bail!(
                        "{}: wrote {} bytes, planned {}",
                        t.name,
                        out.len(),
                        t.size
                    );
                }
                let span = profile::span("write", None);
                writer.write_owned(out)?;
                write_tensor_padding(&mut writer, t.size)?;
                drop(span);
                summary.gptq += 1;
                summary.bytes_in += t.input_bytes as u64;
                summary.bytes_out += t.size as u64;
                let entry = by_type.entry(ty.id()).or_default();
                entry.0 += 1;
                entry.1 += t.size as u64;
                continue;
            }
            let gpu = t.target.and_then(|ty| gpu_for(plan, ty));
            let slice_rows = match (gpu.is_some(), expert_rows) {
                // the GPU takes whole experts by the chunk, each weighed by its own imatrix slice
                (true, Some(e)) => e * (GPU_CHUNK_BYTES / (e * cols * 4).max(1)).max(1),
                (true, None) => (GPU_CHUNK_BYTES / (cols * 4).max(1)).clamp(1, rows.max(1)),
                (false, Some(e)) => e,
                (false, None) => (SLICE_BYTES / source_row.max(1)).clamp(1, rows.max(1)),
            };
            let mut written = 0usize;
            let mut row_scales = Vec::new();
            let mut bytes = Vec::new();
            let mut values = match t.from_values {
                true => {
                    let source = plan.checkpoint.as_ref().expect("planned from it");
                    let values = checkpoint_values(&**source, t.name, cols)
                        .map_err(|e| inference_tensor::Error::Msg(format!("{}: {e}", t.name)))?;
                    if values.len() * std::mem::size_of::<f32>() != t.source_bytes {
                        inference_tensor::bail!(
                            "{}: the checkpoint holds {} values, planned {}",
                            t.name,
                            values.len(),
                            rows * cols
                        );
                    }
                    Some(std::io::Cursor::new(
                        values
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>(),
                    ))
                }
                false => None,
            };
            // the source's slices read on a thread, a few ahead of the quantizing and writing
            let (slice_tx, slices) = std::sync::mpsc::sync_channel(SLICE_READ_AHEAD);
            if values.is_none() {
                let name = t.name;
                scope.spawn(move || {
                    let mut at = 0u64;
                    for first in (0..rows).step_by(slice_rows) {
                        let n = slice_rows.min(rows - first);
                        let mut bytes = vec![0u8; n * source_row];
                        let read = source.read(name, at, &mut bytes).map(|()| bytes);
                        at += (n * source_row) as u64;
                        let failed = read.is_err();
                        if slice_tx.send(read).is_err() || failed {
                            return;
                        }
                    }
                });
            }
            for first in (0..rows).step_by(slice_rows) {
                let n = slice_rows.min(rows - first);
                match &mut values {
                    Some(values) => {
                        bytes.resize(n * source_row, 0);
                        values.read_exact(&mut bytes)?;
                    }
                    None => {
                        let _span = profile::span("read.wait", None);
                        bytes = slices.recv().map_err(|_| {
                            inference_tensor::Error::msg("the slice reader stopped")
                        })??;
                    }
                }
                let Some(ty) = t.target else {
                    written += bytes.len();
                    writer.write_owned(std::mem::take(&mut bytes))?;
                    continue;
                };
                let span = profile::span(
                    if gpu.is_some() {
                        "quantize.gpu"
                    } else {
                        "quantize.cpu"
                    },
                    None,
                );
                let out = match gpu {
                    _ if ty == GgufType::F8E4M3 => {
                        let values = to_f32(t.source_type, &bytes);
                        values.map(|values| {
                            let (codes, scales) = quantize_fp8_rows(cols, &values);
                            row_scales.extend(scales);
                            codes
                        })
                    }
                    Some(dev) => {
                        let (w, per) = match expert_rows {
                            Some(e) => (
                                imatrix.map(|w| &w[first / e * cols..(first + n) / e * cols]),
                                e,
                            ),
                            None => (imatrix.map(Vec::as_slice), n),
                        };
                        gpu_quantize(dev, ty, cols, t.source_type, &bytes, w, per)
                    }
                    None => {
                        let w = imatrix.map(|w| {
                            let expert = expert_rows.map_or(0, |e| first / e);
                            &w[expert * cols..(expert + 1) * cols]
                        });
                        quantize_slice(ty, cols, &to_f32(t.source_type, &bytes)?, w, plan.quantizer)
                    }
                }
                .map_err(|e| inference_tensor::Error::Msg(format!("{}: {e}", t.name)))?;
                drop(span);
                let span = profile::span("write", None);
                written += out.len();
                writer.write_owned(out)?;
                drop(span);
            }
            if written != t.size {
                inference_tensor::bail!("{}: wrote {written} bytes, planned {}", t.name, t.size);
            }
            write_tensor_padding(&mut writer, t.size)?;
            if t.scale_dims.is_some() {
                summary.bytes_out += write_scales(&mut writer, &row_scales)? as u64;
            }
            summary.bytes_in += t.input_bytes as u64;
            summary.bytes_out += t.size as u64;
            let entry = by_type
                .entry(t.target.map_or(t.source_type, |ty| ty.id()))
                .or_default();
            entry.0 += 1;
            entry.1 += t.size as u64;
        }
        Ok(())
    })?;
    writer.finish()?.sync_all()?;
    let mut by_type = by_type
        .into_iter()
        .map(|(id, (n, bytes))| (GgufDType::new(id).name().to_string(), n, bytes))
        .collect::<Vec<_>>();
    by_type.sort_by_key(|(_, _, bytes)| std::cmp::Reverse(*bytes));
    summary.by_type = by_type;
    Ok(summary)
}

/// The float tensors of a safetensors file that `keep` selects, copied as they are (F32, F16, BF16) into a GGUF with
/// `metadata`, each recorded with the shape `dims` gives it (its own, or the same elements reshaped); returns how many
/// were written.
pub fn write_safetensors_gguf(
    src: &Path,
    dst: &Path,
    keep: impl Fn(&str) -> bool,
    dims: impl Fn(&str, &[usize]) -> Vec<usize>,
    metadata: &[(&str, &gguf_file::Value)],
) -> Result<usize> {
    write_safetensors_gguf_inner(src, dst, &keep, &dims, metadata)
}

fn write_safetensors_gguf_inner(
    src: &Path,
    dst: &Path,
    keep: &dyn Fn(&str) -> bool,
    dims: &dyn Fn(&str, &[usize]) -> Vec<usize>,
    metadata: &[(&str, &gguf_file::Value)],
) -> Result<usize> {
    use safetensors::Dtype;
    // SAFETY: the file is only read, and not expected to change while it is mapped
    let st = unsafe { inference_tensor::safetensors::MmapedSafetensors::new(src)? };
    let mut tensors = st
        .tensors()
        .into_iter()
        .filter(|(name, _)| keep(name))
        .collect::<Vec<_>>();
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    let ids = tensors
        .iter()
        .map(|(name, view)| match view.dtype() {
            Dtype::F32 => Ok(GgufType::F32.id()),
            Dtype::F16 => Ok(GgufType::F16.id()),
            Dtype::BF16 => Ok(GgufType::BF16.id()),
            other => inference_tensor::bail!("{name}: {other:?} tensors have no GGUF float type"),
        })
        .collect::<Result<Vec<_>>>()?;
    let shapes = tensors
        .iter()
        .map(|(name, view)| {
            let shape = dims(name, view.shape());
            if shape.iter().product::<usize>() != view.shape().iter().product::<usize>() {
                inference_tensor::bail!(
                    "{name}: {:?} does not hold its {:?} elements",
                    shape,
                    view.shape()
                );
            }
            Ok(shape)
        })
        .collect::<Result<Vec<_>>>()?;
    let entries = tensors
        .iter()
        .zip(&ids)
        .zip(&shapes)
        .map(|(((name, view), &ggml_dtype), dims)| TensorEntry {
            name,
            dims,
            ggml_dtype,
            size_in_bytes: view.data().len(),
        })
        .collect::<Vec<_>>();
    let mut writer = BufWriter::new(File::create(dst)?);
    write_header(
        &mut writer,
        metadata.len(),
        &gguf_file::metadata_bytes(metadata)?,
        &entries,
    )?;
    for (_, view) in &tensors {
        writer.write_all(view.data())?;
        write_tensor_padding(&mut writer, view.data().len())?;
    }
    writer
        .into_inner()
        .map_err(|e| e.into_error())?
        .sync_all()?;
    Ok(tensors.len())
}

/// llama.cpp's imatrix, legacy `.dat` or GGUF (`<tensor>.in_sum2` over `<tensor>.counts` per expert), as per-tensor
/// mean squared activations.
pub fn load_imatrix(path: &Path) -> Result<HashMap<String, Vec<f32>>> {
    if path.extension().is_none_or(|e| e != "gguf") {
        return inference_tensor::quantized::imatrix_file::load_imatrix(path);
    }
    let mut reader = BufReader::new(File::open(path)?);
    let content = gguf_file::Content::read(&mut reader)?;
    let mut out = HashMap::new();
    for name in content.tensor_infos.keys() {
        let Some(tensor) = name.strip_suffix(".in_sum2") else {
            continue;
        };
        let read = |name: &str, reader: &mut BufReader<File>| -> Result<Vec<f32>> {
            content
                .tensor(reader, name, &Device::Cpu)?
                .dequantize(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let sums = read(name, &mut reader)?;
        let counts = read(&format!("{tensor}.counts"), &mut reader)?;
        let per = sums.len() / counts.len().max(1);
        let values = sums
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let c = counts[i / per];
                // llama.cpp stores 1 where an expert saw no tokens
                if c == 0.0 { 1.0 } else { s / c }
            })
            .collect();
        out.insert(tensor.to_string(), values);
    }
    Ok(out)
}

/// `entries` as llama.cpp's legacy `.dat` imatrix (one call per entry, so the values are read back as they are).
pub fn save_legacy_imatrix(
    entries: &HashMap<String, Vec<f32>>,
    dataset: &str,
    path: &Path,
) -> Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    let as_i32 = |n: usize| i32::try_from(n).map_err(inference_tensor::Error::msg);
    let mut names = entries.keys().collect::<Vec<_>>();
    names.sort();
    w.write_all(&as_i32(names.len())?.to_le_bytes())?;
    for name in names {
        let values = &entries[name];
        w.write_all(&as_i32(name.len())?.to_le_bytes())?;
        w.write_all(name.as_bytes())?;
        w.write_all(&1i32.to_le_bytes())?;
        w.write_all(&as_i32(values.len())?.to_le_bytes())?;
        for v in values {
            w.write_all(&v.to_le_bytes())?;
        }
    }
    // the chunk count, then the dataset's name
    w.write_all(&1i32.to_le_bytes())?;
    w.write_all(&as_i32(dataset.len())?.to_le_bytes())?;
    w.write_all(dataset.as_bytes())?;
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_tensor::DType;
    use inference_tensor::quantized::gguf_file::Value;

    // direct reads at unaligned offsets, across pieces and readers, up to the file's end
    #[cfg(target_os = "linux")]
    #[test]
    fn direct_reads_match_the_file() -> Result<()> {
        use std::os::unix::fs::OpenOptionsExt;
        // tmpfs refuses O_DIRECT; the crate's own directory is on a real filesystem
        let dir = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let path = dir.path().join("source.bin");
        let len = 3 * DIRECT_PIECE + 12_345;
        let bytes: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
        std::fs::write(&path, &bytes)?;
        let Ok(file) = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(&path)
        else {
            return Ok(());
        };
        for (at, n) in [
            (0, len),
            (7, DIRECT_PIECE),
            (DIRECT_ALIGN - 1, 2 * DIRECT_PIECE + 3),
            (len - 5_000, 5_000),
            (DIRECT_PIECE + 1, 1),
        ] {
            let mut buf = vec![0u8; n];
            read_direct(&file, at as u64, &mut buf)?;
            assert!(buf == bytes[at..at + n], "{n} bytes at {at}");
        }
        Ok(())
    }

    const PIN_ROWS: usize = 8;
    const PIN_COLS: usize = 512;

    // a reproducible layer: small values with sparse outliers, and a skewed imatrix (the same LCG regenerates them
    // outside Rust to check the pins against ik_llama.cpp's own quantizer)
    fn pinned_layer() -> (Vec<f32>, Vec<f32>) {
        let mut state = 12_345u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32, state)
        };
        let values = (0..PIN_ROWS * PIN_COLS)
            .map(|_| {
                let (u, s) = next();
                let scale = if (s >> 4) & 31 == 0 { 0.4 } else { 0.04 };
                (u - 0.5) * scale
            })
            .collect();
        let imatrix = (0..PIN_COLS)
            .map(|_| 0.05 + 4.0 * next().0.powi(3))
            .collect();
        (values, imatrix)
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    // ik_llama.cpp's quantizer, as its AVX2 build (gcc, -march=native) writes these bytes: the pins are its own
    // `ggml_quantize_chunk`'s on the same layer (scripts/iq_quantize_parity.py compares more against a build of it)
    #[test]
    fn the_ik_quantizer_writes_ik_llamas_bytes() -> Result<()> {
        let (values, imatrix) = pinned_layer();
        let pins: Vec<(&str, u64, u64)> = PINNED_IK.into_iter().chain(PINNED_IK_GRID).collect();
        let mut got = Vec::new();
        for &(name, _, _) in &pins {
            let ty = writable_type(name)?;
            let hash = |w| {
                quantize_matrix(ty, PIN_COLS, &values, w, PIN_ROWS, Quantizer::IkLlama)
                    .map(|b| fnv1a(&b))
            };
            // the types that need an imatrix have no plain bytes to pin
            let plain = if iq_quantize::requires_imatrix(ty) {
                0
            } else {
                hash(None)?
            };
            got.push((name, plain, hash(Some(&imatrix))?));
        }
        assert_eq!(got, pins);
        Ok(())
    }

    const PINNED_IK_GRID: [(&str, u64, u64); 7] = [
        ("iq2_xxs", 0, 3960069783596285320),
        ("iq2_xs", 0, 3351784405228797559),
        ("iq2_s", 1979530409175927814, 173424413650317151),
        ("iq3_xxs", 6333467982077396785, 267139717862269199),
        ("iq3_s", 5272524117869529413, 3851133074760413839),
        ("iq1_s", 0, 15644970516814970719),
        ("iq1_m", 4877935477014574425, 546727153653379684),
    ];

    const PINNED_IK: [(&str, u64, u64); 22] = [
        ("q2_k", 13302739417286923110, 11601392929549359756),
        ("q3_k", 16392672201002081248, 17943740573164000344),
        ("q4_k", 14679928973253263191, 14544912929349767743),
        ("q5_k", 15584132874035254720, 5277963835315783023),
        ("q6_k", 15677125580282521591, 18396251129581993316),
        ("q4_0", 10936624288346114449, 11794455730010133618),
        ("q4_1", 10411377467337899343, 2434393147449071549),
        ("q5_0", 337873762312862314, 16479908197838349031),
        ("q5_1", 1211858028360391952, 13589153157721327241),
        ("q8_0", 11372417339874904451, 11372417339874904451),
        ("iq4_nl", 9596728955645266052, 12830532639945862795),
        ("iq4_xs", 1175151790720974940, 8216451137976519682),
        ("iq4_ks", 15587783422239331424, 2233139334062329897),
        ("iq4_kss", 6028622500172932859, 11259105053868730158),
        ("iq3_ks", 9489437392515969846, 7909008254536332893),
        ("iq4_k", 1218790085772916998, 1746605175614080506),
        ("iq5_k", 12684198281061345845, 9503425583734344496),
        ("iq6_k", 6322503743507938634, 15054075590079698388),
        ("iq5_ks", 2090599585914991567, 9131578548779100885),
        ("iq4_kt", 7193134108297217391, 1934496878300995815),
        ("mxfp4", 12853461151205632198, 12853461151205632198),
        ("nvfp4", 13837889779363320782, 13837889779363320782),
    ];

    #[test]
    fn a_rewritten_gguf_keeps_metadata_and_quantizes_by_rule() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (src, dst) = (dir.path().join("src.gguf"), dir.path().join("dst.gguf"));
        let cols = 512;
        let values = (0..4 * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect::<Vec<_>>();
        let w = Tensor::from_slice(&values, (4, cols), &Device::Cpu)?;
        let experts = Tensor::from_slice(&values, (2, 2, cols), &Device::Cpu)?;
        let norm = Tensor::ones(cols, inference_tensor::DType::F32, &Device::Cpu)?;
        let tensors = [
            (
                "blk.0.attn_q.weight",
                QTensor::quantize(&w, GgmlDType::BF16)?,
            ),
            (
                "blk.0.ffn_up_exps.weight",
                QTensor::quantize(&experts, GgmlDType::BF16)?,
            ),
            (
                "blk.0.attn_norm.weight",
                QTensor::quantize(&norm, GgmlDType::F32)?,
            ),
        ];
        let arch = Value::String("tiny".into());
        let tokens = Value::Array((0..100).map(|i| Value::String(format!("t{i}"))).collect());
        let mut file = File::create(&src)?;
        gguf_file::write(
            &mut file,
            &[
                ("general.architecture", &arch),
                ("tokenizer.ggml.tokens", &tokens),
            ],
            &tensors.iter().map(|(n, t)| (*n, t)).collect::<Vec<_>>(),
        )?;
        drop(file);

        let imatrix = HashMap::from([(
            "blk.0.ffn_up_exps.weight".to_string(),
            (0..2 * cols)
                .map(|i| 1.0 + (i % 7) as f32)
                .collect::<Vec<_>>(),
        )]);
        let plan = RequantizePlan {
            rules: vec![
                (
                    Regex::new(r"_exps\.weight$").unwrap(),
                    writable_type("iq4_ks")?,
                ),
                (Regex::new(r".*").unwrap(), writable_type("q8_0")?),
            ],
            imatrix: Some(imatrix.clone()),
            quantizer: Quantizer::LlamaCpp,
            reuse: Vec::new(),
            only: None,
            gpu: None,
            hessians: None,
            hessian_weights_only: false,
            gptq_damp: 0.0,
            report_hessians: None,
            checkpoint: None,
        };
        let summary = requantize_gguf(&src, &dst, &plan, |_, _, _| {})?;
        assert_eq!(summary.quantized, 2);
        assert_eq!(summary.without_imatrix, ["blk.0.attn_q.weight"]);
        // a second run reusing the first copies both quantized tensors and writes the same file
        let again = dst.with_extension("again.gguf");
        let plan = RequantizePlan {
            reuse: vec![dst.clone()],
            ..plan
        };
        let summary_again = requantize_gguf(&src, &again, &plan, |_, _, _| {})?;
        assert_eq!(summary_again.reused, 2);
        assert_eq!(std::fs::read(&again)?, std::fs::read(&dst)?);
        // an overlay of one tensor at another type replaces that tensor when listed after the model
        let overlay = dst.with_extension("overlay.gguf");
        let overlaying = RequantizePlan {
            rules: vec![(Regex::new(r".*").unwrap(), writable_type("f16")?)],
            imatrix: None,
            quantizer: Quantizer::LlamaCpp,
            reuse: Vec::new(),
            only: Some(Regex::new(r"attn_q\.weight$").unwrap()),
            gpu: None,
            hessians: None,
            hessian_weights_only: false,
            gptq_damp: 0.0,
            report_hessians: None,
            checkpoint: None,
        };
        let overlaid = requantize_gguf(&src, &overlay, &overlaying, |_, _, _| {})?;
        assert_eq!(overlaid.tensors, 1);
        let archive = super::super::archive::GgufArchive::open([&dst, &overlay])?;
        let q = &archive.tensors()["blk.0.attn_q.weight"];
        assert_eq!((q.dtype().raw(), q.shard_index()), (1, 1));
        assert_eq!(
            archive.tensors()["blk.0.ffn_up_exps.weight"].shard_index(),
            0
        );

        let mut reader = BufReader::new(File::open(&dst)?);
        let header = Header::read(&mut reader)?;
        assert_eq!(header.tensor_order, tensors.map(|(n, _)| n.to_string()));
        assert_eq!(header.metadata["general.architecture"].to_string()?, "tiny");
        assert_eq!(
            header.metadata["tokenizer.ggml.tokens"].to_vec()?.len(),
            100
        );
        let ids = |n: &str| header.tensor_infos[n].ggml_dtype;
        assert_eq!(ids("blk.0.attn_q.weight"), GgufType::Q8_0.id());
        assert_eq!(ids("blk.0.ffn_up_exps.weight"), GgufType::Iq4Ks.id());
        assert_eq!(ids("blk.0.attn_norm.weight"), 0);

        let info = &header.tensor_infos["blk.0.ffn_up_exps.weight"];
        let mut bytes = vec![0u8; summary.bytes_out as usize];
        reader.seek(SeekFrom::Start(header.tensor_data_offset + info.offset))?;
        let row = GgufType::Iq4Ks.row_bytes(cols).unwrap();
        reader.read_exact(&mut bytes[..4 * row])?;
        let w = &imatrix["blk.0.ffn_up_exps.weight"];
        let expected = quantize_matrix(
            GgufType::Iq4Ks,
            cols,
            &values,
            Some(w),
            2,
            Quantizer::LlamaCpp,
        )?;
        assert_eq!(&bytes[..4 * row], expected.as_slice());
        // the second expert's rows weighed by the second slice, not the first
        let first_only = iq_quantize::quantize_rows(
            GgufType::Iq4Ks,
            cols,
            &values,
            Some(&w[..cols]),
            Quantizer::LlamaCpp,
        )?;
        assert_ne!(&bytes[2 * row..4 * row], &first_only[2 * row..]);

        let dat = dir.path().join("imatrix.dat");
        save_legacy_imatrix(&imatrix, "synthetic", &dat)?;
        assert_eq!(load_imatrix(&dat)?, imatrix);
        Ok(())
    }

    // the largest difference of `layer`'s weight or `out` from the exact values, over the largest value
    fn worst(a: &Tensor, b: &Tensor) -> Result<f32> {
        let read = |t: &Tensor| {
            t.to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let (a, b) = (read(a)?, read(b)?);
        assert_eq!(a.len(), b.len());
        let largest = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        Ok(a.iter()
            .zip(&b)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
            / largest)
    }

    fn check_written_fp8(device: &Device, dtype: DType) -> Result<()> {
        // half of the step between E4M3's largest values
        const ROUNDING: f32 = 16.5 / F8E4M3_MAX;
        // of bf16 in and out
        const KERNEL_TOL: f32 = 2e-2;
        const EXPERTS: usize = 3;
        const ROWS: usize = 4;
        const COLS: usize = 64;
        let dir = tempfile::tempdir()?;
        let (src, dst) = (dir.path().join("src.gguf"), dir.path().join("dst.gguf"));
        // each row on its own scale, so a scale read for another row shows
        let values = (0..EXPERTS * ROWS * COLS)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0 * (1 + i / COLS) as f32)
            .collect::<Vec<_>>();
        let stack = Tensor::from_slice(&values, (EXPERTS, ROWS, COLS), &Device::Cpu)?;
        let matrix = stack.reshape((EXPERTS * ROWS, COLS))?;
        let norm = Tensor::ones(COLS, DType::F32, &Device::Cpu)?;
        let names = [
            "blk.0.attn_q.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.attn_norm.weight",
        ];
        let tensors = [&matrix, &stack, &norm]
            .map(|t| QTensor::quantize(t, GgmlDType::F32))
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let arch = Value::String("tiny".into());
        gguf_file::write(
            &mut File::create(&src)?,
            &[("general.architecture", &arch)],
            &names.into_iter().zip(&tensors).collect::<Vec<_>>(),
        )?;
        let plan = RequantizePlan {
            rules: vec![(Regex::new(r".*").unwrap(), writable_type("f8_e4m3")?)],
            imatrix: None,
            quantizer: Quantizer::LlamaCpp,
            reuse: Vec::new(),
            only: None,
            gpu: None,
            hessians: None,
            hessian_weights_only: false,
            gptq_damp: 0.0,
            report_hessians: None,
            checkpoint: None,
        };
        assert_eq!(
            requantize_gguf(&src, &dst, &plan, |_, _, _| {})?.quantized,
            2
        );

        let archive = std::sync::Arc::new(super::super::archive::GgufArchive::open_file(&dst)?);
        assert_eq!(
            archive.tensors()["blk.0.ffn_up_exps.scale"].shape(),
            [EXPERTS, ROWS]
        );
        let bindings = super::super::GgufBindingMap::new()
            .with_binding(
                "q.weight",
                super::super::GgufTensorBinding::tensor(names[0]),
            )
            .with_binding(
                "up.weight",
                super::super::GgufTensorBinding::tensor(names[1]),
            )
            .with_binding(
                "half.weight",
                super::super::GgufTensorBinding::tensor(names[0]).slice(0, ROWS, 2 * ROWS),
            );
        let source = super::super::GgufWeightSource::new(archive, &bindings, dtype)?
            .with_device(device.clone());
        let exact = source.materialize_tensor("half.weight", device)?;
        assert!(worst(&exact, &matrix.narrow(0, ROWS, 2 * ROWS)?)? < ROUNDING);

        let load = |key: &str, shard| {
            crate::QuantizedWeightSource::load_linear(&source, key, device, shard)
                .map(|layer| layer.expect("bound"))
        };
        let xs = Tensor::from_slice(
            &(0..EXPERTS * COLS)
                .map(|i| ((i * 53 % 89) as f32 - 44.0) / 32.0)
                .collect::<Vec<_>>(),
            (EXPERTS, COLS),
            &Device::Cpu,
        )?;
        let on_device = xs.to_dtype(dtype)?.to_device(device)?;
        let layer = load("q", crate::Shard::default())?;
        assert!(worst(&layer.dequantize_w()?, &matrix)? < ROUNDING);
        let whole = xs.matmul(
            &layer
                .dequantize_w()?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .t()?,
        )?;
        assert!(worst(&layer.forward(&on_device)?, &whole)? < KERNEL_TOL);
        let last = crate::Shard::Simple {
            dim: 0,
            rank: 1,
            world_size: 2,
        };
        let half = EXPERTS * ROWS / 2;
        assert!(
            worst(
                &load("q", last)?.forward(&on_device)?,
                &whole.narrow(1, half, half)?
            )? < KERNEL_TOL
        );

        let layer = load("up", crate::Shard::default())?;
        assert!(worst(&layer.dequantize_w()?, &stack)? < ROUNDING);
        // a token an expert, in another order
        let order = [2u32, 0, 1];
        let routed = layer.gather_forward(
            &on_device.reshape((EXPERTS, 1, COLS))?,
            &Tensor::from_slice(&order, (EXPERTS, 1), device)?,
        )?;
        let experts = order
            .iter()
            .enumerate()
            .map(|(token, &e)| whole.get(token)?.narrow(0, e as usize * ROWS, ROWS))
            .collect::<Result<Vec<_>>>()?;
        assert!(worst(&routed, &Tensor::stack(&experts, 0)?)? < KERNEL_TOL);
        // the bytes a device map counts are the ones loaded
        let sizes = crate::QuantizedWeightSource::layer_resident_bytes(&source, dtype)?;
        let elements = values.len();
        let stored = |native: bool| elements * if native { 1 } else { dtype.size_in_bytes() };
        let half = elements * 2 / EXPERTS * dtype.size_in_bytes();
        let (matrix, stack) = (!device.is_cpu(), device.is_cuda() && dtype == DType::BF16);
        assert_eq!(sizes, Some(vec![stored(matrix) + stored(stack) + half]));
        Ok(())
    }

    #[test]
    fn written_fp8_reads_back_with_its_scales() -> Result<()> {
        check_written_fp8(&Device::Cpu, DType::F32)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn written_fp8_stays_e4m3_on_cuda() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        check_written_fp8(&device, DType::BF16)?;
        check_written_fp8(&device, DType::F32)
    }

    // an NVFP4 source's fixed blocks and scales for one expert stack
    struct FixedNvfp4 {
        tensor: &'static str,
        blocks: Vec<u8>,
        scales: Vec<f32>,
        values_of: &'static str,
        values: Vec<f32>,
    }

    impl CheckpointSource for FixedNvfp4 {
        fn holds_nvfp4(&self, tensor: &str) -> bool {
            tensor == self.tensor
        }

        fn read_nvfp4(&self, _tensor: &str) -> Result<(Vec<u8>, Vec<f32>)> {
            Ok((self.blocks.clone(), self.scales.clone()))
        }

        fn holds_values(&self, tensor: &str) -> bool {
            tensor == self.values_of
        }

        fn values(&self, _tensor: &str) -> Result<Vec<f32>> {
            Ok(self.values.clone())
        }
    }

    // a stack the checkpoint holds as NVFP4 is written as its blocks when no rule names another type, its scales the
    // next tensor; a tensor it holds as values is quantized from them
    #[test]
    fn an_nvfp4_source_writes_its_stacks_and_their_scales() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (src, dst) = (dir.path().join("src.gguf"), dir.path().join("dst.gguf"));
        let (experts, rows, cols) = (2, 2, 128);
        let values = (0..experts * rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect::<Vec<_>>();
        let stack = Tensor::from_slice(&values, (experts, rows, cols), &Device::Cpu)?;
        let other = Tensor::from_slice(&values[..rows * cols], (rows, cols), &Device::Cpu)?;
        let tensors = [
            (
                "blk.0.ffn_down_exps.weight",
                QTensor::quantize(&stack, GgmlDType::BF16)?,
            ),
            (
                "blk.0.attn_q.weight",
                QTensor::quantize(&other, GgmlDType::BF16)?,
            ),
        ];
        let arch = Value::String("tiny".into());
        let mut file = File::create(&src)?;
        gguf_file::write(
            &mut file,
            &[("general.architecture", &arch)],
            &tensors.iter().map(|(n, t)| (*n, t)).collect::<Vec<_>>(),
        )?;
        drop(file);
        let size = experts * rows * GgufType::Nvfp4.row_bytes(cols).unwrap();
        let blocks = (0..size).map(|i| (i * 13) as u8).collect::<Vec<_>>();
        let scales = vec![0.5f32, 2.0];
        // the checkpoint's own values of `attn_q`, which its quantization reads in place of the GGUF's
        let checkpoint_values = values[..rows * cols]
            .iter()
            .map(|v| -v * 0.75)
            .collect::<Vec<_>>();
        let plan = RequantizePlan {
            rules: vec![(Regex::new(r"attn_q").unwrap(), writable_type("q8_0")?)],
            imatrix: None,
            quantizer: Quantizer::LlamaCpp,
            reuse: Vec::new(),
            only: None,
            gpu: None,
            hessians: None,
            hessian_weights_only: false,
            gptq_damp: 0.0,
            report_hessians: None,
            checkpoint: Some(Box::new(FixedNvfp4 {
                tensor: "blk.0.ffn_down_exps.weight",
                blocks: blocks.clone(),
                scales: scales.clone(),
                values_of: "blk.0.attn_q.weight",
                values: checkpoint_values.clone(),
            })),
        };
        let summary = requantize_gguf(&src, &dst, &plan, |_, _, _| {})?;
        assert_eq!(summary.tensors, 3);
        let mut reader = BufReader::new(File::open(&dst)?);
        let header = Header::read(&mut reader)?;
        assert_eq!(
            header.tensor_order,
            [
                "blk.0.ffn_down_exps.weight",
                "blk.0.ffn_down_exps.scale",
                "blk.0.attn_q.weight"
            ]
        );
        let read = |reader: &mut BufReader<File>, name: &str, len: usize| -> Result<Vec<u8>> {
            let mut bytes = vec![0u8; len];
            reader.seek(SeekFrom::Start(
                header.tensor_data_offset + header.tensor_infos[name].offset,
            ))?;
            reader.read_exact(&mut bytes)?;
            Ok(bytes)
        };
        let stack = &header.tensor_infos["blk.0.ffn_down_exps.weight"];
        assert_eq!(stack.ggml_dtype, GgufType::Nvfp4.id());
        assert_eq!(
            read(&mut reader, "blk.0.ffn_down_exps.weight", size)?,
            blocks
        );
        let scale = &header.tensor_infos["blk.0.ffn_down_exps.scale"];
        assert_eq!(
            (scale.ggml_dtype, scale.shape.dims()),
            (GGML_F32, &[experts][..])
        );
        let stored = read(&mut reader, "blk.0.ffn_down_exps.scale", 4 * experts)?;
        assert_eq!(
            stored,
            scales
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            header.tensor_infos["blk.0.attn_q.weight"].ggml_dtype,
            GgufType::Q8_0.id()
        );
        let q8 = GgufType::Q8_0.row_bytes(cols).unwrap() * rows;
        let expected = quantize_matrix(
            GgufType::Q8_0,
            cols,
            &checkpoint_values,
            None,
            1,
            Quantizer::LlamaCpp,
        )?;
        assert_eq!(read(&mut reader, "blk.0.attn_q.weight", q8)?, expected);
        Ok(())
    }

    // a rule naming another type quantizes an NVFP4 stack from its values (each expert's blocks times its scale), and
    // the source's scales for it go: the new type carries none
    #[test]
    fn a_rule_requantizes_an_nvfp4_stack_from_its_values() -> Result<()> {
        const SCALE_BYTE: u8 = 0x30;
        // block_nvfp4's leading UE4M3 scales, one a 16 of its 64 values
        const NVFP4_SCALES: usize = 4;
        let dir = tempfile::tempdir()?;
        let (src, dst) = (dir.path().join("src.gguf"), dir.path().join("dst.gguf"));
        let (experts, rows, cols) = (2, 2, 128);
        let stack = Tensor::zeros(
            (experts, rows, cols),
            inference_tensor::DType::F32,
            &Device::Cpu,
        )?;
        let stale = Tensor::new(&[3.0f32, 5.0], &Device::Cpu)?;
        let tensors = [
            (
                "blk.0.ffn_down_exps.weight",
                QTensor::quantize(&stack, GgmlDType::BF16)?,
            ),
            (
                "blk.0.ffn_down_exps.scale",
                QTensor::quantize(&stale, GgmlDType::F32)?,
            ),
        ];
        let arch = Value::String("tiny".into());
        let mut file = File::create(&src)?;
        gguf_file::write(
            &mut file,
            &[("general.architecture", &arch)],
            &tensors.iter().map(|(n, t)| (*n, t)).collect::<Vec<_>>(),
        )?;
        drop(file);
        let block_bytes = GgufType::Nvfp4.type_size();
        let size = experts * rows * GgufType::Nvfp4.row_bytes(cols).unwrap();
        // finite UE4M3 scales, arbitrary codes
        let blocks = (0..size)
            .map(|i| match i % block_bytes {
                k if k < NVFP4_SCALES => SCALE_BYTE + (i / block_bytes % 8) as u8,
                _ => (i * 13) as u8,
            })
            .collect::<Vec<_>>();
        let scales = vec![0.5f32, 2.0];
        let plan = RequantizePlan {
            rules: vec![(
                Regex::new(r"ffn_down_exps").unwrap(),
                writable_type("q8_0")?,
            )],
            imatrix: None,
            quantizer: Quantizer::LlamaCpp,
            reuse: Vec::new(),
            only: None,
            gpu: None,
            hessians: None,
            hessian_weights_only: false,
            gptq_damp: 0.0,
            report_hessians: None,
            checkpoint: Some(Box::new(FixedNvfp4 {
                tensor: "blk.0.ffn_down_exps.weight",
                blocks: blocks.clone(),
                scales: scales.clone(),
                values_of: "",
                values: Vec::new(),
            })),
        };
        requantize_gguf(&src, &dst, &plan, |_, _, _| {})?;
        let mut reader = BufReader::new(File::open(&dst)?);
        let header = Header::read(&mut reader)?;
        assert_eq!(header.tensor_order, ["blk.0.ffn_down_exps.weight"]);
        let info = &header.tensor_infos["blk.0.ffn_down_exps.weight"];
        assert_eq!(info.ggml_dtype, GgufType::Q8_0.id());
        let mut values = super::super::raw::dequantize_rows(GgufType::Nvfp4, cols, &blocks)?;
        for (expert, scale) in values.chunks_exact_mut(rows * cols).zip(&scales) {
            expert.iter_mut().for_each(|v| *v *= scale);
        }
        let expected =
            quantize_matrix(GgufType::Q8_0, cols, &values, None, 1, Quantizer::LlamaCpp)?;
        let mut bytes = vec![0u8; expected.len()];
        reader.seek(SeekFrom::Start(header.tensor_data_offset + info.offset))?;
        reader.read_exact(&mut bytes)?;
        assert_eq!(bytes, expected);
        Ok(())
    }

    // one Hessian for a whole stack, as a calibration collects for an expert stack's shared input
    struct StackHessian {
        name: &'static str,
        cols: usize,
    }

    impl HessianSource for StackHessian {
        fn covers(&self, name: &str) -> bool {
            name == self.name
        }

        fn hessian(&self, name: &str, expert: Option<usize>) -> Result<Option<Vec<f32>>> {
            Ok((name == self.name && expert.is_none()).then(|| {
                (0..self.cols * self.cols)
                    .map(|i| if i % (self.cols + 1) == 0 { 1.0 } else { 0.01 })
                    .collect()
            }))
        }
    }

    // GPTQ takes a stack the checkpoint's values stand in for (an NVFP4 one a rule requantizes), its Hessian beside it
    #[test]
    fn gptq_requantizes_an_nvfp4_stack_from_its_values() -> Result<()> {
        const SCALE_BYTE: u8 = 0x30;
        const NVFP4_SCALES: usize = 4;
        let dir = tempfile::tempdir()?;
        let (src, dst) = (dir.path().join("src.gguf"), dir.path().join("dst.gguf"));
        let (experts, rows, cols) = (2, 4, 128);
        let stack = Tensor::zeros(
            (experts, rows, cols),
            inference_tensor::DType::F32,
            &Device::Cpu,
        )?;
        let tensors = [(
            "blk.0.ffn_down_exps.weight",
            QTensor::quantize(&stack, GgmlDType::BF16)?,
        )];
        let arch = Value::String("tiny".into());
        let mut file = File::create(&src)?;
        gguf_file::write(
            &mut file,
            &[("general.architecture", &arch)],
            &tensors.iter().map(|(n, t)| (*n, t)).collect::<Vec<_>>(),
        )?;
        drop(file);
        let block_bytes = GgufType::Nvfp4.type_size();
        let size = experts * rows * GgufType::Nvfp4.row_bytes(cols).unwrap();
        let blocks = (0..size)
            .map(|i| match i % block_bytes {
                k if k < NVFP4_SCALES => SCALE_BYTE + (i / block_bytes % 8) as u8,
                _ => (i * 13) as u8,
            })
            .collect::<Vec<_>>();
        let mut plan = RequantizePlan {
            rules: vec![(
                Regex::new(r"ffn_down_exps").unwrap(),
                writable_type("iq4_nl")?,
            )],
            imatrix: None,
            quantizer: Quantizer::LlamaCpp,
            reuse: Vec::new(),
            only: None,
            gpu: Device::new_cuda(0).ok(),
            hessians: Some(Box::new(StackHessian {
                name: "blk.0.ffn_down_exps.weight",
                cols,
            })),
            hessian_weights_only: false,
            gptq_damp: 0.1,
            report_hessians: None,
            checkpoint: Some(Box::new(FixedNvfp4 {
                tensor: "blk.0.ffn_down_exps.weight",
                blocks,
                scales: vec![0.5, 2.0],
                values_of: "",
                values: Vec::new(),
            })),
        };
        let summary = requantize_gguf(&src, &dst, &plan, |_, _, _| {})?;
        assert_eq!(summary.gptq, 1);
        let header = Header::read(&mut BufReader::new(File::open(&dst)?))?;
        assert_eq!(
            header.tensor_infos["blk.0.ffn_down_exps.weight"].ggml_dtype,
            GgufType::Iq4Nl.id()
        );
        // a type with no feedback is refused, and the stack's own NVFP4 blocks are copied past its Hessian
        plan.rules[0].1 = writable_type("ptq1_0")?;
        let refused = requantize_gguf(&src, &dst, &plan, |_, _, _| {}).unwrap_err();
        assert!(
            refused.to_string().contains("no GPTQ error feedback"),
            "{refused}"
        );
        plan.rules.clear();
        let summary = requantize_gguf(&src, &dst, &plan, |_, _, _| {})?;
        assert_eq!((summary.gptq, summary.quantized), (0, 1));
        Ok(())
    }
}
