//! A Hugging Face checkpoint as the GGUF llama.cpp's `convert_hf_to_gguf.py` writes from it, built a tensor at a time
//! for the requantizer: the same metadata and tensors, less the model-card `general.*` keys no loader reads.

mod metadata;
mod nemotron_h;
mod pre_hashes;
mod text;
mod vocab;

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use inference_quant::requantize::RequantizeSource;
use inference_tensor::quantized::gguf_file::{self, Header, RawTensorInfo, Value, VersionedMagic};
use serde_json::Value as Json;

const GGML_F32: u32 = 0;
const GGML_F16: u32 = 1;
const GGML_BF16: u32 = 30;
// `general.file_type`: llama.cpp's `LlamaFileType`
const FILE_TYPE_F32: u32 = 0;
const FILE_TYPE_F16: u32 = 1;
const FILE_TYPE_BF16: u32 = 32;
const SAFETENSORS_HEADER_LEN: u64 = 8;
const INDEX_FILE: &str = "model.safetensors.index.json";
const SHARD_PREFIX: &str = "model";
const SHARD_SUFFIX: &str = ".safetensors";

/// The float type a converted GGUF stores its weight matrices at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatType {
    F32,
    F16,
    Bf16,
}

impl FloatType {
    fn ggml(self) -> u32 {
        match self {
            Self::F32 => GGML_F32,
            Self::F16 => GGML_F16,
            Self::Bf16 => GGML_BF16,
        }
    }

    fn file_type(self) -> u32 {
        match self {
            Self::F32 => FILE_TYPE_F32,
            Self::F16 => FILE_TYPE_F16,
            Self::Bf16 => FILE_TYPE_BF16,
        }
    }
}

/// How to convert: the output float type (by default the checkpoint's, as llama.cpp's `--outtype auto` picks it) and
/// the pre-tokenizer name for a tokenizer llama.cpp's table does not know.
#[derive(Clone, Debug, Default)]
pub struct ConvertOptions {
    pub outtype: Option<FloatType>,
    pub tokenizer_pre: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceDType {
    F32,
    F16,
    Bf16,
}

impl SourceDType {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::Bf16,
            other => anyhow::bail!("checkpoint tensors of {other} are not converted yet"),
        })
    }

    fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }

    fn ggml(self) -> u32 {
        match self {
            Self::F32 => GGML_F32,
            Self::F16 => GGML_F16,
            Self::Bf16 => GGML_BF16,
        }
    }
}

struct SourceTensor {
    shard: usize,
    dtype: SourceDType,
    shape: Vec<usize>,
    start: u64,
}

impl SourceTensor {
    fn bytes(&self) -> usize {
        self.shape.iter().product::<usize>() * self.dtype.size()
    }
}

/// A checkpoint's safetensors shards, indexed in llama.cpp's reading order: shards by file name, each shard's
/// tensors by name (as the safetensors library lists them).
pub(crate) struct Checkpoint {
    dir: PathBuf,
    config: Json,
    shards: Vec<Mutex<File>>,
    tensors: HashMap<String, SourceTensor>,
    order: Vec<String>,
}

impl Checkpoint {
    fn open(dir: &Path) -> Result<Self> {
        let config: Json = serde_json::from_str(
            &std::fs::read_to_string(dir.join("config.json")).context("reading config.json")?,
        )?;
        let shard_names = match std::fs::read_to_string(dir.join(INDEX_FILE)) {
            Ok(text) => {
                let index: Json = serde_json::from_str(&text)?;
                let mut names = index
                    .get("weight_map")
                    .and_then(Json::as_object)
                    .with_context(|| format!("{INDEX_FILE} has no weight map"))?
                    .values()
                    .filter_map(Json::as_str)
                    .map(str::to_string)
                    .collect::<Vec<_>>();
                names.sort();
                names.dedup();
                names
            }
            Err(_) => {
                let mut names = std::fs::read_dir(dir)?
                    .filter_map(|e| e.ok()?.file_name().into_string().ok())
                    .filter(|n| n.starts_with(SHARD_PREFIX) && n.ends_with(SHARD_SUFFIX))
                    .collect::<Vec<_>>();
                names.sort();
                names
            }
        };
        anyhow::ensure!(
            !shard_names.is_empty(),
            "`{}` holds no safetensors shards",
            dir.display()
        );
        let mut shards = Vec::new();
        let mut tensors = HashMap::new();
        let mut order = Vec::new();
        for (shard, name) in shard_names.iter().enumerate() {
            let path = dir.join(name);
            let mut file =
                File::open(&path).with_context(|| format!("opening {}", path.display()))?;
            let mut len = [0u8; 8];
            file.read_exact(&mut len)?;
            let len = u64::from_le_bytes(len);
            let mut header = vec![0u8; usize::try_from(len)?];
            file.read_exact(&mut header)?;
            let header: serde_json::Map<String, Json> = serde_json::from_slice(&header)
                .with_context(|| format!("reading the header of {}", path.display()))?;
            let mut entries = header.into_iter().collect::<Vec<_>>();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            for (tensor, info) in entries {
                if tensor == "__metadata__" {
                    continue;
                }
                let field = |key: &str| {
                    info.get(key)
                        .with_context(|| format!("{tensor}: no `{key}` in the header"))
                };
                let dtype = SourceDType::parse(field("dtype")?.as_str().unwrap_or_default())
                    .with_context(|| format!("{tensor} in {name}"))?;
                let shape = field("shape")?
                    .as_array()
                    .context("a shape that is not a list")?
                    .iter()
                    .map(|d| metadata::count(d).context("a dimension that is not a count"))
                    .collect::<Result<Vec<_>>>()?;
                let start = field("data_offsets")?
                    .get(0)
                    .and_then(Json::as_u64)
                    .context("no data offsets")?;
                order.push(tensor.clone());
                tensors.insert(
                    tensor,
                    SourceTensor {
                        shard,
                        dtype,
                        shape,
                        start: SAFETENSORS_HEADER_LEN + len + start,
                    },
                );
            }
            shards.push(Mutex::new(file));
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            shards,
            tensors,
            order,
        })
    }

    fn tensor(&self, name: &str) -> Result<&SourceTensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("the checkpoint has no `{name}`"))
    }

    fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.tensor(name)?.shape)
    }

    fn raw(&self, name: &str) -> Result<Vec<u8>> {
        let tensor = self.tensor(name)?;
        let mut bytes = vec![0u8; tensor.bytes()];
        let mut file = self.shards[tensor.shard]
            .lock()
            .expect("a checkpoint shard poisoned");
        file.seek(SeekFrom::Start(tensor.start))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    /// `--outtype auto`: the first tensor of two or more dimensions decides, BF16 staying BF16 and anything else
    /// becoming F16.
    fn guessed_outtype(&self) -> FloatType {
        let first = self
            .order
            .iter()
            .filter_map(|name| self.tensors.get(name))
            .find(|t| t.shape.len() >= 2);
        match first.map(|t| t.dtype) {
            Some(SourceDType::Bf16) => FloatType::Bf16,
            _ => FloatType::F16,
        }
    }
}

/// What a converted tensor does to its source values beyond retyping them.
#[derive(Clone, Debug, PartialEq)]
enum ValueOp {
    None,
    // Mamba-2's A from its log: `-exp(A_log)` correctly rounded to f32; llama.cpp's is torch's, whose CPU exp (MKL's
    // or SLEEF's, by build and machine) is off by an ulp in a few percent of values
    NegExp,
    // `LlamaModel.permute`: each head's rotary halves interleaved, rows of `heads` heads
    RotaryPermute { heads: usize },
    // Synthesized tensor (e.g. Llama 3 `rope_freqs.weight`) with no checkpoint source tensor
    Generated(Vec<f32>),
    // Splits a 3D `[n_expert, 2*n_ff, n_embd]` tensor along axis 1 into its first (`second=false`) or second half
    SplitHalf { second: bool },
    // Gemma / Gemma 2 RMSNorm weights are stored centered at 0 in HF and shifted by +1.0 in GGUF
    AddOne,
}

/// One GGUF tensor: its checkpoint parts (stacked or concatenated along the outermost dimension), what is done to
/// them, its shape (outermost first) and its GGUF type.
struct TensorPlan {
    name: String,
    parts: Vec<String>,
    op: ValueOp,
    shape: Vec<usize>,
    ggml: u32,
}

/// What an architecture's converter emits for one GGUF tensor, before the type rule picks its type.
pub(crate) struct Emitted {
    name: String,
    parts: Vec<String>,
    op: ValueOp,
    shape: Vec<usize>,
    // the architecture's `_tensor_requires_f32` match on the tensor's role
    role_f32: bool,
}

/// `ModelBase.prepare_tensors`' type rule for a float output: F32 for one-dimensional tensors, norms, the roles that
/// need it and anything not named `.weight`; the output type otherwise.
fn output_type(emitted: &Emitted, outtype: FloatType) -> u32 {
    let name = &emitted.name;
    let tail = &name[name.len().saturating_sub(7)..];
    if emitted.shape.len() <= 1
        || name.ends_with("_norm.weight")
        || emitted.role_f32
        || !matches!(tail, ".weight" | ".lora_a" | ".lora_b")
    {
        GGML_F32
    } else {
        outtype.ggml()
    }
}

/// A checkpoint converted to GGUF, one tensor built at a time as the requantizer reads it.
pub struct HfGgufSource {
    header: Header,
    metadata: Vec<(String, Value)>,
    checkpoint: Checkpoint,
    plans: HashMap<String, TensorPlan>,
    // the tensor last built, as the requantizer reads one at a time in slices
    last: Mutex<Option<(String, Arc<Vec<u8>>)>>,
}

#[derive(Clone, Copy)]
enum Architecture {
    NemotronH,
    Text(text::TextFamily),
}

fn architecture(dir: &Path) -> Result<Option<Architecture>> {
    let config: Json = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let classes = config
        .get("architectures")
        .and_then(Json::as_array)
        .map(|a| a.iter().filter_map(Json::as_str).collect::<Vec<_>>())
        .unwrap_or_default();
    Ok(classes.iter().find_map(|class| match *class {
        "NemotronHForCausalLM" => Some(Architecture::NemotronH),
        "LlamaForCausalLM" | "LLaMAForCausalLM" | "MistralForCausalLM" | "MixtralForCausalLM"
        | "LlamaModel" => Some(Architecture::Text(text::TextFamily::Llama)),
        "SmolLM3ForCausalLM" => Some(Architecture::Text(text::TextFamily::SmolLm3)),
        "Qwen2ForCausalLM" | "Qwen2Model" => Some(Architecture::Text(text::TextFamily::Qwen2)),
        "Qwen2MoeForCausalLM" => Some(Architecture::Text(text::TextFamily::Qwen2Moe)),
        "Qwen3ForCausalLM" | "Qwen3Model" => Some(Architecture::Text(text::TextFamily::Qwen3)),
        "Qwen3MoeForCausalLM" => Some(Architecture::Text(text::TextFamily::Qwen3Moe)),
        "GemmaForCausalLM" => Some(Architecture::Text(text::TextFamily::Gemma)),
        "Gemma2ForCausalLM" => Some(Architecture::Text(text::TextFamily::Gemma2)),
        _ => None,
    }))
}

impl HfGgufSource {
    pub fn open(dir: &Path, options: &ConvertOptions) -> Result<Self> {
        let arch = architecture(dir)?.with_context(|| {
            format!(
                "`{}` is no checkpoint the GGUF converter knows (its config's `architectures`)",
                dir.display()
            )
        })?;
        let checkpoint = Checkpoint::open(dir)?;
        let outtype = options
            .outtype
            .unwrap_or_else(|| checkpoint.guessed_outtype());
        let converted = match arch {
            Architecture::NemotronH => nemotron_h::convert(&checkpoint, outtype, options)?,
            Architecture::Text(family) => text::convert(&checkpoint, family, outtype, options)?,
        };
        let mut plans = HashMap::new();
        let mut tensor_order = Vec::new();
        let mut tensor_infos = HashMap::new();
        for emitted in converted.tensors {
            let ggml = output_type(&emitted, outtype);
            tensor_infos.insert(
                emitted.name.clone(),
                RawTensorInfo {
                    ggml_dtype: ggml,
                    shape: emitted.shape.clone().into(),
                    offset: 0,
                },
            );
            tensor_order.push(emitted.name.clone());
            plans.insert(
                emitted.name.clone(),
                TensorPlan {
                    name: emitted.name,
                    parts: emitted.parts,
                    op: emitted.op,
                    shape: emitted.shape,
                    ggml,
                },
            );
        }
        let metadata = converted.metadata;
        let header = Header {
            magic: VersionedMagic::GgufV3,
            metadata: metadata.iter().cloned().collect(),
            large_arrays: HashMap::new(),
            tensor_infos,
            tensor_data_offset: 0,
            metadata_span: 0..0,
            tensor_order,
        };
        Ok(Self {
            header,
            metadata,
            checkpoint,
            plans,
            last: Mutex::new(None),
        })
    }

    fn bytes(&self, name: &str) -> Result<Arc<Vec<u8>>> {
        let mut last = self.last.lock().expect("converted tensor cache poisoned");
        if let Some((held, bytes)) = last.as_ref()
            && held == name
        {
            return Ok(bytes.clone());
        }
        let plan = self
            .plans
            .get(name)
            .with_context(|| format!("the converted GGUF has no `{name}`"))?;
        let bytes = Arc::new(self.build(plan)?);
        *last = Some((name.to_string(), bytes.clone()));
        Ok(bytes)
    }

    fn build(&self, plan: &TensorPlan) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        if let ValueOp::Generated(values) = &plan.op {
            encode(values, plan.ggml, &mut out);
        } else {
            for part in &plan.parts {
                let source = self.checkpoint.tensor(part)?;
                let mut raw = self.checkpoint.raw(part)?;
                match plan.op {
                    ValueOp::RotaryPermute { heads } => {
                        raw = rotary_permute(&raw, &source.shape, source.dtype.size(), heads)
                            .with_context(|| format!("permuting {part} for {}", plan.name))?;
                    }
                    ValueOp::SplitHalf { second } => {
                        raw = split_axis1_half(&raw, &source.shape, source.dtype.size(), second)
                            .with_context(|| format!("splitting {part} for {}", plan.name))?;
                    }
                    ValueOp::None | ValueOp::NegExp | ValueOp::AddOne | ValueOp::Generated(_) => {}
                }
                if !matches!(plan.op, ValueOp::NegExp | ValueOp::AddOne)
                    && source.dtype.ggml() == plan.ggml
                {
                    out.extend_from_slice(&raw);
                    continue;
                }
                let mut values = decode(&raw, source.dtype);
                match plan.op {
                    ValueOp::NegExp => {
                        for v in &mut values {
                            #[allow(clippy::cast_possible_truncation)]
                            let exp = f64::from(*v).exp() as f32;
                            *v = -exp;
                        }
                    }
                    ValueOp::AddOne => {
                        for v in &mut values {
                            *v += 1.0;
                        }
                    }
                    _ => {}
                }
                encode(&values, plan.ggml, &mut out);
            }
        }
        let elements = plan.shape.iter().product::<usize>();
        let size = match plan.ggml {
            GGML_F32 => 4,
            _ => 2,
        };
        anyhow::ensure!(
            out.len() == elements * size,
            "{}: {} bytes built for {elements} elements",
            plan.name,
            out.len()
        );
        Ok(out)
    }
}

// splits a 3D `[outer, 2*mid, inner]` tensor along axis 1 into its first (`second=false`) or second half
fn split_axis1_half(raw: &[u8], shape: &[usize], elem: usize, second: bool) -> Result<Vec<u8>> {
    anyhow::ensure!(
        shape.len() == 3 && shape[1].is_multiple_of(2),
        "cannot split shape {shape:?} in half along axis 1"
    );
    let (outer, mid, inner) = (shape[0], shape[1], shape[2]);
    let half_bytes = (mid / 2) * inner * elem;
    let slice_bytes = mid * inner * elem;
    let mut out = Vec::with_capacity(outer * half_bytes);
    for o in 0..outer {
        let base = o * slice_bytes + if second { half_bytes } else { 0 };
        out.extend_from_slice(&raw[base..base + half_bytes]);
    }
    Ok(out)
}

// rows of `heads` heads, each `[2, half]` rows reordered to `[half, 2]`
fn rotary_permute(raw: &[u8], shape: &[usize], elem: usize, heads: usize) -> Result<Vec<u8>> {
    let rows = shape.first().copied().unwrap_or(0);
    let row_bytes = shape[1..].iter().product::<usize>() * elem;
    anyhow::ensure!(
        heads > 0 && rows.is_multiple_of(2 * heads),
        "{rows} rows do not split into {heads} heads' rotary halves"
    );
    let half = rows / heads / 2;
    let mut out = vec![0u8; raw.len()];
    for h in 0..heads {
        for j in 0..half {
            for t in 0..2 {
                let src = h * 2 * half + t * half + j;
                let dst = h * 2 * half + j * 2 + t;
                out[dst * row_bytes..(dst + 1) * row_bytes]
                    .copy_from_slice(&raw[src * row_bytes..(src + 1) * row_bytes]);
            }
        }
    }
    Ok(out)
}

fn decode(raw: &[u8], dtype: SourceDType) -> Vec<f32> {
    match dtype {
        SourceDType::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        SourceDType::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_le_bytes(*b).to_f32())
            .collect(),
        SourceDType::Bf16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::bf16::from_le_bytes(*b).to_f32())
            .collect(),
    }
}

// gguf-py's `quantize_bf16`: NaNs made quiet, then rounded to nearest even
fn bf16_bits(v: f32) -> u16 {
    let mut n = u64::from(v.to_bits());
    if n & 0x7fff_ffff > 0x7f80_0000 {
        n = (n & 0xffff_0000) | (64 << 16);
    }
    let rounded = (n + (0x7fff + ((n >> 16) & 1))) >> 16;
    #[allow(clippy::cast_possible_truncation)]
    let bits = rounded as u16;
    bits
}

fn encode(values: &[f32], ggml: u32, out: &mut Vec<u8>) {
    match ggml {
        GGML_F32 => out.extend(values.iter().flat_map(|v| v.to_le_bytes())),
        GGML_F16 => out.extend(
            values
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes()),
        ),
        _ => out.extend(values.iter().flat_map(|v| bf16_bits(*v).to_le_bytes())),
    }
}

/// An architecture's conversion: the metadata, and the tensors in llama.cpp's order.
pub(crate) struct Converted {
    metadata: Vec<(String, Value)>,
    tensors: Vec<Emitted>,
}

impl RequantizeSource for HfGgufSource {
    fn header(&self) -> &Header {
        &self.header
    }

    fn metadata(&self) -> inference_tensor::Result<(Vec<u8>, usize)> {
        let entries = self
            .metadata
            .iter()
            .map(|(name, value)| (name.as_str(), value))
            .collect::<Vec<_>>();
        Ok((gguf_file::metadata_bytes(&entries)?, entries.len()))
    }

    fn read(&self, name: &str, offset: u64, buf: &mut [u8]) -> inference_tensor::Result<()> {
        let bytes = self.bytes(name).map_err(inference_tensor::Error::msg)?;
        let start = usize::try_from(offset).map_err(inference_tensor::Error::wrap)?;
        let held = bytes
            .get(start..start + buf.len())
            .ok_or_else(|| inference_tensor::Error::msg(format!("{name}: a read past its end")))?;
        buf.copy_from_slice(held);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_to_nearest_even_and_quiets_nans() {
        assert_eq!(bf16_bits(1.0), 0x3f80);
        // halfway between 0x3f80 and 0x3f81: to the even one
        assert_eq!(bf16_bits(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16_bits(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(bf16_bits(f32::from_bits(0x7f80_0001)), 0x7fc0);
    }

    #[test]
    fn a_rotary_permute_interleaves_each_heads_halves() {
        // 2 heads of 4 rows, one byte a row: [a0 a1 b0 b1] per head becomes [a0 b0 a1 b1]
        let raw = (0u8..8).collect::<Vec<_>>();
        let out = rotary_permute(&raw, &[8, 1], 1, 2).unwrap();
        assert_eq!(out, vec![0, 2, 1, 3, 4, 6, 5, 7]);
    }

    #[test]
    fn split_axis1_half_splits_3d_tensor_into_gate_and_up_halves() {
        // [outer=2, mid=4, inner=2], 1 byte per element
        let raw = (0u8..16).collect::<Vec<_>>();
        let first = split_axis1_half(&raw, &[2, 4, 2], 1, false).unwrap();
        let second = split_axis1_half(&raw, &[2, 4, 2], 1, true).unwrap();
        assert_eq!(first, vec![0, 1, 2, 3, 8, 9, 10, 11]);
        assert_eq!(second, vec![4, 5, 6, 7, 12, 13, 14, 15]);
    }
}
