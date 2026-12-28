//! Projector GGUFs in llama.cpp's mmproj layout, written from a checkpoint's own tensors: each family gives a spec (the
//! file's keys and, per tensor, the checkpoint tensor it is, reshaped or cut), beside the binding that reads it back.

mod deepseek_v4;
mod gemma;
mod glm4v;
mod granite;
mod idefics3;
mod internvl;
mod lfm2_vl;
mod lfm3_audio;
mod lfm3_vl;
mod llama4;
mod minimax_m3;
mod moonvit;
mod muse_glimmer;
mod ocr;
mod pixtral;
mod qwen;
mod whisper;

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use inference_quant::GgufType;
use inference_tensor::quantized::gguf_file::{self, Value};
use inference_tensor::safetensors::MmapedSafetensors;
use inference_tensor::{DType, Device, Tensor};
use serde_json::Value as Json;

use crate::{
    fish_realtime_bindings,
    hf_convert::{Layout, metadata::sampling_metadata},
};

const PREPROCESSOR_CONFIG: &str = "preprocessor_config.json";
const PROCESSOR_CONFIG: &str = "processor_config.json";
const TEMPLATE: &str = "chat_template.jinja";
const TOKENIZER_CONFIG: &str = "tokenizer_config.json";
/// The checkpoint's chat template, which a published text GGUF may carry without its media parts.
pub const CHAT_TEMPLATE_KEY: &str = "clip.chat_template";
const SAFETENSORS_EXTENSION: &str = "safetensors";
pub const MMPROJ_ARCHITECTURE: &str = "clip";
pub const MMPROJ_TYPE: &str = "mmproj";
const QUANTIZATION_VERSION: u32 = 2;

/// A checkpoint tensor as the file stores it.
#[derive(Clone, Debug)]
pub enum Source {
    Tensor(String),
    /// The same elements under another (row-major) shape.
    Reshape(Box<Source>, Vec<usize>),
    /// The dims reordered (a linear patch embedding laid out as llama.cpp's conv).
    Permute(Box<Source>, Vec<usize>),
    /// `len` rows from `start` of the outermost dim (one of q, k, v from a fused qkv).
    Rows {
        input: Box<Source>,
        start: usize,
        len: usize,
    },
    /// A single row from the outermost dim (rank drops by 1, e.g. Pixtral's `[IMG_BREAK]` embedding).
    Row {
        input: Box<Source>,
        index: usize,
    },
    /// A square grid of `width`-wide rows (a position table) resized bilinearly to `side x side`, without aligned
    /// corners, as `(1, side * side, width)`.
    Grid {
        input: Box<Source>,
        side: usize,
    },
    /// Adds a scalar in f32 (Gemma 3's `+1` RMSNorm convention).
    AddScalar {
        input: Box<Source>,
        scalar: f64,
    },
    /// Permutes half-split rotary rows into llama.cpp's adjacent-pair order across `heads` heads.
    RotaryPermute {
        input: Box<Source>,
        heads: usize,
    },
    /// Permutes the first `rotary_dims` of each head from half-split into adjacent-pair order, leaving the tail intact.
    PartialRotaryPermute {
        input: Box<Source>,
        heads: usize,
        rotary_dims: usize,
    },
    /// Permutes MiniMax-M3 ViT 3D axial RoPE rows from `[Ta Ha Wa | Tb Hb Wb | pad]` to `[Ta Tb | Ha Hb | Wa Wb | pad]`.
    VitAxialRopePermute {
        input: Box<Source>,
        heads: usize,
    },
    /// Selects a single index along `dim`, dropping that axis.
    Select {
        input: Box<Source>,
        dim: usize,
        index: usize,
    },
    /// Sums along `dim`, dropping that axis.
    SumDim {
        input: Box<Source>,
        dim: usize,
    },
    /// BatchNorm folded scale `weight / sqrt(running_var + eps)` in f32.
    BatchNormScale {
        weight: String,
        running_var: String,
        eps: f64,
    },
    /// BatchNorm folded bias `bias - running_mean * (weight / sqrt(running_var + eps))` in f32.
    BatchNormBias {
        weight: String,
        bias: String,
        running_mean: String,
        running_var: String,
        eps: f64,
    },
    /// Synthesizes Whisper/Qwen-Omni `SinusoidsPositionEmbedding` `[length, channels]` in f32.
    SinusoidPositions {
        length: usize,
        channels: usize,
        max_timescale: f64,
    },
    /// MoonViT3d's fused qkv, its queries and keys regrouped for llama.cpp's 2D RoPE.
    MoonVitQkv {
        input: Box<Source>,
        heads: usize,
    },
    /// Elementwise `softplus(x) = ln(1 + exp(x))` in f32 (Gemma 4 audio `per_dim_scale`).
    Softplus(Box<Source>),
    /// Converts a 0D scalar tensor into a 1D `[1]` tensor, leaving higher-rank tensors unchanged.
    UnsqueezeScalar(Box<Source>),
    /// Tensors of one shape as the rows of a new outermost dim.
    Stack(Vec<Source>),
    /// Values that are no checkpoint tensor's, and their shape.
    Values(Vec<f32>, Vec<usize>),
    /// A tensor of another safetensors file, by its path (LFM3's codec).
    Beside(PathBuf, String),
}

impl Source {
    pub fn tensor(name: impl Into<String>) -> Self {
        Self::Tensor(name.into())
    }

    pub fn reshape(self, dims: Vec<usize>) -> Self {
        Self::Reshape(Box::new(self), dims)
    }

    pub fn permute(self, dims: Vec<usize>) -> Self {
        Self::Permute(Box::new(self), dims)
    }

    pub fn grid(self, side: usize) -> Self {
        Self::Grid {
            input: Box::new(self),
            side,
        }
    }

    pub fn rows(self, start: usize, len: usize) -> Self {
        Self::Rows {
            input: Box::new(self),
            start,
            len,
        }
    }

    pub fn row(self, index: usize) -> Self {
        Self::Row {
            input: Box::new(self),
            index,
        }
    }

    pub fn add_scalar(self, scalar: f64) -> Self {
        Self::AddScalar {
            input: Box::new(self),
            scalar,
        }
    }

    pub fn rotary_permute(self, heads: usize) -> Self {
        Self::RotaryPermute {
            input: Box::new(self),
            heads,
        }
    }

    pub fn partial_rotary_permute(self, heads: usize, rotary_dims: usize) -> Self {
        Self::PartialRotaryPermute {
            input: Box::new(self),
            heads,
            rotary_dims,
        }
    }

    pub fn vit_axial_rope_permute(self, heads: usize) -> Self {
        Self::VitAxialRopePermute {
            input: Box::new(self),
            heads,
        }
    }

    pub fn moonvit_qkv(self, heads: usize) -> Self {
        Self::MoonVitQkv {
            input: Box::new(self),
            heads,
        }
    }

    pub fn select(self, dim: usize, index: usize) -> Self {
        Self::Select {
            input: Box::new(self),
            dim,
            index,
        }
    }

    pub fn sum_dim(self, dim: usize) -> Self {
        Self::SumDim {
            input: Box::new(self),
            dim,
        }
    }

    pub fn softplus(self) -> Self {
        Self::Softplus(Box::new(self))
    }

    pub fn unsqueeze_scalar(self) -> Self {
        Self::UnsqueezeScalar(Box::new(self))
    }

    /// The checkpoint's tensors it is made of; the folded batch norms count as their weight's alone.
    fn root_tensors(&self) -> Vec<&str> {
        match self {
            Self::Tensor(name)
            | Self::BatchNormScale { weight: name, .. }
            | Self::BatchNormBias { weight: name, .. } => vec![name],
            Self::SinusoidPositions { .. } | Self::Values(..) | Self::Beside(..) => Vec::new(),
            Self::Stack(inputs) => inputs.iter().flat_map(Self::root_tensors).collect(),
            Self::Reshape(input, _)
            | Self::Permute(input, _)
            | Self::Rows { input, .. }
            | Self::Row { input, .. }
            | Self::Grid { input, .. }
            | Self::AddScalar { input, .. }
            | Self::RotaryPermute { input, .. }
            | Self::PartialRotaryPermute { input, .. }
            | Self::VitAxialRopePermute { input, .. }
            | Self::MoonVitQkv { input, .. }
            | Self::Select { input, .. }
            | Self::SumDim { input, .. }
            | Self::Softplus(input)
            | Self::UnsqueezeScalar(input) => input.root_tensors(),
        }
    }

    fn materialize(&self, weights: &MmapedSafetensors) -> Result<Tensor> {
        Ok(match self {
            Self::Tensor(name) => weights
                .load(name, &Device::Cpu)
                .with_context(|| format!("checkpoint tensor `{name}`"))?,
            Self::Reshape(input, dims) => input.materialize(weights)?.reshape(dims.as_slice())?,
            Self::Permute(input, dims) => input
                .materialize(weights)?
                .permute(dims.as_slice())?
                .contiguous()?,
            Self::Grid { input, side } => {
                let table = input.materialize(weights)?.to_dtype(DType::F32)?;
                let width = *table.dims().last().unwrap_or(&1);
                let cells = table.elem_count() / width;
                let from = (cells as f64).sqrt() as usize;
                if from * from != cells {
                    bail!("a {cells}-cell grid is not square");
                }
                table
                    .reshape((from, from, width))?
                    .permute((2, 0, 1))?
                    .unsqueeze(0)?
                    .upsample_bilinear2d(*side, *side, false)?
                    .squeeze(0)?
                    .permute((1, 2, 0))?
                    .reshape((1, side * side, width))?
            }
            Self::Rows { input, start, len } => {
                input.materialize(weights)?.narrow(0, *start, *len)?
            }
            Self::Row { input, index } => input
                .materialize(weights)?
                .narrow(0, *index, 1)?
                .squeeze(0)?
                .contiguous()?,
            Self::AddScalar { input, scalar } => {
                let tensor = input.materialize(weights)?.to_dtype(DType::F32)?;
                (tensor + *scalar)?
            }
            Self::RotaryPermute { input, heads } => {
                let tensor = input.materialize(weights)?;
                let orig = tensor.dims().to_vec();
                if orig.is_empty() || *heads == 0 || !orig[0].is_multiple_of(*heads * 2) {
                    bail!("cannot rotary-permute shape {orig:?} across {heads} heads");
                }
                let mut reshaped = vec![*heads, 2, orig[0] / *heads / 2];
                reshaped.extend_from_slice(&orig[1..]);
                tensor
                    .reshape(reshaped.as_slice())?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape(orig.as_slice())?
            }
            Self::PartialRotaryPermute {
                input,
                heads,
                rotary_dims,
            } => {
                let tensor = input.materialize(weights)?;
                let orig = tensor.dims().to_vec();
                if orig.is_empty()
                    || *heads == 0
                    || !orig[0].is_multiple_of(*heads)
                    || !rotary_dims.is_multiple_of(2)
                {
                    bail!(
                        "cannot partial-rotary-permute shape {orig:?} across {heads} heads (dims {rotary_dims})"
                    );
                }
                let head_dim = orig[0] / *heads;
                if *rotary_dims > head_dim {
                    bail!("rotary_dims {rotary_dims} exceeds head_dim {head_dim}");
                }
                let mut head_shape = vec![*heads, head_dim];
                head_shape.extend_from_slice(&orig[1..]);
                let by_head = tensor.reshape(head_shape.as_slice())?;
                let rot = by_head.narrow(1, 0, *rotary_dims)?;
                let mut rot_shape = vec![*heads, 2, *rotary_dims / 2];
                rot_shape.extend_from_slice(&orig[1..]);
                let mut permuted_shape = vec![*heads, *rotary_dims];
                permuted_shape.extend_from_slice(&orig[1..]);
                let rot = rot
                    .reshape(rot_shape.as_slice())?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape(permuted_shape.as_slice())?;
                if *rotary_dims == head_dim {
                    rot.reshape(orig.as_slice())?
                } else {
                    let tail = by_head.narrow(1, *rotary_dims, head_dim - *rotary_dims)?;
                    Tensor::cat(&[&rot, &tail], 1)?
                        .contiguous()?
                        .reshape(orig.as_slice())?
                }
            }
            Self::VitAxialRopePermute { input, heads } => {
                let tensor = input.materialize(weights)?;
                let orig = tensor.dims().to_vec();
                if orig.is_empty() || *heads == 0 || !orig[0].is_multiple_of(*heads) {
                    bail!("cannot axial-rope-permute shape {orig:?} across {heads} heads");
                }
                let head_dim = orig[0] / *heads;
                let ah = (head_dim / 3) / 2;
                let rot_dims = 6 * ah;
                if rot_dims == 0 {
                    bail!("head_dim {head_dim} is too small for 3D axial RoPE permutation");
                }
                let mut head_shape = vec![*heads, head_dim];
                head_shape.extend_from_slice(&orig[1..]);
                let by_head = tensor.reshape(head_shape.as_slice())?;
                let mut rot_shape = vec![*heads, 2, 3, ah];
                rot_shape.extend_from_slice(&orig[1..]);
                let mut permuted_shape = vec![*heads, rot_dims];
                permuted_shape.extend_from_slice(&orig[1..]);
                let rot = by_head
                    .narrow(1, 0, rot_dims)?
                    .reshape(rot_shape.as_slice())?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape(permuted_shape.as_slice())?;
                if rot_dims == head_dim {
                    rot.reshape(orig.as_slice())?
                } else {
                    let tail = by_head.narrow(1, rot_dims, head_dim - rot_dims)?;
                    Tensor::cat(&[&rot, &tail], 1)?
                        .contiguous()?
                        .reshape(orig.as_slice())?
                }
            }
            Self::MoonVitQkv { input, heads } => {
                let fused = input.materialize(weights)?;
                let width = fused.dim(0)? / 3;
                // each head's values go by (y, x) pairs of (cos, sin); llama.cpp wants all of y before x
                let pairs = width / heads / 4;
                if pairs * heads * 12 != fused.dim(0)? {
                    bail!("a fused qkv of {:?} across {heads} heads", fused.dims());
                }
                let mut parts = Vec::with_capacity(3);
                for part in 0..2 {
                    let rows = fused.narrow(0, part * width, width)?;
                    parts.push(
                        rows.reshape((*heads, pairs, 2, 2, ()))?
                            .permute((0, 2, 1, 3, 4))?
                            .contiguous()?
                            .reshape(rows.dims())?,
                    );
                }
                parts.push(fused.narrow(0, 2 * width, width)?);
                Tensor::cat(&parts, 0)?
            }
            Self::Select { input, dim, index } => input
                .materialize(weights)?
                .narrow(*dim, *index, 1)?
                .squeeze(*dim)?
                .contiguous()?,
            Self::SumDim { input, dim } => input
                .materialize(weights)?
                .to_dtype(DType::F32)?
                .sum(*dim)?
                .contiguous()?,
            Self::BatchNormScale {
                weight,
                running_var,
                eps,
            } => {
                let w = weights.load(weight, &Device::Cpu)?.to_dtype(DType::F32)?;
                let var = weights
                    .load(running_var, &Device::Cpu)?
                    .to_dtype(DType::F32)?;
                (w / (var + *eps)?.sqrt()?)?
            }
            Self::BatchNormBias {
                weight,
                bias,
                running_mean,
                running_var,
                eps,
            } => {
                let w = weights.load(weight, &Device::Cpu)?.to_dtype(DType::F32)?;
                let b = weights.load(bias, &Device::Cpu)?.to_dtype(DType::F32)?;
                let mean = weights
                    .load(running_mean, &Device::Cpu)?
                    .to_dtype(DType::F32)?;
                let var = weights
                    .load(running_var, &Device::Cpu)?
                    .to_dtype(DType::F32)?;
                let scale = (w / (var + *eps)?.sqrt()?)?;
                (b - (mean * scale)?)?
            }
            Self::SinusoidPositions {
                length,
                channels,
                max_timescale,
            } => {
                if !channels.is_multiple_of(2) || *channels < 4 {
                    bail!("sinusoid positions require an even channel count >= 4, got {channels}");
                }
                let half = *channels / 2;
                let neg_log_inc = (-max_timescale.ln() / (half - 1) as f64) as f32;
                let inv: Vec<f32> = (0..half).map(|i| (neg_log_inc * i as f32).exp()).collect();
                let mut out = vec![0f32; length * channels];
                for t in 0..*length {
                    let tf = t as f32;
                    let row = &mut out[t * channels..(t + 1) * channels];
                    for c in 0..half {
                        let angle = tf * inv[c];
                        row[c] = angle.sin();
                        row[half + c] = angle.cos();
                    }
                }
                Tensor::from_vec(out, (*length, *channels), &Device::Cpu)?
            }
            Self::Softplus(input) => {
                let tensor = input.materialize(weights)?.to_dtype(DType::F32)?;
                let shape = tensor.dims().to_vec();
                let values: Vec<f32> = tensor
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .into_iter()
                    .map(|x| if x > 20.0 { x } else { x.exp().ln_1p() })
                    .collect();
                Tensor::from_vec(values, shape.as_slice(), &Device::Cpu)?
            }
            Self::Stack(inputs) => {
                let inputs = inputs.iter().map(|input| input.materialize(weights));
                Tensor::stack(&inputs.collect::<Result<Vec<_>>>()?, 0)?
            }
            Self::Values(values, dims) => {
                Tensor::from_vec(values.clone(), dims.as_slice(), &Device::Cpu)?
            }
            Self::Beside(path, name) => {
                // SAFETY: the file is only read, and not expected to change while it is mapped
                let weights = unsafe { MmapedSafetensors::new(path)? };
                Self::tensor(name.as_str()).materialize(&weights)?
            }
            Self::UnsqueezeScalar(input) => {
                let tensor = input.materialize(weights)?;
                if tensor.rank() == 0 {
                    tensor.unsqueeze(0)?
                } else {
                    tensor
                }
            }
        })
    }
}

/// How a tensor is stored: matrices at the writer's matrix type, everything else (norms, biases, convolutions,
/// embeddings, position tables) in f32, as llama.cpp's converter keeps them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Matrix,
    Float,
    /// Forced to f16 regardless of the writer's matrix type (llama.cpp's Gemma 3 / 3n input projections).
    Float16,
    /// Stored as f16 when the writer's matrix type is f16, otherwise f32 (llama.cpp's `.patch_embd.weight` /
    /// `.patch_merger.weight`).
    PatchConv,
}

#[derive(Clone, Debug)]
pub struct MmprojTensor {
    pub name: String,
    pub source: Source,
    pub role: Role,
}

impl MmprojTensor {
    pub fn new(name: impl Into<String>, source: Source, role: Role) -> Self {
        Self {
            name: name.into(),
            source,
            role,
        }
    }
}

/// What a family writes: the file's keys past `general.architecture` / `general.type` / `general.file_type`, and its
/// tensors.
#[derive(Default)]
pub struct MmprojSpec {
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<MmprojTensor>,
}

/// The checkpoint a spec is built from: its configs and every tensor of the safetensors files present.
pub struct Checkpoint {
    dir: PathBuf,
    // in Mistral's own format, which names no class
    native: bool,
    pub config: Json,
    pub preprocessor: Option<Json>,
    pub chat_template: Option<String>,
    pub weights: MmapedSafetensors,
    tensor_names: Vec<String>,
    tensor_order: HashMap<String, usize>,
}

impl Checkpoint {
    /// A checkpoint directory; shards its index lists but that are not on disk are left out, so a family whose towers
    /// sit in one shard needs only that one.
    pub fn open(dir: &Path) -> Result<Self> {
        let layout = Layout::of(dir);
        let config = read_json(dir, layout.config)?
            .with_context(|| format!("{} has no {}", dir.display(), layout.config))?;
        let files = shard_files(dir, read_json(dir, layout.index)?)?;
        if files.is_empty() {
            bail!("{} has no safetensors files", dir.display());
        }
        let tensor_names = read_tensor_order(&files)?;
        let tensor_order = tensor_names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), i))
            .collect();
        // SAFETY: the files are only read, and not expected to change while they are mapped
        let weights = unsafe { MmapedSafetensors::multi(&files)? };
        let template = dir.join(TEMPLATE);
        let chat_template = if template.is_file() {
            Some(std::fs::read_to_string(&template)?)
        } else {
            read_json(dir, TOKENIZER_CONFIG)?
                .and_then(|tokenizer| tokenizer["chat_template"].as_str().map(str::to_string))
        };
        let preprocessor = load_preprocessor(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            native: layout.is_native(),
            config,
            preprocessor,
            chat_template,
            weights,
            tensor_names,
            tensor_order,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn tensor_names(&self) -> &[String] {
        &self.tensor_names
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self
            .weights
            .get(name)
            .with_context(|| format!("checkpoint tensor `{name}`"))?
            .shape()
            .to_vec())
    }

    pub fn contains(&self, name: &str) -> bool {
        self.weights.get(name).is_ok()
    }

    /// Whether two tensors hold the same bytes.
    pub fn same(&self, a: &str, b: &str) -> Result<bool> {
        let (a, b) = (self.weights.get(a)?, self.weights.get(b)?);
        Ok(a.dtype() == b.dtype() && a.shape() == b.shape() && a.data() == b.data())
    }

    pub fn architecture(&self) -> Option<&str> {
        if self.native {
            let vision = self.config.get("vision_encoder")?;
            return vision.is_object().then_some(pixtral::NATIVE);
        }
        self.config["architectures"][0].as_str()
    }
}

pub(crate) fn read_json(dir: &Path, name: &str) -> Result<Option<Json>> {
    let path = dir.join(name);
    if !path.is_file() {
        return Ok(None);
    }
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    // Python's `json` writes non-finite floats bare (Nano VL's `time_step_limit`)
    let text = inference_nn::loaders::encode_non_finite_floats(&text);
    Ok(Some(
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?,
    ))
}

fn load_preprocessor(dir: &Path) -> Result<Option<Json>> {
    let mut merged = serde_json::Map::new();
    let mut found = false;
    if let Some(Json::Object(cfg)) = read_json(dir, PREPROCESSOR_CONFIG)? {
        found = true;
        for (k, v) in &cfg {
            merged.insert(k.clone(), v.clone());
        }
        if let Some(Json::Object(sub)) = cfg.get("media_proc_cfg") {
            for (k, v) in sub {
                merged.insert(k.clone(), v.clone());
            }
        }
    }
    if let Some(Json::Object(cfg)) = read_json(dir, PROCESSOR_CONFIG)? {
        found = true;
        for (k, v) in &cfg {
            merged.insert(k.clone(), v.clone());
        }
        if let Some(Json::Object(sub)) = cfg.get("image_processor") {
            for (k, v) in sub {
                merged.insert(k.clone(), v.clone());
            }
        }
    }
    Ok(found.then_some(Json::Object(merged)))
}

fn read_tensor_order(files: &[PathBuf]) -> Result<Vec<String>> {
    let mut order = Vec::new();
    for path in files {
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut len = [0u8; 8];
        file.read_exact(&mut len)?;
        let len = usize::try_from(u64::from_le_bytes(len))?;
        let mut header = vec![0u8; len];
        file.read_exact(&mut header)?;
        let map: serde_json::Map<String, Json> = serde_json::from_slice(&header)
            .with_context(|| format!("reading safetensors header of {}", path.display()))?;
        let mut names = map
            .into_iter()
            .map(|(k, _)| k)
            .filter(|k| k != "__metadata__")
            .collect::<Vec<_>>();
        names.sort();
        order.extend(names);
    }
    Ok(order)
}

fn shard_files(dir: &Path, index: Option<Json>) -> Result<Vec<PathBuf>> {
    let names = match index {
        Some(index) => index["weight_map"]
            .as_object()
            .context("the safetensors index has no `weight_map`")?
            .values()
            .filter_map(|file| file.as_str().map(str::to_string))
            .collect::<BTreeSet<_>>(),
        None => std::fs::read_dir(dir)?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| {
                path.extension()
                    .is_some_and(|ext| ext == SAFETENSORS_EXTENSION)
            })
            .filter_map(|path| {
                path.file_name()
                    .map(|name| name.to_string_lossy().into_owned())
            })
            .collect(),
    };
    Ok(names
        .into_iter()
        .map(|name| dir.join(name))
        .filter(|path| path.is_file())
        .collect())
}

// Shared metadata and SigLIP helpers for family specs.

pub(crate) fn req_usize(obj: &Json, keys: &[&str], family: &str) -> Result<usize> {
    for &key in keys {
        if let Some(v) = obj.get(key).and_then(Json::as_u64) {
            return Ok(v as usize);
        }
    }
    bail!("{family}: missing integer key in {keys:?}")
}

pub(crate) fn opt_usize(obj: &Json, keys: &[&str]) -> Option<usize> {
    keys.iter()
        .find_map(|&key| obj.get(key).and_then(Json::as_u64).map(|v| v as usize))
}

pub(crate) fn opt_f64(obj: &Json, keys: &[&str]) -> Option<f64> {
    keys.iter()
        .find_map(|&key| obj.get(key).and_then(Json::as_f64))
}

pub(crate) fn text_hidden_size(config: &Json, family: &str) -> Result<usize> {
    let text = config.get("text_config").filter(|v| v.is_object());
    if let Some(v) = text.and_then(|t| opt_usize(t, &["hidden_size", "n_embd"])) {
        return Ok(v);
    }
    req_usize(config, &["hidden_size", "n_embd"], family)
}

pub(crate) fn preproc_f32_array(
    checkpoint: &Checkpoint,
    key: &str,
    family: &str,
) -> Result<Vec<f32>> {
    let pre = checkpoint.preprocessor.as_ref().with_context(|| {
        format!("{family}: missing preprocessor_config.json / processor_config.json")
    })?;
    let arr = pre
        .get(key)
        .and_then(Json::as_array)
        .with_context(|| format!("{family}: preprocessor config missing float list `{key}`"))?;
    arr.iter()
        .map(|v| {
            v.as_f64()
                .map(|f| f as f32)
                .with_context(|| format!("{family}: `{key}` contains non-numeric entry"))
        })
        .collect()
}

pub(crate) fn f32_array(values: &[f32]) -> Value {
    Value::Array(values.iter().copied().map(Value::F32).collect())
}

pub(crate) fn i32_array(values: &[i32]) -> Value {
    Value::Array(values.iter().copied().map(Value::I32).collect())
}

pub(crate) fn bool_array(values: &[bool]) -> Value {
    Value::Array(values.iter().copied().map(Value::Bool).collect())
}

/// The keys `push_vision_header` writes.
pub(crate) const VISION_HEADER_KEYS: usize = 10;

pub(crate) struct VisionHeader {
    pub projection_dim: usize,
    pub image_size: usize,
    pub patch_size: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub block_count: usize,
    pub head_count: usize,
    pub image_mean: Vec<f32>,
    pub image_std: Vec<f32>,
}

pub(crate) fn push_vision_header(metadata: &mut Vec<(String, Value)>, h: &VisionHeader) {
    metadata.extend([
        ("clip.has_vision_encoder".into(), Value::Bool(true)),
        (
            "clip.vision.projection_dim".into(),
            Value::U32(h.projection_dim as u32),
        ),
        (
            "clip.vision.image_size".into(),
            Value::U32(h.image_size as u32),
        ),
        (
            "clip.vision.patch_size".into(),
            Value::U32(h.patch_size as u32),
        ),
        (
            "clip.vision.embedding_length".into(),
            Value::U32(h.embedding_length as u32),
        ),
        (
            "clip.vision.feed_forward_length".into(),
            Value::U32(h.feed_forward_length as u32),
        ),
        (
            "clip.vision.block_count".into(),
            Value::U32(h.block_count as u32),
        ),
        (
            "clip.vision.attention.head_count".into(),
            Value::U32(h.head_count as u32),
        ),
        ("clip.vision.image_mean".into(), f32_array(&h.image_mean)),
        ("clip.vision.image_std".into(), f32_array(&h.image_std)),
    ]);
}

pub(crate) struct AudioHeader {
    pub projection_dim: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub block_count: usize,
    pub head_count: usize,
}

pub(crate) fn push_audio_header(metadata: &mut Vec<(String, Value)>, h: &AudioHeader) {
    metadata.extend([
        ("clip.has_audio_encoder".into(), Value::Bool(true)),
        (
            "clip.audio.projection_dim".into(),
            Value::U32(h.projection_dim as u32),
        ),
        (
            "clip.audio.embedding_length".into(),
            Value::U32(h.embedding_length as u32),
        ),
        (
            "clip.audio.feed_forward_length".into(),
            Value::U32(h.feed_forward_length as u32),
        ),
        (
            "clip.audio.block_count".into(),
            Value::U32(h.block_count as u32),
        ),
        (
            "clip.audio.attention.head_count".into(),
            Value::U32(h.head_count as u32),
        ),
    ]);
}

pub(crate) fn push_linear(
    checkpoint: &Checkpoint,
    tensors: &mut Vec<MmprojTensor>,
    gguf_base: &str,
    src_base: &str,
    weight_role: Role,
) {
    tensors.push(MmprojTensor::new(
        format!("{gguf_base}.weight"),
        Source::tensor(format!("{src_base}.weight")),
        weight_role,
    ));
    let bias = format!("{src_base}.bias");
    if checkpoint.contains(&bias) {
        tensors.push(MmprojTensor::new(
            format!("{gguf_base}.bias"),
            Source::tensor(bias),
            Role::Float,
        ));
    }
}

/// Each `(gguf, checkpoint, role)` linear or norm under the two prefixes.
pub(crate) fn push_linears(
    checkpoint: &Checkpoint,
    tensors: &mut Vec<MmprojTensor>,
    (gguf_prefix, src_prefix): (&str, &str),
    names: &[(&str, &str, Role)],
) {
    for (gguf, src, role) in names {
        push_linear(
            checkpoint,
            tensors,
            &format!("{gguf_prefix}.{gguf}"),
            &format!("{src_prefix}.{src}"),
            *role,
        );
    }
}

/// The tensors of the towers, by their prefixes, that the spec leaves out.
pub(crate) fn unwritten<'a>(
    checkpoint: &'a Checkpoint,
    spec: &MmprojSpec,
    towers: &[&str],
) -> Vec<&'a str> {
    let written = spec
        .tensors
        .iter()
        .flat_map(|tensor| tensor.source.root_tensors())
        .collect::<BTreeSet<_>>();
    let names = checkpoint.tensor_names().iter().map(String::as_str);
    names
        .filter(|name| towers.iter().any(|tower| name.starts_with(tower)))
        .filter(|name| !written.contains(name))
        .collect()
}

/// Fails for a tensor of the towers, by their prefixes, that the spec leaves out.
pub(crate) fn require_all_written(
    checkpoint: &Checkpoint,
    spec: &MmprojSpec,
    towers: &[&str],
) -> Result<()> {
    match unwritten(checkpoint, spec, towers).first() {
        Some(name) => bail!("no projector tensor for the checkpoint's `{name}`"),
        None => Ok(()),
    }
}

pub(crate) fn push_siglip_encoder(
    checkpoint: &Checkpoint,
    tensors: &mut Vec<MmprojTensor>,
    root: &str,
    layers: usize,
) {
    let pos = format!("{root}.embeddings.position_embedding.weight");
    if checkpoint.contains(&pos) {
        tensors.push(MmprojTensor::new(
            "v.position_embd.weight",
            Source::tensor(pos),
            Role::Float,
        ));
    }
    let post = format!("{root}.post_layernorm");
    if checkpoint.contains(&format!("{post}.weight")) {
        push_linear(checkpoint, tensors, "v.post_ln", &post, Role::Float);
    }
    for layer in 0..layers {
        let src = format!("{root}.encoder.layers.{layer}");
        let dst = format!("v.blk.{layer}");
        push_linear(
            checkpoint,
            tensors,
            &format!("{dst}.ln1"),
            &format!("{src}.layer_norm1"),
            Role::Float,
        );
        push_linear(
            checkpoint,
            tensors,
            &format!("{dst}.ln2"),
            &format!("{src}.layer_norm2"),
            Role::Float,
        );
        for (gguf, hf) in [
            ("attn_q", "self_attn.q_proj"),
            ("attn_k", "self_attn.k_proj"),
            ("attn_v", "self_attn.v_proj"),
            ("attn_out", "self_attn.out_proj"),
            ("ffn_up", "mlp.fc1"),
            ("ffn_down", "mlp.fc2"),
        ] {
            push_linear(
                checkpoint,
                tensors,
                &format!("{dst}.{gguf}"),
                &format!("{src}.{hf}"),
                Role::Matrix,
            );
        }
    }
}

// families by the checkpoint's `architectures[0]`
type SpecBuilder = fn(&Checkpoint) -> Result<MmprojSpec>;
const FAMILIES: [(&str, SpecBuilder); 66] = [
    (
        "AudioFlamingo3ForConditionalGeneration",
        whisper::audio_flamingo3_mmproj_spec,
    ),
    (
        "BailingMoeV3VLForConditionalGeneration",
        qwen::ling3_vl_mmproj_spec,
    ),
    (
        "DeepseekV4ForCausalLM",
        deepseek_v4::deepseek_v4_mmproj_spec,
    ),
    ("DeepseekOCRForCausalLM", ocr::deepseek_ocr_mmproj_spec),
    ("DeepseekOCR2ForCausalLM", ocr::deepseek_ocr2_mmproj_spec),
    (
        "Exaone4_5_ForConditionalGeneration",
        qwen::exaone45_mmproj_spec,
    ),
    (
        fish_realtime_bindings::CLASS,
        qwen::fish_realtime_mmproj_spec,
    ),
    ("Gemma3ForConditionalGeneration", gemma::gemma3_mmproj_spec),
    (
        "Gemma3nForConditionalGeneration",
        gemma::gemma3n_mmproj_spec,
    ),
    ("Gemma4ForConditionalGeneration", gemma::gemma4_mmproj_spec),
    (
        "Gemma4UnifiedForConditionalGeneration",
        gemma::gemma4_unified_mmproj_spec,
    ),
    ("Glm4vForConditionalGeneration", glm4v::glm4v_mmproj_spec),
    ("Glm4vMoeForConditionalGeneration", glm4v::glm4v_mmproj_spec),
    (
        "Glm5NextForConditionalGeneration",
        glm4v::glm5_next_mmproj_spec,
    ),
    (
        "Glm5vForConditionalGeneration",
        moonvit::kimi_k25_mmproj_spec,
    ),
    ("GlmOcrForConditionalGeneration", glm4v::glm4v_mmproj_spec),
    ("HiggsAudio3Model", whisper::higgs_audio_mmproj_spec),
    (
        "InternVLForConditionalGeneration",
        internvl::internvl_mmproj_spec,
    ),
    (
        "KimiK25ForConditionalGeneration",
        moonvit::kimi_k25_mmproj_spec,
    ),
    (
        "KimiK3ForConditionalGeneration",
        moonvit::kimi_k3_mmproj_spec,
    ),
    (
        "KimiK31ForConditionalGeneration",
        moonvit::kimi_k31_mmproj_spec,
    ),
    (
        "KimiVLForConditionalGeneration",
        moonvit::kimi_vl_mmproj_spec,
    ),
    (
        "GlmAsrForConditionalGeneration",
        whisper::glm_asr_mmproj_spec,
    ),
    ("GlmasrModel", whisper::glm_asr_mmproj_spec),
    (
        "Granite4VisionForConditionalGeneration",
        granite::granite4_vision_mmproj_spec,
    ),
    (
        "GraniteSpeechForConditionalGeneration",
        granite::granite_speech_mmproj_spec,
    ),
    (
        "GraniteSpeechPlusForConditionalGeneration",
        granite::granite_speech_plus_mmproj_spec,
    ),
    (
        "Idefics3ForConditionalGeneration",
        idefics3::idefics3_mmproj_spec,
    ),
    (
        "Inkling2LoopForConditionalGeneration",
        super::inkling2_vision_bindings::inkling2_mmproj_spec,
    ),
    (
        "Lfm2VlForConditionalGeneration",
        lfm2_vl::lfm2_vl_mmproj_spec,
    ),
    (
        "Lfm3AudioForConditionalGeneration",
        lfm3_audio::lfm3_audio_mmproj_spec,
    ),
    (
        "Lfm3OmniForConditionalGeneration",
        lfm3_audio::lfm3_omni_mmproj_spec,
    ),
    (
        "Lfm3VlForConditionalGeneration",
        lfm3_vl::lfm3_vl_mmproj_spec,
    ),
    ("Llama4ForConditionalGeneration", llama4::llama4_mmproj_spec),
    (
        "LlavaForConditionalGeneration",
        pixtral::pixtral_mmproj_spec,
    ),
    (
        "MERaLiON2ForConditionalGeneration",
        whisper::meralion2_mmproj_spec,
    ),
    (
        "MiniMaxM3SparseForConditionalGeneration",
        minimax_m3::minimax_m3_mmproj_spec,
    ),
    (
        "MiniMaxM3VLForConditionalGeneration",
        minimax_m3::minimax_m3_mmproj_spec,
    ),
    (
        "Mistral3ForConditionalGeneration",
        pixtral::pixtral_mmproj_spec,
    ),
    (
        "MuseGlimmerForConditionalGeneration",
        muse_glimmer::muse_glimmer_mmproj_spec,
    ),
    (
        "NemotronH_Nano_Omni_Reasoning_V3",
        super::nemotron_omni_bindings::nano_omni_mmproj_spec,
    ),
    (
        "NemotronH_Omni_Reasoning_V3",
        super::nemotron_omni_bindings::omni_v3_mmproj_spec,
    ),
    (
        "NemotronH_Nano_VL_V2",
        super::nemotron_omni_bindings::nano_vl_mmproj_spec,
    ),
    ("OpenJevModel", qwen::qwen3_vl_mmproj_spec),
    (pixtral::NATIVE, pixtral::native_pixtral_mmproj_spec),
    (
        "PaddleOCRVLForConditionalGeneration",
        ocr::paddleocr_vl_mmproj_spec,
    ),
    ("PaddleOCRVisionModel", ocr::paddleocr_vl_mmproj_spec),
    (
        "Qwen2AudioForConditionalGeneration",
        whisper::qwen2_audio_mmproj_spec,
    ),
    (
        "Qwen2VLForConditionalGeneration",
        qwen::qwen2_vl_mmproj_spec,
    ),
    ("Qwen2VLModel", qwen::qwen2_vl_mmproj_spec),
    ("Qwen2_5OmniModel", qwen::qwen2_5_omni_mmproj_spec),
    (
        "Qwen2_5_VLForConditionalGeneration",
        qwen::qwen2_vl_mmproj_spec,
    ),
    (
        "Qwen3ASRForConditionalGeneration",
        qwen::qwen3_asr_mmproj_spec,
    ),
    (
        "Qwen3OmniMoeForConditionalGeneration",
        qwen::qwen3_omni_mmproj_spec,
    ),
    (
        "Qwen3VLForConditionalGeneration",
        qwen::qwen3_vl_mmproj_spec,
    ),
    (
        "Qwen3VLMoeForConditionalGeneration",
        qwen::qwen3_vl_mmproj_spec,
    ),
    (
        "Qwen3_5ForConditionalGeneration",
        qwen::qwen3_vl_mmproj_spec,
    ),
    (
        "Qwen3_5ForSequenceClassification",
        qwen::qwen3_vl_mmproj_spec,
    ),
    (
        "Qwen3_5MoeForConditionalGeneration",
        qwen::qwen3_vl_mmproj_spec,
    ),
    (
        "Qwen4ExpForConditionalGeneration",
        qwen::qwen3_vl_mmproj_spec,
    ),
    ("Qwen4ForConditionalGeneration", qwen::qwen3_vl_mmproj_spec),
    (
        "Qwen4MoeForConditionalGeneration",
        qwen::qwen3_vl_mmproj_spec,
    ),
    (
        "SmolVLMForConditionalGeneration",
        idefics3::idefics3_mmproj_spec,
    ),
    ("UltravoxModel", whisper::ultravox_mmproj_spec),
    ("UnlimitedOCRForCausalLM", ocr::unlimited_ocr_mmproj_spec),
    (
        "VoxtralForConditionalGeneration",
        whisper::voxtral_mmproj_spec,
    ),
];

/// The architectures `write_mmproj` writes a projector for.
pub fn mmproj_architectures() -> impl Iterator<Item = &'static str> {
    FAMILIES.iter().map(|(name, _)| *name)
}

pub struct MmprojSummary {
    pub architecture: String,
    pub tensors: usize,
    pub bytes: usize,
}

/// The projector of the checkpoint in `dir`, its matrices as `matrix_type` (`bf16`, `f16`, `q8_0`, ...; the
/// checkpoint's own float type when `None`).
pub fn write_mmproj(dir: &Path, out: &Path, matrix_type: Option<&str>) -> Result<MmprojSummary> {
    let checkpoint = Checkpoint::open(dir)?;
    let architecture = checkpoint
        .architecture()
        .context(
            "the checkpoint's config names no `architectures`, or params.json no `vision_encoder`",
        )?
        .to_string();
    let Some((_, build)) = FAMILIES.iter().find(|(name, _)| *name == architecture) else {
        bail!(
            "no projector writer for `{architecture}`; written: {:?}",
            mmproj_architectures().collect::<Vec<_>>()
        );
    };
    let mut spec = build(&checkpoint)?;
    // Preserve llama.cpp tensor order: generated extra tensors first, then checkpoint safetensors reading order.
    spec.tensors.sort_by_key(|tensor| {
        let roots = tensor.source.root_tensors();
        // one made of several comes with the last of them
        roots
            .into_iter()
            .map(|root| {
                let place = checkpoint.tensor_order.get(root).copied();
                place.unwrap_or(usize::MAX)
            })
            .max()
    });
    let matrix_type = matrix_type
        .map(inference_quant::requantize::writable_type)
        .transpose()?;
    let (tensors, bytes) = write_spec(&spec, &checkpoint, out, matrix_type)?;
    Ok(MmprojSummary {
        architecture,
        tensors,
        bytes,
    })
}

struct Encoded {
    dims: Vec<usize>,
    ggml_dtype: u32,
    data: Vec<u8>,
}

fn float_bytes(tensor: &Tensor, dtype: DType) -> Result<(u32, Vec<u8>)> {
    let flat = tensor.flatten_all()?;
    Ok(match dtype {
        DType::BF16 => (
            GgufType::BF16.id(),
            flat.to_dtype(DType::BF16)?
                .to_vec1::<half::bf16>()?
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect(),
        ),
        DType::F16 => (
            GgufType::F16.id(),
            flat.to_dtype(DType::F16)?
                .to_vec1::<half::f16>()?
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect(),
        ),
        _ => (
            GgufType::F32.id(),
            flat.to_dtype(DType::F32)?
                .to_vec1::<f32>()?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
    })
}

fn encode(tensor: &Tensor, role: Role, matrix_type: Option<GgufType>) -> Result<(u32, Vec<u8>)> {
    match role {
        Role::Float => return float_bytes(tensor, DType::F32),
        Role::Float16 => return float_bytes(tensor, DType::F16),
        Role::PatchConv => {
            let dtype = if matrix_type == Some(GgufType::F16) {
                DType::F16
            } else {
                DType::F32
            };
            return float_bytes(tensor, dtype);
        }
        Role::Matrix => {
            if tensor.rank() < 2 {
                return float_bytes(tensor, DType::F32);
            }
        }
    }
    let Some(ty) = matrix_type else {
        return float_bytes(tensor, tensor.dtype());
    };
    match ty.candle() {
        Some(inference_tensor::quantized::GgmlDType::F32) => {
            return float_bytes(tensor, DType::F32);
        }
        Some(inference_tensor::quantized::GgmlDType::F16) => {
            return float_bytes(tensor, DType::F16);
        }
        Some(inference_tensor::quantized::GgmlDType::BF16) => {
            return float_bytes(tensor, DType::BF16);
        }
        _ => {}
    }
    let cols = *tensor.dims().last().unwrap_or(&1);
    // a row that is not whole blocks of the type stays at the checkpoint's float type
    if !cols.is_multiple_of(ty.block_size()) {
        return float_bytes(tensor, tensor.dtype());
    }
    let values = tensor
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    let rows = values.len() / cols;
    Ok((
        ty.id(),
        inference_quant::requantize::quantize_matrix(
            ty,
            cols,
            &values,
            None,
            rows,
            inference_quant::requantize::Quantizer::LlamaCpp,
        )?,
    ))
}

fn file_type_id(matrix_type: Option<GgufType>, encoded: &[(Role, &Encoded)]) -> u32 {
    if let Some(ty) = matrix_type {
        return match ty {
            GgufType::F32 => 0,
            GgufType::F16 => 1,
            GgufType::Q4_0 => 2,
            GgufType::Q4_1 => 3,
            GgufType::Q8_0 => 7,
            GgufType::Q5_0 => 8,
            GgufType::Q5_1 => 9,
            GgufType::Q2K => 10,
            GgufType::Q3K => 12,
            GgufType::Q4K => 15,
            GgufType::Q5K => 17,
            GgufType::Q6K => 18,
            GgufType::BF16 => 32,
            _ => 0,
        };
    }
    let first_matrix = encoded
        .iter()
        .find(|(role, _)| *role == Role::Matrix)
        .map(|(_, enc)| enc.ggml_dtype);
    match first_matrix {
        Some(id) if id == GgufType::F16.id() => 1,
        Some(id) if id == GgufType::BF16.id() => 32,
        _ => 0,
    }
}

fn write_spec(
    spec: &MmprojSpec,
    checkpoint: &Checkpoint,
    out: &Path,
    matrix_type: Option<GgufType>,
) -> Result<(usize, usize)> {
    let encoded = spec
        .tensors
        .iter()
        .map(|tensor| {
            let value = tensor.source.materialize(&checkpoint.weights)?;
            let (ggml_dtype, data) = encode(&value, tensor.role, matrix_type)
                .with_context(|| format!("encoding `{}`", tensor.name))?;
            Ok(Encoded {
                dims: value.dims().to_vec(),
                ggml_dtype,
                data,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let pairs = spec
        .tensors
        .iter()
        .zip(&encoded)
        .map(|(t, e)| (t.role, e))
        .collect::<Vec<_>>();
    let mut metadata = vec![
        (
            "general.architecture".to_string(),
            Value::String(MMPROJ_ARCHITECTURE.to_string()),
        ),
        (
            "general.type".to_string(),
            Value::String(MMPROJ_TYPE.to_string()),
        ),
    ];
    metadata.extend(sampling_metadata(checkpoint.dir()));
    metadata.push((
        "general.file_type".to_string(),
        Value::U32(file_type_id(matrix_type, &pairs)),
    ));
    metadata.extend(spec.metadata.iter().cloned());
    metadata.push((
        "general.quantization_version".to_string(),
        Value::U32(QUANTIZATION_VERSION),
    ));
    if let Some(template) = &checkpoint.chat_template {
        metadata.push((
            CHAT_TEMPLATE_KEY.to_string(),
            Value::String(template.clone()),
        ));
    }
    let metadata = metadata
        .iter()
        .map(|(key, value)| (key.as_str(), value))
        .collect::<Vec<_>>();
    let entries = spec
        .tensors
        .iter()
        .zip(&encoded)
        .map(|(tensor, encoded)| gguf_file::TensorEntry {
            name: &tensor.name,
            dims: &encoded.dims,
            ggml_dtype: encoded.ggml_dtype,
            size_in_bytes: encoded.data.len(),
        })
        .collect::<Vec<_>>();
    let mut writer =
        BufWriter::new(File::create(out).with_context(|| format!("creating {}", out.display()))?);
    gguf_file::write_header(
        &mut writer,
        metadata.len(),
        &gguf_file::metadata_bytes(&metadata)?,
        &entries,
    )?;
    let mut bytes = 0;
    for tensor in &encoded {
        gguf_file::write_tensor_data(&mut writer, &tensor.data)?;
        bytes += tensor.data.len();
    }
    std::io::Write::flush(&mut writer)?;
    Ok((encoded.len(), bytes))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding, GgufWeightSource};
    use serde_json::json;

    use super::*;

    fn ramp(shape: &[usize], offset: f32) -> Tensor {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|i| offset + (i as f32) * 0.01).collect();
        Tensor::from_vec(data, shape, &Device::Cpu).unwrap()
    }

    fn write_checkpoint(
        dir: &Path,
        config: Json,
        preproc: Option<(&str, Json)>,
        tensors: HashMap<String, Tensor>,
    ) {
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        if let Some((name, body)) = preproc {
            std::fs::write(dir.join(name), body.to_string()).unwrap();
        }
        inference_tensor::safetensors::save(&tensors, dir.join("model.safetensors")).unwrap();
    }

    struct SiglipDims {
        layers: usize,
        h: usize,
        ffn: usize,
        patch: usize,
        image: usize,
        patch_2d: bool,
    }

    fn insert_siglip(tensors: &mut HashMap<String, Tensor>, root: &str, d: SiglipDims) {
        let SiglipDims {
            layers,
            h,
            ffn,
            patch,
            image,
            patch_2d,
        } = d;
        let pos = (image / patch) * (image / patch);
        if patch_2d {
            tensors.insert(
                format!("{root}.embeddings.patch_embedding.weight"),
                ramp(&[h, patch * patch * 3], 0.1),
            );
        } else {
            tensors.insert(
                format!("{root}.embeddings.patch_embedding.weight"),
                ramp(&[h, 3, patch, patch], 0.1),
            );
        }
        tensors.insert(
            format!("{root}.embeddings.patch_embedding.bias"),
            ramp(&[h], 0.2),
        );
        tensors.insert(
            format!("{root}.embeddings.position_embedding.weight"),
            ramp(&[pos, h], 0.3),
        );
        tensors.insert(format!("{root}.post_layernorm.weight"), ramp(&[h], 0.4));
        tensors.insert(format!("{root}.post_layernorm.bias"), ramp(&[h], 0.5));
        for i in 0..layers {
            let p = format!("{root}.encoder.layers.{i}");
            tensors.insert(format!("{p}.layer_norm1.weight"), ramp(&[h], 0.1));
            tensors.insert(format!("{p}.layer_norm1.bias"), ramp(&[h], 0.2));
            tensors.insert(format!("{p}.layer_norm2.weight"), ramp(&[h], 0.3));
            tensors.insert(format!("{p}.layer_norm2.bias"), ramp(&[h], 0.4));
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                tensors.insert(format!("{p}.self_attn.{proj}.weight"), ramp(&[h, h], 0.1));
                tensors.insert(format!("{p}.self_attn.{proj}.bias"), ramp(&[h], 0.2));
            }
            tensors.insert(format!("{p}.mlp.fc1.weight"), ramp(&[ffn, h], 0.1));
            tensors.insert(format!("{p}.mlp.fc1.bias"), ramp(&[ffn], 0.2));
            tensors.insert(format!("{p}.mlp.fc2.weight"), ramp(&[h, ffn], 0.3));
            tensors.insert(format!("{p}.mlp.fc2.bias"), ramp(&[h], 0.4));
        }
    }

    fn meta_str<'a>(archive: &'a GgufArchive, key: &str) -> Option<&'a str> {
        match archive.metadata_value(key) {
            Some(Value::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    fn meta_u32(archive: &GgufArchive, key: &str) -> Option<u32> {
        match archive.metadata_value(key) {
            Some(Value::U32(v)) => Some(*v),
            _ => None,
        }
    }

    fn meta_bool(archive: &GgufArchive, key: &str) -> Option<bool> {
        match archive.metadata_value(key) {
            Some(Value::Bool(v)) => Some(*v),
            _ => None,
        }
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a.to_dtype(DType::F32).unwrap() - b.to_dtype(DType::F32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    #[test]
    fn gemma3_mmproj_round_trips() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let (h, ffn, layers, patch, image, text_h) = (8, 16, 1, 4, 16, 12);
        let mut tensors = HashMap::new();
        insert_siglip(
            &mut tensors,
            "vision_tower.vision_model",
            SiglipDims {
                layers,
                h,
                ffn,
                patch,
                image,
                patch_2d: false,
            },
        );
        tensors.insert(
            "vision_tower.vision_model.head.probe".into(),
            ramp(&[1, 1, h], 0.0),
        );
        let soft_norm = ramp(&[h], 0.5);
        tensors.insert(
            "multi_modal_projector.mm_input_projection_weight".into(),
            ramp(&[h, text_h], 0.1),
        );
        tensors.insert(
            "multi_modal_projector.mm_soft_emb_norm.weight".into(),
            soft_norm.clone(),
        );
        write_checkpoint(
            tmp.path(),
            json!({
                "architectures": ["Gemma3ForConditionalGeneration"],
                "text_config": { "hidden_size": text_h },
                "vision_config": {
                    "hidden_size": h,
                    "intermediate_size": ffn,
                    "num_hidden_layers": layers,
                    "num_attention_heads": 2,
                    "image_size": image,
                    "patch_size": patch,
                    "layer_norm_eps": 1e-6
                }
            }),
            Some((
                "preprocessor_config.json",
                json!({
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "image_seq_length": 4
                }),
            )),
            tensors,
        );
        let out = tmp.path().join("mmproj.gguf");
        let summary = write_mmproj(tmp.path(), &out, Some("f32"))?;
        assert_eq!(summary.architecture, "Gemma3ForConditionalGeneration");

        let archive = Arc::new(GgufArchive::open([&out])?);
        assert_eq!(meta_str(&archive, "clip.projector_type"), Some("gemma3"));
        assert_eq!(
            meta_u32(&archive, "clip.vision.projector.scale_factor"),
            Some(2)
        );
        assert_eq!(
            archive.tensors()["mm.input_projection.weight"]
                .dtype()
                .raw(),
            GgufType::F16.id()
        );
        assert!(!archive.tensors().contains_key("v.head.probe"));

        let mut bindings = GgufBindingMap::new();
        bindings.insert(
            "soft_norm",
            GgufTensorBinding::tensor("mm.soft_emb_norm.weight"),
        );
        let src = Arc::new(GgufWeightSource::new(archive, &bindings, DType::F32)?);
        let loaded = src
            .sharded_var_builder(Device::Cpu)
            .get_unchecked("soft_norm")?;
        assert_eq!(max_abs_diff(&loaded, &(soft_norm + 1.0)?), 0.0);
        Ok(())
    }

    #[test]
    fn gemma3n_mmproj_round_trips() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let (text_h, vis_h, aud_h, aud_ffn) = (12, 8, 8, 16);
        let mut tensors = HashMap::new();
        for (name, shape) in [
            ("model.embed_vision.embedding.weight", vec![4, vis_h]),
            ("model.embed_vision.hard_embedding_norm.weight", vec![vis_h]),
            ("model.embed_vision.soft_embedding_norm.weight", vec![vis_h]),
            (
                "model.embed_vision.embedding_projection.weight",
                vec![text_h, vis_h],
            ),
            ("model.embed_audio.embedding.weight", vec![4, aud_h]),
            ("model.embed_audio.hard_embedding_norm.weight", vec![aud_h]),
            ("model.embed_audio.soft_embedding_norm.weight", vec![aud_h]),
            (
                "model.embed_audio.embedding_projection.weight",
                vec![text_h, aud_h],
            ),
            (
                "model.vision_tower.timm_model.conv_stem.conv.weight",
                vec![vis_h, 3, 3, 3],
            ),
            (
                "model.vision_tower.timm_model.conv_stem.conv.bias",
                vec![vis_h],
            ),
            (
                "model.vision_tower.timm_model.conv_stem.bn.weight",
                vec![vis_h],
            ),
            (
                "model.vision_tower.timm_model.msfa.ffn.pw_exp.conv.weight",
                vec![vis_h, vis_h, 1, 1],
            ),
            (
                "model.vision_tower.timm_model.msfa.ffn.pw_exp.bn.weight",
                vec![vis_h],
            ),
            (
                "model.vision_tower.timm_model.msfa.ffn.pw_proj.conv.weight",
                vec![vis_h, vis_h, 1, 1],
            ),
            (
                "model.vision_tower.timm_model.msfa.ffn.pw_proj.bn.weight",
                vec![vis_h],
            ),
            (
                "model.vision_tower.timm_model.msfa.norm.weight",
                vec![vis_h],
            ),
            (
                "model.vision_tower.timm_model.blocks.0.0.conv_exp.weight",
                vec![vis_h, vis_h, 3, 3],
            ),
            (
                "model.vision_tower.timm_model.blocks.0.0.bn1.weight",
                vec![vis_h],
            ),
            (
                "model.vision_tower.timm_model.blocks.1.0.layer_scale.gamma",
                vec![vis_h],
            ),
            (
                "model.audio_tower.subsample_conv_projection.conv_0.conv.weight",
                vec![aud_h, 1, 3, 3],
            ),
            (
                "model.audio_tower.subsample_conv_projection.conv_0.norm.weight",
                vec![aud_h],
            ),
            (
                "model.audio_tower.subsample_conv_projection.conv_1.conv.weight",
                vec![aud_h, aud_h, 3, 3],
            ),
            (
                "model.audio_tower.subsample_conv_projection.conv_1.norm.weight",
                vec![aud_h],
            ),
            (
                "model.audio_tower.subsample_conv_projection.input_proj_linear.weight",
                vec![aud_h, aud_h],
            ),
            ("model.audio_tower.conformer.0.norm.weight", vec![aud_h]),
            (
                "model.audio_tower.conformer.0.attention.pre_attn_norm.weight",
                vec![aud_h],
            ),
            (
                "model.audio_tower.conformer.0.attention.attn.q_proj.weight",
                vec![aud_h, aud_h],
            ),
            (
                "model.audio_tower.conformer.0.attention.attn.k_proj.weight",
                vec![aud_h, aud_h],
            ),
            (
                "model.audio_tower.conformer.0.attention.attn.v_proj.weight",
                vec![aud_h, aud_h],
            ),
            (
                "model.audio_tower.conformer.0.attention.attn.per_dim_scale",
                vec![aud_h / 2],
            ),
            (
                "model.audio_tower.conformer.0.attention.attn.relative_position_embedding.pos_proj.weight",
                vec![aud_h, aud_h],
            ),
            (
                "model.audio_tower.conformer.0.attention.post.weight",
                vec![aud_h, aud_h],
            ),
            (
                "model.audio_tower.conformer.0.attention.post_norm.weight",
                vec![aud_h],
            ),
            (
                "model.audio_tower.conformer.0.ffw_layer_start.pre_layer_norm.weight",
                vec![aud_h],
            ),
            (
                "model.audio_tower.conformer.0.ffw_layer_start.ffw_layer_1.weight",
                vec![aud_ffn, aud_h],
            ),
            (
                "model.audio_tower.conformer.0.ffw_layer_start.ffw_layer_2.weight",
                vec![aud_h, aud_ffn],
            ),
            (
                "model.audio_tower.conformer.0.ffw_layer_start.post_layer_norm.weight",
                vec![aud_h],
            ),
            (
                "model.audio_tower.conformer.0.lconv1d.pre_layer_norm.weight",
                vec![aud_h],
            ),
            (
                "model.audio_tower.conformer.0.lconv1d.linear_start.weight",
                vec![aud_h * 2, aud_h],
            ),
            (
                "model.audio_tower.conformer.0.lconv1d.depthwise_conv1d.weight",
                vec![aud_h, 1, 5],
            ),
            (
                "model.audio_tower.conformer.0.lconv1d.conv_norm.weight",
                vec![aud_h],
            ),
            (
                "model.audio_tower.conformer.0.lconv1d.linear_end.weight",
                vec![aud_h, aud_h],
            ),
            (
                "model.audio_tower.conformer.0.ffw_layer_end.pre_layer_norm.weight",
                vec![aud_h],
            ),
            (
                "model.audio_tower.conformer.0.ffw_layer_end.ffw_layer_1.weight",
                vec![aud_ffn, aud_h],
            ),
            (
                "model.audio_tower.conformer.0.ffw_layer_end.ffw_layer_2.weight",
                vec![aud_h, aud_ffn],
            ),
            (
                "model.audio_tower.conformer.0.ffw_layer_end.post_layer_norm.weight",
                vec![aud_h],
            ),
        ] {
            tensors.insert(name.into(), ramp(&shape, 0.1));
        }
        write_checkpoint(
            tmp.path(),
            json!({
                "architectures": ["Gemma3nForConditionalGeneration"],
                "text_config": { "hidden_size": text_h },
                "vision_config": { "hidden_size": vis_h, "intermediate_size": 16, "num_attention_heads": 2 },
                "audio_config": {
                    "hidden_size": aud_h,
                    "intermediate_size": aud_ffn,
                    "conf_num_hidden_layers": 1,
                    "conf_num_attention_heads": 2,
                    "input_feat_size": 128
                }
            }),
            Some((
                "preprocessor_config.json",
                json!({ "size": { "height": 128, "width": 128 }, "image_seq_length": 32 }),
            )),
            tensors,
        );
        let out = tmp.path().join("mmproj.gguf");
        write_mmproj(tmp.path(), &out, Some("f32"))?;
        let archive = GgufArchive::open([&out])?;
        assert_eq!(
            meta_str(&archive, "clip.vision.projector_type"),
            Some("gemma3nv")
        );
        assert_eq!(
            meta_str(&archive, "clip.audio.projector_type"),
            Some("gemma3na")
        );
        assert_eq!(
            archive.tensors()["v.conv_stem.conv.bias"].shape(),
            &[1, vis_h, 1, 1]
        );
        assert_eq!(
            archive.tensors()["a.conv1d.0.norm.weight"].shape(),
            &[aud_h]
        );
        assert_eq!(
            archive.tensors()["a.pre_encode.out.weight"].dtype().raw(),
            GgufType::F16.id()
        );
        assert_eq!(
            archive.tensors()["v.blk.1.0.layer_scale.gamma"].shape(),
            &[vis_h]
        );
        Ok(())
    }

    #[test]
    fn pixtral_rotary_permute_round_trips() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let (h, ffn, heads, patch, image, text_h) = (8, 16, 2, 4, 16, 12);
        let q_orig = ramp(&[h, h], 0.1);
        let mut tensors = HashMap::from([
            (
                "vision_tower.patch_conv.weight".into(),
                ramp(&[h, 3, patch, patch], 0.1),
            ),
            ("vision_tower.ln_pre.weight".into(), ramp(&[h], 0.2)),
            (
                "vision_tower.transformer.layers.0.attention_norm.weight".into(),
                ramp(&[h], 0.1),
            ),
            (
                "vision_tower.transformer.layers.0.ffn_norm.weight".into(),
                ramp(&[h], 0.1),
            ),
            (
                "vision_tower.transformer.layers.0.attention.q_proj.weight".into(),
                q_orig.clone(),
            ),
            (
                "vision_tower.transformer.layers.0.attention.k_proj.weight".into(),
                ramp(&[h, h], 0.2),
            ),
            (
                "vision_tower.transformer.layers.0.attention.v_proj.weight".into(),
                ramp(&[h, h], 0.3),
            ),
            (
                "vision_tower.transformer.layers.0.attention.o_proj.weight".into(),
                ramp(&[h, h], 0.4),
            ),
            (
                "vision_tower.transformer.layers.0.feed_forward.gate_proj.weight".into(),
                ramp(&[ffn, h], 0.1),
            ),
            (
                "vision_tower.transformer.layers.0.feed_forward.up_proj.weight".into(),
                ramp(&[ffn, h], 0.2),
            ),
            (
                "vision_tower.transformer.layers.0.feed_forward.down_proj.weight".into(),
                ramp(&[h, ffn], 0.3),
            ),
            ("multi_modal_projector.norm.weight".into(), ramp(&[h], 0.1)),
            (
                "multi_modal_projector.patch_merger.merging_layer.weight".into(),
                ramp(&[h, h * 4], 0.1),
            ),
            (
                "multi_modal_projector.linear_1.weight".into(),
                ramp(&[text_h, h], 0.1),
            ),
            (
                "multi_modal_projector.linear_2.weight".into(),
                ramp(&[text_h, text_h], 0.2),
            ),
        ]);
        tensors.insert(
            "multi_modal_projector.linear_1.bias".into(),
            ramp(&[text_h], 0.3),
        );
        write_checkpoint(
            tmp.path(),
            json!({
                "architectures": ["Mistral3ForConditionalGeneration"],
                "spatial_merge_size": 2,
                "text_config": { "hidden_size": text_h },
                "vision_config": {
                    "model_type": "pixtral",
                    "hidden_size": h,
                    "intermediate_size": ffn,
                    "num_hidden_layers": 1,
                    "num_attention_heads": heads,
                    "image_size": image,
                    "patch_size": patch,
                    "hidden_act": "silu"
                }
            }),
            Some((
                "preprocessor_config.json",
                json!({ "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5] }),
            )),
            tensors,
        );
        let out = tmp.path().join("mmproj.gguf");
        write_mmproj(tmp.path(), &out, Some("f32"))?;

        let archive = Arc::new(GgufArchive::open([&out])?);
        assert_eq!(meta_str(&archive, "clip.projector_type"), Some("pixtral"));
        assert_eq!(meta_bool(&archive, "clip.use_silu"), Some(true));
        let binding = super::super::multimodal_binding_utils::inverse_llama_permute(
            "v.blk.0.attn_q.weight".into(),
            &[h, h],
            heads,
        )?;
        let mut bindings = GgufBindingMap::new();
        bindings.insert("q", binding);
        let src = Arc::new(GgufWeightSource::new(archive, &bindings, DType::F32)?);
        let recovered = src.sharded_var_builder(Device::Cpu).get_unchecked("q")?;
        assert_eq!(max_abs_diff(&recovered, &q_orig), 0.0);
        Ok(())
    }

    #[test]
    fn lfm2_vl_and_idefics3_round_trip() -> Result<()> {
        // LFM2-VL with processor_config.json + vision_feature_layer=-2 + 2D->4D patch conv
        let tmp = tempfile::tempdir()?;
        let (h, ffn, patch, image, text_h) = (8, 16, 4, 16, 12);
        let mut tensors = HashMap::new();
        insert_siglip(
            &mut tensors,
            "model.vision_tower.vision_model",
            SiglipDims {
                layers: 3,
                h,
                ffn,
                patch,
                image,
                patch_2d: true,
            },
        );
        let patch_orig =
            tensors["model.vision_tower.vision_model.embeddings.patch_embedding.weight"].clone();
        tensors.insert(
            "model.multi_modal_projector.layer_norm.weight".into(),
            ramp(&[h * 4], 0.1),
        );
        tensors.insert(
            "model.multi_modal_projector.linear_1.weight".into(),
            ramp(&[text_h, h * 4], 0.1),
        );
        tensors.insert(
            "model.multi_modal_projector.linear_2.weight".into(),
            ramp(&[text_h, text_h], 0.2),
        );
        write_checkpoint(
            tmp.path(),
            json!({
                "architectures": ["Lfm2VlForConditionalGeneration"],
                "downsample_factor": 2,
                "vision_feature_layer": -2,
                "text_config": { "hidden_size": text_h },
                "vision_config": {
                    "hidden_size": h,
                    "intermediate_size": ffn,
                    "num_hidden_layers": 3,
                    "num_attention_heads": 2,
                    "patch_size": patch,
                    "layer_norm_eps": 1e-6
                }
            }),
            Some((
                "processor_config.json",
                json!({
                    "image_processor": {
                        "image_mean": [0.5, 0.5, 0.5],
                        "image_std": [0.5, 0.5, 0.5],
                        "resample": 2,
                        "max_tiles": 8
                    }
                }),
            )),
            tensors,
        );
        let out = tmp.path().join("lfm2.gguf");
        write_mmproj(tmp.path(), &out, Some("f32"))?;
        let archive = Arc::new(GgufArchive::open([&out])?);
        assert_eq!(meta_str(&archive, "clip.projector_type"), Some("lfm2"));
        assert_eq!(meta_u32(&archive, "clip.vision.block_count"), Some(2));
        assert_eq!(
            meta_str(&archive, "clip.vision.image_resize_algo"),
            Some("bilinear")
        );
        assert_eq!(meta_u32(&archive, "clip.vision.preproc_max_tiles"), Some(8));
        let mut bindings = GgufBindingMap::new();
        super::super::lfm2_vl_bindings::bind_lfm2_vl_vision(&archive, &mut bindings)?;
        let src = Arc::new(GgufWeightSource::new(archive, &bindings, DType::F32)?);
        let recovered = src
            .sharded_var_builder(Device::Cpu)
            .get_unchecked("model.vision_tower.vision_model.embeddings.patch_embedding.weight")?;
        assert_eq!(max_abs_diff(&recovered, &patch_orig), 0.0);

        // Idefics3 / SmolVLM
        let tmp2 = tempfile::tempdir()?;
        let mut t2 = HashMap::new();
        insert_siglip(
            &mut t2,
            "model.vision_model",
            SiglipDims {
                layers: 1,
                h,
                ffn,
                patch,
                image,
                patch_2d: false,
            },
        );
        t2.insert(
            "model.connector.modality_projection.proj.weight".into(),
            ramp(&[text_h, h * 4], 0.1),
        );
        write_checkpoint(
            tmp2.path(),
            json!({
                "architectures": ["SmolVLMForConditionalGeneration"],
                "scale_factor": 2,
                "text_config": { "hidden_size": text_h },
                "vision_config": {
                    "model_type": "smolvlm_vision",
                    "hidden_size": h,
                    "intermediate_size": ffn,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "image_size": image,
                    "patch_size": patch
                }
            }),
            Some((
                "preprocessor_config.json",
                json!({
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "size": { "longest_edge": 384 }
                }),
            )),
            t2,
        );
        let out2 = tmp2.path().join("smolvlm.gguf");
        write_mmproj(tmp2.path(), &out2, Some("f32"))?;
        let archive2 = GgufArchive::open([&out2])?;
        assert_eq!(meta_str(&archive2, "clip.projector_type"), Some("idefics3"));
        assert_eq!(
            meta_u32(&archive2, "clip.vision.preproc_image_size"),
            Some(384)
        );
        assert!(archive2.tensors().contains_key("mm.model.fc.weight"));
        Ok(())
    }

    #[test]
    fn granite_speech_batchnorm_and_kv_split_round_trip() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let (h, ffn, text_h) = (8, 16, 12);
        let kv_orig = ramp(&[h * 2, h], 0.1);
        let bn_w = ramp(&[h], 1.0);
        let bn_b = ramp(&[h], 0.2);
        let bn_mean = ramp(&[h], 0.3);
        let bn_var = ramp(&[h], 0.5);
        let mut tensors = HashMap::from([
            ("encoder.input_linear.weight".into(), ramp(&[h, 16], 0.1)),
            ("encoder.input_linear.bias".into(), ramp(&[h], 0.1)),
            (
                "encoder.layers.0.attn.pre_norm.weight".into(),
                ramp(&[h], 0.1),
            ),
            (
                "encoder.layers.0.attn.to_q.weight".into(),
                ramp(&[h, h], 0.1),
            ),
            ("encoder.layers.0.attn.to_kv.weight".into(), kv_orig.clone()),
            (
                "encoder.layers.0.attn.to_out.weight".into(),
                ramp(&[h, h], 0.1),
            ),
            (
                "encoder.layers.0.attn.rel_pos_emb.weight".into(),
                ramp(&[15, 4], 0.1),
            ),
            (
                "encoder.layers.0.ff1.pre_norm.weight".into(),
                ramp(&[h], 0.1),
            ),
            (
                "encoder.layers.0.ff1.up_proj.weight".into(),
                ramp(&[ffn, h], 0.1),
            ),
            (
                "encoder.layers.0.ff1.down_proj.weight".into(),
                ramp(&[h, ffn], 0.1),
            ),
            (
                "encoder.layers.0.ff2.pre_norm.weight".into(),
                ramp(&[h], 0.1),
            ),
            (
                "encoder.layers.0.ff2.up_proj.weight".into(),
                ramp(&[ffn, h], 0.1),
            ),
            (
                "encoder.layers.0.ff2.down_proj.weight".into(),
                ramp(&[h, ffn], 0.1),
            ),
            ("encoder.layers.0.conv.norm.weight".into(), ramp(&[h], 0.1)),
            ("encoder.layers.0.post_norm.weight".into(), ramp(&[h], 0.1)),
            (
                "encoder.layers.0.conv.batch_norm.weight".into(),
                bn_w.clone(),
            ),
            ("encoder.layers.0.conv.batch_norm.bias".into(), bn_b.clone()),
            (
                "encoder.layers.0.conv.batch_norm.running_mean".into(),
                bn_mean.clone(),
            ),
            (
                "encoder.layers.0.conv.batch_norm.running_var".into(),
                bn_var.clone(),
            ),
            (
                "encoder.layers.0.conv.up_conv.weight".into(),
                ramp(&[h * 2, h, 1], 0.1),
            ),
            (
                "encoder.layers.0.conv.down_conv.weight".into(),
                ramp(&[h, h, 1], 0.1),
            ),
            (
                "encoder.layers.0.conv.depth_conv.conv.weight".into(),
                ramp(&[h, 1, 5], 0.1),
            ),
            ("projector.linear.weight".into(), ramp(&[text_h, h], 0.1)),
            ("projector.qformer.layernorm.weight".into(), ramp(&[h], 0.1)),
            ("projector.query".into(), ramp(&[1, 2, h], 0.1)),
        ]);
        for (role, out_d, in_d) in [
            ("attention.attention.query", h, h),
            ("attention.attention.key", h, h),
            ("attention.attention.value", h, h),
            ("attention.output.dense", h, h),
            ("crossattention.attention.query", h, h),
            ("crossattention.attention.key", h, h),
            ("crossattention.attention.value", h, h),
            ("crossattention.output.dense", h, h),
            ("intermediate_query.dense", ffn, h),
            ("output_query.dense", h, ffn),
        ] {
            tensors.insert(
                format!("projector.qformer.encoder.layer.0.{role}.weight"),
                ramp(&[out_d, in_d], 0.1),
            );
        }
        for norm in [
            "attention.output.LayerNorm",
            "crossattention.output.LayerNorm",
            "output_query.LayerNorm",
        ] {
            tensors.insert(
                format!("projector.qformer.encoder.layer.0.{norm}.weight"),
                ramp(&[h], 0.1),
            );
        }
        write_checkpoint(
            tmp.path(),
            json!({
                "architectures": ["GraniteSpeechForConditionalGeneration"],
                "window_size": 15,
                "downsample_rate": 5,
                "text_config": { "hidden_size": text_h },
                "encoder_config": {
                    "hidden_dim": h,
                    "feedforward_mult": 2,
                    "num_layers": 1,
                    "num_heads": 2,
                    "input_dim": 16,
                    "context_size": 200,
                    "conv_kernel_size": 5,
                    "max_pos_emb": 64
                },
                "projector_config": {
                    "num_attention_heads": 2,
                    "num_hidden_layers": 1
                }
            }),
            None,
            tensors,
        );
        let out = tmp.path().join("granite_speech.gguf");
        write_mmproj(tmp.path(), &out, Some("f32"))?;
        let archive = Arc::new(GgufArchive::open([&out])?);
        assert_eq!(
            meta_str(&archive, "clip.projector_type"),
            Some("granite_speech")
        );
        assert_eq!(
            archive.tensors()["a.blk.0.conv_pw1.weight"].shape(),
            &[h * 2, h]
        );
        assert_eq!(archive.tensors()["a.blk.0.conv_dw.weight"].shape(), &[h, 5]);
        let mut bindings = GgufBindingMap::new();
        bindings.insert(
            "kv",
            GgufTensorBinding::concat(
                vec![
                    GgufTensorBinding::tensor("a.blk.0.attn_k.weight"),
                    GgufTensorBinding::tensor("a.blk.0.attn_v.weight"),
                ],
                0,
            ),
        );
        bindings.insert(
            "bn_a",
            GgufTensorBinding::tensor("a.blk.0.conv_norm.weight"),
        );
        bindings.insert("bn_b", GgufTensorBinding::tensor("a.blk.0.conv_norm.bias"));
        let src = Arc::new(GgufWeightSource::new(archive, &bindings, DType::F32)?);
        let vb = src.sharded_var_builder(Device::Cpu);
        assert_eq!(max_abs_diff(&vb.get_unchecked("kv")?, &kv_orig), 0.0);
        let want_a = (&bn_w / (&bn_var + 1e-5)?.sqrt()?)?;
        let want_b = (&bn_b - (&bn_mean * &want_a)?)?;
        assert_eq!(max_abs_diff(&vb.get_unchecked("bn_a")?, &want_a), 0.0);
        assert_eq!(max_abs_diff(&vb.get_unchecked("bn_b")?, &want_b), 0.0);
        Ok(())
    }

    #[test]
    fn muse_glimmer_temporal_split_and_llama4_round_trip() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let (h, ffn, heads, patch, text_h) = (8, 16, 2, 4, 12);
        let patch_orig = ramp(&[h, 2 * 3 * patch * patch], 0.1);
        let q_orig = ramp(&[h, h], 0.2);
        let tensors = HashMap::from([
            (
                "model.vision_tower.patch_embedder.patch_embedding.weight".into(),
                patch_orig.clone(),
            ),
            (
                "model.vision_tower.patch_embedder.position_embedding_table.weight".into(),
                ramp(&[16, h], 0.1),
            ),
            ("model.vision_tower.ln_pre.weight".into(), ramp(&[h], 0.1)),
            ("model.vision_tower.ln_post.weight".into(), ramp(&[h], 0.1)),
            (
                "model.vision_tower.layers.0.norm1.weight".into(),
                ramp(&[h], 0.1),
            ),
            (
                "model.vision_tower.layers.0.norm2.weight".into(),
                ramp(&[h], 0.1),
            ),
            (
                "model.vision_tower.layers.0.attn.q_proj.weight".into(),
                q_orig.clone(),
            ),
            (
                "model.vision_tower.layers.0.attn.k_proj.weight".into(),
                ramp(&[h, h], 0.1),
            ),
            (
                "model.vision_tower.layers.0.attn.v_proj.weight".into(),
                ramp(&[h, h], 0.1),
            ),
            (
                "model.vision_tower.layers.0.attn.proj.weight".into(),
                ramp(&[h, h], 0.1),
            ),
            (
                "model.vision_tower.layers.0.mlp.fc1.weight".into(),
                ramp(&[ffn, h], 0.1),
            ),
            (
                "model.vision_tower.layers.0.mlp.fc2.weight".into(),
                ramp(&[h, ffn], 0.1),
            ),
            (
                "model.vision_adapter.fc1.weight".into(),
                ramp(&[ffn, h * 4], 0.1),
            ),
            (
                "model.vision_adapter.fc2.weight".into(),
                ramp(&[ffn, ffn], 0.1),
            ),
            (
                "model.vision_projection.weight".into(),
                ramp(&[text_h, ffn], 0.1),
            ),
        ]);
        write_checkpoint(
            tmp.path(),
            json!({
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "text_config": { "hidden_size": text_h },
                "vision_config": {
                    "hidden_size": h,
                    "intermediate_size": ffn,
                    "num_hidden_layers": 1,
                    "num_attention_heads": heads,
                    "patch_size": patch,
                    "patch_temporal": 2,
                    "merge_size": 2,
                    "pos_emb_height": 4,
                    "layer_norm_eps": 1e-6,
                    "use_ij_pos_encoding": true,
                    "video_compression_ratio": 4
                }
            }),
            Some((
                "preprocessor_config.json",
                json!({ "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5] }),
            )),
            tensors,
        );
        let out = tmp.path().join("muse.gguf");
        write_mmproj(tmp.path(), &out, Some("f32"))?;
        let archive = Arc::new(GgufArchive::open([&out])?);
        assert_eq!(
            meta_str(&archive, "clip.vision.projector_type"),
            Some("muse-glimmer-1.5")
        );
        assert_eq!(
            archive.tensors()["v.patch_embd.weight"].shape(),
            &[h, 3, patch, patch]
        );
        assert_eq!(
            archive.tensors()["v.patch_embd.weight.1"].shape(),
            &[h, 3, patch, patch]
        );
        let mut bindings = GgufBindingMap::new();
        bindings.insert(
            "q",
            super::super::multimodal_binding_utils::inverse_llama_permute(
                "v.blk.0.attn_q.weight".into(),
                &[h, h],
                heads,
            )?,
        );
        bindings.insert("p0", GgufTensorBinding::tensor("v.patch_embd.weight"));
        bindings.insert("p1", GgufTensorBinding::tensor("v.patch_embd.weight.1"));
        let src = Arc::new(GgufWeightSource::new(archive, &bindings, DType::F32)?);
        let vb = src.sharded_var_builder(Device::Cpu);
        assert_eq!(max_abs_diff(&vb.get_unchecked("q")?, &q_orig), 0.0);
        let recombined = Tensor::stack(&[vb.get_unchecked("p0")?, vb.get_unchecked("p1")?], 1)?
            .reshape(patch_orig.dims())?;
        assert_eq!(max_abs_diff(&recombined, &patch_orig), 0.0);
        Ok(())
    }

    #[test]
    fn qwen3_vl_and_glm_asr_partial_rotary_round_trip() -> Result<()> {
        // Qwen3-VL with deepstack absolute indexing + Conv3d split
        let tmp = tempfile::tempdir()?;
        let (h, ffn, patch, text_h) = (8, 16, 4, 12);
        let patch_orig = ramp(&[h, 3, 2, patch, patch], 0.1);
        let mut tensors = HashMap::from([
            (
                "model.visual.patch_embed.proj.weight".into(),
                patch_orig.clone(),
            ),
            ("model.visual.patch_embed.proj.bias".into(), ramp(&[h], 0.1)),
            ("model.visual.pos_embed.weight".into(), ramp(&[16, h], 0.1)),
            ("model.visual.merger.norm.weight".into(), ramp(&[h], 0.1)),
            (
                "model.visual.merger.linear_fc1.weight".into(),
                ramp(&[h * 4, h * 4], 0.1),
            ),
            (
                "model.visual.merger.linear_fc2.weight".into(),
                ramp(&[text_h, h * 4], 0.1),
            ),
            (
                "model.visual.deepstack_merger_list.0.norm.weight".into(),
                ramp(&[h * 4], 0.1),
            ),
            (
                "model.visual.deepstack_merger_list.0.linear_fc1.weight".into(),
                ramp(&[h * 4, h * 4], 0.1),
            ),
            (
                "model.visual.deepstack_merger_list.0.linear_fc2.weight".into(),
                ramp(&[text_h, h * 4], 0.1),
            ),
        ]);
        for i in 0..2 {
            let p = format!("model.visual.blocks.{i}");
            tensors.insert(format!("{p}.norm1.weight"), ramp(&[h], 0.1));
            tensors.insert(format!("{p}.norm2.weight"), ramp(&[h], 0.1));
            tensors.insert(format!("{p}.attn.qkv.weight"), ramp(&[h * 3, h], 0.1));
            tensors.insert(format!("{p}.attn.proj.weight"), ramp(&[h, h], 0.1));
            tensors.insert(format!("{p}.mlp.linear_fc1.weight"), ramp(&[ffn, h], 0.1));
            tensors.insert(format!("{p}.mlp.linear_fc2.weight"), ramp(&[h, ffn], 0.1));
        }
        write_checkpoint(
            tmp.path(),
            json!({
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "text_config": { "hidden_size": text_h, "rms_norm_eps": 1e-6 },
                "vision_config": {
                    "hidden_size": h,
                    "intermediate_size": ffn,
                    "depth": 2,
                    "num_heads": 2,
                    "patch_size": patch,
                    "spatial_merge_size": 2,
                    "num_position_embeddings": 16,
                    "deepstack_visual_indexes": [1]
                }
            }),
            Some((
                "preprocessor_config.json",
                json!({ "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5] }),
            )),
            tensors,
        );
        let out = tmp.path().join("qwen3vl.gguf");
        write_mmproj(tmp.path(), &out, Some("f32"))?;
        let archive = Arc::new(GgufArchive::open([&out])?);
        assert_eq!(
            meta_str(&archive, "clip.projector_type"),
            Some("qwen3vl_merger")
        );
        assert!(archive.tensors().contains_key("v.deepstack.1.fc1.weight"));
        assert_eq!(
            archive.tensors()["v.patch_embd.weight"].shape(),
            &[h, 3, patch, patch]
        );
        assert_eq!(
            archive.tensors()["v.patch_embd.weight.1"].shape(),
            &[h, 3, patch, patch]
        );

        // Transformers-layout GLM-ASR partial rotary round-trip
        let tmp2 = tempfile::tempdir()?;
        let (ah, affn, heads, rot_dims) = (16, 64, 2, 4);
        let q_orig = ramp(&[ah, ah], 0.1);
        let t2 = HashMap::from([
            ("audio_tower.conv1.weight".into(), ramp(&[ah, 16, 3], 0.1)),
            ("audio_tower.conv1.bias".into(), ramp(&[ah], 0.1)),
            ("audio_tower.conv2.weight".into(), ramp(&[ah, ah, 3], 0.1)),
            ("audio_tower.conv2.bias".into(), ramp(&[ah], 0.1)),
            ("audio_tower.norm.weight".into(), ramp(&[ah], 0.1)),
            (
                "audio_tower.layers.0.input_layernorm.weight".into(),
                ramp(&[ah], 0.1),
            ),
            (
                "audio_tower.layers.0.post_attention_layernorm.weight".into(),
                ramp(&[ah], 0.1),
            ),
            (
                "audio_tower.layers.0.self_attn.q_proj.weight".into(),
                q_orig.clone(),
            ),
            (
                "audio_tower.layers.0.self_attn.k_proj.weight".into(),
                ramp(&[ah, ah], 0.2),
            ),
            (
                "audio_tower.layers.0.self_attn.v_proj.weight".into(),
                ramp(&[ah, ah], 0.3),
            ),
            (
                "audio_tower.layers.0.self_attn.o_proj.weight".into(),
                ramp(&[ah, ah], 0.4),
            ),
            (
                "audio_tower.layers.0.mlp.fc1.weight".into(),
                ramp(&[affn, ah], 0.1),
            ),
            (
                "audio_tower.layers.0.mlp.fc2.weight".into(),
                ramp(&[ah, affn], 0.2),
            ),
            (
                "multi_modal_projector.linear_1.weight".into(),
                ramp(&[text_h, ah * 4], 0.1),
            ),
            (
                "multi_modal_projector.linear_2.weight".into(),
                ramp(&[text_h, text_h], 0.2),
            ),
        ]);
        write_checkpoint(
            tmp2.path(),
            json!({
                "architectures": ["GlmAsrForConditionalGeneration"],
                "text_config": { "hidden_size": text_h },
                "audio_config": {
                    "hidden_size": ah,
                    "intermediate_size": affn,
                    "num_hidden_layers": 1,
                    "num_attention_heads": heads,
                    "num_mel_bins": 16,
                    "rope_parameters": { "partial_rotary_factor": 0.5 }
                }
            }),
            None,
            t2,
        );
        let out2 = tmp2.path().join("glmasr.gguf");
        write_mmproj(tmp2.path(), &out2, Some("f32"))?;
        let archive2 = Arc::new(GgufArchive::open([&out2])?);
        assert_eq!(meta_str(&archive2, "clip.projector_type"), Some("glma"));
        assert_eq!(
            archive2.tensors()["a.conv1d.1.weight"].dtype().raw(),
            GgufType::F16.id()
        );
        let mut bindings = GgufBindingMap::new();
        bindings.insert(
            "q",
            super::super::multimodal_binding_utils::inverse_partial_rotary_permute(
                "a.blk.0.attn_q.weight".into(),
                &[ah, ah],
                heads,
                rot_dims,
            )?,
        );
        let src = Arc::new(GgufWeightSource::new(archive2, &bindings, DType::F32)?);
        let recovered = src.sharded_var_builder(Device::Cpu).get_unchecked("q")?;
        assert_eq!(max_abs_diff(&recovered, &q_orig), 0.0);
        Ok(())
    }

    #[test]
    fn gemma4_and_gemma4_unified_mmproj_round_trip() -> Result<()> {
        // Gemma 4 vision + audio with clip bounds, softplus per_dim_scale, and depthwise conv squeeze.
        let tmp = tempfile::tempdir()?;
        let (vh, vffn, ah, affn, th, patch) = (8, 16, 8, 16, 12, 4);
        let mut tensors = HashMap::from([
            (
                "model.vision_tower.patch_embedder.input_proj.weight".into(),
                ramp(&[vh, 3 * patch * patch], 0.1),
            ),
            (
                "model.vision_tower.patch_embedder.position_embedding_table".into(),
                ramp(&[2, 4, vh], 0.2),
            ),
            (
                "model.embed_vision.embedding_projection.weight".into(),
                ramp(&[th, vh], 0.1),
            ),
            (
                "model.vision_tower.encoder.layers.0.input_layernorm.weight".into(),
                ramp(&[vh], 0.1),
            ),
            (
                "model.vision_tower.encoder.layers.0.post_attention_layernorm.weight".into(),
                ramp(&[vh], 0.1),
            ),
            (
                "model.vision_tower.encoder.layers.0.pre_feedforward_layernorm.weight".into(),
                ramp(&[vh], 0.1),
            ),
            (
                "model.vision_tower.encoder.layers.0.post_feedforward_layernorm.weight".into(),
                ramp(&[vh], 0.1),
            ),
            (
                "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight".into(),
                ramp(&[vh, vh], 0.1),
            ),
            (
                "model.vision_tower.encoder.layers.0.self_attn.q_proj.input_min".into(),
                Tensor::new(-6.0f32, &Device::Cpu)?,
            ),
            (
                "model.vision_tower.encoder.layers.0.self_attn.k_proj.linear.weight".into(),
                ramp(&[vh, vh], 0.1),
            ),
            (
                "model.vision_tower.encoder.layers.0.self_attn.v_proj.linear.weight".into(),
                ramp(&[vh, vh], 0.1),
            ),
            (
                "model.vision_tower.encoder.layers.0.self_attn.o_proj.linear.weight".into(),
                ramp(&[vh, vh], 0.1),
            ),
            (
                "model.vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight".into(),
                ramp(&[vffn, vh], 0.1),
            ),
            (
                "model.vision_tower.encoder.layers.0.mlp.up_proj.linear.weight".into(),
                ramp(&[vffn, vh], 0.1),
            ),
            (
                "model.vision_tower.encoder.layers.0.mlp.down_proj.linear.weight".into(),
                ramp(&[vh, vffn], 0.1),
            ),
            (
                "model.embed_audio.embedding_projection.weight".into(),
                ramp(&[th, ah], 0.1),
            ),
            (
                "model.audio_tower.subsample_conv_projection.layer0.conv.weight".into(),
                ramp(&[4, 1, 3, 3], 0.1),
            ),
            (
                "model.audio_tower.subsample_conv_projection.layer0.norm.weight".into(),
                ramp(&[4], 0.1),
            ),
            (
                "model.audio_tower.subsample_conv_projection.layer1.conv.weight".into(),
                ramp(&[4, 4, 3, 3], 0.1),
            ),
            (
                "model.audio_tower.subsample_conv_projection.layer1.norm.weight".into(),
                ramp(&[4], 0.1),
            ),
            (
                "model.audio_tower.subsample_conv_projection.input_proj_linear.weight".into(),
                ramp(&[ah, 16], 0.1),
            ),
            (
                "model.audio_tower.output_proj.weight".into(),
                ramp(&[th, ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.norm_pre_attn.weight".into(),
                ramp(&[ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.norm_post_attn.weight".into(),
                ramp(&[ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.norm_out.weight".into(),
                ramp(&[ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.feed_forward1.pre_layer_norm.weight".into(),
                ramp(&[ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.feed_forward1.post_layer_norm.weight".into(),
                ramp(&[ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.feed_forward1.ffw_layer_1.linear.weight".into(),
                ramp(&[affn, ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.feed_forward1.ffw_layer_2.linear.weight".into(),
                ramp(&[ah, affn], 0.1),
            ),
            (
                "model.audio_tower.layers.0.feed_forward2.pre_layer_norm.weight".into(),
                ramp(&[ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.feed_forward2.post_layer_norm.weight".into(),
                ramp(&[ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.feed_forward2.ffw_layer_1.linear.weight".into(),
                ramp(&[affn, ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.feed_forward2.ffw_layer_2.linear.weight".into(),
                ramp(&[ah, affn], 0.1),
            ),
            (
                "model.audio_tower.layers.0.self_attn.q_proj.linear.weight".into(),
                ramp(&[ah, ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.self_attn.k_proj.linear.weight".into(),
                ramp(&[ah, ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.self_attn.v_proj.linear.weight".into(),
                ramp(&[ah, ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.self_attn.post.linear.weight".into(),
                ramp(&[ah, ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.self_attn.relative_k_proj.weight".into(),
                ramp(&[ah, ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.self_attn.per_dim_scale".into(),
                Tensor::from_vec(vec![0.0f32, 1.0, -1.0, 25.0], (4,), &Device::Cpu)?,
            ),
            (
                "model.audio_tower.layers.0.lconv1d.pre_layer_norm.weight".into(),
                ramp(&[ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.lconv1d.linear_start.linear.weight".into(),
                ramp(&[ah * 2, ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.lconv1d.depthwise_conv1d.weight".into(),
                ramp(&[ah, 1, 5], 0.1),
            ),
            (
                "model.audio_tower.layers.0.lconv1d.conv_norm.weight".into(),
                ramp(&[ah], 0.1),
            ),
            (
                "model.audio_tower.layers.0.lconv1d.linear_end.linear.weight".into(),
                ramp(&[ah, ah], 0.1),
            ),
        ]);
        write_checkpoint(
            tmp.path(),
            json!({
                "architectures": ["Gemma4ForConditionalGeneration"],
                "text_config": { "hidden_size": th },
                "vision_config": {
                    "hidden_size": vh,
                    "intermediate_size": vffn,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "patch_size": patch
                },
                "audio_config": {
                    "hidden_size": ah,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "input_feat_size": 128
                }
            }),
            Some((
                "processor_config.json",
                json!({
                    "image_processor": {
                        "image_mean": [0.0, 0.0, 0.0],
                        "image_std": [1.0, 1.0, 1.0]
                    }
                }),
            )),
            std::mem::take(&mut tensors),
        );
        let out = tmp.path().join("gemma4.mmproj.gguf");
        write_mmproj(tmp.path(), &out, Some("f16"))?;
        let archive = Arc::new(GgufArchive::open([&out])?);
        assert_eq!(
            meta_str(&archive, "clip.vision.projector_type"),
            Some("gemma4v")
        );
        assert_eq!(
            meta_str(&archive, "clip.audio.projector_type"),
            Some("gemma4a")
        );
        assert_eq!(
            archive.tensors()["v.patch_embd.weight"].shape(),
            &[vh, 3, patch, patch]
        );
        assert_eq!(archive.tensors()["v.blk.0.attn_q.input_min"].shape(), &[1]);
        assert_eq!(
            archive.tensors()["a.blk.0.conv_dw.weight"].shape(),
            &[ah, 5]
        );
        assert_eq!(
            archive.tensors()["a.input_projection.weight"].dtype().raw(),
            GgufType::F32.id()
        );

        // Gemma 4 Unified HWC->CHW patch permutation + pos_embedding transpose
        let tmp2 = tempfile::tempdir()?;
        let t2 = HashMap::from([
            (
                "model.vision_embedder.patch_dense.weight".into(),
                ramp(&[vh, 3 * patch * patch], 0.1),
            ),
            (
                "model.vision_embedder.patch_ln1.weight".into(),
                ramp(&[3 * patch * patch], 0.1),
            ),
            (
                "model.vision_embedder.patch_ln2.weight".into(),
                ramp(&[vh], 0.1),
            ),
            (
                "model.vision_embedder.pos_norm.weight".into(),
                ramp(&[vh], 0.1),
            ),
            (
                "model.vision_embedder.pos_embedding".into(),
                ramp(&[2, 4, vh], 0.1),
            ),
            (
                "model.embed_vision.embedding_projection.weight".into(),
                ramp(&[th, vh], 0.1),
            ),
            (
                "model.embed_audio.embedding_projection.weight".into(),
                ramp(&[th, ah], 0.1),
            ),
        ]);
        write_checkpoint(
            tmp2.path(),
            json!({
                "architectures": ["Gemma4UnifiedForConditionalGeneration"],
                "text_config": { "hidden_size": th },
                "vision_config": { "mm_embed_dim": vh, "patch_size": patch, "model_patch_size": patch },
                "audio_config": { "audio_embed_dim": ah, "input_feat_size": 128 }
            }),
            Some((
                "processor_config.json",
                json!({
                    "image_processor": {
                        "image_mean": [0.0, 0.0, 0.0],
                        "image_std": [1.0, 1.0, 1.0]
                    }
                }),
            )),
            t2,
        );
        let out2 = tmp2.path().join("gemma4u.mmproj.gguf");
        write_mmproj(tmp2.path(), &out2, Some("f32"))?;
        let archive2 = Arc::new(GgufArchive::open([&out2])?);
        assert_eq!(
            meta_str(&archive2, "clip.vision.projector_type"),
            Some("gemma4uv")
        );
        assert_eq!(
            meta_str(&archive2, "clip.audio.projector_type"),
            Some("gemma4ua")
        );
        assert_eq!(
            archive2.tensors()["v.position_embd.weight"].shape(),
            &[4, 2, vh]
        );
        assert!(archive2.tensors().contains_key("v.patch_norm.3.weight"));
        Ok(())
    }

    #[test]
    fn minimax_m3_mmproj_roundtrips_axial_rope_and_patch_conv() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let (h, inter, heads, p, kt, th, ph) = (48, 96, 3, 14, 2, 64, 64);
        let q_orig = ramp(&[h, h], 0.01);
        let qb_orig = ramp(&[h], 0.1);
        let t = HashMap::from([
            (
                "vision_tower.vision_model.embeddings.patch_embedding.weight".into(),
                ramp(&[h, 3, kt, p, p], 0.001),
            ),
            (
                "vision_tower.vision_model.pre_layrnorm.weight".into(),
                ramp(&[h], 0.1),
            ),
            (
                "vision_tower.vision_model.pre_layrnorm.bias".into(),
                ramp(&[h], 0.0),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.layer_norm1.weight".into(),
                ramp(&[h], 0.1),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.layer_norm1.bias".into(),
                ramp(&[h], 0.0),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.layer_norm2.weight".into(),
                ramp(&[h], 0.1),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.layer_norm2.bias".into(),
                ramp(&[h], 0.0),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight".into(),
                q_orig.clone(),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.bias".into(),
                qb_orig.clone(),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.weight".into(),
                q_orig.clone(),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.bias".into(),
                qb_orig.clone(),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.self_attn.v_proj.weight".into(),
                q_orig.clone(),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.self_attn.v_proj.bias".into(),
                qb_orig.clone(),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.weight".into(),
                q_orig.clone(),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.bias".into(),
                qb_orig.clone(),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight".into(),
                ramp(&[inter, h], 0.01),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.mlp.fc1.bias".into(),
                ramp(&[inter], 0.0),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.mlp.fc2.weight".into(),
                ramp(&[h, inter], 0.01),
            ),
            (
                "vision_tower.vision_model.encoder.layers.0.mlp.fc2.bias".into(),
                ramp(&[h], 0.0),
            ),
            (
                "multi_modal_projector.linear_1.weight".into(),
                ramp(&[ph, h], 0.01),
            ),
            (
                "multi_modal_projector.linear_1.bias".into(),
                ramp(&[ph], 0.0),
            ),
            (
                "multi_modal_projector.linear_2.weight".into(),
                ramp(&[th, ph], 0.01),
            ),
            (
                "multi_modal_projector.linear_2.bias".into(),
                ramp(&[th], 0.0),
            ),
            (
                "patch_merge_mlp.linear_1.weight".into(),
                ramp(&[ph, th * 4], 0.01),
            ),
            ("patch_merge_mlp.linear_1.bias".into(), ramp(&[ph], 0.0)),
            (
                "patch_merge_mlp.linear_2.weight".into(),
                ramp(&[th, ph], 0.01),
            ),
            ("patch_merge_mlp.linear_2.bias".into(), ramp(&[th], 0.0)),
        ]);
        write_checkpoint(
            tmp.path(),
            json!({
                "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
                "projector_hidden_size": ph,
                "text_config": { "hidden_size": th },
                "vision_config": {
                    "hidden_size": h,
                    "intermediate_size": inter,
                    "num_hidden_layers": 1,
                    "num_attention_heads": heads,
                    "patch_size": p,
                    "image_size": 224,
                    "layer_norm_eps": 1e-5,
                    "img_token_compression_config": { "spatial_merge_size": 2, "temporal_patch_size": kt }
                }
            }),
            None,
            t,
        );
        let out = tmp.path().join("minimax_m3.mmproj.gguf");
        write_mmproj(tmp.path(), &out, Some("f32"))?;
        let archive = Arc::new(GgufArchive::open([&out])?);
        assert_eq!(
            meta_str(&archive, "clip.projector_type"),
            Some("minimax_m3")
        );
        assert!(archive.tensors().contains_key("v.patch_embd.weight"));
        assert!(archive.tensors().contains_key("v.patch_embd.weight.1"));
        assert!(archive.tensors().contains_key("v.pre_ln.weight"));
        assert!(archive.tensors().contains_key("mm.1.weight"));
        assert!(archive.tensors().contains_key("mm.merger.fc2.bias"));
        let mut combined_meta = archive.metadata().clone();
        combined_meta.insert(
            "general.architecture".into(),
            Value::String("minimax-m3".into()),
        );
        // Verify unpermute_vit_qk is the exact inverse of VitAxialRopePermute.
        let ckpt = Checkpoint::open(tmp.path())?;
        let src_q =
            Source::tensor("vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight")
                .vit_axial_rope_permute(heads);
        let permuted = src_q.materialize(&ckpt.weights)?;
        assert_ne!(
            permuted.flatten_all()?.to_vec1::<f32>()?,
            q_orig.flatten_all()?.to_vec1::<f32>()?
        );
        let back = permuted
            .reshape((heads, h / heads, h))?
            .narrow(1, 0, 12)?
            .reshape((heads, 3, 2, 2, h))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((heads, 12, h))?;
        let tail = permuted.reshape((heads, h / heads, h))?.narrow(1, 12, 4)?;
        let restored = Tensor::cat(&[&back, &tail], 1)?.reshape((h, h))?;
        assert_eq!(
            restored.flatten_all()?.to_vec1::<f32>()?,
            q_orig.flatten_all()?.to_vec1::<f32>()?
        );
        Ok(())
    }
}
