//! A checkpoint, Hugging Face's or in Mistral's own format, as the GGUF llama.cpp's `convert_hf_to_gguf.py` writes from
//! it, built a tensor at a time for the requantizer: the same metadata and tensors, less the model-card `general.*` keys
//! no loader reads.

mod bert;
pub(crate) mod clef;
mod deepseek;
mod deepseek_v4;
mod ergo;
mod extra;
mod fp8;
mod gated_decoders;
mod gemma;
mod gpt;
mod granite;
mod inkling2;
mod limite;
pub(crate) mod metadata;
mod metis;
mod mistral_large4;
mod moe_decoders;
mod nemochonk;
mod nemotron_decision;
mod nemotron_h;
mod phi;
mod pre_hashes;
mod quark;
mod qwen;
#[cfg(test)]
mod reference_tests;
mod ricursive;
mod rwkv;
mod ssm;
mod text;
pub(crate) mod vocab;
mod zaya1;

pub use inkling2::metadata as inkling2_checkpoint_metadata;
pub(crate) use moe_decoders::lfm2_feed_forward_width;

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use inference_quant::{e8m0_value, requantize::RequantizeSource, split_nibble_pairs};
use inference_tensor::quantized::gguf_file::{self, Header, RawTensorInfo, Value, VersionedMagic};
use serde_json::Value as Json;

use fp8::scale_fp8;

use crate::fish_realtime_bindings;

const GGML_F32: u32 = 0;
const GGML_F16: u32 = 1;
const GGML_I32: u32 = 26;
const GGML_BF16: u32 = 30;
const GGML_MXFP4: u32 = 39;
const MXFP4_GROUP: usize = 32;
// an E8M0 scale and two codes to a byte
const MXFP4_BLOCK_BYTES: usize = 1 + MXFP4_GROUP / 2;
// `general.file_type`: llama.cpp's `LlamaFileType`
const FILE_TYPE_F32: u32 = 0;
const FILE_TYPE_F16: u32 = 1;
const FILE_TYPE_BF16: u32 = 32;
const SAFETENSORS_HEADER_LEN: u64 = 8;
const SHARD_SUFFIX: &str = ".safetensors";

/// The files that hold a checkpoint's config and weights.
pub(crate) struct Layout {
    pub config: &'static str,
    pub index: &'static str,
    shard_prefix: &'static str,
}

const HUGGING_FACE: Layout = Layout {
    config: "config.json",
    index: "model.safetensors.index.json",
    shard_prefix: "model",
};
pub(crate) const MISTRAL: Layout = Layout {
    config: "params.json",
    index: "consolidated.safetensors.index.json",
    shard_prefix: "consolidated",
};

impl Layout {
    /// Mistral's format when the directory has no `config.json`.
    pub fn of(dir: &Path) -> &'static Self {
        let has = |layout: &Self| dir.join(layout.config).is_file();
        if has(&MISTRAL) && !has(&HUGGING_FACE) {
            &MISTRAL
        } else {
            &HUGGING_FACE
        }
    }

    pub fn is_native(&self) -> bool {
        self.config == MISTRAL.config
    }
}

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
    I32,
    I64,
    // codes, which stand for values only with their scales
    F8E4M3,
    I8,
    F8E8M0,
    U8,
}

impl SourceDType {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::Bf16,
            "I32" => Self::I32,
            "I64" => Self::I64,
            "F8_E4M3" => Self::F8E4M3,
            "I8" => Self::I8,
            "F8_E8M0" => Self::F8E8M0,
            "U8" => Self::U8,
            other => anyhow::bail!("checkpoint tensors of {other} are not converted yet"),
        })
    }

    fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::I64 => 8,
            Self::F8E4M3 | Self::I8 | Self::F8E8M0 | Self::U8 => 1,
        }
    }

    fn is_codes(self) -> bool {
        matches!(self, Self::F8E4M3 | Self::I8 | Self::F8E8M0 | Self::U8)
    }

    fn ggml(self) -> u32 {
        match self {
            Self::F32 => GGML_F32,
            Self::F16 => GGML_F16,
            Self::Bf16 => GGML_BF16,
            Self::I32 => GGML_I32,
            Self::I64 | Self::F8E4M3 | Self::I8 | Self::F8E8M0 | Self::U8 => GGML_F32,
        }
    }
}

struct SourceTensor {
    shard: usize,
    dtype: SourceDType,
    shape: Vec<usize>,
    start: u64,
    // the FP8 codes the shard holds in place of `dtype`'s values
    codes: Option<fp8::Codes>,
}

impl SourceTensor {
    fn bytes(&self) -> usize {
        let stored = match self.codes {
            Some(_) => SourceDType::F8E4M3,
            None => self.dtype,
        };
        self.shape.iter().product::<usize>() * stored.size()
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
        let config = read_config(dir)?;
        let layout = Layout::of(dir);
        let shard_names = match std::fs::read_to_string(dir.join(layout.index)) {
            Ok(text) => {
                let index: Json = serde_json::from_str(&text)?;
                let mut names = index
                    .get("weight_map")
                    .and_then(Json::as_object)
                    .with_context(|| format!("{} has no weight map", layout.index))?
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
                    .filter(|n| n.starts_with(layout.shard_prefix) && n.ends_with(SHARD_SUFFIX))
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
        let mut checkpoint = Self {
            dir: dir.to_path_buf(),
            config,
            shards: Vec::new(),
            tensors: HashMap::new(),
            order: Vec::new(),
        };
        for name in &shard_names {
            checkpoint.add_shard(name, "")?;
        }
        Ok(checkpoint)
    }

    /// Reads in the tensors of the file `name`, each called `prefix` and its own name.
    fn add_shard(&mut self, name: &str, prefix: &str) -> Result<()> {
        let path = self.dir.join(name);
        let shard = self.shards.len();
        let mut file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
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
            let tensor = format!("{prefix}{tensor}");
            self.order.push(tensor.clone());
            self.tensors.insert(
                tensor,
                SourceTensor {
                    shard,
                    dtype,
                    shape,
                    start: SAFETENSORS_HEADER_LEN + len + start,
                    codes: None,
                },
            );
        }
        self.shards.push(Mutex::new(file));
        Ok(())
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
        drop(file);
        let Some(codes) = &tensor.codes else {
            return Ok(bytes);
        };
        let scales = self.read_f32(&codes.scale)?;
        scale_fp8(&bytes, &tensor.shape, &scales, codes.block, codes.ranks)
            .with_context(|| format!("scaling {name}"))
    }

    fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let tensor = self.tensor(name)?;
        let raw = self.raw(name)?;
        Ok(match tensor.dtype {
            SourceDType::F8E8M0 => raw.iter().map(|&code| e8m0_value(code)).collect(),
            SourceDType::F8E4M3 | SourceDType::I8 | SourceDType::U8 => {
                anyhow::bail!("{name} holds codes, which need their scales")
            }
            dtype => decode(&raw, dtype),
        })
    }

    fn read_i64(&self, name: &str) -> Result<Vec<i64>> {
        let tensor = self.tensor(name)?;
        anyhow::ensure!(
            tensor.dtype == SourceDType::I64,
            "{name} has dtype {:?}, expected I64",
            tensor.dtype
        );
        let raw = self.raw(name)?;
        Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect())
    }

    fn read_i32_or_i64(&self, name: &str) -> Result<Vec<i32>> {
        let tensor = self.tensor(name)?;
        let raw = self.raw(name)?;
        match tensor.dtype {
            SourceDType::I32 => Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect()),
            SourceDType::I64 => raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i32::try_from(i64::from_le_bytes(*b)).context("i64 out of i32 range"))
                .collect(),
            other => anyhow::bail!("{name} has dtype {other:?}, expected I32 or I64"),
        }
    }

    /// `--outtype auto`: the first BF16 or F16 tensor of two or more dimensions decides, past any in F32; F16 without one.
    fn guessed_outtype(&self) -> FloatType {
        let tensors = self.order.iter().filter_map(|name| self.tensors.get(name));
        tensors
            .filter(|tensor| tensor.shape.len() >= 2)
            .find_map(|tensor| match tensor.dtype {
                SourceDType::Bf16 => Some(FloatType::Bf16),
                SourceDType::F16 => Some(FloatType::F16),
                _ => None,
            })
            .unwrap_or(FloatType::F16)
    }
}

/// Structural raw-byte transform applied to one source part before optional float value ops.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PartOp {
    None,
    // `LlamaModel.permute`: each head's rotary halves interleaved, rows of `heads` heads
    RotaryPermute {
        heads: usize,
    },
    // The same over rows `[start..start + len]`, as Baichuan's fused projection holds q and k
    SliceRotaryPermute {
        start: usize,
        len: usize,
        heads: usize,
    },
    // Splits a 3D `[n_expert, 2*n_ff, n_embd]` tensor along axis 1 into its first (`second=false`) or second half
    SplitHalf {
        second: bool,
    },
    // Swaps the two rows of each head's first `pairs` rotary pairs, over rows of `heads` heads
    SwapRotaryPairs {
        heads: usize,
        pairs: usize,
    },
    // Slices `[start..start + len]` along axis 0
    SliceAxis0 {
        start: usize,
        len: usize,
    },
    // Columns `[start..start + len]` of a matrix
    SliceAxis1 {
        start: usize,
        len: usize,
    },
    // Zero-pads axis 0 up to `rows` (no-op if already at least `rows`)
    PadAxis0 {
        rows: usize,
    },
    // `Qwen3NextModel._split_qkvz`: deinterleaves per-k-head `[q, k, v, z]` blocks along axis 0
    SplitQkvz {
        num_k_heads: usize,
        q_dim: usize,
        k_dim: usize,
        v_dim: usize,
        z_dim: usize,
        take_z: bool,
    },
    // `_LinearAttentionVReorderBase._reorder_v_heads`: grouped `[k, v_per_k, head_dim]` -> tiled `[v_per_k, k, head_dim]`
    ReorderVHeads {
        dim: usize,
        start_offset: usize,
        num_k_heads: usize,
        num_v_per_k: usize,
        head_dim: usize,
    },
    // Transposes the last two dimensions `[..., M, N]` -> `[..., N, M]`
    TransposeLast2,
    // Views `[E * M, N]` as `[E, M, N]` then transposes the last two dimensions -> `[E, N, M]`
    ReshapeAndTransposeLast2 {
        shape: [usize; 3],
    },
    // Transposes last 2 dims of `[E, H, 2*FF]` -> `[E, 2*FF, H]` and splits axis 1 into first or second half
    TransposeLast2AndSplitHalf {
        second: bool,
    },
    // Transposes last 2 dims of `[outer, in, 2*ff]` -> `[outer, 2*ff, in]` then picks even (`odd=false`) or odd axis-1 rows
    TransposeAndDeinterleaveAxis1 {
        odd: bool,
    },
    // Picks even (`odd=false`) or odd (`odd=true`) elements along the last dimension `[..., 2*k]` -> `[..., k]`
    DeinterleaveLastAxis {
        odd: bool,
    },
    // `Glm4Model.normal_to_neox`: for each head of `head_dim` rows, reorders `rotary_dim` from interleaved to [even..., odd...]
    NormalToNeox {
        head_dim: usize,
        rotary_dim: usize,
    },
    // `DeepseekV2Model` / `KimiLinearModel` MLA `kv_b_proj`: view `[n_head_kv, qk_nope + v, kv_lora]`,
    // split along axis 1 into `k_b` (transposed last 2 dims -> `[n_head_kv, kv_lora, qk_nope]`) or `v_b` (`[n_head_kv, v, kv_lora]`)
    MlaSplitKvB {
        n_head_kv: usize,
        qk_nope_head_dim: usize,
        v_head_dim: usize,
        take_v: bool,
    },
    // `RWKV6Qwen2Model`: transpose last 2 dims then permute 5 axis-0 bands [r, k, v, w, g] -> [w, k, v, r, g]
    Rwkv6Qwen2PermuteW,
    // `Inkling2Model` float `w13_weight`: [E, 2*FF, H] interleaved -> [E, 2*FF, H] (all even rows then all odd rows)
    DeinterleaveAxis1,
    // `Inkling2Model` `.static_weight` / `.static_w`: [W, C] -> flip(0).T -> [C, W]
    FlipAxis0AndTranspose,
    // Rows stacked a training rank at a time as `ranks` stretches of `[q, k, v]`, put as all of Q, K, then V
    GatherRanks {
        ranks: usize,
        rows: [usize; 3],
    },
    // FP8 E4M3 codes times the scale of their `block` in tensor `scale`, as f32
    ScaleFp8 {
        scale: String,
        block: [usize; 2],
    },
    // `ModelBase.repack_mxfp4_blocks`: pairs of MXFP4 codes and the E8M0 scales in tensor `scale` as GGUF's blocks
    Mxfp4Blocks {
        scale: String,
    },
}

impl PartOp {
    fn reads_codes(&self) -> bool {
        matches!(self, Self::ScaleFp8 { .. } | Self::Mxfp4Blocks { .. })
    }
}

/// One checkpoint tensor part contributing to a GGUF tensor.
#[derive(Clone, Debug)]
pub(crate) struct Part {
    pub name: String,
    pub op: PartOp,
}

impl Part {
    pub fn plain(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            op: PartOp::None,
        }
    }

    pub fn with_op(name: impl Into<String>, op: PartOp) -> Self {
        Self {
            name: name.into(),
            op,
        }
    }
}

/// What a converted tensor does to its source float values beyond retyping them.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ValueOp {
    None,
    // Mamba-2 / GDN A from its log: `-exp(A_log)` correctly rounded to f32
    NegExp,
    // Ling 3's KDA A from its log, which llama.cpp negates as it reads it
    Exp,
    // Synthesized tensor (e.g. Llama 3 `rope_freqs.weight`) with no checkpoint source tensor
    Generated(Vec<f32>),
    // Synthesized I32 tensor (e.g. DeepSeek-V4 `ffn_gate_tid2eid.weight`) stored as GGML_I32
    GeneratedI32(Vec<i32>),
    // Gemma / Qwen3.5 RMSNorm weights are stored centered at 0 in HF and shifted by +1.0 in GGUF
    AddOne,
    // MXFP4 blocks, which the parts' `Mxfp4Blocks` build
    Mxfp4,
    // The logistic function of each value, times this
    Sigmoid(f32),
    // NemoChonk's streams, each keeping `1 - max_forget * sigmoid(-x)` of itself: the diagonal of a mixing matrix
    Retention { max_forget: f32 },
    // Uniform scalar multiplier (e.g. Falcon-H1 layer multipliers)
    Scale(f32),
    // The same with several, one after the other as each rounds
    Scales(Vec<f32>),
    // Per-row-slice scalar multipliers `(row_count, scale)` in order along axis 0 (Falcon-H1 `mamba.in_proj`)
    ScaleRows(Vec<(usize, f32)>),
    // Negates the second half of each head along axis 0 (Talkie inverse RoPE)
    NegateSecondHalf { heads: usize },
}

/// One GGUF tensor: its checkpoint parts (stacked or concatenated along axis 0 or axis 1), what is done to
/// them, its shape (outermost first) and its GGUF type.
struct TensorPlan {
    name: String,
    parts: Vec<Part>,
    concat_axis1: bool,
    op: ValueOp,
    shape: Vec<usize>,
    ggml: u32,
}

/// What an architecture's converter emits for one GGUF tensor, before the type rule picks its type.
pub(crate) struct Emitted {
    pub name: String,
    pub parts: Vec<Part>,
    pub concat_axis1: bool,
    pub op: ValueOp,
    pub shape: Vec<usize>,
    // the architecture's `_tensor_requires_f32` match on the tensor's role
    pub role_f32: bool,
}

/// `ModelBase.prepare_tensors`' type rule for a float output: F32 for one-dimensional tensors, norms, the roles that
/// need it and anything not named `.weight`; the output type otherwise.
fn output_type(emitted: &Emitted, outtype: FloatType) -> u32 {
    if matches!(emitted.op, ValueOp::GeneratedI32(_)) {
        return GGML_I32;
    }
    if emitted.op == ValueOp::Mxfp4 {
        return GGML_MXFP4;
    }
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
    // the tensor last built, as the requantizer reads one at a time in slices (a tensor read whole passes it by)
    last: Mutex<Option<(String, Arc<Vec<u8>>)>>,
}

#[derive(Clone, Copy)]
enum Architecture {
    NemotronH(nemotron_h::NemotronFamily),
    Bert(bert::BertFamily),
    Gemma(gemma::GemmaFamily),
    Text(text::TextFamily),
    Qwen(qwen::QwenFamily),
    Phi(phi::PhiFamily),
    Granite(granite::GraniteFamily),
    Decoder(moe_decoders::DecoderFamily),
    Deepseek(deepseek::DeepseekFamily),
    Gated(gated_decoders::GatedFamily),
    Gpt(gpt::GptFamily),
    Extra(extra::ExtraFamily),
    DeepseekV4,
    Ssm(ssm::SsmFamily),
    Rwkv(rwkv::RwkvFamily),
    Inkling2 { looped: bool },
    NemoChonk,
    Ergo,
    MistralLarge4,
    Ricursive,
    Limite,
    Metis,
    Quark,
    Zaya1,
}

fn match_hf_class(class: &str) -> Option<Architecture> {
    match class {
        "NemotronHForCausalLM"
        | "NemotronH_Nano_VL_V2"
        | "NemotronH_Nano_VL_V3"
        | "NemotronH_Nano_Omni_V1"
        | "NemotronH_Nano_Omni_Reasoning_V3" => Some(Architecture::NemotronH(
            nemotron_h::NemotronFamily::NemotronH,
        )),
        "NemotronHPuzzleForCausalLM" => {
            Some(Architecture::NemotronH(nemotron_h::NemotronFamily::Puzzle))
        }
        "Nemotron3_5TranscribeForConditionalGeneration" => Some(Architecture::NemotronH(
            nemotron_h::NemotronFamily::Transcribe,
        )),
        "LlamaBidirectionalModel" => Some(Architecture::Text(text::TextFamily::LlamaEmbed)),
        "BertModel" | "BertForMaskedLM" | "CamembertModel" => {
            Some(Architecture::Bert(bert::BertFamily::Bert))
        }
        "BertForSequenceClassification" => {
            Some(Architecture::Bert(bert::BertFamily::BertClassifier))
        }
        "DistilBertModel" | "DistilBertForMaskedLM" | "DistilBertForSequenceClassification" => {
            Some(Architecture::Bert(bert::BertFamily::DistilBert))
        }
        "RobertaModel" | "RobertaForSequenceClassification" => {
            Some(Architecture::Bert(bert::BertFamily::Roberta))
        }
        "XLMRobertaModel" | "XLMRobertaForSequenceClassification" => {
            Some(Architecture::Bert(bert::BertFamily::XlmRoberta))
        }
        "NomicBertModel" => Some(Architecture::Bert(bert::BertFamily::NomicBert)),
        "JinaBertModel" | "JinaBertForMaskedLM" => {
            Some(Architecture::Bert(bert::BertFamily::JinaBertV2))
        }
        "ModernBertModel" | "ModernBertForMaskedLM" | "ModernBertForSequenceClassification" => {
            Some(Architecture::Bert(bert::BertFamily::ModernBert))
        }
        "NeoBERT" | "NeoBERTLMHead" | "NeoBERTForSequenceClassification" => {
            Some(Architecture::Bert(bert::BertFamily::NeoBert))
        }
        "EuroBertModel" | "JinaEmbeddingsV5Model" => {
            Some(Architecture::Bert(bert::BertFamily::EuroBert))
        }
        "LlamaForCausalLM"
        | "LLaMAForCausalLM"
        | "MistralForCausalLM"
        | "MixtralForCausalLM"
        | "IQuestCoderForCausalLM"
        | "LlamaModel"
        | "VLlama3ForCausalLM"
        | "LlavaForConditionalGeneration"
        | "VoxtralForConditionalGeneration"
        | "GlmasrModel"
        | "GlmAsrForConditionalGeneration" => Some(Architecture::Text(text::TextFamily::Llama)),
        "Llama4ForCausalLM" | "Llama4ForConditionalGeneration" => {
            Some(Architecture::Text(text::TextFamily::Llama4))
        }
        "MuseGlimmerForConditionalGeneration" => {
            Some(Architecture::Text(text::TextFamily::MuseGlimmer))
        }
        "Mistral3ForConditionalGeneration" | "Ministral3ForCausalLM" | nemotron_decision::CLASS => {
            Some(Architecture::Text(text::TextFamily::Mistral3))
        }
        "SmolLM3ForCausalLM" => Some(Architecture::Text(text::TextFamily::SmolLm3)),
        "Qwen2ForCausalLM"
        | "KORMoForCausalLM"
        | "Qwen2Model"
        | "Qwen2AudioForConditionalGeneration"
        | "AudioFlamingo3ForConditionalGeneration" => {
            Some(Architecture::Text(text::TextFamily::Qwen2))
        }
        "Qwen2VLModel"
        | "Qwen2VLForConditionalGeneration"
        | "Qwen2_5_VLForConditionalGeneration"
        | "Qwen2_5OmniModel" => Some(Architecture::Text(text::TextFamily::Qwen2Vl)),
        "Qwen2MoeForCausalLM" => Some(Architecture::Text(text::TextFamily::Qwen2Moe)),
        "Qwen3ForCausalLM" | "Qwen3Model" | text::HIGGS_AUDIO_CLASS => {
            Some(Architecture::Text(text::TextFamily::Qwen3))
        }
        "Qwen3VLForConditionalGeneration" => Some(Architecture::Text(text::TextFamily::Qwen3Vl)),
        "Qwen3ASRForConditionalGeneration" => Some(Architecture::Text(text::TextFamily::Qwen3Asr)),
        "Qwen3MoeForCausalLM" => Some(Architecture::Text(text::TextFamily::Qwen3Moe)),
        "Qwen3VLMoeForConditionalGeneration" => {
            Some(Architecture::Text(text::TextFamily::Qwen3VlMoe))
        }
        "Qwen3OmniMoeForConditionalGeneration" => {
            Some(Architecture::Text(text::TextFamily::Qwen3OmniMoe))
        }
        "GemmaForCausalLM" => Some(Architecture::Text(text::TextFamily::Gemma)),
        "Gemma2ForCausalLM" => Some(Architecture::Text(text::TextFamily::Gemma2)),
        "Gemma3ForCausalLM" | "Gemma3ForConditionalGeneration" => {
            Some(Architecture::Gemma(gemma::GemmaFamily::Gemma3))
        }
        "Gemma3nForCausalLM" | "Gemma3nForConditionalGeneration" => {
            Some(Architecture::Gemma(gemma::GemmaFamily::Gemma3n))
        }
        "Gemma4ForCausalLM" | "Gemma4ForConditionalGeneration" => {
            Some(Architecture::Gemma(gemma::GemmaFamily::Gemma4))
        }
        "Gemma4UnifiedForCausalLM" | "Gemma4UnifiedForConditionalGeneration" => {
            Some(Architecture::Gemma(gemma::GemmaFamily::Gemma4Unified))
        }
        "Starcoder2ForCausalLM" => Some(Architecture::Text(text::TextFamily::Starcoder2)),
        "OlmoForCausalLM" | "OLMoForCausalLM" => Some(Architecture::Text(text::TextFamily::Olmo)),
        "Olmo2ForCausalLM" | "Olmo3ForCausalLM" => {
            Some(Architecture::Text(text::TextFamily::Olmo2))
        }
        "OlmoeForCausalLM" => Some(Architecture::Text(text::TextFamily::Olmoe)),
        "PanguEmbeddedForCausalLM" => Some(Architecture::Text(text::TextFamily::Pangu)),
        "SeedOssForCausalLM" => Some(Architecture::Text(text::TextFamily::SeedOss)),
        "QWenLMHeadModel" => Some(Architecture::Qwen(qwen::QwenFamily::Qwen)),
        "Qwen3NextForCausalLM" => Some(Architecture::Qwen(qwen::QwenFamily::Qwen3Next)),
        "Qwen3_5ForConditionalGeneration"
        | "Qwen3_5ForSequenceClassification"
        | "Qwen3_5ForCausalLM"
        | "Qwen3_5TextModel" => Some(Architecture::Qwen(qwen::QwenFamily::Qwen35)),
        "Qwen3_5MoeForConditionalGeneration"
        | "Qwen3_5MoeForCausalLM"
        | fish_realtime_bindings::CLASS => Some(Architecture::Qwen(qwen::QwenFamily::Qwen35Moe)),
        "Qwen4ExpForConditionalGeneration"
        | "Qwen4ExpForCausalLM"
        | "Qwen4MoeForConditionalGeneration"
        | "Qwen4MoeForCausalLM"
        | "Qwen4ForConditionalGeneration"
        | "Qwen4ForCausalLM" => Some(Architecture::Qwen(qwen::QwenFamily::Qwen4Exp)),
        "PhiForCausalLM" => Some(Architecture::Phi(phi::PhiFamily::Phi2)),
        "Phi3ForCausalLM" | "Phi4ForCausalLMV" => Some(Architecture::Phi(phi::PhiFamily::Phi3)),
        "PhiMoEForCausalLM" => Some(Architecture::Phi(phi::PhiFamily::PhiMoe)),
        "GraniteForCausalLM" | "Granite4VisionForConditionalGeneration" => {
            Some(Architecture::Granite(granite::GraniteFamily::Granite))
        }
        "GraniteMoeForCausalLM" | "GraniteMoeSharedForCausalLM" => {
            Some(Architecture::Granite(granite::GraniteFamily::GraniteMoe))
        }
        "GraniteMoeHybridForCausalLM" | "BambaForCausalLM" => {
            Some(Architecture::Granite(granite::GraniteFamily::GraniteHybrid))
        }
        "GraniteSWAForCausalLM" => Some(Architecture::Granite(granite::GraniteFamily::GraniteSwa)),
        "GraniteMoeSWAForCausalLM" => {
            Some(Architecture::Granite(granite::GraniteFamily::GraniteMoeSwa))
        }
        "Ernie4_5_ForCausalLM" | "Ernie4_5ForCausalLM" => {
            Some(Architecture::Decoder(moe_decoders::DecoderFamily::Ernie45))
        }
        "PaddleOCRVLForConditionalGeneration" => Some(Architecture::Decoder(
            moe_decoders::DecoderFamily::PaddleOcr,
        )),
        "Ernie4_5_MoeForCausalLM" => Some(Architecture::Decoder(
            moe_decoders::DecoderFamily::Ernie45Moe,
        )),
        "Lfm2ForCausalLM" | "LFM2ForCausalLM" => {
            Some(Architecture::Decoder(moe_decoders::DecoderFamily::Lfm2))
        }
        "Lfm3ForCausalLM"
        | "Lfm3VlForConditionalGeneration"
        | "Lfm3AudioForConditionalGeneration"
        | "Lfm3OmniForConditionalGeneration" => {
            Some(Architecture::Decoder(moe_decoders::DecoderFamily::Lfm3))
        }
        "Lfm2MoeForCausalLM" => Some(Architecture::Decoder(moe_decoders::DecoderFamily::Lfm2Moe)),
        "ExaoneForCausalLM" => Some(Architecture::Decoder(moe_decoders::DecoderFamily::Exaone)),
        "Exaone4ForCausalLM" | "Exaone4_5_ForConditionalGeneration" => {
            Some(Architecture::Decoder(moe_decoders::DecoderFamily::Exaone4))
        }
        "ExaoneMoEForCausalLM" | "ExaoneMoeForCausalLM" => Some(Architecture::Decoder(
            moe_decoders::DecoderFamily::ExaoneMoe,
        )),
        "MiniMaxText01ForCausalLM" | "MiniMaxM1ForCausalLM" | "MiniMaxForCausalLM" => Some(
            Architecture::Decoder(moe_decoders::DecoderFamily::Minimax01),
        ),
        "MiniMaxM2ForCausalLM" => Some(Architecture::Decoder(
            moe_decoders::DecoderFamily::MinimaxM2,
        )),
        "MiniMaxM3SparseForCausalLM"
        | "MiniMaxM3VLForCausalLM"
        | "MiniMaxM3SparseForConditionalGeneration"
        | "MiniMaxM3VLForConditionalGeneration" => Some(Architecture::Decoder(
            moe_decoders::DecoderFamily::MinimaxM3,
        )),
        "GptOssForCausalLM" => Some(Architecture::Decoder(moe_decoders::DecoderFamily::GptOss)),
        "Glm4ForCausalLM"
        | "Glm4vForConditionalGeneration"
        | "Glm46VForConditionalGeneration"
        | "GlmOcrForConditionalGeneration" => {
            Some(Architecture::Decoder(moe_decoders::DecoderFamily::Glm4))
        }
        "Glm4MoeForCausalLM"
        | "Glm4vMoeForConditionalGeneration"
        | moe_decoders::SOLAR_OPEN_CLASS => {
            Some(Architecture::Decoder(moe_decoders::DecoderFamily::Glm4Moe))
        }
        "DeepseekV2ForCausalLM"
        | "DeepseekV3ForCausalLM"
        | "KimiVLForConditionalGeneration"
        | "KimiK25ForConditionalGeneration"
        | "YoutuForCausalLM"
        | "YoutuVLForConditionalGeneration" => {
            Some(Architecture::Deepseek(deepseek::DeepseekFamily::DeepSeek2))
        }
        "DeepseekV32ForCausalLM" => {
            Some(Architecture::Deepseek(deepseek::DeepseekFamily::DeepSeek32))
        }
        "DeepseekV4ForCausalLM" => Some(Architecture::DeepseekV4),
        "DeepseekOCRForCausalLM" | "DeepseekOCR2ForCausalLM" | "UnlimitedOCRForCausalLM" => Some(
            Architecture::Deepseek(deepseek::DeepseekFamily::DeepSeek2Ocr),
        ),
        "Mistral4ForCausalLM" => Some(Architecture::Deepseek(deepseek::DeepseekFamily::Mistral4)),
        "MistralLarge4ForConditionalGeneration" => Some(Architecture::MistralLarge4),
        "Bienenelfe1ForCausalLM" | "Kolibri1ForCausalLM" => {
            Some(Architecture::Gated(gated_decoders::GatedFamily::Kolibri))
        }
        "GPT2LMHeadModel" => Some(Architecture::Gpt(gpt::GptFamily::Gpt2)),
        "RuGPT3XLForCausalLM" => Some(Architecture::Gpt(gpt::GptFamily::RuGpt3Xl)),
        "FalconForCausalLM" | "RWForCausalLM" => Some(Architecture::Gpt(gpt::GptFamily::Falcon)),
        "GPTBigCodeForCausalLM" => Some(Architecture::Gpt(gpt::GptFamily::StarCoder)),
        "CodeShellForCausalLM" => Some(Architecture::Gpt(gpt::GptFamily::CodeShell)),
        "ChatGLMModel" | "ChatGLMForConditionalGeneration" => {
            Some(Architecture::Gpt(gpt::GptFamily::ChatGlm))
        }
        "MaincoderForCausalLM" => Some(Architecture::Gpt(gpt::GptFamily::Maincoder)),
        "GrokForCausalLM" => Some(Architecture::Gpt(gpt::GptFamily::Grok)),
        "NemotronForCausalLM" => Some(Architecture::Extra(extra::ExtraFamily::Nemotron)),
        "DbrxForCausalLM" => Some(Architecture::Extra(extra::ExtraFamily::Dbrx)),
        "ArcticForCausalLM" => Some(Architecture::Extra(extra::ExtraFamily::Arctic)),
        "TalkieForCausalLM" => Some(Architecture::Extra(extra::ExtraFamily::Talkie)),
        "OpenELMForCausalLM" => Some(Architecture::Extra(extra::ExtraFamily::OpenElm)),
        "DeciLMForCausalLM" => Some(Architecture::Extra(extra::ExtraFamily::Deci)),
        "PLMForCausalLM" => Some(Architecture::Extra(extra::ExtraFamily::Plm)),
        "HrmTextForCausalLM" => Some(Architecture::Extra(extra::ExtraFamily::HrmText)),
        "OrionForCausalLM" => Some(Architecture::Gpt(gpt::GptFamily::Orion)),
        "XverseForCausalLM" => Some(Architecture::Gpt(gpt::GptFamily::Xverse)),
        "StableLmForCausalLM" => Some(Architecture::Gpt(gpt::GptFamily::StableLm)),
        "BloomForCausalLM" | "BloomModel" => Some(Architecture::Gpt(gpt::GptFamily::Bloom)),
        "MPTForCausalLM" => Some(Architecture::Gpt(gpt::GptFamily::Mpt)),
        "GPTRefactForCausalLM" => Some(Architecture::Gpt(gpt::GptFamily::Refact)),
        "BaichuanForCausalLM" | "BaiChuanForCausalLM" => {
            Some(Architecture::Gpt(gpt::GptFamily::Baichuan))
        }
        "GPTNeoXForCausalLM" => Some(Architecture::Gpt(gpt::GptFamily::NeoX)),
        "FlintForCausalLM" => Some(Architecture::Gated(gated_decoders::GatedFamily::Flint)),
        "MellumForCausalLM" => Some(Architecture::Gated(gated_decoders::GatedFamily::Mellum)),
        "AionInstructForCausalLM" | "Y2kSwaForCausalLM" | "RelicForCausalLM" => {
            Some(Architecture::Gated(gated_decoders::GatedFamily::Aion))
        }
        "LagunaForCausalLM" => Some(Architecture::Gated(gated_decoders::GatedFamily::Laguna)),
        "BailingMoeV3ForCausalLM" | "BailingMoeV3VLForConditionalGeneration" => {
            Some(Architecture::Gated(gated_decoders::GatedFamily::Ling3))
        }
        "MiMoV2FlashForCausalLM" | "MiMoV2ForCausalLM" => {
            Some(Architecture::Gated(gated_decoders::GatedFamily::MimoV2))
        }
        "MiniCPM5MoEForCausalLM" => Some(Architecture::Gated(
            gated_decoders::GatedFamily::MiniCpm5Moe,
        )),
        "DomynEdgeForCausalLM" => Some(Architecture::Gated(gated_decoders::GatedFamily::DomynEdge)),
        "Spark2_5ForCausalLM" => Some(Architecture::Gated(gated_decoders::GatedFamily::Spark25)),
        "Glm4MoeLiteForCausalLM" => Some(Architecture::Deepseek(
            deepseek::DeepseekFamily::Glm4MoeLite,
        )),
        "GlmMoeDsaForCausalLM" | "Glm5vForConditionalGeneration" => {
            Some(Architecture::Deepseek(deepseek::DeepseekFamily::GlmDsa))
        }
        "GlmLoopForConditionalGeneration" => {
            Some(Architecture::Deepseek(deepseek::DeepseekFamily::GlmLoop))
        }
        "Glm5NextForCausalLM" | "Glm5NextForConditionalGeneration" => {
            Some(Architecture::Deepseek(deepseek::DeepseekFamily::Glm5Next))
        }
        "KimiLinearModel" | "KimiLinearForCausalLM" => {
            Some(Architecture::Deepseek(deepseek::DeepseekFamily::KimiLinear))
        }
        "KimiK3ForConditionalGeneration" => {
            Some(Architecture::Deepseek(deepseek::DeepseekFamily::KimiK3))
        }
        "KimiK31ForConditionalGeneration" => {
            Some(Architecture::Deepseek(deepseek::DeepseekFamily::KimiK31))
        }
        "HunYuanDenseV1ForCausalLM" => Some(Architecture::Deepseek(
            deepseek::DeepseekFamily::HunYuanDense,
        )),
        "HunYuanMoEV1ForCausalLM" => {
            Some(Architecture::Deepseek(deepseek::DeepseekFamily::HunYuanMoe))
        }
        "MambaForCausalLM" | "MambaLMHeadModel" | "FalconMambaForCausalLM" => {
            Some(Architecture::Ssm(ssm::SsmFamily::Mamba))
        }
        "Mamba2ForCausalLM" => Some(Architecture::Ssm(ssm::SsmFamily::Mamba2)),
        "FalconH1ForCausalLM" => Some(Architecture::Ssm(ssm::SsmFamily::FalconH1)),
        "JambaForCausalLM" => Some(Architecture::Ssm(ssm::SsmFamily::Jamba)),
        "Rwkv6ForCausalLM" => Some(Architecture::Rwkv(rwkv::RwkvFamily::Rwkv6)),
        "RWKV6Qwen2ForCausalLM" => Some(Architecture::Rwkv(rwkv::RwkvFamily::Rwkv6Qwen2)),
        "Rwkv7ForCausalLM" | "RWKV7ForCausalLM" => {
            Some(Architecture::Rwkv(rwkv::RwkvFamily::Rwkv7))
        }
        "RwkvHybridForCausalLM" => Some(Architecture::Rwkv(rwkv::RwkvFamily::Arwkv7)),
        "Inkling2ForConditionalGeneration" | "Inkling2ForCausalLM" => {
            Some(Architecture::Inkling2 { looped: false })
        }
        "Inkling2LoopForConditionalGeneration" | "Inkling2LoopForCausalLM" => {
            Some(Architecture::Inkling2 { looped: true })
        }
        "ErgoForCausalLM" => Some(Architecture::Ergo),
        "RicursiveForCausalLM" => Some(Architecture::Ricursive),
        "LimiteForCausalLM" => Some(Architecture::Limite),
        "Metis16ForCausalLM" => Some(Architecture::Metis),
        "QuarkForCausalLM" => Some(Architecture::Quark),
        "ZayaForCausalLM" => Some(Architecture::Zaya1),
        _ => None,
    }
}

fn match_wrapper_fallback(top_class: &str, sub_model_type: Option<&str>) -> Option<Architecture> {
    match top_class {
        "Idefics3ForConditionalGeneration" | "SmolVLMForConditionalGeneration" => {
            Some(Architecture::Text(text::TextFamily::Llama))
        }
        "Lfm2VlForConditionalGeneration" => {
            Some(Architecture::Decoder(moe_decoders::DecoderFamily::Lfm2))
        }
        "GraniteSpeechForConditionalGeneration" | "GraniteSpeechPlusForConditionalGeneration" => {
            match sub_model_type {
                Some("granitemoehybrid" | "bamba") => {
                    Some(Architecture::Granite(granite::GraniteFamily::GraniteHybrid))
                }
                Some("granitemoe" | "granitemoeshared") => {
                    Some(Architecture::Granite(granite::GraniteFamily::GraniteMoe))
                }
                _ => Some(Architecture::Granite(granite::GraniteFamily::Granite)),
            }
        }
        "MERaLiON2ForConditionalGeneration" => Some(Architecture::Text(text::TextFamily::Gemma2)),
        _ => None,
    }
}

/// The checkpoint's config, whose bare non-finite floats (Mamba-2's `time_step_limit`) JSON has no form for.
fn read_config(dir: &Path) -> Result<Json> {
    let file = Layout::of(dir).config;
    let text =
        std::fs::read_to_string(dir.join(file)).with_context(|| format!("reading {file}"))?;
    let text = inference_nn::loaders::encode_non_finite_floats(&text);
    serde_json::from_str(&text).with_context(|| format!("parsing {file}"))
}

// Mistral's format names no class: `convert_hf_to_gguf.py --mistral-format` goes by the config's sections
fn native_architecture(config: &Json) -> Option<Architecture> {
    let has = |key: &str| config.get(key).is_some_and(|section| !section.is_null());
    (has("gdp") && has("hybrid_layer_pattern")).then_some(Architecture::NemoChonk)
}

fn architecture(dir: &Path) -> Result<Option<Architecture>> {
    let config = read_config(dir)?;
    if Layout::of(dir).is_native() {
        return Ok(native_architecture(&config));
    }
    let top_classes = config
        .get("architectures")
        .and_then(Json::as_array)
        .map(|a| a.iter().filter_map(Json::as_str).collect::<Vec<_>>())
        .unwrap_or_default();
    if let Some(arch) = top_classes.iter().find_map(|c| match_hf_class(c)) {
        if matches!(arch, Architecture::Bert(bert::BertFamily::XlmRoberta))
            && config
                .get("lora_adaptations")
                .and_then(Json::as_array)
                .is_some_and(|a| !a.is_empty())
        {
            return Ok(Some(Architecture::Bert(bert::BertFamily::JinaBertV3)));
        }
        anyhow::ensure!(
            !top_classes.contains(&fish_realtime_bindings::CLASS)
                || config.get("audio_decoder_config").is_none_or(Json::is_null),
            "of the `{}` checkpoints only Fish Realtime's, without an `audio_decoder_config`, converts to GGUF",
            fish_realtime_bindings::CLASS
        );
        // Mistral Small 4 keeps Small 3's class around a decoder of its own
        let decoder = text::sub_text_config(&config).and_then(|text| text.get("model_type"));
        if matches!(arch, Architecture::Text(text::TextFamily::Mistral3))
            && decoder.and_then(Json::as_str) == Some("mistral4")
        {
            return Ok(Some(Architecture::Deepseek(
                deepseek::DeepseekFamily::Mistral4,
            )));
        }
        return Ok(Some(arch));
    }
    // Mirrors `get_model_architecture`: unwrap sub-config `architectures` for multimodal wrappers
    // (Idefics3, SmolVLM, Lfm2Vl, GraniteSpeech, MERaLiON-2, NemotronH-Nano-VL/Omni).
    let sub = text::sub_text_config(&config);
    if let Some(sub_cfg) = sub
        && let Some(sub_classes) = sub_cfg.get("architectures").and_then(Json::as_array)
        && let Some(arch) = sub_classes
            .iter()
            .filter_map(Json::as_str)
            .find_map(match_hf_class)
    {
        return Ok(Some(arch));
    }
    let sub_mt = sub
        .and_then(|t| t.get("model_type"))
        .or_else(|| config.get("model_type"))
        .and_then(Json::as_str);
    if let Some(arch) = top_classes
        .iter()
        .find_map(|c| match_wrapper_fallback(c, sub_mt))
    {
        return Ok(Some(arch));
    }
    Ok(match sub_mt {
        Some("inkling2_loop" | "inkling2_loop_text") => {
            Some(Architecture::Inkling2 { looped: true })
        }
        Some("inkling2" | "inkling2_text") => Some(Architecture::Inkling2 { looped: false }),
        Some("deepseek_v4") => Some(Architecture::DeepseekV4),
        Some("kimi_k3") => Some(Architecture::Deepseek(deepseek::DeepseekFamily::KimiK3)),
        Some("kimi_k31") => Some(Architecture::Deepseek(deepseek::DeepseekFamily::KimiK31)),
        Some("glm5_next" | "glm5_next_text") => {
            Some(Architecture::Deepseek(deepseek::DeepseekFamily::Glm5Next))
        }
        _ => None,
    })
}

impl HfGgufSource {
    pub fn open(dir: &Path, options: &ConvertOptions) -> Result<Self> {
        let arch = architecture(dir)?.with_context(|| {
            format!(
                "`{}` is no checkpoint the GGUF converter knows (by `architectures` in config.json, or by the \
                 sections of Mistral's params.json, of which NemoChonk's are known)",
                dir.display()
            )
        })?;
        let mut checkpoint = Checkpoint::open(dir)?;
        let joint_head = dir.join(clef::HEAD_CONFIG);
        let joint_head = match joint_head.is_file() {
            true => {
                clef::drop_mtp(&mut checkpoint);
                Some(serde_json::from_str::<Json>(&std::fs::read_to_string(
                    joint_head,
                )?)?)
            }
            false => None,
        };
        // these two read their codes themselves
        if !matches!(
            arch,
            Architecture::DeepseekV4 | Architecture::Inkling2 { .. }
        ) {
            checkpoint.resolve_fp8()?;
        }
        let outtype = options
            .outtype
            .unwrap_or_else(|| checkpoint.guessed_outtype());
        let converted = match arch {
            Architecture::NemotronH(family) => {
                nemotron_h::convert(&checkpoint, family, outtype, options)?
            }
            Architecture::Bert(family) => bert::convert(&checkpoint, family, outtype, options)?,
            Architecture::Gemma(family) => gemma::convert(&checkpoint, family, outtype, options)?,
            Architecture::Text(family) => text::convert(&checkpoint, family, outtype, options)?,
            Architecture::Qwen(family) => qwen::convert(&checkpoint, family, outtype, options)?,
            Architecture::Phi(family) => phi::convert(&checkpoint, family, outtype, options)?,
            Architecture::Granite(family) => {
                granite::convert(&checkpoint, family, outtype, options)?
            }
            Architecture::Decoder(family) => {
                moe_decoders::convert(&checkpoint, family, outtype, options)?
            }
            Architecture::Deepseek(family) => {
                deepseek::convert(&checkpoint, family, outtype, options)?
            }
            Architecture::Gated(family) => {
                gated_decoders::convert(&checkpoint, family, outtype, options)?
            }
            Architecture::Gpt(family) => gpt::convert(&checkpoint, family, outtype, options)?,
            Architecture::Extra(family) => extra::convert(&checkpoint, family, outtype, options)?,
            Architecture::DeepseekV4 => deepseek_v4::convert(&checkpoint, outtype, options)?,
            Architecture::Ssm(family) => ssm::convert(&checkpoint, family, outtype, options)?,
            Architecture::Rwkv(family) => rwkv::convert(&checkpoint, family, outtype, options)?,
            Architecture::Inkling2 { looped } => {
                inkling2::convert(&checkpoint, looped, outtype, options)?
            }
            Architecture::NemoChonk => nemochonk::convert(&checkpoint, outtype, options)?,
            Architecture::Ergo => ergo::convert(&checkpoint, outtype, options)?,
            Architecture::MistralLarge4 => mistral_large4::convert(&checkpoint, outtype, options)?,
            Architecture::Ricursive => ricursive::convert(&checkpoint, outtype, options)?,
            Architecture::Limite => limite::convert(&checkpoint, outtype, options)?,
            Architecture::Metis => metis::convert(&checkpoint, outtype, options)?,
            Architecture::Quark => quark::convert(&checkpoint, outtype, options)?,
            Architecture::Zaya1 => zaya1::convert(&checkpoint, outtype, options)?,
        };
        let converted = match joint_head {
            Some(head) => {
                checkpoint.add_shard(clef::HEAD_WEIGHTS, clef::HEAD_PREFIX)?;
                clef::with_head(converted, &checkpoint, &head)?
            }
            None => converted,
        };
        let mut plans = HashMap::new();
        let mut tensor_order = Vec::new();
        let mut tensor_infos = HashMap::new();
        for emitted in converted.tensors {
            let ggml = output_type(&emitted, outtype);
            for part in emitted.parts.iter().filter(|part| !part.op.reads_codes()) {
                let dtype = checkpoint.tensor(&part.name)?.dtype;
                anyhow::ensure!(
                    !dtype.is_codes(),
                    "{}: checkpoint tensors of {dtype:?} are not converted for this architecture yet",
                    part.name
                );
            }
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
                    concat_axis1: emitted.concat_axis1,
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

    fn plan(&self, name: &str) -> Result<&TensorPlan> {
        self.plans
            .get(name)
            .with_context(|| format!("the converted GGUF has no `{name}`"))
    }

    fn bytes(&self, name: &str) -> Result<Arc<Vec<u8>>> {
        let mut last = self.last.lock().expect("converted tensor cache poisoned");
        if let Some((held, bytes)) = last.as_ref()
            && held == name
        {
            return Ok(bytes.clone());
        }
        let bytes = Arc::new(self.build(self.plan(name)?)?);
        *last = Some((name.to_string(), bytes.clone()));
        Ok(bytes)
    }

    fn build_part(&self, part: &Part, plan: &TensorPlan) -> Result<Vec<u8>> {
        let source = self.checkpoint.tensor(&part.name)?;
        let mut raw = self.checkpoint.raw(&part.name)?;
        if let PartOp::Mxfp4Blocks { scale } = &part.op {
            let scales = self.checkpoint.raw(scale)?;
            return mxfp4_blocks(&raw, &scales)
                .with_context(|| format!("packing {} for {}", part.name, plan.name));
        }
        let mut dtype = source.dtype;
        match part.op {
            PartOp::Mxfp4Blocks { .. } => unreachable!("returned above"),
            PartOp::ScaleFp8 { ref scale, block } => {
                let scales = self.checkpoint.read_f32(scale)?;
                raw = scale_fp8(&raw, &source.shape, &scales, block, 1)
                    .with_context(|| format!("scaling {} for {}", part.name, plan.name))?;
                dtype = SourceDType::F32;
            }
            PartOp::None => {}
            PartOp::RotaryPermute { heads } => {
                raw = rotary_permute(&raw, &source.shape, source.dtype.size(), heads)
                    .with_context(|| format!("permuting {} for {}", part.name, plan.name))?;
            }
            PartOp::SliceRotaryPermute { start, len, heads } => {
                let width = source.dtype.size();
                raw = slice_axis0(&raw, &source.shape, width, start, len)
                    .with_context(|| format!("slicing {} for {}", part.name, plan.name))?;
                let mut shape = source.shape.to_vec();
                shape[0] = len;
                raw = rotary_permute(&raw, &shape, width, heads)
                    .with_context(|| format!("permuting {} for {}", part.name, plan.name))?;
            }
            PartOp::SplitHalf { second } => {
                raw = split_axis1_half(&raw, &source.shape, source.dtype.size(), second)
                    .with_context(|| format!("splitting {} for {}", part.name, plan.name))?;
            }
            PartOp::SliceAxis0 { start, len } => {
                raw = slice_axis0(&raw, &source.shape, source.dtype.size(), start, len)
                    .with_context(|| format!("slicing {} for {}", part.name, plan.name))?;
            }
            PartOp::SliceAxis1 { start, len } => {
                raw = slice_axis1(&raw, &source.shape, source.dtype.size(), start, len)
                    .with_context(|| format!("slicing {} for {}", part.name, plan.name))?;
            }
            PartOp::GatherRanks { ranks, rows } => {
                raw = gather_ranks(&raw, &source.shape, ranks, rows)
                    .with_context(|| format!("regrouping {} for {}", part.name, plan.name))?;
            }
            PartOp::SwapRotaryPairs { heads, pairs } => {
                raw = swap_rotary_pairs(&raw, &source.shape, heads, pairs)
                    .with_context(|| format!("swapping {} for {}", part.name, plan.name))?;
            }
            PartOp::PadAxis0 { rows } => {
                raw = pad_axis0(&raw, &source.shape, source.dtype.size(), rows)
                    .with_context(|| format!("padding {} for {}", part.name, plan.name))?;
            }
            PartOp::SplitQkvz {
                num_k_heads,
                q_dim,
                k_dim,
                v_dim,
                z_dim,
                take_z,
            } => {
                raw = split_qkvz(
                    &raw,
                    &source.shape,
                    source.dtype.size(),
                    num_k_heads,
                    q_dim,
                    k_dim,
                    v_dim,
                    z_dim,
                    take_z,
                )
                .with_context(|| format!("splitting qkvz {} for {}", part.name, plan.name))?;
            }
            PartOp::ReorderVHeads {
                dim,
                start_offset,
                num_k_heads,
                num_v_per_k,
                head_dim,
            } => {
                raw = reorder_v_heads(
                    &raw,
                    &source.shape,
                    source.dtype.size(),
                    dim,
                    start_offset,
                    num_k_heads,
                    num_v_per_k,
                    head_dim,
                )
                .with_context(|| format!("reordering V heads {} for {}", part.name, plan.name))?;
            }
            PartOp::TransposeLast2 => {
                raw = transpose_last2(&raw, &source.shape, source.dtype.size())
                    .with_context(|| format!("transposing {} for {}", part.name, plan.name))?;
            }
            PartOp::ReshapeAndTransposeLast2 { shape } => {
                let expected: usize = shape.iter().product();
                let actual: usize = source.shape.iter().product();
                anyhow::ensure!(
                    expected == actual,
                    "reshaping {} ({:?}) to {:?} for {}",
                    part.name,
                    source.shape,
                    shape,
                    plan.name
                );
                raw = transpose_last2(&raw, &shape, source.dtype.size()).with_context(|| {
                    format!("reshaping+transposing {} for {}", part.name, plan.name)
                })?;
            }
            PartOp::TransposeLast2AndSplitHalf { second } => {
                raw = transpose_last2_and_split_half(
                    &raw,
                    &source.shape,
                    source.dtype.size(),
                    second,
                )
                .with_context(|| {
                    format!("transposing/splitting {} for {}", part.name, plan.name)
                })?;
            }
            PartOp::TransposeAndDeinterleaveAxis1 { odd } => {
                raw =
                    transpose_and_deinterleave_axis1(&raw, &source.shape, source.dtype.size(), odd)
                        .with_context(|| {
                            format!("transposing/deinterleaving {} for {}", part.name, plan.name)
                        })?;
            }
            PartOp::DeinterleaveLastAxis { odd } => {
                raw = deinterleave_last_axis(&raw, &source.shape, source.dtype.size(), odd)
                    .with_context(|| format!("deinterleaving {} for {}", part.name, plan.name))?;
            }
            PartOp::NormalToNeox {
                head_dim,
                rotary_dim,
            } => {
                raw = normal_to_neox(
                    &raw,
                    &source.shape,
                    source.dtype.size(),
                    head_dim,
                    rotary_dim,
                )
                .with_context(|| format!("normal_to_neox {} for {}", part.name, plan.name))?;
            }
            PartOp::MlaSplitKvB {
                n_head_kv,
                qk_nope_head_dim,
                v_head_dim,
                take_v,
            } => {
                raw = mla_split_kv_b(
                    &raw,
                    &source.shape,
                    source.dtype.size(),
                    n_head_kv,
                    qk_nope_head_dim,
                    v_head_dim,
                    take_v,
                )
                .with_context(|| format!("splitting kv_b_proj {} for {}", part.name, plan.name))?;
            }
            PartOp::Rwkv6Qwen2PermuteW => {
                raw = rwkv6_qwen2_permute_w(&raw, &source.shape, source.dtype.size())
                    .with_context(|| {
                        format!("permuting rwkv6qwen2 {} for {}", part.name, plan.name)
                    })?;
            }
            PartOp::DeinterleaveAxis1 => {
                raw = deinterleave_axis1(&raw, &source.shape, source.dtype.size())
                    .with_context(|| format!("deinterleaving {} for {}", part.name, plan.name))?;
            }
            PartOp::FlipAxis0AndTranspose => {
                raw = flip_axis0_and_transpose(&raw, &source.shape, source.dtype.size())
                    .with_context(|| format!("flip/transposing {} for {}", part.name, plan.name))?;
            }
        }
        if !matches!(
            plan.op,
            ValueOp::Exp
                | ValueOp::NegExp
                | ValueOp::AddOne
                | ValueOp::Sigmoid(_)
                | ValueOp::Retention { .. }
                | ValueOp::Scale(_)
                | ValueOp::Scales(_)
                | ValueOp::ScaleRows(_)
                | ValueOp::NegateSecondHalf { .. }
        ) && dtype != SourceDType::I64
            && dtype.ggml() == plan.ggml
        {
            return Ok(raw);
        }
        let mut values = decode(&raw, dtype);
        match &plan.op {
            ValueOp::Exp | ValueOp::NegExp => {
                let sign = if plan.op == ValueOp::Exp { 1.0 } else { -1.0 };
                for v in &mut values {
                    #[allow(clippy::cast_possible_truncation)]
                    let exp = f64::from(*v).exp() as f32;
                    *v = sign * exp;
                }
            }
            ValueOp::AddOne => {
                for v in &mut values {
                    *v += 1.0;
                }
            }
            ValueOp::Sigmoid(factor) => {
                for v in &mut values {
                    *v = *factor * sigmoid(*v);
                }
            }
            ValueOp::Retention { max_forget } => {
                let streams = values.len();
                let mut matrix = vec![0.0; streams * streams];
                for (stream, v) in values.iter().enumerate() {
                    matrix[stream * (streams + 1)] = 1.0 - max_forget * sigmoid(-v);
                }
                values = matrix;
            }
            ValueOp::Scale(factor) => {
                for v in &mut values {
                    *v *= *factor;
                }
            }
            ValueOp::Scales(factors) => {
                for v in &mut values {
                    *v = factors.iter().fold(*v, |v, factor| v * factor);
                }
            }
            ValueOp::ScaleRows(bands) => {
                let cols = plan.shape[1..].iter().product::<usize>().max(1);
                let mut row_start = 0usize;
                for &(row_count, factor) in bands {
                    let elem_start = row_start * cols;
                    let elem_end = (row_start + row_count) * cols;
                    anyhow::ensure!(
                        elem_end <= values.len(),
                        "{}: ScaleRows range {elem_start}..{elem_end} exceeds {} elements",
                        plan.name,
                        values.len()
                    );
                    for v in &mut values[elem_start..elem_end] {
                        *v *= factor;
                    }
                    row_start += row_count;
                }
            }
            ValueOp::NegateSecondHalf { heads } => {
                let cols = plan.shape[1];
                let head_dim = plan.shape[0] / heads;
                let half = head_dim / 2;
                for h in 0..*heads {
                    for r in half..head_dim {
                        let row = (h * head_dim + r) * cols;
                        for v in &mut values[row..row + cols] {
                            *v = -*v;
                        }
                    }
                }
            }
            ValueOp::None | ValueOp::Mxfp4 | ValueOp::Generated(_) | ValueOp::GeneratedI32(_) => {}
        }
        let mut encoded = Vec::new();
        encode(&values, plan.ggml, &mut encoded);
        Ok(encoded)
    }

    fn build(&self, plan: &TensorPlan) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        if let ValueOp::Generated(values) = &plan.op {
            encode(values, plan.ggml, &mut out);
        } else if let ValueOp::GeneratedI32(values) = &plan.op {
            out.reserve(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        } else if plan.concat_axis1 {
            anyhow::ensure!(
                plan.shape.len() == 2,
                "{}: axis-1 concat requires a 2D shape, got {:?}",
                plan.name,
                plan.shape
            );
            let rows = plan.shape[0];
            let built: Vec<Vec<u8>> = plan
                .parts
                .iter()
                .map(|part| self.build_part(part, plan))
                .collect::<Result<_>>()?;
            let row_strides: Vec<usize> = built
                .iter()
                .map(|b| {
                    anyhow::ensure!(
                        rows > 0 && b.len().is_multiple_of(rows),
                        "{}: part byte len {} not divisible by {rows} rows",
                        plan.name,
                        b.len()
                    );
                    Ok(b.len() / rows)
                })
                .collect::<Result<_>>()?;
            out.reserve(built.iter().map(Vec::len).sum());
            for r in 0..rows {
                for (b, &stride) in built.iter().zip(&row_strides) {
                    out.extend_from_slice(&b[r * stride..(r + 1) * stride]);
                }
            }
        } else {
            for part in &plan.parts {
                let encoded = self.build_part(part, plan)?;
                out.extend_from_slice(&encoded);
            }
        }
        let elements = plan.shape.iter().product::<usize>();
        let expected = match plan.ggml {
            GGML_F32 | GGML_I32 => elements * 4,
            GGML_MXFP4 => elements / MXFP4_GROUP * MXFP4_BLOCK_BYTES,
            _ => elements * 2,
        };
        anyhow::ensure!(
            out.len() == expected,
            "{}: {} bytes built for {elements} elements",
            plan.name,
            out.len()
        );
        Ok(out)
    }
}

// in torch's steps, each rounded to f32
fn sigmoid(x: f32) -> f32 {
    #[allow(clippy::cast_possible_truncation)]
    let exp = f64::from(-x).exp() as f32;
    (1.0 + exp).recip()
}

fn mxfp4_blocks(pairs: &[u8], scales: &[u8]) -> Result<Vec<u8>> {
    let (groups, rest) = pairs.as_chunks::<{ MXFP4_GROUP / 2 }>();
    anyhow::ensure!(
        rest.is_empty() && groups.len() == scales.len(),
        "{} scales for {} MXFP4 codes",
        scales.len(),
        pairs.len() * 2
    );
    let mut out = Vec::with_capacity(groups.len() * MXFP4_BLOCK_BYTES);
    for (pairs, &scale) in groups.iter().zip(scales) {
        out.push(scale);
        out.extend_from_slice(&split_nibble_pairs(pairs));
    }
    Ok(out)
}

fn slice_axis0(
    raw: &[u8],
    shape: &[usize],
    elem: usize,
    start: usize,
    len: usize,
) -> Result<Vec<u8>> {
    let rows = shape.first().copied().unwrap_or(0);
    anyhow::ensure!(
        start + len <= rows,
        "slice {start}..{} out of bounds for {rows} rows",
        start + len
    );
    let row_bytes = shape[1..].iter().product::<usize>() * elem;
    Ok(raw[start * row_bytes..(start + len) * row_bytes].to_vec())
}

fn slice_axis1(
    raw: &[u8],
    shape: &[usize],
    elem: usize,
    start: usize,
    len: usize,
) -> Result<Vec<u8>> {
    let [_, columns] = *shape else {
        anyhow::bail!("columns of a tensor of shape {shape:?}");
    };
    anyhow::ensure!(
        start + len <= columns,
        "columns {start}..{} of {columns}",
        start + len
    );
    let rows = raw.chunks_exact(columns * elem);
    Ok(rows
        .flat_map(|row| &row[start * elem..(start + len) * elem])
        .copied()
        .collect())
}

fn swap_rotary_pairs(raw: &[u8], shape: &[usize], heads: usize, pairs: usize) -> Result<Vec<u8>> {
    let rows = shape.first().copied().unwrap_or(0);
    let head_dim = rows / heads.max(1);
    anyhow::ensure!(
        rows > 0 && rows == heads * head_dim && 2 * pairs <= head_dim,
        "{pairs} pairs of {heads} heads in {rows} rows"
    );
    let row_bytes = raw.len() / rows;
    let mut out = Vec::with_capacity(raw.len());
    for row in 0..rows {
        let from = match row % head_dim < 2 * pairs {
            true => row / head_dim * head_dim + ((row % head_dim) ^ 1),
            false => row,
        };
        out.extend_from_slice(&raw[from * row_bytes..(from + 1) * row_bytes]);
    }
    Ok(out)
}

fn gather_ranks(raw: &[u8], shape: &[usize], ranks: usize, rows: [usize; 3]) -> Result<Vec<u8>> {
    anyhow::ensure!(
        shape.first() == Some(&rows.iter().sum()) && rows.iter().all(|r| r.is_multiple_of(ranks)),
        "{rows:?} rows of Q, K and V over {ranks} ranks for a weight of {shape:?}"
    );
    let row_bytes = raw.len() / shape[0];
    let rank_bytes = raw.len() / ranks;
    let mut out = Vec::with_capacity(raw.len());
    let mut start = 0;
    for rows in rows {
        let len = rows / ranks * row_bytes;
        for rank in raw.chunks_exact(rank_bytes) {
            out.extend_from_slice(&rank[start..start + len]);
        }
        start += len;
    }
    Ok(out)
}

fn pad_axis0(raw: &[u8], shape: &[usize], elem: usize, target_rows: usize) -> Result<Vec<u8>> {
    let rows = shape.first().copied().unwrap_or(0);
    anyhow::ensure!(
        target_rows >= rows,
        "pad target {target_rows} smaller than {rows} rows"
    );
    let row_bytes = shape[1..].iter().product::<usize>() * elem;
    let mut out = vec![0u8; target_rows * row_bytes];
    out[..raw.len()].copy_from_slice(raw);
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn split_qkvz(
    raw: &[u8],
    shape: &[usize],
    elem: usize,
    num_k_heads: usize,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    z_dim: usize,
    take_z: bool,
) -> Result<Vec<u8>> {
    let rows = shape.first().copied().unwrap_or(0);
    let chunk = q_dim + k_dim + v_dim + z_dim;
    anyhow::ensure!(
        rows == num_k_heads * chunk,
        "qkvz rows {rows} != {num_k_heads} * {chunk}"
    );
    let row_bytes = shape[1..].iter().product::<usize>() * elem;
    let mut out = Vec::new();
    let copy_band = |out: &mut Vec<u8>, band_start: usize, band_len: usize| {
        for g in 0..num_k_heads {
            let src_row = g * chunk + band_start;
            out.extend_from_slice(&raw[src_row * row_bytes..(src_row + band_len) * row_bytes]);
        }
    };
    if take_z {
        out.reserve(num_k_heads * z_dim * row_bytes);
        copy_band(&mut out, q_dim + k_dim + v_dim, z_dim);
    } else {
        out.reserve(num_k_heads * (q_dim + k_dim + v_dim) * row_bytes);
        copy_band(&mut out, 0, q_dim);
        copy_band(&mut out, q_dim, k_dim);
        copy_band(&mut out, q_dim + k_dim, v_dim);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn reorder_v_heads(
    raw: &[u8],
    shape: &[usize],
    elem: usize,
    dim: usize,
    start_offset: usize,
    num_k_heads: usize,
    num_v_per_k: usize,
    head_dim: usize,
) -> Result<Vec<u8>> {
    let v_total = num_k_heads * num_v_per_k * head_dim;
    if dim == 0 {
        let rows = shape.first().copied().unwrap_or(0);
        anyhow::ensure!(
            start_offset + v_total == rows,
            "V-head axis-0 reorder expects {} + {} == {rows}",
            start_offset,
            v_total
        );
        let row_bytes = shape[1..].iter().product::<usize>() * elem;
        let mut out = Vec::with_capacity(raw.len());
        out.extend_from_slice(&raw[..start_offset * row_bytes]);
        for vp in 0..num_v_per_k {
            for k in 0..num_k_heads {
                let src = start_offset + (k * num_v_per_k + vp) * head_dim;
                out.extend_from_slice(&raw[src * row_bytes..(src + head_dim) * row_bytes]);
            }
        }
        Ok(out)
    } else if dim == 1 {
        anyhow::ensure!(
            shape.len() == 2 && start_offset == 0 && shape[1] == v_total,
            "V-head axis-1 reorder expects 2D [rows, {v_total}], got {shape:?}"
        );
        let (rows, cols) = (shape[0], shape[1]);
        let head_bytes = head_dim * elem;
        let row_bytes = cols * elem;
        let mut out = Vec::with_capacity(raw.len());
        for r in 0..rows {
            let row = &raw[r * row_bytes..(r + 1) * row_bytes];
            for vp in 0..num_v_per_k {
                for k in 0..num_k_heads {
                    let src = (k * num_v_per_k + vp) * head_bytes;
                    out.extend_from_slice(&row[src..src + head_bytes]);
                }
            }
        }
        Ok(out)
    } else {
        anyhow::bail!("unsupported V-head reorder dim {dim}");
    }
}

fn transpose_last2(raw: &[u8], shape: &[usize], elem: usize) -> Result<Vec<u8>> {
    anyhow::ensure!(
        shape.len() >= 2,
        "transpose_last2 requires at least 2 dims, got {shape:?}"
    );
    let m = shape[shape.len() - 2];
    let n = shape[shape.len() - 1];
    let outer: usize = shape[..shape.len() - 2].iter().product();
    let mat_bytes = m * n * elem;
    let mut out = vec![0u8; raw.len()];
    for o in 0..outer {
        let base = o * mat_bytes;
        for i in 0..m {
            for j in 0..n {
                let src = base + (i * n + j) * elem;
                let dst = base + (j * m + i) * elem;
                out[dst..dst + elem].copy_from_slice(&raw[src..src + elem]);
            }
        }
    }
    Ok(out)
}

fn transpose_last2_and_split_half(
    raw: &[u8],
    shape: &[usize],
    elem: usize,
    second: bool,
) -> Result<Vec<u8>> {
    anyhow::ensure!(
        shape.len() == 3 && shape[2].is_multiple_of(2),
        "transpose_last2_and_split_half expects [E, H, 2*FF], got {shape:?}"
    );
    let (e, h, two_ff) = (shape[0], shape[1], shape[2]);
    let ff = two_ff / 2;
    let col_off = if second { ff } else { 0 };
    let mut out = vec![0u8; e * ff * h * elem];
    for exp in 0..e {
        for r in 0..h {
            for c in 0..ff {
                let src = ((exp * h + r) * two_ff + (col_off + c)) * elem;
                let dst = ((exp * ff + c) * h + r) * elem;
                out[dst..dst + elem].copy_from_slice(&raw[src..src + elem]);
            }
        }
    }
    Ok(out)
}

fn transpose_and_deinterleave_axis1(
    raw: &[u8],
    shape: &[usize],
    elem: usize,
    odd: bool,
) -> Result<Vec<u8>> {
    anyhow::ensure!(
        shape.len() == 3 && shape[2].is_multiple_of(2),
        "transpose_and_deinterleave_axis1 expects [outer, in, 2*ff], got {shape:?}"
    );
    let (outer, m, n2) = (shape[0], shape[1], shape[2]);
    let half = n2 / 2;
    let start = usize::from(odd);
    let mut out = vec![0u8; outer * half * m * elem];
    for o in 0..outer {
        let src_mat = o * m * n2 * elem;
        let dst_mat = o * half * m * elem;
        for i in 0..m {
            for j in 0..half {
                let src = src_mat + (i * n2 + j * 2 + start) * elem;
                let dst = dst_mat + (j * m + i) * elem;
                out[dst..dst + elem].copy_from_slice(&raw[src..src + elem]);
            }
        }
    }
    Ok(out)
}

fn deinterleave_last_axis(raw: &[u8], shape: &[usize], elem: usize, odd: bool) -> Result<Vec<u8>> {
    let last = *shape.last().context("empty shape")?;
    anyhow::ensure!(
        last.is_multiple_of(2),
        "deinterleave_last_axis requires even last dim, got {shape:?}"
    );
    let outer: usize = shape[..shape.len() - 1].iter().product();
    let half = last / 2;
    let start = usize::from(odd);
    let mut out = Vec::with_capacity(outer * half * elem);
    for o in 0..outer {
        let base = o * last * elem;
        for j in 0..half {
            let src = base + (j * 2 + start) * elem;
            out.extend_from_slice(&raw[src..src + elem]);
        }
    }
    Ok(out)
}

fn normal_to_neox(
    raw: &[u8],
    shape: &[usize],
    elem: usize,
    head_dim: usize,
    rotary_dim: usize,
) -> Result<Vec<u8>> {
    let rows = shape.first().copied().unwrap_or(0);
    anyhow::ensure!(
        head_dim > 0
            && rows.is_multiple_of(head_dim)
            && rotary_dim <= head_dim
            && rotary_dim.is_multiple_of(2),
        "normal_to_neox invalid dims: shape={shape:?}, head_dim={head_dim}, rotary_dim={rotary_dim}"
    );
    let n_heads = rows / head_dim;
    let half = rotary_dim / 2;
    let row_bytes = shape[1..].iter().product::<usize>() * elem;
    let mut out = vec![0u8; raw.len()];
    for h in 0..n_heads {
        let base = h * head_dim;
        for j in 0..half {
            let src_even = base + j * 2;
            let src_odd = base + j * 2 + 1;
            let dst_even = base + j;
            let dst_odd = base + half + j;
            out[dst_even * row_bytes..(dst_even + 1) * row_bytes]
                .copy_from_slice(&raw[src_even * row_bytes..(src_even + 1) * row_bytes]);
            out[dst_odd * row_bytes..(dst_odd + 1) * row_bytes]
                .copy_from_slice(&raw[src_odd * row_bytes..(src_odd + 1) * row_bytes]);
        }
        if rotary_dim < head_dim {
            let src_tail = (base + rotary_dim) * row_bytes;
            let tail_bytes = (head_dim - rotary_dim) * row_bytes;
            out[src_tail..src_tail + tail_bytes]
                .copy_from_slice(&raw[src_tail..src_tail + tail_bytes]);
        }
    }
    Ok(out)
}

fn mla_split_kv_b(
    raw: &[u8],
    shape: &[usize],
    elem: usize,
    n_head_kv: usize,
    qk_nope_head_dim: usize,
    v_head_dim: usize,
    take_v: bool,
) -> Result<Vec<u8>> {
    let head_rows = qk_nope_head_dim + v_head_dim;
    anyhow::ensure!(
        shape.len() == 2 && shape[0] == n_head_kv * head_rows,
        "mla_split_kv_b expects 2D [{n_head_kv} * ({qk_nope_head_dim} + {v_head_dim}), kv_lora], got {shape:?}"
    );
    let cols = shape[1];
    let head_stride = head_rows * cols * elem;
    if take_v {
        let mut out = Vec::with_capacity(n_head_kv * v_head_dim * cols * elem);
        let row_bytes = cols * elem;
        for h in 0..n_head_kv {
            let start = h * head_stride + qk_nope_head_dim * row_bytes;
            let len = v_head_dim * row_bytes;
            out.extend_from_slice(&raw[start..start + len]);
        }
        Ok(out)
    } else {
        // Take [0..qk_nope_head_dim] per head and transpose [qk_nope_head_dim, cols] -> [cols, qk_nope_head_dim].
        let mut out = vec![0u8; n_head_kv * cols * qk_nope_head_dim * elem];
        let out_head_stride = cols * qk_nope_head_dim * elem;
        for h in 0..n_head_kv {
            let src_head = h * head_stride;
            let dst_head = h * out_head_stride;
            for i in 0..qk_nope_head_dim {
                for j in 0..cols {
                    let src = src_head + (i * cols + j) * elem;
                    let dst = dst_head + (j * qk_nope_head_dim + i) * elem;
                    out[dst..dst + elem].copy_from_slice(&raw[src..src + elem]);
                }
            }
        }
        Ok(out)
    }
}

fn rwkv6_qwen2_permute_w(raw: &[u8], shape: &[usize], elem: usize) -> Result<Vec<u8>> {
    // Transpose last 2 dims first, then reorder 5 outer bands [r, k, v, w, g] -> [w, k, v, r, g].
    let transposed = transpose_last2(raw, shape, elem)?;
    anyhow::ensure!(
        transposed.len().is_multiple_of(5),
        "rwkv6_qwen2_permute_w expects byte length divisible by 5, got {}",
        transposed.len()
    );
    let band = transposed.len() / 5;
    let mut out = Vec::with_capacity(transposed.len());
    for idx in [3usize, 1, 2, 0, 4] {
        out.extend_from_slice(&transposed[idx * band..(idx + 1) * band]);
    }
    Ok(out)
}

fn deinterleave_axis1(raw: &[u8], shape: &[usize], elem: usize) -> Result<Vec<u8>> {
    anyhow::ensure!(
        shape.len() == 3 && shape[1].is_multiple_of(2),
        "deinterleave_axis1 expects 3D [E, 2*FF, H], got {shape:?}"
    );
    let (experts, rows2, cols) = (shape[0], shape[1], shape[2]);
    let half = rows2 / 2;
    let row_bytes = cols * elem;
    let exp_bytes = rows2 * row_bytes;
    let mut out = Vec::with_capacity(raw.len());
    for e in 0..experts {
        let base = e * exp_bytes;
        for start in [0usize, 1] {
            for r in 0..half {
                let src = base + (r * 2 + start) * row_bytes;
                out.extend_from_slice(&raw[src..src + row_bytes]);
            }
        }
    }
    Ok(out)
}

fn flip_axis0_and_transpose(raw: &[u8], shape: &[usize], elem: usize) -> Result<Vec<u8>> {
    anyhow::ensure!(
        shape.len() == 2,
        "flip_axis0_and_transpose expects 2D [W, C], got {shape:?}"
    );
    let (w, c) = (shape[0], shape[1]);
    let mut out = vec![0u8; raw.len()];
    for i in 0..w {
        let src_row = w - 1 - i;
        for j in 0..c {
            let src = (src_row * c + j) * elem;
            let dst = (j * w + i) * elem;
            out[dst..dst + elem].copy_from_slice(&raw[src..src + elem]);
        }
    }
    Ok(out)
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
        SourceDType::I32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b) as f32)
            .collect(),
        SourceDType::I64 => raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b) as f32)
            .collect(),
        SourceDType::F8E4M3 | SourceDType::I8 | SourceDType::F8E8M0 | SourceDType::U8 => {
            unreachable!("codes are read with their scales")
        }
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
        let slice = offset > 0 || buf.len() < self.header.tensor_infos[name].shape.elem_count();
        let bytes = if slice {
            self.bytes(name)
        } else {
            self.plan(name)
                .and_then(|plan| self.build(plan))
                .map(Arc::new)
        };
        let bytes = bytes.map_err(inference_tensor::Error::msg)?;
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

    #[test]
    fn slice_axis0_extracts_row_range() {
        let raw = (0u8..12).collect::<Vec<_>>();
        assert_eq!(
            slice_axis0(&raw, &[4, 3], 1, 1, 2).unwrap(),
            vec![3, 4, 5, 6, 7, 8]
        );
    }

    #[test]
    fn slice_axis1_extracts_columns() {
        let raw = (0u8..12).collect::<Vec<_>>();
        assert_eq!(
            slice_axis1(&raw, &[3, 2], 2, 1, 1).unwrap(),
            vec![2, 3, 6, 7, 10, 11]
        );
    }

    #[test]
    fn swap_rotary_pairs_leaves_the_unrotated_rows() {
        let raw = (0u8..12).collect::<Vec<_>>();
        assert_eq!(
            swap_rotary_pairs(&raw, &[12, 1], 2, 2).unwrap(),
            vec![1, 0, 3, 2, 4, 5, 7, 6, 9, 8, 10, 11]
        );
    }

    #[test]
    fn pad_axis0_zero_pads_rows() {
        let raw = vec![1u8, 2, 3, 4];
        assert_eq!(
            pad_axis0(&raw, &[2, 2], 1, 4).unwrap(),
            vec![1, 2, 3, 4, 0, 0, 0, 0]
        );
    }

    #[test]
    fn split_qkvz_deinterleaves_per_head_blocks() {
        // 2 k-heads, each block has q(1), k(1), v(2), z(2) rows of 1 byte
        let raw = (0u8..12).collect::<Vec<_>>();
        let qkv = split_qkvz(&raw, &[12, 1], 1, 2, 1, 1, 2, 2, false).unwrap();
        let z = split_qkvz(&raw, &[12, 1], 1, 2, 1, 1, 2, 2, true).unwrap();
        // q: [0, 6], k: [1, 7], v: [2, 3, 8, 9]; z: [4, 5, 10, 11]
        assert_eq!(qkv, vec![0, 6, 1, 7, 2, 3, 8, 9]);
        assert_eq!(z, vec![4, 5, 10, 11]);
    }

    #[test]
    fn reorder_v_heads_reorders_axis0_with_prefix_and_axis1() {
        // axis 0: 2 prefix rows [100, 101], then k=2, v_per_k=2, head_dim=1 -> [0, 1, 2, 3] becomes [0, 2, 1, 3]
        let raw0 = vec![100u8, 101, 0, 1, 2, 3];
        let out0 = reorder_v_heads(&raw0, &[6, 1], 1, 0, 2, 2, 2, 1).unwrap();
        assert_eq!(out0, vec![100, 101, 0, 2, 1, 3]);
        // axis 1: 2 rows of 4 cols, k=2, v_per_k=2, head_dim=1
        let raw1 = vec![0u8, 1, 2, 3, 4, 5, 6, 7];
        let out1 = reorder_v_heads(&raw1, &[2, 4], 1, 1, 0, 2, 2, 1).unwrap();
        assert_eq!(out1, vec![0, 2, 1, 3, 4, 6, 5, 7]);
    }

    #[test]
    fn transpose_last2_transposes_each_matrix_slice() {
        // [outer=2, m=2, n=3], 1 byte per element
        let raw = (0u8..12).collect::<Vec<_>>();
        let out = transpose_last2(&raw, &[2, 2, 3], 1).unwrap();
        assert_eq!(out, vec![0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11]);
    }

    #[test]
    fn transpose_last2_and_split_half_splits_packed_experts() {
        // [E=1, H=2, 2*FF=4]: [[0,1,2,3], [4,5,6,7]] -> first [[0,4],[1,5]], second [[2,6],[3,7]]
        let raw = (0u8..8).collect::<Vec<_>>();
        assert_eq!(
            transpose_last2_and_split_half(&raw, &[1, 2, 4], 1, false).unwrap(),
            vec![0, 4, 1, 5]
        );
        assert_eq!(
            transpose_last2_and_split_half(&raw, &[1, 2, 4], 1, true).unwrap(),
            vec![2, 6, 3, 7]
        );
    }

    #[test]
    fn transpose_and_deinterleave_axis1_splits_even_and_odd_columns() {
        // [outer=1, in=2, 2*ff=4] -> two [1, 2, 2] matrices
        let raw = vec![0u8, 1, 2, 3, 4, 5, 6, 7];
        let even = transpose_and_deinterleave_axis1(&raw, &[1, 2, 4], 1, false).unwrap();
        let odd = transpose_and_deinterleave_axis1(&raw, &[1, 2, 4], 1, true).unwrap();
        assert_eq!(even, vec![0, 4, 2, 6]);
        assert_eq!(odd, vec![1, 5, 3, 7]);
    }

    #[test]
    fn the_guessed_type_is_the_first_half_precision_matrixs() -> Result<()> {
        use inference_tensor::{DType, Device, Tensor};

        let guess = |dtypes: &[(DType, usize)]| -> Result<FloatType> {
            let dir = tempfile::tempdir()?;
            std::fs::write(dir.path().join("config.json"), "{}")?;
            let mut tensors = HashMap::new();
            for (index, &(dtype, rank)) in dtypes.iter().enumerate() {
                let tensor = Tensor::zeros(vec![2; rank], dtype, &Device::Cpu)?;
                tensors.insert(format!("{index}.weight"), tensor);
            }
            inference_tensor::safetensors::save(&tensors, dir.path().join("model.safetensors"))?;
            Ok(Checkpoint::open(dir.path())?.guessed_outtype())
        };
        let (single, half, brain) = (DType::F32, DType::F16, DType::BF16);
        assert_eq!(
            guess(&[(single, 2), (brain, 2)])?.file_type(),
            FILE_TYPE_BF16
        );
        assert_eq!(guess(&[(brain, 1), (half, 2)])?.file_type(), FILE_TYPE_F16);
        assert_eq!(
            guess(&[(single, 2), (brain, 1)])?.file_type(),
            FILE_TYPE_F16
        );
        Ok(())
    }

    #[test]
    fn deinterleave_last_axis_splits_even_and_odd_entries() {
        let raw = (0u8..8).collect::<Vec<_>>();
        let even = deinterleave_last_axis(&raw, &[2, 4], 1, false).unwrap();
        let odd = deinterleave_last_axis(&raw, &[2, 4], 1, true).unwrap();
        assert_eq!(even, vec![0, 2, 4, 6]);
        assert_eq!(odd, vec![1, 3, 5, 7]);
    }

    #[test]
    fn normal_to_neox_deinterleaves_rotary_prefix_and_keeps_tail() {
        // 2 heads of head_dim=6, rotary_dim=4: [e0 o0 e1 o1 t0 t1] -> [e0 e1 o0 o1 t0 t1]
        let raw = (0u8..12).collect::<Vec<_>>();
        let out = normal_to_neox(&raw, &[12, 1], 1, 6, 4).unwrap();
        assert_eq!(out, vec![0, 2, 1, 3, 4, 5, 6, 8, 7, 9, 10, 11]);
    }

    #[test]
    fn mla_split_kv_b_splits_and_transposes_k_while_keeping_v() {
        // 2 heads, qk_nope=2, v=1, kv_lora=2 -> input [6, 2]
        // Head 0 rows: k=[0,1; 2,3], v=[4,5]; Head 1 rows: k=[6,7; 8,9], v=[10,11]
        let raw = (0u8..12).collect::<Vec<_>>();
        let k_b = mla_split_kv_b(&raw, &[6, 2], 1, 2, 2, 1, false).unwrap();
        let v_b = mla_split_kv_b(&raw, &[6, 2], 1, 2, 2, 1, true).unwrap();
        // k_b transposed per head: [0,2, 1,3] and [6,8, 7,9]
        assert_eq!(k_b, vec![0, 2, 1, 3, 6, 8, 7, 9]);
        assert_eq!(v_b, vec![4, 5, 10, 11]);
    }

    #[test]
    fn rwkv6_qwen2_permute_w_transposes_and_reorders_five_bands() {
        // [5, 1, 2] -> transpose last2 -> [5, 2, 1] -> reorder [3, 1, 2, 0, 4]
        let raw = (0u8..10).collect::<Vec<_>>();
        let out = rwkv6_qwen2_permute_w(&raw, &[5, 1, 2], 1).unwrap();
        assert_eq!(out, vec![6, 7, 2, 3, 4, 5, 0, 1, 8, 9]);
    }

    #[test]
    fn deinterleave_axis1_groups_even_then_odd_rows_per_expert() {
        // [E=1, 2*FF=4, H=2]: rows [0,1], [2,3], [4,5], [6,7] -> even [0,1,4,5], odd [2,3,6,7]
        let raw = (0u8..8).collect::<Vec<_>>();
        let out = deinterleave_axis1(&raw, &[1, 4, 2], 1).unwrap();
        assert_eq!(out, vec![0, 1, 4, 5, 2, 3, 6, 7]);
    }

    #[test]
    fn flip_axis0_and_transpose_reverses_lags_and_transposes() {
        // [W=3, C=2]: [[0,1],[2,3],[4,5]] -> flip [[4,5],[2,3],[0,1]] -> T [[4,2,0],[5,3,1]]
        let raw = (0u8..6).collect::<Vec<_>>();
        let out = flip_axis0_and_transpose(&raw, &[3, 2], 1).unwrap();
        assert_eq!(out, vec![4, 2, 0, 5, 3, 1]);
    }
}
