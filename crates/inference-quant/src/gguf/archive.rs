use std::{
    borrow::Cow,
    collections::{HashMap, HashSet, hash_map::Entry},
    fs::File,
    mem::{align_of, size_of},
    ops::Range,
    path::{Path, PathBuf},
};

use byteorder::{BigEndian, ByteOrder, LittleEndian};
use half::{bf16, f16};
use inference_tensor::{
    Device, Error, Result,
    quantized::{
        GgmlDType, QStorage, QTensor,
        gguf_file::{Header, Value, drop_padding_dims},
        k_quants::{
            BlockQ2K, BlockQ3K, BlockQ4_0, BlockQ4_1, BlockQ4K, BlockQ5_0, BlockQ5_1, BlockQ5K,
            BlockQ6K, BlockQ8_0, BlockQ8_1, BlockQ8K,
        },
    },
};
use memmap2::{Mmap, MmapOptions};

use super::{convert, kernel::GgufType, repack};

pub(crate) const DEFAULT_ALIGNMENT: usize = 32;
// an MTP head file's keys that describe the model it extends
const BLOCK_COUNT_SUFFIX: &str = ".block_count";
const NEXTN_KEY: &str = ".nextn_";
const BLOCK_TENSOR_PREFIX: &str = "blk.";
const NEXTN_PREDICT_LAYERS_SUFFIX: &str = ".nextn_predict_layers";
// a head file over a reduced vocabulary: its own LM head, and the target id of each row
const OUTPUT_HEAD: &str = "output.weight";
const D2T: &str = "d2t";
const MAX_STRING_LENGTH: u64 = 1 << 30;
const MAX_ARRAY_ELEMENTS: u64 = 1 << 30;
// GGML stops at 4; ComfyUI-GGUF keeps a 3D conv at its 5-dim shape, and the cap only bounds a crafted header
const MAX_TENSOR_DIMS: u32 = 8;
const MAX_VALUE_DEPTH: usize = 64;
const SPLIT_NO: &str = "split.no";
const SPLIT_COUNT: &str = "split.count";
const SPLIT_TENSORS_COUNT: &str = "split.tensors.count";
const GENERAL_ALIGNMENT: &str = "general.alignment";
const GENERAL_TYPE: &str = "general.type";
const GENERAL_PREFIX: &str = "general.";
const SPLIT_PREFIX: &str = "split.";
const NGRAM_TABLE: &str = "per_layer_token_embd.weight";
const MMPROJ_TYPE: &str = "mmproj";
/// `general.type` of a GGUF holding replacements for some of a model's tensors, listed with the model it overlays.
pub const OVERLAY_GGUF_TYPE: &str = "tensor-overlay";
// Older converters wrote this type, or none at all with the clip architecture; llama.cpp loads either
const CLIP_VISION_TYPE: &str = "clip-vision";
const GENERAL_ARCHITECTURE: &str = "general.architecture";
const ADAPTER_TYPE: &str = "adapter";
const CLIP_ARCHITECTURE: &str = "clip";
// an untyped clip archive is a projector only if it names one; a bare text CLIP is not
const CLIP_PROJECTOR_TYPE: &str = "clip.projector_type";
/// The projector type a safetensors component reports: towers under the checkpoint's own tensor names.
pub const CHECKPOINT_PROJECTOR: &str = "checkpoint";
const SAFETENSORS_EXTENSION: &str = "safetensors";
// ggml's type ids of the float dtypes a checkpoint stores
const GGML_F32: u32 = 0;
const GGML_F16: u32 = 1;
const GGML_BF16: u32 = 30;
const GGML_I2_S: u32 = 36;
const GGML_IQ4_KS_R16: u32 = 345;
// ik_llama.cpp's NVFP4 and F8_E4M3 with an f32 scale before each row, or before every 128 values
pub(super) const GGML_NVFP4_KS: u32 = 168;
pub(super) const GGML_F8_E4M3_KS: u32 = 169;
pub(super) const GGML_F8_E4M3_B128: u32 = 170;
// files with this key store trellis types under ids that are other types' elsewhere
const TRELLIS_STATE_BITS: &str = "agention.trellis.state_bits";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufEndian {
    Little,
    Big,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufVersion {
    V1,
    V2,
    V3,
}

impl GgufVersion {
    const fn length_prefix_size(self) -> usize {
        match self {
            Self::V1 => 4,
            Self::V2 | Self::V3 => 8,
        }
    }
}

const F32_ROW_META_BYTES: usize = 4;
const F16_ROW_META_BYTES: usize = 2;
const KT_TAIL_BLOCK: usize = 32;
// Per 32-element tail sub-block: IQ3_KT 8 index bytes and 4 sign bytes (plus a nibble scale), IQ4_KT 16 bytes
const KT3_TAIL_BYTES: usize = 12;
const KT4_TAIL_BYTES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GgufDType(u32);

impl GgufDType {
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u32 {
        self.0
    }

    pub const fn name(self) -> &'static str {
        match self.0 {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            6 => "Q5_0",
            7 => "Q5_1",
            8 => "Q8_0",
            9 => "Q8_1",
            10 => "Q2_K",
            11 => "Q3_K",
            12 => "Q4_K",
            13 => "Q5_K",
            14 => "Q6_K",
            15 => "Q8_K",
            16 => "IQ2_XXS",
            17 => "IQ2_XS",
            18 => "IQ3_XXS",
            19 => "IQ1_S",
            20 => "IQ4_NL",
            21 => "IQ3_S",
            22 => "IQ2_S",
            23 => "IQ4_XS",
            24 => "I8",
            25 => "I16",
            26 => "I32",
            27 => "I64",
            28 => "F64",
            29 => "IQ1_M",
            30 => "BF16",
            34 => "TQ1_0",
            35 => "TQ2_0",
            GGML_I2_S => "I2_S",
            39 => "MXFP4",
            40 => "NVFP4",
            41 => "Q1_0",
            42 => "Q2_0",
            43 => "F8_E4M3",
            133 => "Q6_0",
            134 => "IQ1_BN",
            135 => "IQ2_BN",
            137 => "IQ2_K",
            138 => "IQ3_K",
            139 => "IQ4_K",
            140 => "IQ5_K",
            141 => "IQ6_K",
            142 => "PQ2_0",
            143 => "PTQ1_0",
            144 => "IQ4_KS",
            145 => "IQ2_KS",
            146 => "IQ4_KSS",
            152 => "IQ5_KS",
            156 => "IQ3_KS",
            157 => "IQ2_KL",
            153 => "IQ2_KT",
            154 => "IQ3_KT",
            155 => "IQ4_KT",
            158 => "IQ1_KT",
            159 => "Q1_0_G128_R8",
            160 => "PQ2_0_R8",
            161 => "PTQ1_0_R8",
            162 => "TQK6",
            163 => "TQK7",
            164 => "TQ2_T",
            165 => "TQP5",
            166 => "TQP6",
            167 => "TQP7",
            GGML_NVFP4_KS => "NVFP4_KS",
            GGML_F8_E4M3_KS => "F8_E4M3_KS",
            GGML_F8_E4M3_B128 => "F8_E4M3_B128",
            171 => "IQ4_NT",
            172 => "IQ3_NT",
            202 => "Q4_0_R8",
            206 => "Q5_0_R4",
            208 => "Q8_0_R8",
            210 => "Q2_K_R4",
            211 => "Q3_K_R4",
            212 => "Q4_K_R4",
            213 => "Q5_K_R4",
            214 => "Q6_K_R4",
            216 => "IQ2_XXS_R4",
            217 => "IQ2_XS_R4",
            218 => "IQ3_XXS_R4",
            219 => "IQ1_S_R4",
            220 => "IQ4_NL_R4",
            221 => "IQ3_S_R4",
            222 => "IQ2_S_R4",
            223 => "IQ4_XS_R8",
            229 => "IQ1_M_R4",
            230 => "BF16_R16",
            233 => "Q6_0_R4",
            335 => "IQ2_BN_R4",
            337 => "IQ2_K_R4",
            338 => "IQ3_K_R4",
            339 => "IQ4_K_R4",
            340 => "IQ5_K_R4",
            344 => "IQ4_KS_R4",
            GGML_IQ4_KS_R16 => "IQ4_KS_R16",
            346 => "IQ3_KS_R16",
            347 => "IQ5_KS_R16",
            352 => "IQ5_KS_R4",
            354 => "Q2_0_R8",
            353 => "MXFP4_R8",
            396 => "Q8_0_R16",
            397 => "Q8_K_R16",
            398 => "Q8_KV_R8",
            399 => "Q8_K_R8",
            _ => "UNKNOWN",
        }
    }

    // the id ik_llama.cpp gives a type of a file with `TRELLIS_STATE_BITS`
    const fn trellis(self) -> Self {
        Self(match self.0 {
            144 => 164,
            145 => 162,
            146 => 163,
            147 => 165,
            148 => 166,
            149 => 167,
            other => other,
        })
    }

    /// The base type a CPU-repacked (`_R4` / `_R8`) type interleaves, which it is sized and loaded as.
    pub const fn repacked_base(self) -> Option<Self> {
        match repack::repacked(self.0) {
            Some(ty) => Some(Self(ty.base)),
            None => None,
        }
    }

    // ik_llama.cpp's CPU-repacked types without an inverse here (IQ1_S_R4 / IQ1_M_R4 are their own quantizations)
    pub const fn is_unsupported_repack(self) -> bool {
        matches!(self.0, 219 | 229 | 346 | 396..=399)
    }

    /// The type a tensor of this stored type is read as, by the length of its rows.
    pub const fn loaded_as(self, cols: usize) -> Self {
        if let Some(id) = convert::loaded_as(self.0, cols) {
            return Self(id);
        }
        let plain = match self.repacked_base() {
            Some(base) => base,
            None => self,
        };
        match convert::loaded_as(plain.0, cols) {
            Some(id) => Self(id),
            None => plain,
        }
    }

    const fn sized_as(self) -> u32 {
        match self.repacked_base() {
            // rows of whole 32-value blocks, where IQ4_KS's are of 256
            Some(_) if self.0 == GGML_IQ4_KS_R16 => self.0,
            Some(base) => base.0,
            None => self.0,
        }
    }

    pub const fn block_size(self) -> Option<usize> {
        match self.sized_as() {
            0 | 1 | 24..=28 | 30 | 43 | GGML_F8_E4M3_KS => Some(1),
            2 | 3 | 6..=9 | 20 | 39 | 133 | GGML_IQ4_KS_R16 => Some(32),
            40 | 42 | 134 | 135 | GGML_NVFP4_KS => Some(64),
            GGML_I2_S | 41 | 142 | 143 | 162..=167 | GGML_F8_E4M3_B128 => Some(128),
            10..=19 | 21..=23 | 29 | 34 | 35 | 137..=141 | 144..=146 | 152..=158 => Some(256),
            _ => None,
        }
    }

    pub const fn type_size(self) -> Option<usize> {
        match self.sized_as() {
            0 => Some(4),
            1 => Some(2),
            2 => Some(18),
            3 => Some(20),
            6 => Some(22),
            7 => Some(24),
            8 => Some(34),
            9 => Some(36),
            10 => Some(84),
            11 => Some(110),
            12 => Some(144),
            13 => Some(176),
            14 => Some(210),
            15 => Some(292),
            16 => Some(66),
            17 => Some(74),
            18 => Some(98),
            19 => Some(50),
            20 => Some(18),
            21 => Some(110),
            22 => Some(82),
            23 => Some(136),
            24 | 43 | GGML_F8_E4M3_KS => Some(1),
            25 | 30 => Some(2),
            26 => Some(4),
            27 | 28 => Some(8),
            29 => Some(56),
            34 => Some(54),
            35 => Some(66),
            GGML_I2_S => Some(32),
            39 => Some(17),
            40 | GGML_NVFP4_KS => Some(36),
            GGML_F8_E4M3_B128 => Some(132),
            41 | 42 => Some(18),
            133 => Some(26),
            134 => Some(13),
            135 => Some(16),
            137 => Some(76),
            138 => Some(110),
            139 => Some(144),
            140 => Some(176),
            141 => Some(212),
            142 => Some(34),
            143 => Some(28),
            144 => Some(136),
            145 => Some(70),
            146 => Some(128),
            152 => Some(168),
            156 => Some(102),
            157 => Some(86),
            153 => Some(68),
            154 => Some(100),
            155 => Some(128),
            158 => Some(56),
            162 => Some(26),
            163 => Some(30),
            164 => Some(34),
            165 => Some(42),
            166 => Some(50),
            167 => Some(58),
            GGML_IQ4_KS_R16 => Some(17),
            _ => None,
        }
    }

    // ik_llama.cpp's trellis and `_KS` / `_KSS` / `_KL` types start each row with an f32 or f16 scale
    pub const fn row_meta_size(self) -> usize {
        match self.sized_as() {
            135 | 144 | 146 | 152..=155 | 158 | GGML_NVFP4_KS | GGML_IQ4_KS_R16 => {
                F32_ROW_META_BYTES
            }
            // the scale, then padding
            GGML_F8_E4M3_KS => 16,
            134 | 145 | 156 | 157 => F16_ROW_META_BYTES,
            _ => 0,
        }
    }

    // bytes after a tensor's last row
    const fn tensor_tail(self) -> usize {
        match self.0 {
            GGML_I2_S => convert::I2_S_TAIL,
            _ => 0,
        }
    }

    // IQ3_KT and IQ4_KT rows may end in 32-element sub-blocks after the whole blocks
    const fn has_kt_tail(self) -> bool {
        matches!(self.0, 154 | 155)
    }

    /// Bytes per row of `ne0` elements (`ggml_row_size`), if `ne0` is a valid row length for this type.
    pub fn row_size(self, ne0: usize) -> Option<usize> {
        let (block_size, type_size) = (self.block_size()?, self.type_size()?);
        if self.has_kt_tail() {
            if !ne0.is_multiple_of(KT_TAIL_BLOCK) {
                return None;
            }
            let tails = (ne0 % block_size) / KT_TAIL_BLOCK;
            let tail_bytes = if self.0 == 154 {
                tails.div_ceil(2) + KT3_TAIL_BYTES * tails
            } else {
                KT4_TAIL_BYTES * tails
            };
            let bytes = self.row_meta_size() + ne0 / block_size * type_size + tail_bytes;
            return Some(bytes.next_multiple_of(F32_ROW_META_BYTES));
        }
        ne0.is_multiple_of(block_size)
            .then(|| self.row_meta_size() + ne0 / block_size * type_size)
    }

    /// The type our kernels read this as: Candle's, or one we keep as raw ggml blocks.
    pub fn gguf_type(self) -> Option<GgufType> {
        match self.candle_dtype() {
            Ok(dtype) => Some(dtype.into()),
            Err(_) => GgufType::raw_from_id(self.0),
        }
    }

    pub fn candle_dtype(self) -> Result<GgmlDType> {
        let dtype = match self.0 {
            0 => GgmlDType::F32,
            1 => GgmlDType::F16,
            2 => GgmlDType::Q4_0,
            3 => GgmlDType::Q4_1,
            6 => GgmlDType::Q5_0,
            7 => GgmlDType::Q5_1,
            8 => GgmlDType::Q8_0,
            9 => GgmlDType::Q8_1,
            10 => GgmlDType::Q2K,
            11 => GgmlDType::Q3K,
            12 => GgmlDType::Q4K,
            13 => GgmlDType::Q5K,
            14 => GgmlDType::Q6K,
            15 => GgmlDType::Q8K,
            30 => GgmlDType::BF16,
            raw => inference_tensor::bail!("GGUF dtype {raw} is not supported by Candle"),
        };
        Ok(dtype)
    }

    fn tensor_byte_len(self, name: &str, shape: &[usize]) -> Result<Option<usize>> {
        let Some(block_size) = self.block_size() else {
            return Ok(None);
        };
        let ne0 = shape.last().copied().unwrap_or(1);
        let Some(row_bytes) = self.row_size(ne0) else {
            inference_tensor::bail!(
                "GGUF tensor `{name}` has {ne0} elements per row, not a whole row of dtype {} (block size {block_size})",
                self.0
            );
        };
        let elem_count = checked_elem_count(name, shape)?;
        let rows = elem_count.checked_div(ne0).unwrap_or(0);
        let bytes = rows
            .checked_mul(row_bytes)
            .and_then(|bytes| bytes.checked_add(self.tensor_tail()))
            .ok_or_else(|| Error::msg(format!("byte size overflow for GGUF tensor `{name}`")))?;
        Ok(Some(bytes))
    }
}

#[derive(Clone, Debug)]
pub struct GgufShardInfo {
    path: PathBuf,
    version: GgufVersion,
    endian: GgufEndian,
    alignment: usize,
    tensor_data_offset: usize,
    file_len: usize,
}

impl GgufShardInfo {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub const fn version(&self) -> GgufVersion {
        self.version
    }

    pub const fn endian(&self) -> GgufEndian {
        self.endian
    }

    pub const fn alignment(&self) -> usize {
        self.alignment
    }

    pub const fn tensor_data_offset(&self) -> usize {
        self.tensor_data_offset
    }

    pub const fn file_len(&self) -> usize {
        self.file_len
    }
}

#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    name: String,
    shape: Vec<usize>,
    dtype: GgufDType,
    shard_index: usize,
    relative_offset: u64,
    data_range: Option<Range<usize>>,
    storage_range: Range<usize>,
    // differs from `dtype` for a CPU-repacked tensor or one of a type that converts, which every read does
    stored_dtype: GgufDType,
}

impl GgufTensorInfo {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub const fn dtype(&self) -> GgufDType {
        self.dtype
    }

    /// The dtype as written in the file, which differs from `dtype` where reading converts it.
    pub const fn stored_dtype(&self) -> GgufDType {
        self.stored_dtype
    }

    pub const fn shard_index(&self) -> usize {
        self.shard_index
    }

    pub const fn relative_offset(&self) -> u64 {
        self.relative_offset
    }

    pub fn data_range(&self) -> Option<Range<usize>> {
        self.data_range.clone()
    }

    pub fn storage_range(&self) -> Range<usize> {
        self.storage_range.clone()
    }

    pub fn elem_count(&self) -> Result<usize> {
        checked_elem_count(&self.name, &self.shape)
    }

    pub fn byte_len(&self) -> Option<usize> {
        self.data_range.as_ref().map(Range::len)
    }

    /// The bytes the tensor is read as, or why it has none.
    pub fn exact_byte_len(&self) -> Result<usize> {
        if self.data_range.is_some()
            && let Some(len) = self.dtype.tensor_byte_len(&self.name, &self.shape)?
        {
            return Ok(len);
        }
        let dtype = self.stored_dtype;
        if dtype.is_unsupported_repack() {
            inference_tensor::bail!(
                "GGUF tensor `{}` uses ik_llama.cpp CPU-repacked type {}, which is not supported; use the non-repacked GGUF",
                self.name,
                dtype.name()
            );
        }
        inference_tensor::bail!(
            "cannot determine the exact byte length of GGUF tensor `{}` with dtype {} ({})",
            self.name,
            dtype.raw(),
            dtype.name()
        )
    }
}

/// A tensor's bytes: borrowed from the mapping, or owned when reading converted them.
#[derive(Clone, Debug)]
pub struct GgufTensorData<'a> {
    info: &'a GgufTensorInfo,
    bytes: Cow<'a, [u8]>,
}

impl<'a> GgufTensorData<'a> {
    pub const fn info(&self) -> &'a GgufTensorInfo {
        self.info
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn into_bytes(self) -> Cow<'a, [u8]> {
        self.bytes
    }
}

impl AsRef<[u8]> for GgufTensorData<'_> {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

// a model's first block, which a file holding only its MTP head leaves out
const FIRST_BLOCK: usize = 0;

// A file holding only a built-in MTP head: `nextn` metadata, no split keys and no first block
fn is_mtp_head(shard: &ParsedShard) -> bool {
    !shard.metadata.contains_key(SPLIT_NO)
        && !shard.metadata.contains_key(SPLIT_COUNT)
        && shard
            .metadata
            .keys()
            .any(|key| key.ends_with(NEXTN_PREDICT_LAYERS_SUFFIX))
        && !shard
            .tensors
            .iter()
            .any(|tensor| block_index(&tensor.name) == Some(FIRST_BLOCK))
}

fn block_index(name: &str) -> Option<usize> {
    let (block, _) = name.strip_prefix(BLOCK_TENSOR_PREFIX)?.split_once('.')?;
    block.parse().ok()
}

// A file holding only a model's n-gram table, which ik_llama.cpp takes as `--ngram-file`
fn is_ngram_table(shard: &ParsedShard) -> bool {
    !shard.metadata.contains_key(SPLIT_NO)
        && shard.tensors.len() == 1
        && shard.tensors[0].name == NGRAM_TABLE
}

fn is_overlay(shard: &ParsedShard) -> bool {
    shard
        .metadata
        .get(GENERAL_TYPE)
        .and_then(|value| value.to_string().ok())
        .is_some_and(|ty| ty == OVERLAY_GGUF_TYPE)
}

fn owned_paths(paths: impl IntoIterator<Item = impl AsRef<Path>>) -> Vec<PathBuf> {
    paths
        .into_iter()
        .map(|path| path.as_ref().to_path_buf())
        .collect()
}

fn parse_shards(paths: Vec<PathBuf>) -> Result<Vec<ParsedShard>> {
    paths
        .into_iter()
        .map(|path| {
            let file = File::open(&path)
                .map_err(Error::wrap)
                .map_err(|err| err.with_path(&path))?;
            // The mapping is read-only and remains owned by the archive.
            let mmap = unsafe { MmapOptions::new().map(&file) }
                .map_err(Error::wrap)
                .map_err(|err| err.with_path(&path))?;
            ParsedShard::parse(path.clone(), mmap).map_err(|err| err.with_path(&path))
        })
        .collect()
}

pub struct GgufArchive {
    mappings: Vec<Mmap>,
    shards: Vec<GgufShardInfo>,
    metadata: HashMap<String, Value>,
    tensors: HashMap<String, GgufTensorInfo>,
}

impl std::fmt::Debug for GgufArchive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufArchive")
            .field("shards", &self.shards)
            .field("metadata", &self.metadata)
            .field("tensors", &self.tensors)
            .finish_non_exhaustive()
    }
}

impl GgufArchive {
    pub fn open<I, P>(paths: I) -> Result<Self>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        Self::open_shards(parse_shards(owned_paths(paths))?)
    }

    fn open_shards(parsed: Vec<ParsedShard>) -> Result<Self> {
        let (overlays, parsed): (Vec<_>, Vec<_>) = if parsed.len() > 1 {
            parsed.into_iter().partition(is_overlay)
        } else {
            (Vec::new(), parsed)
        };
        // a built-in MTP head shipped as its own file (llama.cpp's draft head) extends the model it is listed with
        let (heads, parsed): (Vec<_>, Vec<_>) = if parsed.len() > 1 {
            parsed.into_iter().partition(is_mtp_head)
        } else {
            (Vec::new(), parsed)
        };
        let (tables, model): (Vec<_>, Vec<_>) = if parsed.len() > 1 {
            parsed.into_iter().partition(is_ngram_table)
        } else {
            (Vec::new(), parsed)
        };
        let mut archive = Self::from_parsed(model)?;
        for head in heads {
            archive.merge_mtp_head(Self::from_parsed(vec![head])?)?;
        }
        for table in tables {
            archive.add_ngram_table(Self::from_parsed(vec![table])?)?;
        }
        for overlay in overlays {
            archive.apply_overlay(Self::from_parsed(vec![overlay])?)?;
        }
        Ok(archive)
    }

    /// This archive mapped again with the tensors of the GGUF at `path` (an overlay, or a quantization of the model)
    /// in place of its own.
    pub fn with_overlay(&self, path: impl AsRef<Path>) -> Result<Self> {
        let map = |shard: &GgufShardInfo| {
            let file = File::open(&shard.path)?;
            // The mapping is read-only and remains owned by the archive.
            Ok(unsafe { MmapOptions::new().map(&file) }?)
        };
        let mut archive = Self {
            mappings: self.shards.iter().map(map).collect::<Result<_>>()?,
            shards: self.shards.clone(),
            metadata: self.metadata.clone(),
            tensors: self.tensors.clone(),
        };
        archive.apply_overlay(Self::open_file(path)?)?;
        Ok(archive)
    }

    // An overlay's tensors take the place of the model's same-named, same-shaped ones; its metadata is not read.
    fn apply_overlay(&mut self, overlay: Self) -> Result<()> {
        let shard_offset = self.shards.len();
        for (name, mut tensor) in overlay.tensors {
            match self.tensors.get(&name) {
                Some(model) if model.shape == tensor.shape => {}
                Some(model) => inference_tensor::bail!(
                    "overlay tensor `{name}` is {:?}, the model's {:?}",
                    tensor.shape,
                    model.shape
                ),
                None => inference_tensor::bail!("overlay tensor `{name}` is not in the model"),
            }
            tensor.shard_index += shard_offset;
            self.tensors.insert(name, tensor);
        }
        self.mappings.extend(overlay.mappings);
        self.shards.extend(overlay.shards);
        Ok(())
    }

    fn add_ngram_table(&mut self, table: Self) -> Result<()> {
        let shard_offset = self.shards.len();
        for (name, mut tensor) in table.tensors {
            tensor.shard_index += shard_offset;
            if self.tensors.insert(name, tensor).is_some() {
                inference_tensor::bail!(
                    "the model already holds an n-gram table (`{NGRAM_TABLE}`)"
                );
            }
        }
        self.mappings.extend(table.mappings);
        self.shards.extend(table.shards);
        Ok(())
    }

    // the first block of the MTP head this archive holds, if any
    fn first_nextn_block(&self) -> Option<usize> {
        let count = |suffix: &str| {
            let (_, value) = self
                .metadata
                .iter()
                .find(|(key, _)| key.ends_with(suffix))?;
            usize::try_from(value.to_u32().ok()?).ok()
        };
        let nextn = count(NEXTN_PREDICT_LAYERS_SUFFIX).filter(|&layers| layers > 0)?;
        count(BLOCK_COUNT_SUFFIX)?.checked_sub(nextn)
    }

    // The head's block count (the model's blocks and its own) and `nextn` keys describe the model it extends; every
    // other key it shares keeps the model's value (a head file repeats some, e.g. one layer's compress ratios). Its
    // block takes the place of a head the model ships.
    fn merge_mtp_head(&mut self, mut head: Self) -> Result<()> {
        let own_head = self.first_nextn_block();
        // llama.cpp's name for a head's own LM head, which a file of the head alone stores as the model's
        if head.tensors.contains_key(D2T)
            && let Some(block) = head.first_nextn_block()
            && let Some(mut lm_head) = head.tensors.remove(OUTPUT_HEAD)
        {
            lm_head.name = format!("{BLOCK_TENSOR_PREFIX}{block}.nextn.shared_head_head.weight");
            head.tensors.insert(lm_head.name.clone(), lm_head);
        }
        for (key, value) in &head.metadata {
            if key.starts_with(GENERAL_PREFIX) || key.starts_with(SPLIT_PREFIX) {
                continue;
            }
            if key.ends_with(BLOCK_COUNT_SUFFIX) || key.contains(NEXTN_KEY) {
                self.metadata.insert(key.clone(), value.clone());
            } else {
                self.metadata
                    .entry(key.clone())
                    .or_insert_with(|| value.clone());
            }
        }
        let shard_offset = self.shards.len();
        let Self {
            mappings,
            shards,
            tensors,
            ..
        } = head;
        for (name, mut tensor) in tensors {
            let replaces = own_head
                .zip(block_index(&name))
                .is_some_and(|(first, block)| block >= first);
            if self.tensors.contains_key(&name) && !replaces {
                // llama.cpp's `--mtp` export repeats what the head shares with the model (embeddings, final norm,
                // lm_head) so it also runs as a standalone draft; the model's copy serves both
                if !name.starts_with(BLOCK_TENSOR_PREFIX) {
                    continue;
                }
                inference_tensor::bail!(
                    "GGUF tensor `{name}` is in both the model and its MTP head"
                );
            }
            tensor.shard_index += shard_offset;
            self.tensors.insert(name, tensor);
        }
        self.mappings.extend(mappings);
        self.shards.extend(shards);
        Ok(())
    }

    /// A checkpoint's safetensors file as a projector component: its float tensors under their own names, reporting
    /// `CHECKPOINT_PROJECTOR`.
    pub fn open_safetensors(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)
            .map_err(Error::wrap)
            .map_err(|err| err.with_path(&path))?;
        // The mapping is read-only and remains owned by the archive.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(Error::wrap)
            .map_err(|err| err.with_path(&path))?;
        let (header_len, header) = safetensors::SafeTensors::read_metadata(&mmap)
            .map_err(Error::wrap)
            .map_err(|err| err.with_path(&path))?;
        let data_start = header_len + size_of::<u64>();
        let mut tensors = HashMap::new();
        for (name, info) in header.tensors() {
            let raw = match info.dtype {
                safetensors::Dtype::F32 => GGML_F32,
                safetensors::Dtype::F16 => GGML_F16,
                safetensors::Dtype::BF16 => GGML_BF16,
                // integer buffers (a batch norm's sample count) are training state
                _ => continue,
            };
            let dtype = GgufDType::new(raw);
            let (start, end) = info.data_offsets;
            let range = data_start + start..data_start + end;
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    shape: info.shape.clone(),
                    dtype,
                    shard_index: 0,
                    relative_offset: start as u64,
                    data_range: Some(range.clone()),
                    storage_range: range,
                    stored_dtype: dtype,
                },
            );
        }
        let metadata = HashMap::from([
            (
                GENERAL_TYPE.to_string(),
                Value::String(MMPROJ_TYPE.to_string()),
            ),
            (
                CLIP_PROJECTOR_TYPE.to_string(),
                Value::String(CHECKPOINT_PROJECTOR.to_string()),
            ),
        ]);
        let info = GgufShardInfo {
            path,
            version: GgufVersion::V3,
            endian: GgufEndian::Little,
            alignment: 1,
            tensor_data_offset: data_start,
            file_len: mmap.len(),
        };
        Ok(Self {
            mappings: vec![mmap],
            shards: vec![info],
            metadata,
            tensors,
        })
    }

    /// The catalog of a GGUF not written yet, from its header: names, shapes, types and metadata, with no data to read.
    pub fn from_header(header: &Header) -> Self {
        let tensors = header.tensor_infos.iter().map(|(name, info)| {
            let dtype = GgufDType::new(info.ggml_dtype);
            let info = GgufTensorInfo {
                name: name.clone(),
                shape: info.shape.dims().to_vec(),
                dtype,
                shard_index: 0,
                relative_offset: 0,
                data_range: None,
                storage_range: 0..0,
                stored_dtype: dtype,
            };
            (name.clone(), info)
        });
        Self {
            mappings: Vec::new(),
            shards: Vec::new(),
            metadata: header.metadata.clone(),
            tensors: tensors.collect(),
        }
    }

    /// Opens independent GGUF components while keeping adjacent split shards in one archive; a `.safetensors` path
    /// is a component of its own (`open_safetensors`).
    pub fn open_components<I, P>(paths: I) -> Result<Vec<Self>>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        let (checkpoints, ggufs): (Vec<PathBuf>, Vec<PathBuf>) = paths
            .into_iter()
            .map(|path| path.as_ref().to_path_buf())
            .partition(|path| {
                path.extension()
                    .is_some_and(|extension| extension == SAFETENSORS_EXTENSION)
            });
        let mut components = checkpoints
            .iter()
            .map(Self::open_safetensors)
            .collect::<Result<Vec<_>>>()?;
        if !ggufs.is_empty() || components.is_empty() {
            components.extend(Self::open_gguf_components(ggufs)?);
        }
        Ok(components)
    }

    fn open_gguf_components(paths: Vec<PathBuf>) -> Result<Vec<Self>> {
        let mut parsed = parse_shards(paths)?;
        if parsed.is_empty() {
            inference_tensor::bail!("at least one GGUF file is required");
        }

        let mut components = Vec::new();
        while !parsed.is_empty() {
            let count = declared_split_count(&parsed[0].metadata)?.unwrap_or(1);
            if count > parsed.len() {
                inference_tensor::bail!(
                    "{} GGUF shards remain, but split metadata declares {count}",
                    parsed.len()
                );
            }
            let component = parsed.drain(..count).collect::<Vec<_>>();
            components.push(Self::from_parsed(component)?);
        }
        Ok(components)
    }

    fn from_parsed(mut parsed: Vec<ParsedShard>) -> Result<Self> {
        if parsed.is_empty() {
            inference_tensor::bail!("at least one GGUF file is required");
        }

        validate_and_order_splits(&mut parsed)?;
        let alignment = archive_alignment(&parsed)?;
        let declared_total = declared_tensor_count(&parsed)?;
        let mut mappings = Vec::with_capacity(parsed.len());
        let mut shards = Vec::with_capacity(parsed.len());
        let mut metadata = HashMap::new();
        let mut tensors = HashMap::new();

        for (shard_index, mut shard) in parsed.into_iter().enumerate() {
            merge_metadata(
                &mut metadata,
                std::mem::take(&mut shard.metadata),
                shard_index,
            )?;
            let (mmap, shard_info, shard_tensors) = shard.finish(shard_index, alignment)?;
            for tensor in shard_tensors {
                let name = tensor.name.clone();
                match tensors.entry(name.clone()) {
                    Entry::Vacant(entry) => {
                        entry.insert(tensor);
                    }
                    Entry::Occupied(_) => {
                        inference_tensor::bail!("GGUF tensor `{name}` is duplicated across shards")
                    }
                }
            }
            mappings.push(mmap);
            shards.push(shard_info);
        }

        if let Some(expected) = declared_total
            && tensors.len() != expected
        {
            inference_tensor::bail!(
                "GGUF split metadata declares {expected} tensors, but {} were cataloged",
                tensors.len()
            );
        }

        Ok(Self {
            mappings,
            shards,
            metadata,
            tensors,
        })
    }

    /// Files the metadata under `to`'s keys, for a GGUF that shares that architecture's layout under another name.
    pub fn rename_architecture(&mut self, to: &str) -> Result<()> {
        let Some(Value::String(from)) = self.metadata.get(GENERAL_ARCHITECTURE).cloned() else {
            inference_tensor::bail!("GGUF metadata is missing `{GENERAL_ARCHITECTURE}`");
        };
        let prefix = format!("{from}.");
        self.metadata = std::mem::take(&mut self.metadata)
            .into_iter()
            .map(|(key, value)| match key.strip_prefix(&prefix) {
                Some(rest) => (format!("{to}.{rest}"), value),
                None => (key, value),
            })
            .collect();
        self.metadata.insert(
            GENERAL_ARCHITECTURE.to_string(),
            Value::String(to.to_string()),
        );
        Ok(())
    }

    pub fn open_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::open([path])
    }

    pub fn merge_component(&mut self, component: Self) -> Result<()> {
        self.merge_components([component])
    }

    pub fn merge_components<I>(&mut self, components: I) -> Result<()>
    where
        I: IntoIterator<Item = Self>,
    {
        let components = components.into_iter().collect::<Vec<_>>();
        let mut metadata = self.metadata.clone();
        let mut tensor_names = self.tensors.keys().cloned().collect::<HashSet<_>>();

        for component in &components {
            validate_component_type(component)?;
            for (key, value) in &component.metadata {
                if key.starts_with(GENERAL_PREFIX) || key.starts_with(SPLIT_PREFIX) {
                    continue;
                }
                match metadata.entry(key.clone()) {
                    Entry::Vacant(entry) => {
                        entry.insert(value.clone());
                    }
                    Entry::Occupied(entry) => {
                        if !values_equal(entry.get(), value) {
                            inference_tensor::bail!(
                                "GGUF component metadata key `{}` conflicts with the main archive or another component",
                                entry.key()
                            );
                        }
                    }
                }
            }
            for name in component.tensors.keys() {
                if !tensor_names.insert(name.clone()) {
                    inference_tensor::bail!("GGUF tensor `{name}` is duplicated across components");
                }
            }
        }

        self.metadata = metadata;
        for component in components {
            let shard_offset = self.shards.len();
            let Self {
                mappings,
                shards,
                tensors,
                ..
            } = component;
            for (name, mut tensor) in tensors {
                tensor.shard_index += shard_offset;
                self.tensors.insert(name, tensor);
            }
            self.mappings.extend(mappings);
            self.shards.extend(shards);
        }
        Ok(())
    }

    /// Adds a LoRA adapter GGUF with its tensors and metadata under `prefix`, so adapters sharing names sit side by side.
    pub fn merge_adapter(&mut self, adapter: Self, prefix: &str) -> Result<()> {
        if !matches!(adapter.metadata_value(GENERAL_TYPE), Some(Value::String(t)) if t == ADAPTER_TYPE)
        {
            inference_tensor::bail!("GGUF `{GENERAL_TYPE}` of an adapter must be `{ADAPTER_TYPE}`");
        }
        self.merge_prefixed(adapter, prefix);
        Ok(())
    }

    /// Adds another GGUF with its tensors and metadata under `prefix`, whatever names the two share.
    pub fn merge_prefixed(&mut self, other: Self, prefix: &str) {
        let shard_offset = self.shards.len();
        let Self {
            mappings,
            shards,
            metadata,
            tensors,
        } = other;
        for (key, value) in metadata {
            if !key.starts_with(GENERAL_PREFIX) {
                self.metadata.insert(format!("{prefix}{key}"), value);
            }
        }
        for (name, mut tensor) in tensors {
            tensor.shard_index += shard_offset;
            tensor.name = format!("{prefix}{name}");
            self.tensors.insert(tensor.name.clone(), tensor);
        }
        self.mappings.extend(mappings);
        self.shards.extend(shards);
    }

    pub fn shards(&self) -> &[GgufShardInfo] {
        &self.shards
    }

    pub fn metadata(&self) -> &HashMap<String, Value> {
        &self.metadata
    }

    pub fn metadata_value(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    pub fn tensors(&self) -> &HashMap<String, GgufTensorInfo> {
        &self.tensors
    }

    pub fn tensor_info(&self, name: &str) -> Result<&GgufTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::msg(format!("cannot find GGUF tensor `{name}`")))
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_data(&self, name: &str) -> Result<GgufTensorData<'_>> {
        let info = self.tensor_info(name)?;
        info.exact_byte_len()?;
        let range = info.data_range.clone().unwrap_or_default();
        let stored = &self.mappings[info.shard_index][range];
        let bytes = if info.stored_dtype == info.dtype {
            Cow::Borrowed(stored)
        } else {
            let cols = info.shape.last().copied().unwrap_or(1);
            let converted = as_loaded(info.stored_dtype, cols, stored)
                .map_err(|err| err.context(format!("GGUF tensor `{name}`")))?;
            Cow::Owned(converted)
        };
        Ok(GgufTensorData { info, bytes })
    }

    /// What the matmul's output of a converted tensor is multiplied by, for the part of its scale an f16 cannot hold.
    pub(super) fn residual_scale(&self, name: &str) -> Result<Option<f32>> {
        let info = self.tensor_info(name)?;
        let stored = info.stored_dtype;
        let (plain, group) = match repack::repacked(stored.raw()) {
            Some(ty) => (ty.base, ty.rows),
            None => (stored.raw(), 1),
        };
        let cols = info.shape.last().copied().unwrap_or(1);
        let range = info.data_range.clone().unwrap_or_default();
        let bytes = &self.mappings[info.shard_index][range];
        Ok(convert::residual_scale(plain, cols, group, bytes))
    }

    /// A tensor's blocks as they sit in its shard's mapping (shard, byte range), when stored as read: little-endian
    /// and not converted.
    pub fn mapped_range(&self, name: &str) -> Option<(usize, Range<usize>)> {
        let info = self.tensors.get(name)?;
        let little = self.shards.get(info.shard_index)?.endian == GgufEndian::Little;
        (little && info.stored_dtype == info.dtype)
            .then(|| {
                info.data_range
                    .clone()
                    .map(|range| (info.shard_index, range))
            })
            .flatten()
    }

    /// Every byte of shard `shard`'s mapping.
    pub fn shard_bytes(&self, shard: usize) -> &[u8] {
        &self.mappings[shard]
    }

    pub fn load_qtensor(&self, name: &str, device: &Device) -> Result<QTensor> {
        let data = self.tensor_data(name)?;
        let info = data.info();
        if self.shards[info.shard_index].endian != GgufEndian::Little {
            inference_tensor::bail!("big-endian GGUF tensor loading is not supported");
        }
        qtensor_from_gguf_data(
            info.dtype.candle_dtype()?,
            data.bytes(),
            info.shape.clone(),
            device,
        )
    }
}

// `stored`, rows of `cols` elements of a type that loads as another, as that type
pub(super) fn as_loaded(ty: GgufDType, cols: usize, stored: &[u8]) -> Result<Vec<u8>> {
    if convert::loaded_as(ty.raw(), cols).is_some() {
        return convert::convert(ty.raw(), cols, stored);
    }
    let (plain, bytes) = match ty.repacked_base() {
        Some(base) => (base, Cow::Owned(repack::unpack(ty.raw(), cols, stored)?)),
        None => (ty, Cow::Borrowed(stored)),
    };
    if convert::loaded_as(plain.raw(), cols).is_none() {
        return Ok(bytes.into_owned());
    }
    convert::convert(plain.raw(), cols, &bytes)
}

pub(super) fn qtensor_from_gguf_data(
    dtype: GgmlDType,
    data: &[u8],
    dims: Vec<usize>,
    device: &Device,
) -> Result<QTensor> {
    let elem_count = dims.iter().try_fold(1usize, |count, dim| {
        count
            .checked_mul(*dim)
            .ok_or_else(|| Error::msg("GGUF tensor element count overflow"))
    })?;
    let block_size = dtype.block_size();
    if !elem_count.is_multiple_of(block_size) {
        inference_tensor::bail!(
            "GGUF tensor has {elem_count} elements, not divisible by {dtype:?} block size {block_size}"
        );
    }
    let expected = (elem_count / block_size)
        .checked_mul(dtype.type_size())
        .ok_or_else(|| Error::msg("GGUF tensor byte length overflow"))?;
    if data.len() != expected {
        inference_tensor::bail!(
            "GGUF {dtype:?} tensor contains {} bytes, expected {expected}",
            data.len()
        );
    }
    let storage = if data.as_ptr().align_offset(ggml_dtype_alignment(dtype)) == 0 {
        QStorage::from_data(Cow::Borrowed(data), device, dtype)?
    } else {
        let mut aligned = vec![0u128; data.len().div_ceil(size_of::<u128>())];
        let bytes = bytemuck::cast_slice_mut(&mut aligned);
        bytes[..data.len()].copy_from_slice(data);
        QStorage::from_data(Cow::Borrowed(&bytes[..data.len()]), device, dtype)?
    };
    QTensor::new(storage, dims)
}

const fn ggml_dtype_alignment(dtype: GgmlDType) -> usize {
    match dtype {
        GgmlDType::F32 => align_of::<f32>(),
        GgmlDType::F16 => align_of::<f16>(),
        GgmlDType::Q4_0 => align_of::<BlockQ4_0>(),
        GgmlDType::Q4_1 => align_of::<BlockQ4_1>(),
        GgmlDType::Q5_0 => align_of::<BlockQ5_0>(),
        GgmlDType::Q5_1 => align_of::<BlockQ5_1>(),
        GgmlDType::Q8_0 => align_of::<BlockQ8_0>(),
        GgmlDType::Q8_1 => align_of::<BlockQ8_1>(),
        GgmlDType::Q2K => align_of::<BlockQ2K>(),
        GgmlDType::Q3K => align_of::<BlockQ3K>(),
        GgmlDType::Q4K => align_of::<BlockQ4K>(),
        GgmlDType::Q5K => align_of::<BlockQ5K>(),
        GgmlDType::Q6K => align_of::<BlockQ6K>(),
        GgmlDType::Q8K => align_of::<BlockQ8K>(),
        GgmlDType::BF16 => align_of::<bf16>(),
    }
}

#[derive(Debug)]
struct RawTensorInfo {
    name: String,
    shape: Vec<usize>,
    dtype: GgufDType,
    offset: u64,
}

struct ParsedShard {
    path: PathBuf,
    mmap: Mmap,
    version: GgufVersion,
    endian: GgufEndian,
    metadata: HashMap<String, Value>,
    tensors: Vec<RawTensorInfo>,
    header_end: usize,
}

impl ParsedShard {
    fn parse(path: PathBuf, mmap: Mmap) -> Result<Self> {
        let (endian, initial_offset) = parse_magic(&mmap)?;
        let mut reader = SliceReader::new(&mmap, initial_offset, endian);
        let version = match reader.read_u32()? {
            1 => GgufVersion::V1,
            2 => GgufVersion::V2,
            3 => GgufVersion::V3,
            version => inference_tensor::bail!("unsupported GGUF version {version}"),
        };
        let tensor_count = reader.read_length(version)?;
        let metadata_count = reader.read_length(version)?;
        if tensor_count > MAX_ARRAY_ELEMENTS {
            inference_tensor::bail!(
                "GGUF tensor count {tensor_count} exceeds maximum {MAX_ARRAY_ELEMENTS}"
            );
        }
        if metadata_count > MAX_ARRAY_ELEMENTS {
            inference_tensor::bail!(
                "GGUF metadata count {metadata_count} exceeds maximum {MAX_ARRAY_ELEMENTS}"
            );
        }
        validate_header_minimum(reader.remaining(), version, tensor_count, metadata_count)?;

        let mut metadata = HashMap::new();
        for _ in 0..metadata_count {
            let key = reader.read_string(version)?;
            let value_type = ValueType::from_raw(reader.read_u32()?)?;
            let value = reader.read_value(value_type, version, 0)?;
            if metadata.insert(key.clone(), value).is_some() {
                inference_tensor::bail!("GGUF metadata key `{key}` is duplicated");
            }
        }

        let trellis = metadata.get(TRELLIS_STATE_BITS);
        if let Some(bits) = trellis
            && !matches!(bits, Value::U32(super::agention::STATE_BITS))
        {
            inference_tensor::bail!(
                "GGUF `{TRELLIS_STATE_BITS}` is {bits:?}; only {}-bit trellises are read",
                super::agention::STATE_BITS
            );
        }

        let mut tensors = Vec::new();
        let mut names = HashMap::new();
        for tensor_index in 0..tensor_count {
            let name = reader.read_string(version)?;
            if names.insert(name.clone(), tensor_index).is_some() {
                inference_tensor::bail!("GGUF tensor `{name}` is duplicated");
            }
            let n_dims = reader.read_u32()?;
            if n_dims > MAX_TENSOR_DIMS {
                inference_tensor::bail!(
                    "GGUF tensor `{name}` has {n_dims} dimensions, maximum is {MAX_TENSOR_DIMS}"
                );
            }
            let mut shape = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                let dim = match version {
                    GgufVersion::V1 => u64::from(reader.read_u32()?),
                    GgufVersion::V2 | GgufVersion::V3 => reader.read_u64()?,
                };
                shape.push(usize::try_from(dim).map_err(Error::wrap)?);
            }
            shape.reverse();
            checked_elem_count(&name, &shape)?;
            let dtype = GgufDType::new(reader.read_u32()?);
            let dtype = if trellis.is_some() {
                dtype.trellis()
            } else {
                dtype
            };
            let offset = reader.read_u64()?;
            tensors.push(RawTensorInfo {
                name,
                shape,
                dtype,
                offset,
            });
        }
        drop_padding_dims(&mut tensors.iter_mut().map(|t| &mut t.shape).collect::<Vec<_>>());

        let header_end = reader.position();
        Ok(Self {
            path,
            mmap,
            version,
            endian,
            metadata,
            tensors,
            header_end,
        })
    }

    // Prism's first Ternary-Bonsai files keep PQ2_0's blocks, 34 bytes for 128 values, under the id of Q2_0, whose take
    // 36. The gaps between tensors tell the two apart where padding does not hide it; every tensor has to agree.
    fn holds_pq2_0_as_q2_0(&self, tensor_data_offset: usize, alignment: usize) -> bool {
        let fits = |ty: GgufType, raw: &RawTensorInfo, room: usize| {
            let len = GgufDType::new(ty.id()).tensor_byte_len(&raw.name, &raw.shape);
            len.ok().flatten().is_some_and(|len| {
                len <= room && align_up(len, alignment).is_ok_and(|padded| room <= padded)
            })
        };
        let data_len = self.mmap.len().saturating_sub(tensor_data_offset) as u64;
        let mut told_apart = false;
        for (index, raw) in self.tensors.iter().enumerate() {
            if raw.dtype.raw() != GgufType::Q2_0.id() {
                continue;
            }
            let end = self
                .tensors
                .get(index + 1)
                .map_or(data_len, |next| next.offset);
            let room = end.saturating_sub(raw.offset) as usize;
            if !fits(GgufType::Pq2_0, raw, room) {
                return false;
            }
            told_apart |= !fits(GgufType::Q2_0, raw, room);
        }
        told_apart
    }

    fn finish(
        mut self,
        shard_index: usize,
        alignment: usize,
    ) -> Result<(Mmap, GgufShardInfo, Vec<GgufTensorInfo>)> {
        let tensor_data_offset = align_up(self.header_end, alignment)?;
        if !self.tensors.is_empty() && tensor_data_offset > self.mmap.len() {
            inference_tensor::bail!(
                "GGUF tensor data begins at byte {tensor_data_offset}, beyond file length {}",
                self.mmap.len()
            );
        }

        if self.holds_pq2_0_as_q2_0(tensor_data_offset, alignment) {
            for raw in self
                .tensors
                .iter_mut()
                .filter(|raw| raw.dtype.raw() == GgufType::Q2_0.id())
            {
                raw.dtype = GgufDType::new(GgufType::Pq2_0.id());
            }
        }

        let mut tensors = Vec::with_capacity(self.tensors.len());
        for (index, raw) in self.tensors.iter().enumerate() {
            let offset = usize::try_from(raw.offset).map_err(Error::wrap)?;
            if !offset.is_multiple_of(alignment) {
                inference_tensor::bail!(
                    "GGUF tensor `{}` offset {offset} is not aligned to {alignment} bytes",
                    raw.name
                );
            }
            if index == 0 && offset != 0 {
                inference_tensor::bail!(
                    "first GGUF tensor `{}` starts at relative offset {offset}, expected 0",
                    raw.name
                );
            }
            let next_offset = self
                .tensors
                .get(index + 1)
                .map(|next| usize::try_from(next.offset).map_err(Error::wrap))
                .transpose()?;
            if let Some(next_offset) = next_offset
                && next_offset <= offset
            {
                inference_tensor::bail!(
                    "GGUF tensor `{}` offset {offset} is not before the next tensor offset {next_offset}",
                    raw.name
                );
            }

            let absolute_start = tensor_data_offset.checked_add(offset).ok_or_else(|| {
                Error::msg(format!("offset overflow for GGUF tensor `{}`", raw.name))
            })?;
            let available_end = match next_offset {
                Some(next) => tensor_data_offset.checked_add(next).ok_or_else(|| {
                    Error::msg(format!("offset overflow for GGUF tensor `{}`", raw.name))
                })?,
                None => self.mmap.len(),
            };
            if absolute_start > available_end || available_end > self.mmap.len() {
                inference_tensor::bail!(
                    "GGUF tensor `{}` range begins at {absolute_start} with storage ending at {available_end}, outside file length {}",
                    raw.name,
                    self.mmap.len()
                );
            }

            let exact_len = raw.dtype.tensor_byte_len(&raw.name, &raw.shape)?;
            let (data_range, storage_end) = match exact_len {
                Some(exact_len) => {
                    let exact_end = absolute_start.checked_add(exact_len).ok_or_else(|| {
                        Error::msg(format!(
                            "byte range overflow for GGUF tensor `{}`",
                            raw.name
                        ))
                    })?;
                    if exact_end > available_end {
                        inference_tensor::bail!(
                            "GGUF tensor `{}` needs {exact_len} bytes at byte {absolute_start}, but its storage ends at {available_end}",
                            raw.name
                        );
                    }
                    let padded_len = align_up(exact_len, alignment)?;
                    let expected_next = offset.checked_add(padded_len).ok_or_else(|| {
                        Error::msg(format!(
                            "padded size overflow for GGUF tensor `{}`",
                            raw.name
                        ))
                    })?;
                    if let Some(next_offset) = next_offset
                        && next_offset != expected_next
                    {
                        inference_tensor::bail!(
                            "GGUF tensor `{}` is followed by offset {next_offset}, expected {expected_next}",
                            raw.name
                        );
                    }
                    let storage_end = absolute_start.checked_add(padded_len).ok_or_else(|| {
                        Error::msg(format!(
                            "storage range overflow for GGUF tensor `{}`",
                            raw.name
                        ))
                    })?;
                    // a file may end at its last tensor's bytes, without the padding after them (llama.cpp loads it)
                    let storage_end = storage_end.min(self.mmap.len());
                    (Some(absolute_start..exact_end), storage_end)
                }
                None => (None, available_end),
            };

            tensors.push(GgufTensorInfo {
                name: raw.name.clone(),
                shape: raw.shape.clone(),
                dtype: raw.dtype.loaded_as(raw.shape.last().copied().unwrap_or(1)),
                shard_index,
                relative_offset: raw.offset,
                data_range,
                storage_range: absolute_start..storage_end,
                stored_dtype: raw.dtype,
            });
        }

        let info = GgufShardInfo {
            path: self.path,
            version: self.version,
            endian: self.endian,
            alignment,
            tensor_data_offset,
            file_len: self.mmap.len(),
        };
        Ok((self.mmap, info, tensors))
    }
}

struct SliceReader<'a> {
    data: &'a [u8],
    position: usize,
    endian: GgufEndian,
}

impl<'a> SliceReader<'a> {
    const fn new(data: &'a [u8], position: usize, endian: GgufEndian) -> Self {
        Self {
            data,
            position,
            endian,
        }
    }

    const fn position(&self) -> usize {
        self.position
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.position)
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(len)
            .ok_or_else(|| Error::msg("GGUF read offset overflow"))?;
        let bytes = self.data.get(self.position..end).ok_or_else(|| {
            Error::msg(format!(
                "GGUF needs {len} bytes at offset {}, only {} remain",
                self.position,
                self.remaining()
            ))
        })?;
        self.position = end;
        Ok(bytes)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        let bytes = self.read_exact(2)?;
        Ok(match self.endian {
            GgufEndian::Little => LittleEndian::read_u16(bytes),
            GgufEndian::Big => BigEndian::read_u16(bytes),
        })
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(self.read_u16()? as i16)
    }

    fn read_u32(&mut self) -> Result<u32> {
        let bytes = self.read_exact(4)?;
        Ok(match self.endian {
            GgufEndian::Little => LittleEndian::read_u32(bytes),
            GgufEndian::Big => BigEndian::read_u32(bytes),
        })
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(self.read_u32()? as i32)
    }

    fn read_u64(&mut self) -> Result<u64> {
        let bytes = self.read_exact(8)?;
        Ok(match self.endian {
            GgufEndian::Little => LittleEndian::read_u64(bytes),
            GgufEndian::Big => BigEndian::read_u64(bytes),
        })
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(self.read_u64()? as i64)
    }

    fn read_length(&mut self, version: GgufVersion) -> Result<u64> {
        match version {
            GgufVersion::V1 => Ok(u64::from(self.read_u32()?)),
            GgufVersion::V2 | GgufVersion::V3 => self.read_u64(),
        }
    }

    fn read_string(&mut self, version: GgufVersion) -> Result<String> {
        let len = self.read_length(version)?;
        if len > MAX_STRING_LENGTH {
            inference_tensor::bail!("GGUF string length {len} exceeds maximum {MAX_STRING_LENGTH}");
        }
        let len = usize::try_from(len).map_err(Error::wrap)?;
        let mut bytes = self.read_exact(len)?;
        while bytes.last() == Some(&0) {
            bytes = &bytes[..bytes.len() - 1];
        }
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_value(
        &mut self,
        value_type: ValueType,
        version: GgufVersion,
        depth: usize,
    ) -> Result<Value> {
        if depth > MAX_VALUE_DEPTH {
            inference_tensor::bail!("GGUF value nesting exceeds maximum depth {MAX_VALUE_DEPTH}");
        }
        let value = match value_type {
            ValueType::U8 => Value::U8(self.read_u8()?),
            ValueType::I8 => Value::I8(self.read_i8()?),
            ValueType::U16 => Value::U16(self.read_u16()?),
            ValueType::I16 => Value::I16(self.read_i16()?),
            ValueType::U32 => Value::U32(self.read_u32()?),
            ValueType::I32 => Value::I32(self.read_i32()?),
            ValueType::U64 => Value::U64(self.read_u64()?),
            ValueType::I64 => Value::I64(self.read_i64()?),
            ValueType::F32 => Value::F32(f32::from_bits(self.read_u32()?)),
            ValueType::F64 => Value::F64(f64::from_bits(self.read_u64()?)),
            ValueType::Bool => match self.read_u8()? {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                value => inference_tensor::bail!("invalid GGUF boolean value {value}"),
            },
            ValueType::String => Value::String(self.read_string(version)?),
            ValueType::Array => {
                let element_type = ValueType::from_raw(self.read_u32()?)?;
                let len = self.read_length(version)?;
                if len > MAX_ARRAY_ELEMENTS {
                    inference_tensor::bail!(
                        "GGUF array length {len} exceeds maximum {MAX_ARRAY_ELEMENTS}"
                    );
                }
                let minimum = u128::from(len)
                    .checked_mul(element_type.min_disk_size(version) as u128)
                    .ok_or_else(|| Error::msg("GGUF array minimum size overflow"))?;
                if minimum > self.remaining() as u128 {
                    inference_tensor::bail!(
                        "GGUF array of {len} values needs at least {minimum} bytes, only {} remain",
                        self.remaining()
                    );
                }
                let mut values = Vec::new();
                for _ in 0..len {
                    values.push(self.read_value(element_type, version, depth + 1)?);
                }
                Value::Array(values)
            }
        };
        Ok(value)
    }
}

#[derive(Clone, Copy)]
enum ValueType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    Array,
    U64,
    I64,
    F64,
}

impl ValueType {
    fn from_raw(raw: u32) -> Result<Self> {
        let value_type = match raw {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            raw => inference_tensor::bail!("unknown GGUF value type {raw}"),
        };
        Ok(value_type)
    }

    const fn min_disk_size(self, version: GgufVersion) -> usize {
        match self {
            Self::U8 | Self::I8 | Self::Bool => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
            Self::String => version.length_prefix_size(),
            Self::Array => 4 + version.length_prefix_size(),
        }
    }
}

fn parse_magic(data: &[u8]) -> Result<(GgufEndian, usize)> {
    let magic = data
        .get(..4)
        .ok_or_else(|| Error::msg("GGUF file is shorter than its magic"))?;
    match magic {
        b"GGUF" => Ok((GgufEndian::Little, 4)),
        b"FUGG" => Ok((GgufEndian::Big, 4)),
        _ => inference_tensor::bail!("invalid GGUF magic {magic:02x?}"),
    }
}

fn validate_header_minimum(
    remaining: usize,
    version: GgufVersion,
    tensor_count: u64,
    metadata_count: u64,
) -> Result<()> {
    let prefix = version.length_prefix_size() as u128;
    let metadata_minimum = u128::from(metadata_count)
        .checked_mul(prefix + 4 + 1)
        .ok_or_else(|| Error::msg("GGUF metadata minimum size overflow"))?;
    let tensor_minimum = u128::from(tensor_count)
        .checked_mul(prefix + 4 + 4 + 8)
        .ok_or_else(|| Error::msg("GGUF tensor-info minimum size overflow"))?;
    let minimum = metadata_minimum
        .checked_add(tensor_minimum)
        .ok_or_else(|| Error::msg("GGUF header minimum size overflow"))?;
    if minimum > remaining as u128 {
        inference_tensor::bail!(
            "GGUF header declares {tensor_count} tensors and {metadata_count} metadata entries needing at least {minimum} bytes, only {remaining} remain"
        );
    }
    Ok(())
}

fn validate_and_order_splits(shards: &mut [ParsedShard]) -> Result<()> {
    let mut has_split_metadata = false;
    for shard in shards.iter() {
        has_split_metadata |= declared_split_count(&shard.metadata)?.is_some();
    }
    if !has_split_metadata {
        if shards.len() != 1 {
            inference_tensor::bail!(
                "{} GGUF files were supplied without split metadata",
                shards.len()
            );
        }
        return Ok(());
    }

    let mut expected_count = None;
    let mut indices = HashMap::new();
    for shard in shards.iter() {
        let index = metadata_usize(&shard.metadata, SPLIT_NO)?.ok_or_else(|| {
            Error::msg(format!(
                "GGUF shard `{}` is missing `{SPLIT_NO}`",
                shard.path.display()
            ))
        })?;
        let count = metadata_usize(&shard.metadata, SPLIT_COUNT)?.ok_or_else(|| {
            Error::msg(format!(
                "GGUF shard `{}` is missing `{SPLIT_COUNT}`",
                shard.path.display()
            ))
        })?;
        if count == 0 {
            inference_tensor::bail!("GGUF `{SPLIT_COUNT}` must be positive");
        }
        if index >= count {
            inference_tensor::bail!("GGUF split index {index} is outside split count {count}");
        }
        if let Some(expected) = expected_count {
            if count != expected {
                inference_tensor::bail!(
                    "GGUF shards disagree on split count: {expected} and {count}"
                );
            }
        } else {
            expected_count = Some(count);
        }
        if indices.insert(index, shard.path.clone()).is_some() {
            inference_tensor::bail!("GGUF split index {index} is duplicated");
        }
    }

    let expected_count = expected_count.unwrap_or(1);
    if shards.len() != expected_count {
        inference_tensor::bail!(
            "{} GGUF shards were supplied, but split metadata declares {expected_count}",
            shards.len()
        );
    }
    shards.sort_by_key(|shard| metadata_usize(&shard.metadata, SPLIT_NO).ok().flatten());
    for (expected, shard) in shards.iter().enumerate() {
        let actual = metadata_usize(&shard.metadata, SPLIT_NO)?.unwrap();
        if actual != expected {
            inference_tensor::bail!("missing GGUF split index {expected}");
        }
    }
    Ok(())
}

fn archive_alignment(shards: &[ParsedShard]) -> Result<usize> {
    let primary =
        metadata_usize(&shards[0].metadata, GENERAL_ALIGNMENT)?.unwrap_or(DEFAULT_ALIGNMENT);
    if primary == 0 || !primary.is_power_of_two() {
        inference_tensor::bail!("GGUF alignment {primary} is not a nonzero power of two");
    }
    for shard in shards.iter().skip(1) {
        if let Some(alignment) = metadata_usize(&shard.metadata, GENERAL_ALIGNMENT)?
            && alignment != primary
        {
            inference_tensor::bail!("GGUF shards disagree on alignment: {primary} and {alignment}");
        }
    }
    Ok(primary)
}

fn declared_tensor_count(shards: &[ParsedShard]) -> Result<Option<usize>> {
    let mut declared = None;
    for shard in shards {
        let Some(count) = metadata_usize(&shard.metadata, SPLIT_TENSORS_COUNT)? else {
            continue;
        };
        if let Some(expected) = declared {
            if count != expected {
                inference_tensor::bail!(
                    "GGUF shards disagree on declared tensor count: {expected} and {count}"
                );
            }
        } else {
            declared = Some(count);
        }
    }
    if shards.len() > 1 && declared.is_none() {
        inference_tensor::bail!("split GGUF is missing `{SPLIT_TENSORS_COUNT}`");
    }
    Ok(declared)
}

fn merge_metadata(
    merged: &mut HashMap<String, Value>,
    shard: HashMap<String, Value>,
    shard_index: usize,
) -> Result<()> {
    for (key, value) in shard {
        if key == SPLIT_NO && shard_index != 0 {
            continue;
        }
        match merged.entry(key) {
            Entry::Vacant(entry) => {
                entry.insert(value);
            }
            Entry::Occupied(entry) => {
                if !values_equal(entry.get(), &value) {
                    inference_tensor::bail!(
                        "GGUF shards disagree on metadata key `{}`",
                        entry.key()
                    );
                }
            }
        }
    }
    Ok(())
}

fn values_equal(lhs: &Value, rhs: &Value) -> bool {
    match (lhs, rhs) {
        (Value::U8(lhs), Value::U8(rhs)) => lhs == rhs,
        (Value::I8(lhs), Value::I8(rhs)) => lhs == rhs,
        (Value::U16(lhs), Value::U16(rhs)) => lhs == rhs,
        (Value::I16(lhs), Value::I16(rhs)) => lhs == rhs,
        (Value::U32(lhs), Value::U32(rhs)) => lhs == rhs,
        (Value::I32(lhs), Value::I32(rhs)) => lhs == rhs,
        (Value::U64(lhs), Value::U64(rhs)) => lhs == rhs,
        (Value::I64(lhs), Value::I64(rhs)) => lhs == rhs,
        (Value::F32(lhs), Value::F32(rhs)) => lhs.to_bits() == rhs.to_bits(),
        (Value::F64(lhs), Value::F64(rhs)) => lhs.to_bits() == rhs.to_bits(),
        (Value::Bool(lhs), Value::Bool(rhs)) => lhs == rhs,
        (Value::String(lhs), Value::String(rhs)) => lhs == rhs,
        (Value::Array(lhs), Value::Array(rhs)) => {
            lhs.len() == rhs.len()
                && lhs
                    .iter()
                    .zip(rhs.iter())
                    .all(|(lhs, rhs)| values_equal(lhs, rhs))
        }
        _ => false,
    }
}

fn validate_component_type(component: &GgufArchive) -> Result<()> {
    match component.metadata_value(GENERAL_TYPE) {
        Some(Value::String(value)) if value == MMPROJ_TYPE || value == CLIP_VISION_TYPE => Ok(()),
        Some(Value::String(value)) => {
            inference_tensor::bail!(
                "GGUF component `{GENERAL_TYPE}` must be `{MMPROJ_TYPE}` or `{CLIP_VISION_TYPE}`, got `{value}`"
            )
        }
        Some(_) => inference_tensor::bail!("GGUF component `{GENERAL_TYPE}` must be a string"),
        None => match component.metadata_value(GENERAL_ARCHITECTURE) {
            Some(Value::String(arch))
                if arch == CLIP_ARCHITECTURE
                    && component.metadata_value(CLIP_PROJECTOR_TYPE).is_some() =>
            {
                Ok(())
            }
            _ => inference_tensor::bail!(
                "GGUF component is missing `{GENERAL_TYPE}` and is not a `{CLIP_ARCHITECTURE}` projector"
            ),
        },
    }
}

// a shard's count, where it declares more than one: llama.cpp's merge leaves `split.count` 0 on the whole file, and its
// loader reads 0 or 1 as no split
fn declared_split_count(metadata: &HashMap<String, Value>) -> Result<Option<usize>> {
    Ok(metadata_usize(metadata, SPLIT_COUNT)?.filter(|&count| count > 1))
}

fn metadata_usize(metadata: &HashMap<String, Value>, key: &str) -> Result<Option<usize>> {
    let Some(value) = metadata.get(key) else {
        return Ok(None);
    };
    let value = match value {
        Value::U8(value) => u64::from(*value),
        Value::U16(value) => u64::from(*value),
        Value::U32(value) => u64::from(*value),
        Value::U64(value) => *value,
        Value::I8(value) if *value >= 0 => *value as u64,
        Value::I16(value) if *value >= 0 => *value as u64,
        Value::I32(value) if *value >= 0 => *value as u64,
        Value::I64(value) if *value >= 0 => *value as u64,
        _ => inference_tensor::bail!("GGUF metadata `{key}` must be a nonnegative integer"),
    };
    Ok(Some(usize::try_from(value).map_err(Error::wrap)?))
}

fn checked_elem_count(name: &str, shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |count, dimension| {
        count
            .checked_mul(*dimension)
            .ok_or_else(|| Error::msg(format!("element count overflow for GGUF tensor `{name}`")))
    })
}

fn align_up(value: usize, alignment: usize) -> Result<usize> {
    let remainder = value % alignment;
    if remainder == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - remainder)
            .ok_or_else(|| Error::msg("GGUF alignment overflow"))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::{fs, io::Write, sync::Arc};

    use byteorder::{LittleEndian, WriteBytesExt};
    use inference_tensor::quantized::GgmlDType;
    use tempfile::NamedTempFile;

    use super::*;

    pub(crate) struct TestTensor {
        pub(crate) name: &'static str,
        pub(crate) shape: Vec<u64>,
        pub(crate) dtype: u32,
        pub(crate) data: Vec<u8>,
        pub(crate) offset: Option<u64>,
    }

    fn write_string(writer: &mut impl Write, value: &str) {
        writer
            .write_u64::<LittleEndian>(value.len() as u64)
            .unwrap();
        writer.write_all(value.as_bytes()).unwrap();
    }

    fn value_type(value: &Value) -> u32 {
        match value {
            Value::U8(_) => 0,
            Value::I8(_) => 1,
            Value::U16(_) => 2,
            Value::I16(_) => 3,
            Value::U32(_) => 4,
            Value::I32(_) => 5,
            Value::F32(_) => 6,
            Value::Bool(_) => 7,
            Value::String(_) => 8,
            Value::Array(_) => 9,
            Value::U64(_) => 10,
            Value::I64(_) => 11,
            Value::F64(_) => 12,
        }
    }

    fn write_value(writer: &mut impl Write, value: &Value) {
        match value {
            Value::U8(value) => writer.write_u8(*value).unwrap(),
            Value::I8(value) => writer.write_i8(*value).unwrap(),
            Value::U16(value) => writer.write_u16::<LittleEndian>(*value).unwrap(),
            Value::I16(value) => writer.write_i16::<LittleEndian>(*value).unwrap(),
            Value::U32(value) => writer.write_u32::<LittleEndian>(*value).unwrap(),
            Value::I32(value) => writer.write_i32::<LittleEndian>(*value).unwrap(),
            Value::U64(value) => writer.write_u64::<LittleEndian>(*value).unwrap(),
            Value::I64(value) => writer.write_i64::<LittleEndian>(*value).unwrap(),
            Value::F32(value) => writer.write_f32::<LittleEndian>(*value).unwrap(),
            Value::F64(value) => writer.write_f64::<LittleEndian>(*value).unwrap(),
            Value::Bool(value) => writer.write_u8(u8::from(*value)).unwrap(),
            Value::String(value) => write_string(writer, value),
            Value::Array(values) => {
                let element_type = values.first().map(value_type).unwrap_or(4);
                writer.write_u32::<LittleEndian>(element_type).unwrap();
                writer
                    .write_u64::<LittleEndian>(values.len() as u64)
                    .unwrap();
                for value in values {
                    assert_eq!(value_type(value), element_type);
                    write_value(writer, value);
                }
            }
        }
    }

    pub(crate) fn write_test_gguf(
        metadata: &[(&str, Value)],
        tensors: &[TestTensor],
        alignment: usize,
    ) -> NamedTempFile {
        let mut offsets = Vec::new();
        let mut next_offset = 0usize;
        for tensor in tensors {
            let offset = tensor.offset.unwrap_or(next_offset as u64);
            offsets.push(offset);
            next_offset = usize::try_from(offset).unwrap() + tensor.data.len();
            next_offset = next_offset.div_ceil(alignment) * alignment;
        }

        let mut bytes = Vec::new();
        bytes.write_all(b"GGUF").unwrap();
        bytes.write_u32::<LittleEndian>(3).unwrap();
        bytes
            .write_u64::<LittleEndian>(tensors.len() as u64)
            .unwrap();
        bytes
            .write_u64::<LittleEndian>(metadata.len() as u64)
            .unwrap();
        for (key, value) in metadata {
            write_string(&mut bytes, key);
            bytes.write_u32::<LittleEndian>(value_type(value)).unwrap();
            write_value(&mut bytes, value);
        }
        for (tensor, offset) in tensors.iter().zip(offsets.iter()) {
            write_string(&mut bytes, tensor.name);
            bytes
                .write_u32::<LittleEndian>(tensor.shape.len() as u32)
                .unwrap();
            for dimension in tensor.shape.iter().rev() {
                bytes.write_u64::<LittleEndian>(*dimension).unwrap();
            }
            bytes.write_u32::<LittleEndian>(tensor.dtype).unwrap();
            bytes.write_u64::<LittleEndian>(*offset).unwrap();
        }
        let data_offset = bytes.len().div_ceil(alignment) * alignment;
        bytes.resize(data_offset, 0);
        for (tensor, offset) in tensors.iter().zip(offsets) {
            let start = data_offset + usize::try_from(offset).unwrap();
            bytes.resize(start, 0);
            bytes.extend_from_slice(&tensor.data);
            let padded = bytes.len().div_ceil(alignment) * alignment;
            bytes.resize(padded, 0);
        }

        let mut file = NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        file.flush().unwrap();
        file
    }

    #[test]
    fn an_ngram_table_file_extends_the_model_it_is_listed_with() -> Result<()> {
        let tensor = |name, value: f32| TestTensor {
            name,
            shape: vec![2],
            dtype: 0,
            data: [value; 2].iter().flat_map(|v| v.to_le_bytes()).collect(),
            offset: None,
        };
        let model = write_test_gguf(
            &base_metadata(),
            &[tensor("blk.0.a.weight", 1.0)],
            DEFAULT_ALIGNMENT,
        );
        let table = write_test_gguf(
            &base_metadata(),
            &[tensor(NGRAM_TABLE, 2.0)],
            DEFAULT_ALIGNMENT,
        );
        for paths in [[&model, &table], [&table, &model]] {
            let archive = GgufArchive::open(paths.map(|file| file.path()))?;
            for (name, value) in [("blk.0.a.weight", 1.0f32), (NGRAM_TABLE, 2.0)] {
                let data = archive.tensor_data(name)?;
                assert_eq!(data.bytes()[..4], value.to_le_bytes(), "{name}");
            }
        }
        assert!(GgufArchive::open([&model, &table, &table].map(|file| file.path())).is_err());
        assert!(GgufArchive::open([&model, &model].map(|file| file.path())).is_err());
        Ok(())
    }

    // A head file whose own LM head covers a reduced vocabulary keeps it beside the model's, and its block takes the
    // place of the head the model ships.
    #[test]
    fn a_reduced_mtp_head_file_replaces_the_models_head() -> Result<()> {
        let tensor = |name, rows: u64| TestTensor {
            name,
            shape: vec![rows],
            dtype: 0,
            data: vec![0; usize::try_from(rows).expect("tiny") * size_of::<f32>()],
            offset: None,
        };
        let mut metadata = base_metadata();
        metadata.push(("qwen35.block_count", Value::U32(3)));
        metadata.push(("qwen35.nextn_predict_layers", Value::U32(1)));
        let shared = "blk.2.nextn.enorm.weight";
        let model = write_test_gguf(
            &metadata,
            &[
                tensor("blk.0.attn_norm.weight", 8),
                tensor("blk.1.attn_norm.weight", 8),
                tensor(shared, 8),
                tensor(OUTPUT_HEAD, 8),
            ],
            DEFAULT_ALIGNMENT,
        );
        let head = write_test_gguf(
            &metadata,
            &[tensor(shared, 8), tensor(OUTPUT_HEAD, 4), tensor(D2T, 4)],
            DEFAULT_ALIGNMENT,
        );
        let archive = GgufArchive::open([model.path(), head.path()])?;
        let tensors = archive.tensors();
        assert_eq!(tensors[shared].shard_index, 1);
        assert_eq!(tensors[OUTPUT_HEAD].shape(), [8]);
        let own = &tensors["blk.2.nextn.shared_head_head.weight"];
        assert_eq!((own.shape(), own.shard_index), (&[4][..], 1));
        assert!(tensors.contains_key(D2T));

        let clash = write_test_gguf(
            &metadata,
            &[tensor("blk.1.attn_norm.weight", 8)],
            DEFAULT_ALIGNMENT,
        );
        assert!(GgufArchive::open([model.path(), clash.path()]).is_err());
        Ok(())
    }

    // An MTP head file listed after the model: its block count and `nextn` keys describe the merged model, any other
    // key it repeats keeps the model's value, and its tensors join the model's, the model's copy of any it repeats.
    #[test]
    fn an_mtp_head_file_extends_the_model_it_is_listed_with() -> Result<()> {
        let f32_data = (0..8)
            .flat_map(|value| (value as f32).to_le_bytes())
            .collect::<Vec<_>>();
        let tensor = |name| TestTensor {
            name,
            shape: vec![8],
            dtype: 0,
            data: f32_data.clone(),
            offset: None,
        };
        let mut model_metadata = base_metadata();
        model_metadata.push(("qwen3.block_count", Value::U32(2)));
        model_metadata.push(("qwen3.context_length", Value::U32(4096)));
        let model = write_test_gguf(
            &model_metadata,
            &[
                tensor("blk.1.attn_norm.weight"),
                tensor("token_embd.weight"),
            ],
            DEFAULT_ALIGNMENT,
        );
        let mut head_metadata = base_metadata();
        head_metadata.push(("qwen3.block_count", Value::U32(3)));
        head_metadata.push(("qwen3.nextn_predict_layers", Value::U32(1)));
        head_metadata.push(("qwen3.context_length", Value::U32(1)));
        let head = write_test_gguf(
            &head_metadata,
            &[
                tensor("blk.2.nextn.enorm.weight"),
                tensor("token_embd.weight"),
            ],
            DEFAULT_ALIGNMENT,
        );

        let archive = GgufArchive::open([model.path(), head.path()])?;
        let value = |key| archive.metadata_value(key).cloned();
        assert!(matches!(value("qwen3.block_count"), Some(Value::U32(3))));
        assert!(matches!(
            value("qwen3.nextn_predict_layers"),
            Some(Value::U32(1))
        ));
        assert!(matches!(
            value("qwen3.context_length"),
            Some(Value::U32(4096))
        ));
        assert!(archive.tensors().contains_key("blk.1.attn_norm.weight"));
        assert!(archive.tensors().contains_key("blk.2.nextn.enorm.weight"));
        assert_eq!(archive.tensors()["token_embd.weight"].shard_index, 0);
        assert_eq!(archive.shards().len(), 2);

        // a block tensor in both is two answers to one weight
        let clash = write_test_gguf(
            &head_metadata,
            &[tensor("blk.1.attn_norm.weight")],
            DEFAULT_ALIGNMENT,
        );
        assert!(GgufArchive::open([model.path(), clash.path()]).is_err());
        Ok(())
    }

    fn base_metadata() -> Vec<(&'static str, Value)> {
        vec![
            ("general.architecture", Value::String("qwen3".to_string())),
            (GENERAL_ALIGNMENT, Value::U32(DEFAULT_ALIGNMENT as u32)),
            (
                "tokenizer.ggml.tokens",
                Value::Array(vec![
                    Value::String("hello".to_string()),
                    Value::String("world".to_string()),
                ]),
            ),
        ]
    }

    // ggml_row_size in ik_llama.cpp: the f32 or f16 row scale, whole blocks, IQ3_KT / IQ4_KT tails (padded to 4 bytes)
    #[test]
    fn trellis_rows_carry_a_scale_and_tails() {
        let row = |raw, ne0| GgufDType::new(raw).row_size(ne0);
        assert_eq!(row(158, 512), Some(116));
        assert_eq!(row(153, 512), Some(140));
        assert_eq!(row(154, 544), Some(220));
        assert_eq!(row(155, 544), Some(276));
        assert_eq!(row(154, 288), Some(120));
        assert_eq!(row(153, 288), None);
        assert_eq!(row(155, 300), None);
        assert_eq!(row(2, 64), Some(36));
        assert_eq!(row(144, 512), Some(276));
        assert_eq!(row(145, 512), Some(142));
        assert_eq!(row(137, 512), Some(152));
        assert_eq!(row(146, 512), Some(260));
        assert_eq!(row(152, 512), Some(340));
        assert_eq!(row(156, 512), Some(206));
        assert_eq!(row(157, 512), Some(174));
    }

    #[test]
    fn supported_dtype_catalog_matches_candle() {
        for (raw, dtype) in [
            (0, GgmlDType::F32),
            (1, GgmlDType::F16),
            (2, GgmlDType::Q4_0),
            (3, GgmlDType::Q4_1),
            (6, GgmlDType::Q5_0),
            (7, GgmlDType::Q5_1),
            (8, GgmlDType::Q8_0),
            (9, GgmlDType::Q8_1),
            (10, GgmlDType::Q2K),
            (11, GgmlDType::Q3K),
            (12, GgmlDType::Q4K),
            (13, GgmlDType::Q5K),
            (14, GgmlDType::Q6K),
            (15, GgmlDType::Q8K),
            (30, GgmlDType::BF16),
        ] {
            let catalog = GgufDType::new(raw);
            assert_eq!(catalog.block_size(), Some(dtype.block_size()), "{dtype:?}");
            assert_eq!(catalog.type_size(), Some(dtype.type_size()), "{dtype:?}");
        }
    }

    #[test]
    fn stages_unaligned_quantized_data() -> Result<()> {
        let mut bytes = vec![0u8; GgmlDType::Q4_0.type_size() + 1];
        let aligned = ggml_dtype_alignment(GgmlDType::Q4_0);
        let start = usize::from(bytes.as_ptr().align_offset(aligned) == 0);
        let data = &mut bytes[start..start + GgmlDType::Q4_0.type_size()];
        assert_ne!(data.as_ptr().align_offset(aligned), 0);

        let tensor = qtensor_from_gguf_data(GgmlDType::Q4_0, data, vec![32], &Device::Cpu)?;
        assert_eq!(tensor.dtype(), GgmlDType::Q4_0);
        assert_eq!(tensor.dequantize(&Device::Cpu)?.dims(), [32]);
        Ok(())
    }

    #[test]
    fn catalogs_tensors_and_loads_supported_qtensor() -> Result<()> {
        let q4_data = vec![7; 36];
        let q8_1_data = vec![3; 36];
        let q8_k_data = vec![5; 292];
        let f32_data = (0..8)
            .flat_map(|value| (value as f32).to_le_bytes())
            .collect::<Vec<_>>();
        let file = write_test_gguf(
            &base_metadata(),
            &[
                TestTensor {
                    name: "blk.0.attn_q.weight",
                    shape: vec![2, 32],
                    dtype: 2,
                    data: q4_data.clone(),
                    offset: None,
                },
                TestTensor {
                    name: "blk.0.attn_k.weight",
                    shape: vec![1, 32],
                    dtype: 9,
                    data: q8_1_data.clone(),
                    offset: None,
                },
                TestTensor {
                    name: "blk.0.attn_v.weight",
                    shape: vec![1, 256],
                    dtype: 15,
                    data: q8_k_data.clone(),
                    offset: None,
                },
                TestTensor {
                    name: "output_norm.weight",
                    shape: vec![8],
                    dtype: 0,
                    data: f32_data.clone(),
                    offset: None,
                },
            ],
            DEFAULT_ALIGNMENT,
        );

        let archive = GgufArchive::open_file(file.path())?;
        assert_eq!(archive.shards().len(), 1);
        assert_eq!(
            archive
                .metadata_value("general.architecture")
                .unwrap()
                .to_string()?,
            "qwen3"
        );
        let q4 = archive.tensor_info("blk.0.attn_q.weight")?;
        assert_eq!(q4.shape(), [2, 32]);
        assert_eq!(q4.dtype().raw(), 2);
        assert_eq!(q4.byte_len(), Some(36));
        assert_eq!(archive.tensor_data(q4.name())?.bytes(), q4_data);
        assert_eq!(
            q4.data_range().unwrap().start,
            archive.shards()[0].tensor_data_offset()
        );
        let q8_1 = archive.tensor_info("blk.0.attn_k.weight")?;
        assert_eq!(q8_1.byte_len(), Some(36));
        assert_eq!(
            archive.load_qtensor(q8_1.name(), &Device::Cpu)?.dtype(),
            GgmlDType::Q8_1
        );
        assert_eq!(archive.tensor_data(q8_1.name())?.bytes(), q8_1_data);
        let q8_k = archive.tensor_info("blk.0.attn_v.weight")?;
        assert_eq!(q8_k.byte_len(), Some(292));
        assert_eq!(
            archive.load_qtensor(q8_k.name(), &Device::Cpu)?.dtype(),
            GgmlDType::Q8K
        );
        assert_eq!(archive.tensor_data(q8_k.name())?.bytes(), q8_k_data);

        let dense = archive.load_qtensor("output_norm.weight", &Device::Cpu)?;
        assert_eq!(dense.dtype(), GgmlDType::F32);
        assert_eq!(dense.shape().dims(), [8]);
        assert_eq!(archive.tensor_data("output_norm.weight")?.bytes(), f32_data);
        Ok(())
    }

    #[test]
    fn retains_iq_and_future_dtype_codes() -> Result<()> {
        let file = write_test_gguf(
            &base_metadata(),
            &[
                TestTensor {
                    name: "iq.weight",
                    shape: vec![256],
                    dtype: 16,
                    data: vec![1; 66],
                    offset: None,
                },
                TestTensor {
                    name: "future.weight",
                    shape: vec![32],
                    dtype: 999,
                    data: vec![2; 17],
                    offset: None,
                },
            ],
            DEFAULT_ALIGNMENT,
        );
        let archive = GgufArchive::open_file(file.path())?;

        let iq = archive.tensor_info("iq.weight")?;
        assert_eq!(iq.dtype().raw(), 16);
        assert_eq!(iq.byte_len(), Some(66));
        assert_eq!(archive.tensor_data(iq.name())?.bytes().len(), 66);
        assert!(archive.load_qtensor(iq.name(), &Device::Cpu).is_err());

        let future = archive.tensor_info("future.weight")?;
        assert_eq!(future.dtype().raw(), 999);
        assert_eq!(future.byte_len(), None);
        assert!(archive.tensor_data(future.name()).is_err());
        assert_eq!(future.storage_range().len(), DEFAULT_ALIGNMENT);
        Ok(())
    }

    #[test]
    fn unsupported_repacked_types_are_named_when_read() -> Result<()> {
        let file = write_test_gguf(
            &base_metadata(),
            &[TestTensor {
                name: "iq1_s_r4.weight",
                shape: vec![4, 256],
                dtype: 219,
                data: vec![0; 4 * 50],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let archive = GgufArchive::open_file(file.path())?;
        let info = archive.tensor_info("iq1_s_r4.weight")?;
        assert_eq!(info.dtype().name(), "IQ1_S_R4");
        assert!(info.dtype().is_unsupported_repack());
        let err = archive
            .tensor_data("iq1_s_r4.weight")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("ik_llama.cpp CPU-repacked type IQ1_S_R4, which is not supported; use the non-repacked GGUF"),
            "{err}"
        );
        assert_eq!(info.exact_byte_len().unwrap_err().to_string(), err);
        Ok(())
    }

    #[test]
    fn unreadable_types_are_refused_by_name() -> Result<()> {
        for (id, name) in [
            (171, "IQ4_NT"),
            (172, "IQ3_NT"),
            (346, "IQ3_KS_R16"),
            (396, "Q8_0_R16"),
        ] {
            let tensor = TestTensor {
                name: "w.weight",
                shape: vec![1, 256],
                dtype: id,
                data: vec![0; 160],
                offset: None,
            };
            let file = write_test_gguf(&base_metadata(), &[tensor], DEFAULT_ALIGNMENT);
            let archive = GgufArchive::open_file(file.path())?;
            assert_eq!(archive.tensor_info("w.weight")?.dtype().gguf_type(), None);
            let err = archive.tensor_data("w.weight").unwrap_err().to_string();
            assert!(err.contains(name), "{id}: {err}");
        }
        Ok(())
    }

    #[test]
    fn repacked_tensors_read_as_their_base_type() -> Result<()> {
        // a Candle type, an 8-row type and a row-scaled raw type
        let name = |g: &repack::tests::Golden| match g.ty.as_str() {
            "Q4_K_R4" => Some("q4_k_r4.weight"),
            "Q8_0_R8" => Some("q8_0_r8.weight"),
            "IQ4_KS_R4" => Some("iq4_ks_r4.weight"),
            "PTQ1_0_R8" => Some("ptq1_0_r8.weight"),
            _ => None,
        };
        let goldens = repack::tests::goldens()
            .into_iter()
            .filter_map(|g| Some((name(&g)?, g)))
            .collect::<Vec<_>>();
        let tensors = goldens
            .iter()
            .map(|(name, g)| TestTensor {
                name,
                shape: vec![repack::tests::GOLDEN_ROWS as u64, g.cols as u64],
                dtype: g.id,
                data: g.repacked(),
                offset: None,
            })
            .collect::<Vec<_>>();
        assert_eq!(tensors.len(), 4);
        let file = write_test_gguf(&base_metadata(), &tensors, DEFAULT_ALIGNMENT);
        let archive = GgufArchive::open_file(file.path())?;
        for (name, g) in &goldens {
            let info = archive.tensor_info(name)?;
            assert_eq!(info.dtype().raw(), g.base);
            assert_eq!(info.stored_dtype().name(), g.ty);
            assert_eq!(info.byte_len(), Some(g.plain().len()));
            assert!(archive.tensor_data(name)?.bytes() == g.plain(), "{}", g.ty);
            assert!(
                archive.tensor_data(name)?.bytes() == g.plain(),
                "{} on a second read",
                g.ty
            );
            if let Ok(dtype) = GgufDType::new(g.base).candle_dtype() {
                let qtensor = archive.load_qtensor(name, &Device::Cpu)?;
                assert_eq!(qtensor.dtype(), dtype);
                assert_eq!(qtensor.shape().dims(), [repack::tests::GOLDEN_ROWS, g.cols]);
            }
        }
        Ok(())
    }

    // Rows and values from ik_llama.cpp (tests/fixtures/gguf_low_bit/make_agention_goldens.py)
    const AGENTION_GOLDENS: &str =
        include_str!("../../tests/fixtures/gguf_low_bit/agention_goldens.json");

    #[test]
    fn agention_trellises_hold_the_references_values() -> Result<()> {
        let goldens: Vec<DecodedGolden> =
            serde_json::from_str(AGENTION_GOLDENS).expect("valid goldens");
        assert_eq!(goldens.len(), 6);
        let name = "blk.0.w.weight";
        for golden in goldens {
            let tensor = || golden.tensor(name, None);
            let mut keys = base_metadata();
            keys.push((TRELLIS_STATE_BITS, Value::U32(15)));
            let file = write_test_gguf(&keys, &[tensor()], DEFAULT_ALIGNMENT);
            let archive = GgufArchive::open_file(file.path())?;
            let info = archive.tensor_info(name)?;
            assert_eq!(info.stored_dtype().name(), golden.ty);
            let ty = info.dtype().gguf_type().expect("a type we read");
            let data = archive.tensor_data(name)?;
            let got = crate::dequantize_rows(ty, golden.cols, data.bytes())?;
            assert!(got == golden.values(), "{} holds other values", golden.ty);

            // the same ids without the key are other types
            let file = write_test_gguf(&base_metadata(), &[tensor()], DEFAULT_ALIGNMENT);
            let other = GgufArchive::open_file(file.path())
                .and_then(|archive| Ok(archive.tensor_info(name)?.stored_dtype().name()));
            assert!(other.is_err() || other.is_ok_and(|other| other != golden.ty));

            keys.pop();
            keys.push((TRELLIS_STATE_BITS, Value::U32(16)));
            let file = write_test_gguf(&keys, &[tensor()], DEFAULT_ALIGNMENT);
            assert!(GgufArchive::open_file(file.path()).is_err());
        }
        Ok(())
    }

    // Rows and values from ik_llama.cpp (tests/fixtures/gguf_low_bit/make_converted_goldens.py)
    const CONVERTED_GOLDENS: &str =
        include_str!("../../tests/fixtures/gguf_low_bit/converted_goldens.json");

    /// A `gguf_low_bit` fixture: a tensor as a file stores it, and the values the reference reads from it.
    #[derive(inference_json::FromJson)]
    pub(crate) struct DecodedGolden {
        pub(crate) ty: String,
        id: u32,
        pub(crate) cols: usize,
        stored: String,
        decoded: String,
    }

    impl DecodedGolden {
        pub(crate) fn values(&self) -> Vec<f32> {
            decode_base64(&self.decoded)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        }

        /// A file of the tensor as `name`, its rows shared out over `experts` where given.
        pub(crate) fn file(&self, name: &'static str, experts: Option<usize>) -> NamedTempFile {
            let tensor = self.tensor(name, experts);
            write_test_gguf(&base_metadata(), &[tensor], DEFAULT_ALIGNMENT)
        }

        fn tensor(&self, name: &'static str, experts: Option<usize>) -> TestTensor {
            let rows = self.values().len() / self.cols / experts.unwrap_or(1);
            let mut shape = vec![rows as u64, self.cols as u64];
            if let Some(experts) = experts {
                shape.insert(0, experts as u64);
            }
            TestTensor {
                name,
                shape,
                dtype: self.id,
                data: decode_base64(&self.stored),
                offset: None,
            }
        }
    }

    fn decode_base64(text: &str) -> Vec<u8> {
        use base64::{Engine, prelude::BASE64_STANDARD};
        BASE64_STANDARD.decode(text).expect("base64")
    }

    #[test]
    fn converted_tensors_hold_the_references_values() -> Result<()> {
        use super::super::weight_source::{GgufBindingMap, GgufTensorBinding, GgufWeightSource};
        use crate::QuantizedWeightSource;
        let goldens: Vec<DecodedGolden> =
            serde_json::from_str(CONVERTED_GOLDENS).expect("valid goldens");
        assert_eq!(goldens.len(), 6);
        for golden in goldens {
            let (bitnet, loaded) = match golden.ty.as_str() {
                "Q6_0" | "IQ4_KS_R16" => (false, crate::GgufType::Q8_0),
                _ => (true, crate::GgufType::Q2_0),
            };
            let (want, cols) = (golden.values(), golden.cols);
            let name = "blk.0.w.weight";
            let file = golden.file(name, None);
            let archive = Arc::new(GgufArchive::open_file(file.path())?);
            let info = archive.tensor_info(name)?;
            assert_eq!(info.stored_dtype().name(), golden.ty);
            assert_eq!(info.dtype().gguf_type(), Some(loaded), "{}", golden.ty);
            let data = archive.tensor_data(name)?;
            let blocks = crate::dequantize_rows(loaded, cols, data.bytes())?;
            // the blocks alone are an f16's rounding away
            let rounded = blocks
                .iter()
                .zip(&want)
                .all(|(a, b)| (a - b).abs() <= b.abs() / 2048.0);
            assert!(rounded, "{} blocks hold other values", golden.ty);
            if golden.ty == "Q6_0" {
                assert_eq!(blocks, want);
            }
            if !bitnet {
                continue;
            }

            let binding = GgufTensorBinding::tensor(name);
            let bindings = GgufBindingMap::new().with_binding("w.weight", binding);
            let source =
                GgufWeightSource::new(archive.clone(), &bindings, inference_tensor::DType::F32)?;
            let layer = source
                .load_linear("w", &Device::Cpu, crate::Shard::default())?
                .expect("a bound weight");
            let got = layer.dequantize_w()?.flatten_all()?.to_vec1::<f32>()?;
            let close = got
                .iter()
                .zip(&want)
                .all(|(a, b)| (a - b).abs() <= b.abs() * 2e-7);
            assert!(close, "{} weights lose part of their scale", golden.ty);
        }
        Ok(())
    }

    #[test]
    fn pq2_0_tensors_read_as_q2_0_with_the_same_values() -> Result<()> {
        let golden = repack::tests::goldens()
            .into_iter()
            .find(|g| g.ty == "PQ2_0_R8")
            .expect("a PQ2_0_R8 golden");
        let plain = golden.plain();
        let shape = vec![repack::tests::GOLDEN_ROWS as u64, golden.cols as u64];
        let tensor = |name, dtype, data| TestTensor {
            name,
            shape: shape.clone(),
            dtype,
            data,
            offset: None,
        };
        let tensors = [
            tensor("plain.weight", golden.base, plain.clone()),
            tensor("repacked.weight", golden.id, golden.repacked()),
        ];
        let file = write_test_gguf(&base_metadata(), &tensors, DEFAULT_ALIGNMENT);
        let archive = GgufArchive::open_file(file.path())?;
        // d first, then four codes to a byte, the first lowest
        let want = plain
            .as_chunks::<34>()
            .0
            .iter()
            .flat_map(|block| {
                let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
                (0..128).map(move |j| d * (f32::from(block[2 + j / 4] >> (2 * (j % 4)) & 3) - 1.0))
            })
            .collect::<Vec<_>>();
        for tensor in &tensors {
            let info = archive.tensor_info(tensor.name)?;
            assert_eq!(info.dtype().name(), "Q2_0");
            assert_eq!(info.stored_dtype().raw(), tensor.dtype);
            assert_eq!(info.byte_len(), Some(plain.len()));
            let data = archive.tensor_data(tensor.name)?;
            assert_eq!(info.exact_byte_len()?, data.bytes().len());
            let ty = crate::GgufType::Q2_0;
            assert_eq!(crate::dequantize_rows(ty, golden.cols, data.bytes())?, want);
            assert!(archive.mapped_range(tensor.name).is_none());
        }
        Ok(())
    }

    #[test]
    fn repacked_tensor_with_a_partial_group_fails_to_read() -> Result<()> {
        let golden = repack::tests::goldens()
            .into_iter()
            .find(|g| g.ty == "Q4_K_R4")
            .unwrap();
        let rows = repack::tests::GOLDEN_ROWS - 1;
        let mut data = golden.repacked();
        data.truncate(data.len() / repack::tests::GOLDEN_ROWS * rows);
        let file = write_test_gguf(
            &base_metadata(),
            &[TestTensor {
                name: "odd.weight",
                shape: vec![rows as u64, golden.cols as u64],
                dtype: golden.id,
                data,
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let archive = GgufArchive::open_file(file.path())?;
        assert!(archive.tensor_data("odd.weight").is_err());
        Ok(())
    }

    #[test]
    fn a_merged_file_with_split_count_zero_opens_whole() -> Result<()> {
        let merged = write_test_gguf(
            &[
                ("general.architecture", Value::String("qwen3".to_string())),
                (GENERAL_ALIGNMENT, Value::U32(DEFAULT_ALIGNMENT as u32)),
                (SPLIT_NO, Value::U16(0)),
                (SPLIT_COUNT, Value::U16(0)),
                (SPLIT_TENSORS_COUNT, Value::I32(1)),
            ],
            &[TestTensor {
                name: "whole.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![2; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let archive = GgufArchive::open([merged.path()])?;
        assert_eq!(archive.tensor_data("whole.weight")?.bytes(), [2u8; 32]);
        Ok(())
    }

    #[test]
    fn orders_and_validates_split_shards() -> Result<()> {
        let first = write_test_gguf(
            &[
                ("general.architecture", Value::String("qwen3".to_string())),
                (GENERAL_ALIGNMENT, Value::U32(DEFAULT_ALIGNMENT as u32)),
                (SPLIT_NO, Value::U16(0)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(2)),
            ],
            &[TestTensor {
                name: "first.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let second = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(1)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(2)),
            ],
            &[TestTensor {
                name: "second.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );

        let archive = GgufArchive::open([second.path(), first.path()])?;
        assert_eq!(archive.shards()[0].path(), first.path());
        assert_eq!(archive.shards()[1].path(), second.path());
        assert!(archive.contains_tensor("first.weight"));
        assert!(archive.contains_tensor("second.weight"));
        assert_eq!(
            archive
                .metadata_value("general.architecture")
                .unwrap()
                .to_string()?,
            "qwen3"
        );
        Ok(())
    }

    // a checkpoint shard beside a text GGUF: its float tensors under their own names, integer buffers left out
    #[test]
    fn a_safetensors_shard_merges_as_a_checkpoint_projector() -> Result<()> {
        let main_file = write_test_gguf(
            &[
                (
                    "general.architecture",
                    Value::String("nemotron_h_moe".to_string()),
                ),
                (GENERAL_TYPE, Value::String("model".to_string())),
            ],
            &[TestTensor {
                name: "token_embd.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let dir = tempfile::tempdir().map_err(Error::wrap)?;
        let shard = dir.path().join("model-00001-of-00002.safetensors");
        let weight = inference_tensor::Tensor::arange(0f32, 6., &inference_tensor::Device::Cpu)?
            .reshape((2, 3))?
            .to_dtype(inference_tensor::DType::BF16)?;
        let count = inference_tensor::Tensor::new(&[3i64], &inference_tensor::Device::Cpu)?;
        inference_tensor::safetensors::save(
            &HashMap::from([
                (
                    "sound_projection.linear1.weight".to_string(),
                    weight.clone(),
                ),
                ("sound_encoder.norm.num_batches_tracked".to_string(), count),
            ]),
            &shard,
        )?;

        let mut archive = GgufArchive::open([main_file.path()])?;
        let components = GgufArchive::open_components([&shard])?;
        assert_eq!(components.len(), 1);
        archive.merge_components(components)?;
        assert!(matches!(
            archive.metadata_value(CLIP_PROJECTOR_TYPE),
            Some(Value::String(projector)) if projector == CHECKPOINT_PROJECTOR
        ));
        assert!(!archive.contains_tensor("sound_encoder.norm.num_batches_tracked"));
        let info = archive.tensor_info("sound_projection.linear1.weight")?;
        assert_eq!(info.shape(), [2, 3]);
        assert_eq!(info.dtype().raw(), GGML_BF16);
        let read = archive.load_qtensor(
            "sound_projection.linear1.weight",
            &inference_tensor::Device::Cpu,
        )?;
        let read = read.dequantize(&inference_tensor::Device::Cpu)?;
        assert_eq!(
            read.to_vec2::<f32>()?,
            weight
                .to_dtype(inference_tensor::DType::F32)?
                .to_vec2::<f32>()?
        );
        Ok(())
    }

    #[test]
    fn merges_split_mmproj_component() -> Result<()> {
        let main_file = write_test_gguf(
            &[
                ("general.architecture", Value::String("qwen3".to_string())),
                (GENERAL_TYPE, Value::String("model".to_string())),
                ("general.name", Value::String("text".to_string())),
                ("shared.value", Value::U32(7)),
            ],
            &[TestTensor {
                name: "token_embd.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let component_first = write_test_gguf(
            &[
                ("general.architecture", Value::String("clip".to_string())),
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
                ("general.name", Value::String("vision".to_string())),
                (SPLIT_NO, Value::U16(0)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::U32(2)),
                (
                    "clip.projector_type",
                    Value::String("qwen3vl_merger".to_string()),
                ),
                ("shared.value", Value::U32(7)),
            ],
            &[TestTensor {
                name: "v.patch_embd.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![2; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let component_second = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(1)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::U32(2)),
            ],
            &[TestTensor {
                name: "mm.0.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![3; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );

        let mut archive = GgufArchive::open_file(main_file.path())?;
        let component = GgufArchive::open([component_second.path(), component_first.path()])?;
        archive.merge_component(component)?;

        assert_eq!(archive.shards().len(), 3);
        assert_eq!(archive.shards()[0].path(), main_file.path());
        assert_eq!(archive.shards()[1].path(), component_first.path());
        assert_eq!(archive.shards()[2].path(), component_second.path());
        assert_eq!(archive.tensor_info("token_embd.weight")?.shard_index(), 0);
        assert_eq!(archive.tensor_info("v.patch_embd.weight")?.shard_index(), 1);
        assert_eq!(archive.tensor_info("mm.0.weight")?.shard_index(), 2);
        assert_eq!(
            archive.tensor_data("v.patch_embd.weight")?.bytes(),
            vec![2; 32]
        );
        assert_eq!(archive.tensor_data("mm.0.weight")?.bytes(), vec![3; 32]);
        assert_eq!(
            archive
                .metadata_value("general.architecture")
                .unwrap()
                .to_string()?,
            "qwen3"
        );
        assert_eq!(
            archive.metadata_value(GENERAL_TYPE).unwrap().to_string()?,
            "model"
        );
        assert_eq!(
            archive
                .metadata_value("general.name")
                .unwrap()
                .to_string()?,
            "text"
        );
        assert_eq!(
            archive
                .metadata_value("clip.projector_type")
                .unwrap()
                .to_string()?,
            "qwen3vl_merger"
        );
        assert!(archive.metadata_value(SPLIT_COUNT).is_none());
        Ok(())
    }

    #[test]
    fn merges_multiple_mmproj_components() -> Result<()> {
        let main_file = write_test_gguf(&base_metadata(), &[], DEFAULT_ALIGNMENT);
        let vision_file = write_test_gguf(
            &[
                ("general.architecture", Value::String("clip".to_string())),
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
                ("clip.has_vision_encoder", Value::Bool(true)),
            ],
            &[TestTensor {
                name: "v.patch_embd.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let audio_file = write_test_gguf(
            &[
                ("general.architecture", Value::String("clip".to_string())),
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
                ("clip.has_audio_encoder", Value::Bool(true)),
            ],
            &[TestTensor {
                name: "a.position_embd.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![2; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );

        let mut archive = GgufArchive::open_file(main_file.path())?;
        archive.merge_components([
            GgufArchive::open_file(vision_file.path())?,
            GgufArchive::open_file(audio_file.path())?,
        ])?;

        assert_eq!(archive.tensor_info("v.patch_embd.weight")?.shard_index(), 1);
        assert_eq!(
            archive.tensor_info("a.position_embd.weight")?.shard_index(),
            2
        );
        assert!(matches!(
            archive.metadata_value("clip.has_vision_encoder"),
            Some(Value::Bool(true))
        ));
        assert!(matches!(
            archive.metadata_value("clip.has_audio_encoder"),
            Some(Value::Bool(true))
        ));
        Ok(())
    }

    #[test]
    fn opens_split_and_independent_mmproj_components() -> Result<()> {
        let main_file = write_test_gguf(&base_metadata(), &[], DEFAULT_ALIGNMENT);
        let vision_first = write_test_gguf(
            &[
                ("general.architecture", Value::String("clip".to_string())),
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
                (SPLIT_NO, Value::U16(0)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::U32(2)),
            ],
            &[TestTensor {
                name: "v.patch_embd.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let vision_second = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(1)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::U32(2)),
            ],
            &[TestTensor {
                name: "mm.0.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![2; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let audio = write_test_gguf(
            &[
                ("general.architecture", Value::String("clip".to_string())),
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
            ],
            &[TestTensor {
                name: "a.position_embd.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![3; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );

        let components = GgufArchive::open_components([
            vision_second.path(),
            vision_first.path(),
            audio.path(),
        ])?;

        assert_eq!(components.len(), 2);
        assert_eq!(components[0].shards().len(), 2);
        assert!(components[0].contains_tensor("v.patch_embd.weight"));
        assert!(components[0].contains_tensor("mm.0.weight"));
        assert_eq!(components[1].shards().len(), 1);
        assert!(components[1].contains_tensor("a.position_embd.weight"));

        let mut archive = GgufArchive::open_file(main_file.path())?;
        archive.merge_components(components)?;
        assert_eq!(archive.shards().len(), 4);
        assert_eq!(archive.tensor_info("v.patch_embd.weight")?.shard_index(), 1);
        assert_eq!(archive.tensor_info("mm.0.weight")?.shard_index(), 2);
        assert_eq!(
            archive.tensor_info("a.position_embd.weight")?.shard_index(),
            3
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_or_duplicate_mmproj_components() {
        let main_file = write_test_gguf(
            &base_metadata(),
            &[TestTensor {
                name: "duplicate.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let wrong_type_file = write_test_gguf(
            &[(GENERAL_TYPE, Value::String("model".to_string()))],
            &[],
            DEFAULT_ALIGNMENT,
        );
        let duplicate_file = write_test_gguf(
            &[(GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string()))],
            &[TestTensor {
                name: "duplicate.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );

        let mut archive = GgufArchive::open_file(main_file.path()).unwrap();
        let error = archive
            .merge_component(GgufArchive::open_file(wrong_type_file.path()).unwrap())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("must be `mmproj` or `clip-vision`")
        );
        let error = archive
            .merge_component(GgufArchive::open_file(duplicate_file.path()).unwrap())
            .unwrap_err();
        assert!(error.to_string().contains("duplicated across components"));
        assert_eq!(archive.shards().len(), 1);
    }

    // llama.cpp loads the projectors older converters wrote; an untyped archive of another architecture stays out
    #[test]
    fn older_mmproj_typings_merge_as_components() {
        let main_file = write_test_gguf(&base_metadata(), &[], DEFAULT_ALIGNMENT);
        let typings = [
            (
                vec![(GENERAL_TYPE, Value::String(CLIP_VISION_TYPE.to_string()))],
                true,
            ),
            (
                vec![
                    (
                        GENERAL_ARCHITECTURE,
                        Value::String(CLIP_ARCHITECTURE.to_string()),
                    ),
                    (CLIP_PROJECTOR_TYPE, Value::String("gemma3".to_string())),
                ],
                true,
            ),
            (
                vec![(
                    GENERAL_ARCHITECTURE,
                    Value::String(CLIP_ARCHITECTURE.to_string()),
                )],
                false,
            ),
            (
                vec![(GENERAL_ARCHITECTURE, Value::String("llama".to_string()))],
                false,
            ),
        ];
        for (metadata, merges) in typings {
            let component = write_test_gguf(&metadata, &[], DEFAULT_ALIGNMENT);
            let mut archive = GgufArchive::open_file(main_file.path()).unwrap();
            let merged = archive.merge_component(GgufArchive::open_file(component.path()).unwrap());
            assert_eq!(merged.is_ok(), merges, "{metadata:?}");
        }
    }

    #[test]
    fn rejects_conflicting_component_metadata_atomically() {
        let main_file = write_test_gguf(&base_metadata(), &[], DEFAULT_ALIGNMENT);
        let first_file = write_test_gguf(
            &[
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
                (
                    "clip.projector_type",
                    Value::String("qwen3vl_merger".to_string()),
                ),
            ],
            &[TestTensor {
                name: "first.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let second_file = write_test_gguf(
            &[
                (GENERAL_TYPE, Value::String(MMPROJ_TYPE.to_string())),
                ("clip.projector_type", Value::String("gemma3".to_string())),
            ],
            &[TestTensor {
                name: "second.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![2; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );

        let mut archive = GgufArchive::open_file(main_file.path()).unwrap();
        let error = archive
            .merge_components([
                GgufArchive::open_file(first_file.path()).unwrap(),
                GgufArchive::open_file(second_file.path()).unwrap(),
            ])
            .unwrap_err();
        assert!(error.to_string().contains("component metadata key"));
        assert_eq!(archive.shards().len(), 1);
        assert!(!archive.contains_tensor("first.weight"));
        assert!(!archive.contains_tensor("second.weight"));
        assert!(archive.metadata_value("clip.projector_type").is_none());
    }

    #[test]
    fn rejects_duplicate_split_tensor_names() {
        let first = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(0)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(2)),
            ],
            &[TestTensor {
                name: "duplicate.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let second = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(1)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(2)),
            ],
            &[TestTensor {
                name: "duplicate.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![1; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let error = GgufArchive::open([first.path(), second.path()]).unwrap_err();
        assert!(error.to_string().contains("duplicated across shards"));
    }

    #[test]
    fn rejects_incomplete_splits_and_wrong_total_count() {
        let first = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(0)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(1)),
            ],
            &[TestTensor {
                name: "first.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let error = GgufArchive::open_file(first.path()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("were supplied, but split metadata declares 2")
        );

        let first = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(0)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(3)),
            ],
            &[TestTensor {
                name: "first.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let second = write_test_gguf(
            &[
                (SPLIT_NO, Value::U16(1)),
                (SPLIT_COUNT, Value::U16(2)),
                (SPLIT_TENSORS_COUNT, Value::I32(3)),
            ],
            &[TestTensor {
                name: "second.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let error = GgufArchive::open([first.path(), second.path()]).unwrap_err();
        assert!(error.to_string().contains("declares 3 tensors"));
    }

    #[test]
    fn pq2_0_blocks_under_the_id_of_q2_0_load_as_themselves() -> Result<()> {
        const COLS: usize = 128;
        let [q2_0, pq2_0] = [GgufType::Q2_0.id(), GgufType::Pq2_0.id()];
        let blocks = |rows: usize, block: usize| -> Vec<u8> {
            (0..rows * block).map(|at| (at * 37 % 251) as u8).collect()
        };
        let tensor = |name, id, rows: usize, data| TestTensor {
            name,
            shape: vec![rows as u64, COLS as u64],
            dtype: id,
            offset: None,
            data,
        };
        // padding leaves 4 rows as long in either type, and 16 rows apart
        let open = |id, block: usize| {
            let tensors = [
                tensor("few", id, 4, blocks(4, block)),
                tensor("many", id, 16, blocks(16, block)),
            ];
            let file = write_test_gguf(&base_metadata(), &tensors, DEFAULT_ALIGNMENT);
            GgufArchive::open_file(file.path())
        };
        let (as_q2_0, as_pq2_0, true_q2_0) = (open(q2_0, 34)?, open(pq2_0, 34)?, open(q2_0, 36)?);
        for name in ["few", "many"] {
            assert_eq!(as_q2_0.tensor_info(name)?.stored_dtype.raw(), pq2_0);
            assert_eq!(true_q2_0.tensor_info(name)?.stored_dtype.raw(), q2_0);
            let [read, expected] = [&as_q2_0, &as_pq2_0].map(|a| a.tensor_data(name));
            assert!(read?.bytes() == expected?.bytes(), "{name}");
        }

        let mixed = [
            tensor("one", q2_0, 16, blocks(16, 34)),
            tensor("other", q2_0, 16, blocks(16, 36)),
        ];
        let file = write_test_gguf(&base_metadata(), &mixed, DEFAULT_ALIGNMENT);
        assert!(GgufArchive::open_file(file.path()).is_err());
        Ok(())
    }

    #[test]
    fn rejects_truncated_storage_and_unaligned_offsets() {
        let file = write_test_gguf(
            &base_metadata(),
            &[TestTensor {
                name: "truncated.weight",
                shape: vec![8],
                dtype: 0,
                data: vec![0; 32],
                offset: None,
            }],
            DEFAULT_ALIGNMENT,
        );
        let shortened_len = fs::metadata(file.path()).unwrap().len() - 1;
        file.as_file().set_len(shortened_len).unwrap();
        let error = GgufArchive::open_file(file.path()).unwrap_err();
        assert!(error.to_string().contains("storage ends"));

        let file = write_test_gguf(
            &base_metadata(),
            &[
                TestTensor {
                    name: "aligned.weight",
                    shape: vec![32],
                    dtype: 999,
                    data: vec![0; 17],
                    offset: Some(0),
                },
                TestTensor {
                    name: "unaligned.weight",
                    shape: vec![8],
                    dtype: 0,
                    data: vec![0; 32],
                    offset: Some(33),
                },
            ],
            DEFAULT_ALIGNMENT,
        );
        let error = GgufArchive::open_file(file.path()).unwrap_err();
        assert!(error.to_string().contains("not aligned"));
    }

    #[test]
    fn archive_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<GgufArchive>();

        let file = write_test_gguf(&base_metadata(), &[], DEFAULT_ALIGNMENT);
        let archive = Arc::new(GgufArchive::open_file(file.path()).unwrap());
        let copy = archive.clone();
        std::thread::spawn(move || {
            assert_eq!(copy.shards().len(), 1);
        })
        .join()
        .unwrap();
    }
}
