//! Support for the [GGUF file format](https://github.com/philpax/ggml/blob/gguf-spec/docs/gguf.md).
//!
//! Spec: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>

use super::{GgmlDType, QTensor};
use crate::{Context, Device, Result};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use std::collections::HashMap;

pub const DEFAULT_ALIGNMENT: u64 = 32;

// Caps mirror ggml-org/llama.cpp#19856 (GGUF_MAX_STRING_LENGTH,
// GGUF_MAX_ARRAY_ELEMENTS); the dims cap is set below. The depth cap
// bounds recursion through nested `Value::Array` so a crafted file cannot
// overflow the stack with a chain of arrays-of-arrays.
const GGUF_MAX_STRING_LENGTH: u64 = 1 << 30;
const GGUF_MAX_ARRAY_ELEMENTS: u64 = 1 << 30;
// arrays of fixed-size values past this are located, not parsed: a Value per byte of an embedded blob costs 32x
const INLINE_ARRAY_ELEMENTS: u64 = 1 << 20;
// longer metadata arrays are data (vocabularies, embedded tables), not facts a summary reports
const SUMMARY_ARRAY_ELEMENTS: u64 = 64;
const GGML_MAX_DIMS: usize = 4;
// past ggml's own limit: ComfyUI-GGUF keeps a 3D conv at its 5-dim shape
const GGUF_MAX_TENSOR_DIMS: u32 = 8;
// the version llama.cpp writes; 2 and 3 lay a little-endian file out alike
const WRITTEN_VERSION: u32 = 3;
const GGUF_MAX_VALUE_DEPTH: usize = 64;

// `file_size` is the byte length captured once up front, so this avoids
// seeking to the end and back on every length-prefixed read.
fn remaining_bytes<R: std::io::Seek>(reader: &mut R, file_size: u64) -> Result<u64> {
    let cur = reader.stream_position()?;
    Ok(file_size.saturating_sub(cur))
}

fn read_length<R: std::io::Read>(reader: &mut R, magic: &VersionedMagic) -> Result<u64> {
    match magic {
        VersionedMagic::GgufV1 => Ok(reader.read_u32::<LittleEndian>()? as u64),
        VersionedMagic::GgufV2 | VersionedMagic::GgufV3 => Ok(reader.read_u64::<LittleEndian>()?),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Magic {
    Gguf,
}

impl TryFrom<u32> for Magic {
    type Error = crate::Error;
    fn try_from(value: u32) -> Result<Self> {
        let magic = match value {
            0x46554747 | 0x47475546 => Self::Gguf,
            _ => crate::bail!("unknown magic 0x{value:08x}"),
        };
        Ok(magic)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VersionedMagic {
    GgufV1,
    GgufV2,
    GgufV3,
}

impl VersionedMagic {
    fn read<R: std::io::Read>(reader: &mut R) -> Result<Self> {
        let magic = reader.read_u32::<LittleEndian>()?;
        let magic = Magic::try_from(magic)?;
        let version = reader.read_u32::<LittleEndian>()?;
        let versioned_magic = match (magic, version) {
            (Magic::Gguf, 1) => Self::GgufV1,
            (Magic::Gguf, 2) => Self::GgufV2,
            (Magic::Gguf, 3) => Self::GgufV3,
            _ => crate::bail!("gguf: unsupported magic/version {magic:?}/{version}"),
        };
        Ok(versioned_magic)
    }

    fn length_prefix_size(&self) -> u64 {
        match self {
            Self::GgufV1 => 4,
            Self::GgufV2 | Self::GgufV3 => 8,
        }
    }
}

#[derive(Debug)]
pub struct TensorInfo {
    pub ggml_dtype: GgmlDType,
    pub shape: crate::Shape,
    pub offset: u64,
}

impl TensorInfo {
    pub fn read<R: std::io::Seek + std::io::Read>(
        &self,
        reader: &mut R,
        tensor_data_offset: u64,
        device: &Device,
    ) -> Result<QTensor> {
        let tensor_elems = self.shape.elem_count();
        let block_size = self.ggml_dtype.block_size();
        if !tensor_elems.is_multiple_of(block_size) {
            crate::bail!(
                "the number of elements {tensor_elems} is not divisible by the block size {block_size}"
            )
        }
        let size_in_bytes = tensor_elems / block_size * self.ggml_dtype.type_size();
        let tensor_start = tensor_data_offset.saturating_add(self.offset);
        let file_size = reader.seek(std::io::SeekFrom::End(0))?;
        let remaining = file_size.saturating_sub(tensor_start);
        if size_in_bytes as u64 > remaining {
            crate::bail!(
                "tensor needs {size_in_bytes} bytes at offset {tensor_start}, only {remaining} remaining in file"
            )
        }
        let mut raw_data = vec![0u8; size_in_bytes];
        reader.seek(std::io::SeekFrom::Start(tensor_start))?;
        reader.read_exact(&mut raw_data)?;
        super::ggml_file::qtensor_from_ggml(
            self.ggml_dtype,
            &raw_data,
            self.shape.dims().to_vec(),
            device,
        )
    }
}

/// A metadata array left in the file: `len` values of `value_type` starting at byte `offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LargeArray {
    pub value_type: ValueType,
    pub len: u64,
    pub offset: u64,
}

#[derive(Debug)]
pub struct Content {
    pub magic: VersionedMagic,
    pub metadata: HashMap<String, Value>,
    /// Top-level arrays of fixed-size values too long to parse into `metadata`; read them with `read_large_array`.
    pub large_arrays: HashMap<String, LargeArray>,
    pub tensor_infos: HashMap<String, TensorInfo>,
    pub tensor_data_offset: u64,
}

fn read_string<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
    magic: &VersionedMagic,
    file_size: u64,
) -> Result<String> {
    let len = read_length(reader, magic)?;
    if len > GGUF_MAX_STRING_LENGTH {
        crate::bail!("gguf: string length {len} exceeds max {GGUF_MAX_STRING_LENGTH}")
    }
    let remaining = remaining_bytes(reader, file_size)?;
    if len > remaining {
        crate::bail!("gguf: string length {len} exceeds remaining file bytes {remaining}")
    }
    let mut v = vec![0u8; len as usize];
    reader.read_exact(&mut v)?;
    // GGUF strings are supposed to be non-null terminated but in practice this happens.
    while let Some(0) = v.last() {
        v.pop();
    }
    // GGUF strings are utf8 encoded but there are cases that don't seem to be valid.
    Ok(String::from_utf8_lossy(&v).into_owned())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueType {
    // The value is a 8-bit unsigned integer.
    U8,
    // The value is a 8-bit signed integer.
    I8,
    // The value is a 16-bit unsigned little-endian integer.
    U16,
    // The value is a 16-bit signed little-endian integer.
    I16,
    // The value is a 32-bit unsigned little-endian integer.
    U32,
    // The value is a 32-bit signed little-endian integer.
    I32,
    // The value is a 64-bit unsigned little-endian integer.
    U64,
    // The value is a 64-bit signed little-endian integer.
    I64,
    // The value is a 32-bit IEEE754 floating point number.
    F32,
    // The value is a 64-bit IEEE754 floating point number.
    F64,
    // The value is a boolean.
    // 1-byte value where 0 is false and 1 is true.
    // Anything else is invalid, and should be treated as either the model being invalid or the reader being buggy.
    Bool,
    // The value is a UTF-8 non-null-terminated string, with length prepended.
    String,
    // The value is an array of other values, with the length and type prepended.
    // Arrays can be nested, and the length of the array is the number of elements in the array, not the number of bytes.
    Array,
}

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn value_type(&self) -> ValueType {
        match self {
            Self::U8(_) => ValueType::U8,
            Self::I8(_) => ValueType::I8,
            Self::U16(_) => ValueType::U16,
            Self::I16(_) => ValueType::I16,
            Self::U32(_) => ValueType::U32,
            Self::I32(_) => ValueType::I32,
            Self::U64(_) => ValueType::U64,
            Self::I64(_) => ValueType::I64,
            Self::F32(_) => ValueType::F32,
            Self::F64(_) => ValueType::F64,
            Self::Bool(_) => ValueType::Bool,
            Self::String(_) => ValueType::String,
            Self::Array(_) => ValueType::Array,
        }
    }

    pub fn to_u8(&self) -> Result<u8> {
        match self {
            Self::U8(v) => Ok(*v),
            v => crate::bail!("not a u8 {v:?}"),
        }
    }

    pub fn to_i8(&self) -> Result<i8> {
        match self {
            Self::I8(v) => Ok(*v),
            v => crate::bail!("not a i8 {v:?}"),
        }
    }

    pub fn to_u16(&self) -> Result<u16> {
        match self {
            Self::U16(v) => Ok(*v),
            v => crate::bail!("not a u16 {v:?}"),
        }
    }

    pub fn to_i16(&self) -> Result<i16> {
        match self {
            Self::I16(v) => Ok(*v),
            v => crate::bail!("not a i16 {v:?}"),
        }
    }

    pub fn to_u32(&self) -> Result<u32> {
        match self {
            Self::U32(v) => Ok(*v),
            v => crate::bail!("not a u32 {v:?}"),
        }
    }

    pub fn to_i32(&self) -> Result<i32> {
        match self {
            Self::I32(v) => Ok(*v),
            v => crate::bail!("not a i32 {v:?}"),
        }
    }

    /// This will also automatically upcast any integral types which will not truncate.
    pub fn to_u64(&self) -> Result<u64> {
        match self {
            Self::U64(v) => Ok(*v),
            // Autoupcast cases here
            Self::U8(v) => Ok(*v as u64),
            Self::U16(v) => Ok(*v as u64),
            Self::U32(v) => Ok(*v as u64),
            Self::Bool(v) => Ok(*v as u64),
            v => crate::bail!("not a u64 or upcastable to u64 {v:?}"),
        }
    }

    pub fn to_i64(&self) -> Result<i64> {
        match self {
            Self::I64(v) => Ok(*v),
            v => crate::bail!("not a i64 {v:?}"),
        }
    }

    pub fn to_f32(&self) -> Result<f32> {
        match self {
            Self::F32(v) => Ok(*v),
            v => crate::bail!("not a f32 {v:?}"),
        }
    }

    pub fn to_f64(&self) -> Result<f64> {
        match self {
            Self::F64(v) => Ok(*v),
            v => crate::bail!("not a f64 {v:?}"),
        }
    }

    pub fn to_bool(&self) -> Result<bool> {
        match self {
            Self::Bool(v) => Ok(*v),
            v => crate::bail!("not a bool {v:?}"),
        }
    }

    pub fn to_vec(&self) -> Result<&Vec<Value>> {
        match self {
            Self::Array(v) => Ok(v),
            v => crate::bail!("not a vec {v:?}"),
        }
    }

    pub fn to_string(&self) -> Result<&String> {
        match self {
            Self::String(v) => Ok(v),
            v => crate::bail!("not a string {v:?}"),
        }
    }

    fn read<R: std::io::Read + std::io::Seek>(
        reader: &mut R,
        value_type: ValueType,
        magic: &VersionedMagic,
        depth: usize,
        file_size: u64,
    ) -> Result<Self> {
        if depth > GGUF_MAX_VALUE_DEPTH {
            crate::bail!("gguf: value nesting depth exceeds max {GGUF_MAX_VALUE_DEPTH}")
        }
        let v = match value_type {
            ValueType::U8 => Self::U8(reader.read_u8()?),
            ValueType::I8 => Self::I8(reader.read_i8()?),
            ValueType::U16 => Self::U16(reader.read_u16::<LittleEndian>()?),
            ValueType::I16 => Self::I16(reader.read_i16::<LittleEndian>()?),
            ValueType::U32 => Self::U32(reader.read_u32::<LittleEndian>()?),
            ValueType::I32 => Self::I32(reader.read_i32::<LittleEndian>()?),
            ValueType::U64 => Self::U64(reader.read_u64::<LittleEndian>()?),
            ValueType::I64 => Self::I64(reader.read_i64::<LittleEndian>()?),
            ValueType::F32 => Self::F32(reader.read_f32::<LittleEndian>()?),
            ValueType::F64 => Self::F64(reader.read_f64::<LittleEndian>()?),
            ValueType::Bool => match reader.read_u8()? {
                0 => Self::Bool(false),
                1 => Self::Bool(true),
                b => crate::bail!("unexpected bool value {b}"),
            },
            ValueType::String => Self::String(read_string(reader, magic, file_size)?),
            ValueType::Array => {
                let value_type = reader.read_u32::<LittleEndian>()?;
                let value_type = ValueType::from_u32(value_type)?;
                let len = read_length(reader, magic)?;
                if len > GGUF_MAX_ARRAY_ELEMENTS {
                    crate::bail!("gguf: array length {len} exceeds max {GGUF_MAX_ARRAY_ELEMENTS}")
                }
                let needed = len.saturating_mul(value_type.min_disk_size(magic));
                let remaining = remaining_bytes(reader, file_size)?;
                if needed > remaining {
                    crate::bail!(
                        "gguf: array of {len} elements needs at least {needed} bytes, only {remaining} remaining"
                    )
                }
                let mut vs = Vec::new();
                for _ in 0..len {
                    vs.push(Value::read(
                        reader,
                        value_type,
                        magic,
                        depth + 1,
                        file_size,
                    )?)
                }
                Self::Array(vs)
            }
        };
        Ok(v)
    }

    fn write<W: std::io::Write>(&self, w: &mut W) -> Result<()> {
        match self {
            &Self::U8(v) => w.write_u8(v)?,
            &Self::I8(v) => w.write_i8(v)?,
            &Self::U16(v) => w.write_u16::<LittleEndian>(v)?,
            &Self::I16(v) => w.write_i16::<LittleEndian>(v)?,
            &Self::U32(v) => w.write_u32::<LittleEndian>(v)?,
            &Self::I32(v) => w.write_i32::<LittleEndian>(v)?,
            &Self::U64(v) => w.write_u64::<LittleEndian>(v)?,
            &Self::I64(v) => w.write_i64::<LittleEndian>(v)?,
            &Self::F32(v) => w.write_f32::<LittleEndian>(v)?,
            &Self::F64(v) => w.write_f64::<LittleEndian>(v)?,
            &Self::Bool(v) => w.write_u8(u8::from(v))?,
            Self::String(v) => write_string(w, v.as_str())?,
            Self::Array(v) => {
                // The `Value` type does not enforce that all the values in an Array have the same
                // type.
                let value_type = if v.is_empty() {
                    // Doesn't matter, the array is empty.
                    ValueType::U32
                } else {
                    let value_type: std::collections::HashSet<_> =
                        v.iter().map(|elem| elem.value_type()).collect();
                    if value_type.len() != 1 {
                        crate::bail!("multiple value-types in the same array {value_type:?}")
                    }
                    value_type.into_iter().next().context("empty value_type")?
                };
                w.write_u32::<LittleEndian>(value_type.to_u32())?;
                w.write_u64::<LittleEndian>(v.len() as u64)?;
                for elem in v.iter() {
                    elem.write(w)?
                }
            }
        }
        Ok(())
    }
}

impl ValueType {
    fn from_u32(v: u32) -> Result<Self> {
        let v = match v {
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
            v => crate::bail!("unrecognized value-type {v:#08x}"),
        };
        Ok(v)
    }

    fn to_u32(self) -> u32 {
        match self {
            Self::U8 => 0,
            Self::I8 => 1,
            Self::U16 => 2,
            Self::I16 => 3,
            Self::U32 => 4,
            Self::I32 => 5,
            Self::F32 => 6,
            Self::Bool => 7,
            Self::String => 8,
            Self::Array => 9,
            Self::U64 => 10,
            Self::I64 => 11,
            Self::F64 => 12,
        }
    }

    /// Minimum on-disk size of one value of this type, used to reject array
    /// lengths that exceed the remaining file size before allocating.
    fn min_disk_size(&self, magic: &VersionedMagic) -> u64 {
        match self {
            Self::U8 | Self::I8 | Self::Bool => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
            Self::String => magic.length_prefix_size(),
            Self::Array => 4 + magic.length_prefix_size(),
        }
    }
}

// Seeks past an array of over SUMMARY_ARRAY_ELEMENTS fixed-size values or strings; false leaves any other unread.
fn skip_long_array<R: std::io::Seek + std::io::Read>(
    reader: &mut R,
    value_type: ValueType,
    magic: &VersionedMagic,
    file_size: u64,
) -> Result<bool> {
    if value_type != ValueType::Array {
        return Ok(false);
    }
    let start = reader.stream_position()?;
    let element = ValueType::from_u32(reader.read_u32::<LittleEndian>()?)?;
    let len = read_length(reader, magic)?;
    if len <= SUMMARY_ARRAY_ELEMENTS || element == ValueType::Array {
        reader.seek(std::io::SeekFrom::Start(start))?;
        return Ok(false);
    }
    if element == ValueType::String {
        // read through the reader's buffer: a seek or position query per short string costs a syscall each
        let mut scratch = Vec::new();
        for _ in 0..len {
            let bytes = read_length(reader, magic)?;
            if bytes > GGUF_MAX_STRING_LENGTH {
                crate::bail!("gguf: string length {bytes} exceeds max {GGUF_MAX_STRING_LENGTH}")
            }
            scratch.resize(bytes as usize, 0);
            reader.read_exact(&mut scratch)?;
        }
        return Ok(true);
    }
    let bytes = len.saturating_mul(element.min_disk_size(magic));
    if bytes > remaining_bytes(reader, file_size)? {
        crate::bail!("gguf: array of {len} elements needs {bytes} bytes, past the end of the file")
    }
    reader.seek(std::io::SeekFrom::Current(bytes as i64))?;
    Ok(true)
}

/// Skips past a long array of fixed-size values and returns where it is; any other value is left unread.
fn large_array<R: std::io::Seek + std::io::Read>(
    reader: &mut R,
    value_type: ValueType,
    magic: &VersionedMagic,
    file_size: u64,
) -> Result<Option<LargeArray>> {
    if value_type != ValueType::Array {
        return Ok(None);
    }
    let start = reader.stream_position()?;
    let element = ValueType::from_u32(reader.read_u32::<LittleEndian>()?)?;
    let len = read_length(reader, magic)?;
    let fixed = !matches!(element, ValueType::String | ValueType::Array);
    if !fixed || len <= INLINE_ARRAY_ELEMENTS {
        reader.seek(std::io::SeekFrom::Start(start))?;
        return Ok(None);
    }
    let offset = reader.stream_position()?;
    let bytes = len.saturating_mul(element.min_disk_size(magic));
    if bytes > file_size.saturating_sub(offset) {
        crate::bail!("gguf: array of {len} elements needs {bytes} bytes, past the end of the file")
    }
    reader.seek(std::io::SeekFrom::Start(offset + bytes))?;
    Ok(Some(LargeArray {
        value_type: element,
        len,
        offset,
    }))
}

const ARCHITECTURE_KEY: &str = "general.architecture";

/// `general.architecture` when it is the first key, as llama.cpp and gguf-py write it; reads only the header and that key.
pub fn peek_architecture<R: std::io::Seek + std::io::Read>(
    reader: &mut R,
) -> Result<Option<String>> {
    let start = reader.stream_position()?;
    let file_size = reader.seek(std::io::SeekFrom::End(0))?;
    reader.seek(std::io::SeekFrom::Start(start))?;
    let magic = VersionedMagic::read(reader)?;
    let _tensor_count = read_length(reader, &magic)?;
    if read_length(reader, &magic)? == 0
        || read_string(reader, &magic, file_size)? != ARCHITECTURE_KEY
    {
        return Ok(None);
    }
    match ValueType::from_u32(reader.read_u32::<LittleEndian>()?)? {
        ValueType::String => Ok(Some(read_string(reader, &magic, file_size)?)),
        _ => Ok(None),
    }
}

/// Drops the leading ones ggml's writer pads with from a file's tensor shapes (outermost first).
///
/// It writes four dims for every tensor, so a vector of 32 is `[1, 1, 1, 32]`; other writers store each tensor's own
/// rank, and those files are left alone. A real size of 1 in front is lost with the padding: readers that know the shape
/// they want compare with [`same_but_for_unit_dims`].
pub fn drop_padding_dims(shapes: &mut [&mut Vec<usize>]) {
    if shapes.iter().any(|dims| dims.len() != GGML_MAX_DIMS) {
        return;
    }
    for dims in shapes {
        let padding = dims.iter().take_while(|&&dim| dim == 1).count();
        dims.drain(..padding.min(GGML_MAX_DIMS - 1));
    }
}

/// Whether two shapes hold the same values in the same order, sizes of 1 aside.
pub fn same_but_for_unit_dims(a: &[usize], b: &[usize]) -> bool {
    let sizes =
        |dims: &[usize]| -> Vec<usize> { dims.iter().copied().filter(|&d| d != 1).collect() };
    sizes(a) == sizes(b)
}

/// A tensor's entry in a GGUF's table, its dtype the raw GGML id (types this crate cannot run included).
#[derive(Debug, Clone)]
pub struct RawTensorInfo {
    pub ggml_dtype: u32,
    pub shape: crate::Shape,
    pub offset: u64,
}

/// Everything in a GGUF before its tensor data, read without converting tensor dtypes: what inspecting a file
/// needs, from files whose tensors this crate cannot load too.
#[derive(Debug)]
pub struct Header {
    pub magic: VersionedMagic,
    pub metadata: HashMap<String, Value>,
    /// Top-level arrays of fixed-size values too long to parse into `metadata`, left in the file.
    pub large_arrays: HashMap<String, LargeArray>,
    pub tensor_infos: HashMap<String, RawTensorInfo>,
    pub tensor_data_offset: u64,
    /// Where the metadata entries lie in the file, for copying them into another as they are.
    pub metadata_span: std::ops::Range<u64>,
    /// The tensors' names in the order of the file's table.
    pub tensor_order: Vec<String>,
}

impl Header {
    pub fn read<R: std::io::Seek + std::io::Read>(reader: &mut R) -> Result<Self> {
        Self::read_with(reader, false)
    }

    /// `read` without metadata arrays longer than a few dozen values (a tokenizer's vocabulary, a model's
    /// embedded data): they are skipped, not kept, so a summary of a large file stays cheap.
    pub fn read_summary<R: std::io::Seek + std::io::Read>(reader: &mut R) -> Result<Self> {
        Self::read_with(reader, true)
    }

    fn read_with<R: std::io::Seek + std::io::Read>(
        reader: &mut R,
        skip_long_arrays: bool,
    ) -> Result<Self> {
        // Capture the file size once so the bounds checks below don't have to
        // seek to the end and back on every length-prefixed read.
        let start = reader.stream_position()?;
        let file_size = reader.seek(std::io::SeekFrom::End(0))?;
        reader.seek(std::io::SeekFrom::Start(start))?;

        let magic = VersionedMagic::read(reader)?;
        let tensor_count = read_length(reader, &magic)?;
        let metadata_kv_count = read_length(reader, &magic)?;

        if tensor_count > GGUF_MAX_ARRAY_ELEMENTS {
            crate::bail!("gguf: tensor_count {tensor_count} exceeds max {GGUF_MAX_ARRAY_ELEMENTS}")
        }
        if metadata_kv_count > GGUF_MAX_ARRAY_ELEMENTS {
            crate::bail!(
                "gguf: metadata_kv_count {metadata_kv_count} exceeds max {GGUF_MAX_ARRAY_ELEMENTS}"
            )
        }

        // Reject header-declared counts that can't fit in the file at minimum size.
        // Per-entry minima: a metadata kv is at least `key_len_prefix + u32 value_type
        // + 1 byte value`; a tensor info is at least `name_len_prefix + u32 n_dims
        // + u32 dtype + u64 offset`.
        let prefix = magic.length_prefix_size();
        let min_per_kv = prefix + 4 + 1;
        let min_per_tensor = prefix + 4 + 4 + 8;
        let needed = metadata_kv_count
            .saturating_mul(min_per_kv)
            .saturating_add(tensor_count.saturating_mul(min_per_tensor));
        let remaining = remaining_bytes(reader, file_size)?;
        if needed > remaining {
            crate::bail!(
                "gguf: header declares {tensor_count} tensors and {metadata_kv_count} metadata entries, needs at least {needed} bytes, only {remaining} remaining"
            )
        }

        let metadata_start = reader.stream_position()?;
        let mut metadata = HashMap::new();
        let mut large_arrays = HashMap::new();
        for _idx in 0..metadata_kv_count {
            let key = read_string(reader, &magic, file_size)?;
            let value_type = reader.read_u32::<LittleEndian>()?;
            let value_type = ValueType::from_u32(value_type)?;
            if skip_long_arrays && skip_long_array(reader, value_type, &magic, file_size)? {
                continue;
            }
            if let Some(array) = large_array(reader, value_type, &magic, file_size)? {
                large_arrays.insert(key, array);
                continue;
            }
            let value = Value::read(reader, value_type, &magic, 0, file_size)?;
            metadata.insert(key, value);
        }
        let metadata_span = metadata_start..reader.stream_position()?;
        let mut entries = Vec::with_capacity(tensor_count as usize);
        for _idx in 0..tensor_count {
            let tensor_name = read_string(reader, &magic, file_size)?;
            let n_dimensions = reader.read_u32::<LittleEndian>()?;
            if n_dimensions > GGUF_MAX_TENSOR_DIMS {
                crate::bail!(
                    "gguf: tensor '{tensor_name}' has {n_dimensions} dimensions, max is {GGUF_MAX_TENSOR_DIMS}"
                )
            }

            let mut dimensions: Vec<usize> = match magic {
                VersionedMagic::GgufV1 => {
                    let mut dimensions = vec![0; n_dimensions as usize];
                    reader.read_u32_into::<LittleEndian>(&mut dimensions)?;
                    dimensions.into_iter().map(|c| c as usize).collect()
                }
                VersionedMagic::GgufV2 | VersionedMagic::GgufV3 => {
                    let mut dimensions = vec![0; n_dimensions as usize];
                    reader.read_u64_into::<LittleEndian>(&mut dimensions)?;
                    dimensions.into_iter().map(|c| c as usize).collect()
                }
            };

            dimensions.reverse();
            let ggml_dtype = reader.read_u32::<LittleEndian>()?;
            let offset = reader.read_u64::<LittleEndian>()?;
            entries.push((tensor_name, dimensions, ggml_dtype, offset));
        }
        drop_padding_dims(
            &mut entries
                .iter_mut()
                .map(|entry| &mut entry.1)
                .collect::<Vec<_>>(),
        );
        let tensor_order = entries.iter().map(|entry| entry.0.clone()).collect();
        let tensor_infos = entries
            .into_iter()
            .map(|(name, dims, ggml_dtype, offset)| {
                let shape = crate::Shape::from(dims);
                let info = RawTensorInfo {
                    ggml_dtype,
                    shape,
                    offset,
                };
                (name, info)
            })
            .collect();
        let position = reader.stream_position()?;
        let alignment = match metadata.get("general.alignment") {
            Some(Value::U8(v)) => *v as u64,
            Some(Value::U16(v)) => *v as u64,
            Some(Value::U32(v)) => *v as u64,
            Some(Value::I8(v)) if *v >= 0 => *v as u64,
            Some(Value::I16(v)) if *v >= 0 => *v as u64,
            Some(Value::I32(v)) if *v >= 0 => *v as u64,
            _ => DEFAULT_ALIGNMENT,
        };
        let tensor_data_offset = position.div_ceil(alignment) * alignment;
        Ok(Self {
            magic,
            metadata,
            large_arrays,
            tensor_infos,
            tensor_data_offset,
            metadata_span,
            tensor_order,
        })
    }
}

fn read_large_array(
    arrays: &HashMap<String, LargeArray>,
    magic: &VersionedMagic,
    reader: &mut dyn ReadSeek,
    name: &str,
    range: std::ops::Range<u64>,
) -> Result<Vec<u8>> {
    let Some(array) = arrays.get(name) else {
        crate::bail!("gguf: no large array {name}")
    };
    if range.start > range.end || range.end > array.len {
        crate::bail!("gguf: {range:?} is outside {name}'s {} elements", array.len)
    }
    let size = array.value_type.min_disk_size(magic);
    reader.seek(std::io::SeekFrom::Start(array.offset + range.start * size))?;
    let mut bytes = vec![0u8; ((range.end - range.start) * size) as usize];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}

/// A reader a large array is read back through.
pub trait ReadSeek: std::io::Read + std::io::Seek {}

impl<R: std::io::Read + std::io::Seek> ReadSeek for R {}

impl Header {
    /// The raw little-endian bytes of `range` (in elements) of a large array.
    pub fn read_large_array(
        &self,
        reader: &mut dyn ReadSeek,
        name: &str,
        range: std::ops::Range<u64>,
    ) -> Result<Vec<u8>> {
        read_large_array(&self.large_arrays, &self.magic, reader, name, range)
    }
}

impl Content {
    /// The raw little-endian bytes of `range` (in elements) of a large array.
    pub fn read_large_array(
        &self,
        reader: &mut dyn ReadSeek,
        name: &str,
        range: std::ops::Range<u64>,
    ) -> Result<Vec<u8>> {
        read_large_array(&self.large_arrays, &self.magic, reader, name, range)
    }

    pub fn read<R: std::io::Seek + std::io::Read>(reader: &mut R) -> Result<Self> {
        let header = Header::read(reader)?;
        let tensor_infos = header
            .tensor_infos
            .into_iter()
            .map(|(name, info)| {
                let ggml_dtype = GgmlDType::from_u32(info.ggml_dtype)?;
                Ok((
                    name,
                    TensorInfo {
                        ggml_dtype,
                        shape: info.shape,
                        offset: info.offset,
                    },
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            magic: header.magic,
            metadata: header.metadata,
            large_arrays: header.large_arrays,
            tensor_infos,
            tensor_data_offset: header.tensor_data_offset,
        })
    }

    pub fn tensor<R: std::io::Seek + std::io::Read>(
        &self,
        reader: &mut R,
        name: &str,
        device: &Device,
    ) -> Result<QTensor> {
        let tensor_info = match self.tensor_infos.get(name) {
            Some(tensor_info) => tensor_info,
            None => crate::bail!("cannot find tensor info for {name}"),
        };
        tensor_info.read(reader, self.tensor_data_offset, device)
    }
}

fn write_string<W: std::io::Write>(w: &mut W, str: &str) -> Result<()> {
    let bytes = str.as_bytes();
    w.write_u64::<LittleEndian>(bytes.len() as u64)?;
    w.write_all(bytes)?;
    Ok(())
}

/// A tensor's entry in a GGUF's table written ahead of its data: its dims (outermost first), ggml type id and size.
pub struct TensorEntry<'a> {
    pub name: &'a str,
    pub dims: &'a [usize],
    pub ggml_dtype: u32,
    pub size_in_bytes: usize,
}

fn padding(len: usize) -> usize {
    31 - (31 + len) % 32
}

/// A GGUF up to its tensor data: `kv_count` metadata entries already serialized as `kv_bytes`, then the table of
/// `tensors`, whose data [`write_tensor_data`] appends in the same order.
pub fn write_header<W: std::io::Seek + std::io::Write>(
    w: &mut W,
    kv_count: usize,
    kv_bytes: &[u8],
    tensors: &[TensorEntry<'_>],
) -> Result<()> {
    w.write_u32::<LittleEndian>(0x46554747)?;
    w.write_u32::<LittleEndian>(WRITTEN_VERSION)?;
    w.write_u64::<LittleEndian>(tensors.len() as u64)?;
    w.write_u64::<LittleEndian>(kv_count as u64)?;
    w.write_all(kv_bytes)?;
    let mut offset = 0usize;
    for tensor in tensors {
        write_string(w, tensor.name)?;
        w.write_u32::<LittleEndian>(tensor.dims.len() as u32)?;
        for &dim in tensor.dims.iter().rev() {
            w.write_u64::<LittleEndian>(dim as u64)?;
        }
        w.write_u32::<LittleEndian>(tensor.ggml_dtype)?;
        w.write_u64::<LittleEndian>(offset as u64)?;
        offset += tensor.size_in_bytes + padding(tensor.size_in_bytes);
    }
    let pos = w.stream_position()? as usize;
    w.write_all(&vec![0u8; padding(pos)])?;
    Ok(())
}

/// One tensor's data after [`write_header`], padded to the next tensor's offset.
pub fn write_tensor_data<W: std::io::Write>(w: &mut W, data: &[u8]) -> Result<()> {
    w.write_all(data)?;
    write_tensor_padding(w, data.len())
}

/// The padding after a tensor of `size_in_bytes` whose data was written in pieces.
pub fn write_tensor_padding<W: std::io::Write>(w: &mut W, size_in_bytes: usize) -> Result<()> {
    w.write_all(&vec![0u8; padding(size_in_bytes)])?;
    Ok(())
}

/// `metadata` as the key/value bytes [`write_header`] takes.
pub fn metadata_bytes(metadata: &[(&str, &Value)]) -> Result<Vec<u8>> {
    let mut kv_bytes = Vec::new();
    for (name, value) in metadata.iter() {
        write_string(&mut kv_bytes, name)?;
        kv_bytes.write_u32::<LittleEndian>(value.value_type().to_u32())?;
        value.write(&mut kv_bytes)?;
    }
    Ok(kv_bytes)
}

pub fn write<W: std::io::Seek + std::io::Write>(
    w: &mut W,
    metadata: &[(&str, &Value)],
    tensors: &[(&str, &QTensor)],
) -> Result<()> {
    let kv_bytes = metadata_bytes(metadata)?;
    let entries = tensors
        .iter()
        .map(|(name, tensor)| TensorEntry {
            name,
            dims: tensor.shape().dims(),
            ggml_dtype: tensor.dtype().to_u32(),
            size_in_bytes: tensor.storage_size_in_bytes(),
        })
        .collect::<Vec<_>>();
    write_header(w, metadata.len(), &kv_bytes, &entries)?;
    for (_name, tensor) in tensors.iter() {
        write_tensor_data(w, &tensor.data()?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_skips_long_arrays_and_keeps_the_rest() -> Result<()> {
        let tokens = Value::Array(
            (0..SUMMARY_ARRAY_ELEMENTS + 1)
                .map(|i| Value::String(format!("token{i}")))
                .collect(),
        );
        let scores = Value::Array(
            (0..SUMMARY_ARRAY_ELEMENTS + 1)
                .map(|i| Value::F32(i as f32))
                .collect(),
        );
        let short = Value::Array(vec![Value::U32(1), Value::U32(2)]);
        let name = Value::String("tiny".to_string());
        let mut file = std::io::Cursor::new(Vec::new());
        write(
            &mut file,
            &[
                ("tokenizer.tokens", &tokens),
                ("tokenizer.scores", &scores),
                ("short", &short),
                ("general.name", &name),
            ],
            &[],
        )?;
        file.set_position(0);
        let summary = Header::read_summary(&mut file)?;
        assert!(!summary.metadata.contains_key("tokenizer.tokens"));
        assert!(!summary.metadata.contains_key("tokenizer.scores"));
        assert_eq!(summary.metadata["short"].to_vec()?.len(), 2);
        assert_eq!(summary.metadata["general.name"].to_string()?, "tiny");
        file.set_position(0);
        let full = Header::read(&mut file)?;
        assert_eq!(full.metadata["tokenizer.tokens"].to_vec()?.len(), 65);
        assert_eq!(full.tensor_data_offset, summary.tensor_data_offset);
        Ok(())
    }

    fn read_back(shapes: &[(&str, &[usize])]) -> Result<HashMap<String, crate::Tensor>> {
        let tensors = shapes
            .iter()
            .map(|(_, stored)| {
                let t = crate::Tensor::zeros(*stored, crate::DType::F32, &Device::Cpu)?;
                QTensor::quantize(&t, GgmlDType::F32)
            })
            .collect::<Result<Vec<_>>>()?;
        let named = shapes.iter().map(|s| s.0).zip(&tensors).collect::<Vec<_>>();
        let mut file = std::io::Cursor::new(Vec::new());
        write(&mut file, &[], &named)?;
        file.set_position(0);
        let content = Content::read(&mut file)?;
        shapes
            .iter()
            .map(|(name, _)| {
                let t = content.tensor(&mut file, name, &Device::Cpu)?;
                Ok((name.to_string(), t.dequantize(&Device::Cpu)?))
            })
            .collect()
    }

    #[test]
    fn dims_written_in_full_read_as_the_tensors_own() -> Result<()> {
        use crate::nn::{VarBuilder, var_builder::GgufTensors};
        let stored: [(&str, &[usize]); 5] = [
            ("vector", &[1, 1, 1, 6]),
            ("matrix", &[1, 1, 2, 3]),
            ("kernel", &[2, 1, 1, 3]),
            ("bias", &[1, 2, 1, 1]),
            ("one", &[1, 1, 1, 1]),
        ];
        let own_rank: [(&str, &[usize]); 5] = [
            ("vector", &[6]),
            ("matrix", &[2, 3]),
            ("kernel", &[2, 1, 1, 3]),
            ("bias", &[2, 1, 1]),
            ("one", &[1]),
        ];
        let tensors = read_back(&stored)?;
        for (name, dims) in own_rank {
            assert_eq!(tensors[name].dims(), dims, "{name}");
        }
        let vb = VarBuilder::from_backend(
            Box::new(GgufTensors(tensors)),
            crate::DType::F32,
            Device::Cpu,
        );
        for (name, dims) in stored {
            assert_eq!(vb.get(dims, name)?.dims(), dims, "{name}");
        }
        assert!(vb.get((3, 2), "matrix").is_err());

        let mixed: [(&str, &[usize]); 3] =
            [("vector", &[6]), ("row", &[1, 6]), ("bias", &[1, 2, 1, 1])];
        let tensors = read_back(&mixed)?;
        for (name, dims) in mixed {
            assert_eq!(tensors[name].dims(), dims, "{name}");
        }
        Ok(())
    }

    // An embedded blob is located, not parsed, and reads back by element range; a short array still parses
    #[test]
    fn long_fixed_size_arrays_are_located_not_parsed() -> Result<()> {
        let len = INLINE_ARRAY_ELEMENTS as usize + 3;
        let blob = Value::Array((0..len).map(|i| Value::U8((i % 251) as u8)).collect());
        let short = Value::Array(vec![Value::U64(7), Value::U64(9)]);
        let name = Value::String("probe".into());
        let mut buf = std::io::Cursor::new(Vec::new());
        write(
            &mut buf,
            &[("blob", &blob), ("short", &short), ("name", &name)],
            &[],
        )?;
        buf.set_position(0);
        let content = Content::read(&mut buf)?;
        assert!(!content.metadata.contains_key("blob"));
        assert_eq!(content.large_arrays["blob"].len, len as u64);
        assert_eq!(content.metadata["short"].to_vec()?.len(), 2);
        assert_eq!(content.metadata["name"].to_string()?, "probe");
        let tail = content.read_large_array(&mut buf, "blob", len as u64 - 3..len as u64)?;
        let want = (len - 3..len).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        assert_eq!(tail, want);
        assert!(
            content
                .read_large_array(&mut buf, "blob", 0..len as u64 + 1)
                .is_err()
        );
        Ok(())
    }
}
