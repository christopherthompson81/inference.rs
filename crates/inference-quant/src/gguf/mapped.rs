//! A GGUF tensor's blocks read in place from the file mapping, so a load need not copy what it only reads.

use std::ops::Range;
use std::sync::Arc;

use inference_tensor::{CpuStorage, DType, Device, Result, Storage, Tensor};
use rayon::prelude::*;

use super::archive::{GgufArchive, GgufDType};
use super::kernel::GgufType;
use crate::ShardedVarBuilder;

// rows a gather task dequantizes: a decode step's few rows stay on one thread
const GATHER_ROWS_PER_TASK: usize = 256;

/// A UQFF's names for a table kept as GGUF blocks (U8, `[rows, row bytes]`), its ggml type id and its row width.
pub const STORED_BLOCKS: &str = "blocks";
const STORED_BLOCKS_TYPE: &str = "blocks_type";
const STORED_BLOCKS_COLS: &str = "blocks_cols";

/// A weight's GGUF blocks in its archive's mapping, which this keeps alive.
#[derive(Clone)]
pub struct MappedBlocks {
    pub ty: GgufType,
    /// Logical dims, outermost first.
    pub dims: Vec<usize>,
    archive: Arc<GgufArchive>,
    shard: usize,
    range: Range<usize>,
}

impl MappedBlocks {
    pub(crate) fn new(
        ty: GgufType,
        dims: Vec<usize>,
        archive: Arc<GgufArchive>,
        shard: usize,
        range: Range<usize>,
    ) -> Self {
        Self {
            ty,
            dims,
            archive,
            shard,
            range,
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.archive.shard_bytes(self.shard)[self.range.clone()]
    }

    /// Mapped bytes after the blocks, which a kernel reading whole tiles past the end may touch.
    pub fn trailing(&self) -> usize {
        self.archive.shard_bytes(self.shard).len() - self.range.end
    }

    /// The whole shard mapping these blocks sit in, and their offset in it.
    pub fn shard_mapping(&self) -> (&[u8], usize) {
        (self.archive.shard_bytes(self.shard), self.range.start)
    }

    /// Identifies the mapping, so registrations of it can be shared.
    pub fn shard_key(&self) -> (usize, usize) {
        (Arc::as_ptr(&self.archive) as usize, self.shard)
    }

    /// Rows `ids` of a `[rows, cols]` weight, dequantized to f32 and laid out one after another.
    pub fn gather_rows(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let [rows, cols] = self.dims[..] else {
            inference_tensor::bail!("gathering rows needs a 2-D weight, got {:?}", self.dims);
        };
        gather_rows(self.ty, [rows, cols], self.bytes(), ids)
    }

    /// A copy of a `[rows, cols]` weight's blocks, for a UQFF.
    pub fn stored(&self) -> Result<StoredBlocks> {
        let [rows, cols] = self.dims[..] else {
            inference_tensor::bail!("stored blocks are a 2-D weight's, got {:?}", self.dims);
        };
        let bytes = self.bytes();
        let shape = (rows, bytes.len() / rows.max(1));
        Ok(StoredBlocks {
            ty: self.ty,
            dims: [rows, cols],
            blocks: Tensor::from_slice(bytes, shape, &Device::Cpu)?,
        })
    }
}

/// A `[rows, cols]` weight's GGUF blocks in host memory, as a UQFF keeps them.
pub struct StoredBlocks {
    ty: GgufType,
    dims: [usize; 2],
    blocks: Tensor,
}

impl StoredBlocks {
    pub fn load(vb: &ShardedVarBuilder) -> Result<Self> {
        let scalar = |name| vb.get_unchecked_dtype(name, DType::U32)?.to_scalar::<u32>();
        let id = scalar(STORED_BLOCKS_TYPE)?;
        let ty = GgufDType::new(id).gguf_type().ok_or_else(|| {
            inference_tensor::Error::msg(format!("stored blocks of unknown ggml type {id}"))
        })?;
        let cols = scalar(STORED_BLOCKS_COLS)? as usize;
        let blocks = vb
            .get_unchecked_dtype(STORED_BLOCKS, DType::U8)?
            .contiguous()?;
        let (rows, row_bytes) = blocks.dims2()?;
        if ty.row_bytes(cols) != Some(row_bytes) {
            inference_tensor::bail!("{row_bytes} bytes a row for {cols} values of {ty:?}");
        }
        Ok(Self {
            ty,
            dims: [rows, cols],
            blocks,
        })
    }

    /// What [`Self::load`] reads.
    pub fn tensors(&self) -> Result<Vec<(String, Tensor)>> {
        let scalar = |value: u32| Tensor::new(value, &Device::Cpu);
        Ok(vec![
            (STORED_BLOCKS.to_string(), self.blocks.clone()),
            (STORED_BLOCKS_TYPE.to_string(), scalar(self.ty.id())?),
            (STORED_BLOCKS_COLS.to_string(), scalar(self.dims[1] as u32)?),
        ])
    }

    pub fn dims(&self) -> [usize; 2] {
        self.dims
    }

    /// As [`MappedBlocks::gather_rows`].
    pub fn gather_rows(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let (storage, layout) = self.blocks.storage_and_layout();
        let Storage::Cpu(CpuStorage::U8(bytes)) = &*storage else {
            inference_tensor::bail!("stored blocks are read as bytes on the host");
        };
        let bytes = &bytes[layout.start_offset()..][..layout.shape().elem_count()];
        gather_rows(self.ty, self.dims, bytes, ids)
    }
}

fn gather_rows(
    ty: GgufType,
    [rows, cols]: [usize; 2],
    bytes: &[u8],
    ids: &[u32],
) -> Result<Vec<f32>> {
    let row_bytes = ty.row_bytes(cols).ok_or_else(|| {
        inference_tensor::Error::msg(format!("{:?} rows cannot hold {cols} values", ty))
    })?;
    if let Some(&id) = ids.iter().find(|&&id| id as usize >= rows) {
        inference_tensor::bail!("row {id} is past the weight's {rows} rows");
    }
    // rows of a cold mapping fault in one at a time per thread: each task hints its rows, then threads keep many
    // reads in flight (a prompt's gather is millions of rows, whose hints alone held one core)
    let mut out = vec![0f32; ids.len() * cols];
    out.par_chunks_mut(cols * GATHER_ROWS_PER_TASK)
        .zip(ids.par_chunks(GATHER_ROWS_PER_TASK))
        .try_for_each(|(out, ids)| -> Result<()> {
            for &id in ids {
                will_need(&bytes[id as usize * row_bytes..][..row_bytes]);
            }
            for (out, &id) in out.chunks_mut(cols).zip(ids) {
                let id = id as usize;
                out.copy_from_slice(&super::raw::dequantize_rows(
                    ty,
                    cols,
                    &bytes[id * row_bytes..][..row_bytes],
                )?);
            }
            Ok(())
        })?;
    Ok(out)
}

// Starts reading a mapped range's pages so a gather of scattered rows faults them in together, not one by one: a
// Qwen3.8-Flash-Next PLE gather reads ~40 rows of 90 bytes from a 27 GiB table, each on its own page
#[cfg(unix)]
fn will_need(range: &[u8]) {
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // SAFETY: sysconf reads a constant of the system
    let page = *PAGE.get_or_init(|| unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(1) as usize);
    let start = range.as_ptr() as usize & !(page - 1);
    let end = range.as_ptr() as usize + range.len();
    // SAFETY: the advice only schedules reads of pages the mapping already covers
    unsafe {
        libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_WILLNEED);
    }
}

#[cfg(not(unix))]
fn will_need(_range: &[u8]) {}
