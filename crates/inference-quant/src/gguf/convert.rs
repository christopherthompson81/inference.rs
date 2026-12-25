//! Stored GGUF types no kernel reads, whose blocks another type holds without loss: they convert while they are read.

use inference_tensor::Result;

const PQ2_0: u32 = 142;
const Q2_0: u32 = 42;

const SCALE: usize = size_of::<half::f16>();
const PQ2_0_ELEMS: usize = 128;
const PQ2_0_BYTES: usize = SCALE + PQ2_0_ELEMS / 4;

/// The ggml type id rows of type `id` load as, where that is another one.
pub const fn loaded_as(id: u32) -> Option<u32> {
    match id {
        PQ2_0 => Some(Q2_0),
        _ => None,
    }
}

/// The rows of `cols` elements in `bytes` of type `id`, as the type [`loaded_as`] names.
pub fn convert(id: u32, cols: usize, bytes: &[u8]) -> Result<Vec<u8>> {
    let (elems, block_bytes, convert_block) = match id {
        PQ2_0 => (PQ2_0_ELEMS, PQ2_0_BYTES, pq2_0),
        _ => inference_tensor::bail!("ggml type {id} is not converted while loading"),
    };
    if cols == 0 || !cols.is_multiple_of(elems) || !bytes.len().is_multiple_of(block_bytes) {
        inference_tensor::bail!(
            "ggml type {id} needs rows of whole {elems}-element blocks, got {cols} elements"
        );
    }
    let mut out = Vec::new();
    for block in bytes.chunks_exact(block_bytes) {
        convert_block(block, &mut out);
    }
    Ok(out)
}

// Q2_0's codes, with one scale to two of its blocks
fn pq2_0(block: &[u8], out: &mut Vec<u8>) {
    let (scale, qs) = block.split_at(SCALE);
    for half in qs.chunks_exact(qs.len() / 2) {
        out.extend_from_slice(scale);
        out.extend_from_slice(half);
    }
}
