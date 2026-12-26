//! AgentionAI's trellis types (TQ2_T, TQK6, TQK7, TQP5, TQP6, TQP7): 128 values under one f16 scale. A step's state is
//! a 16-bit window of the block's circular bit stream, and its low 15 bits hash to one or two pairs of the codebook.

use super::agention_codebook::CODEBOOK;
use super::kernel::GgufType;

pub(super) const BLOCK: usize = 128;
/// The state width the decoder reads, which files state in their metadata.
pub(super) const STATE_BITS: u32 = 15;
const STATE_MASK: u32 = (1 << STATE_BITS) - 1;
const SCALE_BYTES: usize = 2;
const HASH: u32 = 0x9e37_79b1;
const PAIR_SHIFTS: [u32; 2] = [21, 10];
const POINT_MASK: usize = 2047;

/// How a type's stream maps to values: the bits a step adds and the codebook pairs its state gives.
#[derive(Clone, Copy)]
struct Trellis {
    bits: usize,
    pairs: usize,
    // TQ2_T's bytes run first step first, the others' streams last step first
    forward: bool,
}

fn trellis(ty: GgufType) -> Trellis {
    let (bits, pairs, forward) = match ty {
        GgufType::Tq2T => (8, 2, true),
        GgufType::Tqk6 => (6, 2, false),
        GgufType::Tqk7 => (7, 2, false),
        GgufType::Tqp5 => (5, 1, false),
        GgufType::Tqp6 => (6, 1, false),
        GgufType::Tqp7 => (7, 1, false),
        other => unreachable!("{other:?} is no Agention trellis"),
    };
    Trellis {
        bits,
        pairs,
        forward,
    }
}

impl Trellis {
    // the state after `step`, of a block's `stream`
    fn state(self, stream: &[u8], step: usize) -> u32 {
        let steps = BLOCK / (2 * self.pairs);
        let bit = (steps - 1 - step) * self.bits;
        let byte = |i: usize| {
            let i = i % stream.len();
            let at = if self.forward {
                stream.len() - 1 - i
            } else {
                i
            };
            u32::from(stream[at])
        };
        let window = byte(bit / 8) | byte(bit / 8 + 1) << 8 | byte(bit / 8 + 2) << 16;
        (window >> (bit % 8)) & STATE_MASK
    }
}

/// The values of a row of `ty`, `row` its blocks.
pub(super) fn dequantize_row(ty: GgufType, row: &[u8], values: &mut [f32]) {
    let trellis = trellis(ty);
    let blocks = row.chunks_exact(ty.type_size());
    for (block, out) in blocks.zip(values.as_chunks_mut::<BLOCK>().0) {
        let (scale, stream) = block.split_at(SCALE_BYTES);
        let scale = half::f16::from_le_bytes([scale[0], scale[1]]).to_f32();
        for (step, out) in out.chunks_exact_mut(2 * trellis.pairs).enumerate() {
            let hash = trellis.state(stream, step).wrapping_mul(HASH);
            for (pair, shift) in out.as_chunks_mut::<2>().0.iter_mut().zip(PAIR_SHIFTS) {
                let point = CODEBOOK[(hash >> shift) as usize & POINT_MASK];
                *pair = [point as u16, (point >> 16) as u16]
                    .map(|bits| scale * half::f16::from_bits(bits).to_f32());
            }
        }
    }
}
