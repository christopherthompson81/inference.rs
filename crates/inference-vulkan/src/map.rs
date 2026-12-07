//! Elementwise maps over strided operands: `map_f32` and `map_half` compute, `copy_b32` and `copy_b16` copy 4- and
//! 2-byte elements bit for bit.

use std::sync::Arc;

use crate::memory::Buffer;
use crate::{Error, Recorder, Result};

/// The most dims a map's shape has (the shaders' `MAX_DIMS`).
pub const MAX_DIMS: usize = 6;
pub(crate) const MAP_BINDINGS: usize = 3;
// n, rank, op, p0, p1 and the three offsets, then each of dims and the three operands' strides
pub(crate) const MAP_PUSH_BYTES: u32 = ((8 + 4 * MAX_DIMS) * 4) as u32;
const THREADS: usize = 256;
// enough workgroups to fill the GPU; past them each thread loops
const MAX_GROUPS: usize = 4096;

/// An elementwise op, numbered as the shaders' constants.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u32)]
pub enum MapOp {
    Copy = 0,
    Add = 1,
    Sub = 2,
    Mul = 3,
    Div = 4,
    Maximum = 5,
    Minimum = 6,
    Neg = 7,
    Exp = 8,
    Log = 9,
    Sqr = 10,
    Sqrt = 11,
    Recip = 12,
    Silu = 13,
    Relu = 14,
    Gelu = 15,
    Tanh = 16,
    Abs = 17,
    /// `x * p0 + p1`
    Affine = 18,
    /// `x ^ p0`
    Powf = 19,
    Sin = 20,
    Cos = 21,
    /// every element `p0`
    Fill = 22,
    Floor = 23,
    Ceil = 24,
    Round = 25,
    Sign = 26,
    /// `x` where positive, else `p0 * (e^x - 1)`
    Elu = 27,
    Sigmoid = 28,
    /// `max(x, 0)^2`
    Relu2 = 29,
    /// `x * (1 + erf(x / sqrt 2)) / 2`
    GeluErf = 30,
    /// a GLU's halves, `act(a) * b`
    SiluMul = 31,
    GeluMul = 32,
    ReluMul = 33,
    GeluErfMul = 34,
    SigmoidMul = 35,
    /// `p0 tanh(a / p0) sigmoid(a) * p1 tanh(b / p1)`
    SoftcapSiluMul = 36,
    /// `max(x, p0)`: a scalar bound without a tensor for it
    MaxScalar = 37,
    /// `min(x, p0)`
    MinScalar = 38,
}

impl MapOp {
    /// A GLU's halves, act(a) * b.
    pub fn is_glu(self) -> bool {
        (MapOp::SiluMul as u32..=MapOp::SoftcapSiluMul as u32).contains(&(self as u32))
    }

    fn binary(self) -> bool {
        (MapOp::Add as u32..=MapOp::Minimum as u32).contains(&(self as u32)) || self.is_glu()
    }
}

// what a map's kernel reads and writes: f32 or 16-bit float values, or 4- or 2-byte elements bit for bit
#[derive(Clone, Copy, PartialEq)]
enum Elements {
    F32,
    Half(Half),
    Bits32,
    Bits16,
}

/// The 16-bit float format of a kernel's operands, computed in f32 either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Half {
    Bf16,
    F16,
}

/// One operand: its buffer, the element its first index starts at, and its stride along each of the map's dims.
#[derive(Clone, Copy)]
pub struct Operand<'a> {
    pub buffer: &'a Arc<Buffer>,
    pub offset: usize,
    pub strides: &'a [usize],
}

/// `out = op(a[, b])` over `dims`; `b` is read only by binary ops, `a` by all but `Fill`.
pub struct Map<'a> {
    pub op: MapOp,
    pub dims: &'a [usize],
    pub a: Operand<'a>,
    pub b: Option<Operand<'a>>,
    pub out: Operand<'a>,
    pub params: [f32; 2],
}

impl Recorder<'_> {
    pub fn map_f32(&self, map: &Map<'_>) -> Result<()> {
        let params = map.params.map(f32::to_bits);
        self.map(map, params, Elements::F32)
    }

    /// [`Self::map_f32`] over 16-bit float operands, computed in f32.
    pub fn map_half(&self, map: &Map<'_>, half: Half) -> Result<()> {
        let params = map.params.map(f32::to_bits);
        self.map(map, params, Elements::Half(half))
    }

    /// [`Self::copy_b32`] over 2-byte elements, `fill` the half `Fill` writes.
    pub fn copy_b16(&self, map: &Map<'_>, fill: u16) -> Result<()> {
        if !matches!(map.op, MapOp::Copy | MapOp::Fill) {
            return Err(Error::Invalid(format!(
                "copy_b16 runs Copy and Fill, not {:?}",
                map.op
            )));
        }
        self.map(map, [u32::from(fill), 0], Elements::Bits16)
    }

    /// [`Self::map_f32`]'s `Copy` and `Fill` over 4-byte elements of any type, `fill` the word `Fill` writes.
    pub fn copy_b32(&self, map: &Map<'_>, fill: u32) -> Result<()> {
        if !matches!(map.op, MapOp::Copy | MapOp::Fill) {
            return Err(Error::Invalid(format!(
                "copy_b32 runs Copy and Fill, not {:?}",
                map.op
            )));
        }
        self.map(map, [fill, 0], Elements::Bits32)
    }

    fn map(&self, map: &Map<'_>, params: [u32; 2], elements: Elements) -> Result<()> {
        let rank = map.dims.len();
        let b = map.b.unwrap_or(map.a);
        let n: usize = map.dims.iter().product();
        if rank > MAX_DIMS
            || [map.a, b, map.out].iter().any(|o| o.strides.len() != rank)
            || (map.op.binary() && map.b.is_none())
        {
            return Err(Error::Invalid(format!(
                "a {:?} map over {:?}",
                map.op, map.dims
            )));
        }
        if n == 0 {
            return Ok(());
        }
        if elements == Elements::F32 && map.op == MapOp::Relu2 && self.relu2_q8(map, n)? {
            return Ok(());
        }
        let small = |v: usize| {
            u32::try_from(v).map_err(|_| Error::Invalid(format!("map index {v} past u32")))
        };
        let mut words = vec![
            small(n)?,
            small(rank)?,
            map.op as u32,
            params[0],
            params[1],
            small(map.a.offset)?,
            small(b.offset)?,
            small(map.out.offset)?,
        ];
        for list in [map.dims, map.a.strides, b.strides, map.out.strides] {
            for i in 0..MAX_DIMS {
                words.push(small(list.get(i).copied().unwrap_or(0))?);
            }
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let kernels = &self.context.kernels;
        let pipeline = match elements {
            Elements::F32 => &kernels.map_f32,
            Elements::Half(Half::Bf16) => &kernels.map_bf16,
            Elements::Half(Half::F16) => &kernels.map_f16,
            Elements::Bits32 => &kernels.copy_b32,
            Elements::Bits16 => &kernels.copy_b16,
        };
        let groups = n.div_ceil(THREADS).min(MAX_GROUPS) as u32;
        self.profile_shape(|| format!("{:?} n={n}", map.op), 0);
        pipeline.dispatch(
            self,
            &[map.a.buffer.buffer, b.buffer.buffer, map.out.buffer.buffer],
            &bytes,
            [groups, 1, 1],
        );
        self.retain(map.a.buffer.clone());
        self.retain(b.buffer.clone());
        self.retain(map.out.buffer.clone());
        Ok(())
    }
}

pub(crate) const RELU2_Q8_BINDINGS: usize = 4;
pub(crate) const RELU2_Q8_PUSH_BYTES: u32 = 4 * 4;
// the most values a relu^2 quantizes too: a decode step's expert activations (a few rows of a few thousand)
const RELU2_Q8_MAX: usize = 1 << 16;
// relu2_q8's values a thread
const RELU2_LANE_VALUES: usize = 4;

impl Recorder<'_> {
    // relu(a)^2 over contiguous operands, its int8 blocks written and cached for the matvec that reads it; whether
    // it ran (a decode-size run of whole blocks, into its own buffer)
    fn relu2_q8(&self, map: &Map<'_>, n: usize) -> Result<bool> {
        let contiguous = |o: &Operand<'_>| {
            let mut stride = 1;
            map.dims.iter().zip(o.strides).rev().all(|(&d, &s)| {
                let ok = d == 1 || s == stride;
                stride *= d;
                ok
            })
        };
        if !n.is_multiple_of(crate::kernels::BLOCK_VALUES)
            || n > RELU2_Q8_MAX
            || !contiguous(&map.a)
            || !contiguous(&map.out)
            || Arc::ptr_eq(map.a.buffer, map.out.buffer)
        {
            return Ok(false);
        }
        let blocks = Arc::new(Buffer::new(
            map.out.buffer.context(),
            crate::MatVec::scratch_bytes(1, n),
        )?);
        let s_off = n / crate::kernels::BLOCK_VALUES * crate::kernels::Q8_WORD_BYTES
            / crate::kernels::Q8_SCALE_BYTES;
        let small = |v: usize| {
            u32::try_from(v).map_err(|_| Error::Invalid(format!("map index {v} past u32")))
        };
        let bytes: Vec<u8> = [
            small(n)?,
            small(map.a.offset)?,
            small(map.out.offset)?,
            small(s_off)?,
        ]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
        let threads = n / RELU2_LANE_VALUES;
        self.context.kernels.relu2_q8.dispatch(
            self,
            &[
                map.a.buffer.buffer,
                map.out.buffer.buffer,
                blocks.buffer,
                blocks.buffer,
            ],
            &bytes,
            [threads.div_ceil(THREADS) as u32, 1, 1],
        );
        self.context
            .remember_quantized(map.out.buffer, map.out.offset, n, &blocks, s_off);
        for buffer in [map.a.buffer, map.out.buffer, &blocks] {
            self.retain(buffer.clone());
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    const TOLERANCE: f32 = 1e-5;

    fn context() -> Option<Arc<Context>> {
        Context::new()
            .map_err(|err| eprintln!("skipping: {err}"))
            .ok()
    }

    fn buffer(context: &Arc<Context>, values: &[f32]) -> Result<Arc<Buffer>> {
        Ok(Arc::new(Buffer::with_f32(context, values)?))
    }

    // a captured chain replays as often as asked with its input rewritten in place before each, matching the formula;
    // reading back or uploading inside a capture fails rather than reading what never ran or replaying stale data
    #[test]
    fn a_captured_chain_replays_with_new_inputs() -> Result<()> {
        const N: usize = 300;
        const STEPS: usize = 3;
        let Some(context) = context() else {
            return Ok(());
        };
        let input = Arc::new(Buffer::new(&context, N * 4)?);
        let mid = Arc::new(Buffer::new(&context, N * 4)?);
        let out = Arc::new(Buffer::new(&context, N * 4)?);
        let operand = |buffer| Operand {
            buffer,
            offset: 0,
            strides: &[1],
        };
        let chain = |r: &crate::Recorder<'_>| {
            r.map_f32(&Map {
                op: MapOp::Silu,
                dims: &[N],
                a: operand(&input),
                b: None,
                out: operand(&mid),
                params: [0.0; 2],
            })?;
            r.map_f32(&Map {
                op: MapOp::Mul,
                dims: &[N],
                a: operand(&mid),
                b: Some(operand(&input)),
                out: operand(&out),
                params: [0.0; 2],
            })
        };

        context.begin_capture()?;
        assert!(out.read_f32().is_err());
        assert!(buffer(&context, &[1.0]).is_err());
        drop(context.end_capture()?);

        context.begin_capture()?;
        context.record(chain)?;
        let capture = context.end_capture()?;
        assert_eq!(capture.dispatches(), 2);
        for step in 0..STEPS {
            let x: Vec<f32> = (0..N)
                .map(|i| (i as f32 - 150.0) * 0.02 + step as f32)
                .collect();
            let staged = buffer(&context, &x)?;
            context.record(|r| {
                r.copy(staged.buffer, 0, input.buffer, 0, (N * 4) as u64);
                r.retain(staged.clone());
                Ok(())
            })?;
            context.replay(&capture)?;
            let got = out.read_f32()?;
            for (i, &x) in x.iter().enumerate() {
                let want = x * x / (1.0 + (-x).exp());
                assert!(
                    (got[i] - want).abs() <= TOLERANCE * want.abs().max(1.0),
                    "step {step}, {i}"
                );
            }
        }
        Ok(())
    }

    // a [2, 3] lhs times a broadcast row, a transposed read, and a unary op into a strided output
    #[test]
    fn maps_read_and_write_strided_operands() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        let lhs: Vec<f32> = (0..6).map(|i| i as f32 - 2.5).collect();
        let row = [2.0f32, -1.0, 0.5];
        let (a, b) = (buffer(&context, &lhs)?, buffer(&context, &row)?);
        let out = Arc::new(Buffer::new(&context, 64 * 4)?);
        let operand = |buffer, offset, strides| Operand {
            buffer,
            offset,
            strides,
        };
        context.submit(|r| {
            r.map_f32(&Map {
                op: MapOp::Mul,
                dims: &[2, 3],
                a: operand(&a, 0, &[3, 1]),
                b: Some(operand(&b, 0, &[0, 1])),
                out: operand(&out, 0, &[3, 1]),
                params: [0.0; 2],
            })?;
            // the transpose of lhs, [3, 2], silu'd into every other element from 10
            r.map_f32(&Map {
                op: MapOp::Silu,
                dims: &[3, 2],
                a: operand(&a, 0, &[1, 3]),
                b: None,
                out: operand(&out, 10, &[4, 2]),
                params: [0.0; 2],
            })
        })?;
        let got = out.read_f32()?;
        for r in 0..2 {
            for c in 0..3 {
                assert!((got[r * 3 + c] - lhs[r * 3 + c] * row[c]).abs() <= TOLERANCE);
            }
        }
        for r in 0..3 {
            for c in 0..2 {
                let x = lhs[c * 3 + r];
                let want = x / (1.0 + (-x).exp());
                assert!(
                    (got[10 + r * 4 + c * 2] - want).abs() <= TOLERANCE,
                    "{r},{c}"
                );
            }
        }
        Ok(())
    }

    // u32 words that read as denormal floats survive the copy and the fill unchanged
    #[test]
    fn copy_b32_keeps_bits() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        let words: Vec<u32> = (0..300).map(|i| i * 7 + 1).collect();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let src = Arc::new(Buffer::with_bytes(&context, &bytes)?);
        let out = Arc::new(Buffer::new(&context, (words.len() + 4) * 4)?);
        let strides = [1usize];
        context.submit(|r| {
            let operand = |buffer, offset| Operand {
                buffer,
                offset,
                strides: &strides,
            };
            r.copy_b32(
                &Map {
                    op: MapOp::Copy,
                    dims: &[words.len()],
                    a: operand(&src, 0),
                    b: None,
                    out: operand(&out, 0),
                    params: [0.0; 2],
                },
                0,
            )?;
            r.copy_b32(
                &Map {
                    op: MapOp::Fill,
                    dims: &[4],
                    a: operand(&src, 0),
                    b: None,
                    out: operand(&out, words.len()),
                    params: [0.0; 2],
                },
                3,
            )
        })?;
        let got: Vec<u32> = out
            .read()?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        assert_eq!(&got[..words.len()], &words[..]);
        assert_eq!(&got[words.len()..words.len() + 4], &[3; 4]);
        Ok(())
    }

    // a shader's straight copy over 256 MB, against `memory::tests::copy_bandwidth`
    #[test]
    #[ignore = "benchmark"]
    fn copy_b32_bandwidth() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const WORDS: usize = 64 << 20;
        let src = Arc::new(Buffer::new(&context, WORDS * 4)?);
        let out = Arc::new(Buffer::new(&context, WORDS * 4)?);
        let strides = [1usize];
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            context.submit(|r| {
                for _ in 0..20 {
                    let operand = |buffer, offset| Operand {
                        buffer,
                        offset,
                        strides: &strides,
                    };
                    r.copy_b32(
                        &Map {
                            op: MapOp::Copy,
                            dims: &[WORDS],
                            a: operand(&src, 0),
                            b: None,
                            out: operand(&out, 0),
                            params: [0.0; 2],
                        },
                        0,
                    )?;
                }
                Ok(())
            })?;
            eprintln!(
                "copy_b32: {:.0} GB/s",
                20.0 * 8.0 * WORDS as f64 / t0.elapsed().as_secs_f64() / 1e9
            );
        }
        Ok(())
    }
}
