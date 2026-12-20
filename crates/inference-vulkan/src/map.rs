//! Elementwise maps over strided operands: `map_f32` and `map_half` compute, `copy_b32` and `copy_b16` copy 4- and
//! 2-byte elements bit for bit.

use std::sync::Arc;

use crate::Buffer;
use crate::{Error, Recorder, Result};

/// The most dims a map's shape has (the shaders' `MAX_DIMS`).
pub const MAX_DIMS: usize = 6;
pub(crate) const MAP_BINDINGS: usize = 3;
// n, rank, op, p0, p1 and the three offsets, then each of dims and the three operands' strides
pub(crate) const MAP_PUSH_BYTES: u32 = ((8 + 4 * MAX_DIMS) * 4) as u32;
const THREADS: usize = 256;
/// The bytes a compare's thread packs into one word.
pub const CMP_WORD: usize = 4;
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
    Erf = 39,
    /// the compares, run by [`Recorder::cmp`] into bytes
    Eq = 40,
    Ne = 41,
    Lt = 42,
    Le = 43,
    Gt = 44,
    Ge = 45,
}

impl MapOp {
    /// A GLU's halves, act(a) * b.
    pub fn is_glu(self) -> bool {
        (MapOp::SiluMul as u32..=MapOp::SoftcapSiluMul as u32).contains(&(self as u32))
    }

    /// A compare, 1 where it holds.
    pub fn is_cmp(self) -> bool {
        self as u32 >= MapOp::Eq as u32
    }

    fn binary(self) -> bool {
        (MapOp::Add as u32..=MapOp::Minimum as u32).contains(&(self as u32))
            || self.is_glu()
            || self.is_cmp()
    }
}

// what a map's kernel reads and writes: f32 or 16-bit float values, or 4- or 2-byte elements bit for bit (a compare's
// Bits32 operands u32s)
#[derive(Clone, Copy, PartialEq)]
enum Elements {
    F32,
    Half(Half),
    Bits32,
    Bits16,
    U32,
    I64,
}

/// A compare's operand type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOperands {
    F32,
    Half(Half),
    U32,
    I64,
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

    /// A compare `map` into bytes, 0 or 1, contiguous in `map.out` from a word-aligned offset, over `operands`: f32,
    /// a 16-bit float, or u32.
    pub fn cmp(&self, map: &Map<'_>, operands: CmpOperands) -> Result<()> {
        let n: usize = map.dims.iter().product();
        if !map.op.is_cmp()
            || !map.out.offset.is_multiple_of(CMP_WORD)
            || map.out.buffer.len() < (map.out.offset + n).next_multiple_of(CMP_WORD)
        {
            return Err(Error::Invalid(format!(
                "a {:?} compare over {:?}",
                map.op, map.dims
            )));
        }
        let elements = match operands {
            CmpOperands::F32 => Elements::F32,
            CmpOperands::Half(half) => Elements::Half(half),
            CmpOperands::U32 => Elements::Bits32,
            CmpOperands::I64 => Elements::I64,
        };
        self.map(map, map.params.map(f32::to_bits), elements)
    }

    /// [`Self::map_f32`] over signed 64-bit integer operands for Add, Sub, Maximum and Minimum.
    pub fn map_i64(&self, map: &Map<'_>) -> Result<()> {
        if !matches!(
            map.op,
            MapOp::Add | MapOp::Sub | MapOp::Maximum | MapOp::Minimum
        ) {
            return Err(Error::Invalid(format!("map_i64 does not run {:?}", map.op)));
        }
        self.map(map, [0; 2], Elements::I64)
    }

    /// [`Self::copy_b32`] over 1-byte elements, `fill` the byte `Fill` writes; `contig` takes the word-packed path
    /// when `map.out` is contiguous from a word-aligned offset.
    pub fn copy_b8(&self, map: &Map<'_>, fill: u8, contig: bool) -> Result<()> {
        let rank = map.dims.len();
        let n: usize = map.dims.iter().product();
        let aligned = map.a.buffer.len().is_multiple_of(CMP_WORD)
            && map.out.buffer.len().is_multiple_of(CMP_WORD)
            && (!contig || map.out.offset.is_multiple_of(CMP_WORD));
        if !matches!(map.op, MapOp::Copy | MapOp::Fill)
            || rank > MAX_DIMS
            || [map.a, map.out].iter().any(|o| o.strides.len() != rank)
            || !aligned
        {
            return Err(Error::Invalid(format!(
                "copy_b8 {:?} over {:?}",
                map.op, map.dims
            )));
        }
        if n == 0 {
            return Ok(());
        }
        // copy_b8.comp's op codes: COPY=0, CONTIG_COPY=1, FILL=22, CONTIG_FILL=23
        let op_code = match (map.op, contig) {
            (MapOp::Copy, false) => 0,
            (MapOp::Copy, true) => 1,
            (MapOp::Fill, false) => 22,
            (MapOp::Fill, true) => 23,
            _ => unreachable!("checked above"),
        };
        let bytes = push_bytes_op(
            map,
            map.a,
            op_code,
            n,
            [u32::from(fill), 0],
            map.out.strides,
        )?;
        let threads = if contig { n.div_ceil(CMP_WORD) } else { n };
        let groups = threads.div_ceil(THREADS).min(MAX_GROUPS) as u32;
        self.profile_shape(|| format!("{:?} b8 n={n}", map.op), 0);
        self.context.kernels.copy_b8.dispatch(
            self,
            &[
                map.a.buffer.buffer,
                map.a.buffer.buffer,
                map.out.buffer.buffer,
            ],
            &bytes,
            [groups, 1, 1],
        );
        self.retain(map.a.buffer.clone());
        self.retain(map.out.buffer.clone());
        Ok(())
    }

    /// [`Self::map_f32`] over u32 operands as integers (wrapping), for Add, Sub, Mul, Maximum, Minimum, Copy, Fill and
    /// Affine, `params` the factors as whole u32s.
    pub fn map_u32(&self, map: &Map<'_>, params: [u32; 2]) -> Result<()> {
        if !matches!(
            map.op,
            MapOp::Add
                | MapOp::Sub
                | MapOp::Mul
                | MapOp::Maximum
                | MapOp::Minimum
                | MapOp::Copy
                | MapOp::Fill
                | MapOp::Affine
        ) {
            return Err(Error::Invalid(format!("map_u32 does not run {:?}", map.op)));
        }
        self.map(map, params, Elements::U32)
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
        if elements == Elements::F32
            && (map.op == MapOp::Relu2 || map.op.is_glu())
            && self.map_q8(map, b, n, params)?
        {
            return Ok(());
        }
        let bytes = push_bytes(map, b, n, params, map.out.strides)?;
        let kernels = &self.context.kernels;
        let pipeline = match elements {
            Elements::Bits16 if map.op.is_cmp() => {
                return Err(Error::Invalid(format!("a {:?} over 16-bit words", map.op)));
            }
            Elements::Bits32 if map.op.is_cmp() => &kernels.cmp_u32,
            Elements::I64 if map.op.is_cmp() => &kernels.cmp_i64,
            Elements::F32 if map.op.is_cmp() => &kernels.cmp_f32,
            Elements::Half(Half::Bf16) if map.op.is_cmp() => &kernels.cmp_bf16,
            Elements::Half(Half::F16) if map.op.is_cmp() => &kernels.cmp_f16,
            Elements::F32 => &kernels.map_f32,
            Elements::Half(Half::Bf16) => &kernels.map_bf16,
            Elements::Half(Half::F16) => &kernels.map_f16,
            Elements::Bits32 => &kernels.copy_b32,
            Elements::Bits16 => &kernels.copy_b16,
            Elements::U32 => &kernels.map_u32,
            Elements::I64 => &kernels.map_i64,
        };
        let threads = if map.op.is_cmp() {
            n.div_ceil(CMP_WORD)
        } else {
            n
        };
        let groups = threads.div_ceil(THREADS).min(MAX_GROUPS) as u32;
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

// map_main.glsl's push constants, `last` the output's strides (or under Q8, where the scales start)
fn push_bytes(
    map: &Map<'_>,
    b: Operand<'_>,
    n: usize,
    params: [u32; 2],
    last: &[usize],
) -> Result<Vec<u8>> {
    push_bytes_op(map, b, map.op as u32, n, params, last)
}

fn push_bytes_op(
    map: &Map<'_>,
    b: Operand<'_>,
    op_code: u32,
    n: usize,
    params: [u32; 2],
    last: &[usize],
) -> Result<Vec<u8>> {
    let small =
        |v: usize| u32::try_from(v).map_err(|_| Error::Invalid(format!("map index {v} past u32")));
    let mut words = vec![
        small(n)?,
        small(map.dims.len())?,
        op_code,
        params[0],
        params[1],
        small(map.a.offset)?,
        small(b.offset)?,
        small(map.out.offset)?,
    ];
    for list in [map.dims, map.a.strides, b.strides, last] {
        for i in 0..MAX_DIMS {
            words.push(small(list.get(i).copied().unwrap_or(0))?);
        }
    }
    Ok(words.iter().flat_map(|w| w.to_le_bytes()).collect())
}

pub(crate) const MAP_Q8_BINDINGS: usize = 5;
pub(crate) const WHERE_BINDINGS: usize = 4;
pub(crate) const WHERE_PUSH_BYTES: u32 = ((6 + 4 * MAX_DIMS) * 4) as u32;
// where_main.glsl's flag for a byte condition
const WHERE_COND_U8: u32 = 1;

/// `out = cond != 0 ? t : f` over `dims`, `out` contiguous from its offset; `cond` bytes or u32s.
pub struct Where<'a> {
    pub dims: &'a [usize],
    pub cond: Operand<'a>,
    pub cond_u8: bool,
    pub t: Operand<'a>,
    pub f: Operand<'a>,
    pub out: &'a Arc<Buffer>,
}

impl Recorder<'_> {
    /// [`Where`] over 4-byte values, or 2-byte ones with `two_byte`, copied bit for bit.
    pub fn where_cond(&self, w: &Where<'_>, two_byte: bool) -> Result<()> {
        let rank = w.dims.len();
        let n: usize = w.dims.iter().product();
        if rank > MAX_DIMS
            || [w.cond, w.t, w.f].iter().any(|o| o.strides.len() != rank)
            || (w.cond_u8 && !w.cond.buffer.len().is_multiple_of(CMP_WORD))
        {
            return Err(Error::Invalid(format!("a where over {:?}", w.dims)));
        }
        if n == 0 {
            return Ok(());
        }
        let small = |v: usize| {
            u32::try_from(v).map_err(|_| Error::Invalid(format!("where index {v} past u32")))
        };
        let flags = if w.cond_u8 { WHERE_COND_U8 } else { 0 };
        let mut words = vec![
            small(n)?,
            small(rank)?,
            flags,
            small(w.cond.offset)?,
            small(w.t.offset)?,
            small(w.f.offset)?,
        ];
        for list in [w.dims, w.cond.strides, w.t.strides, w.f.strides] {
            for i in 0..MAX_DIMS {
                words.push(small(list.get(i).copied().unwrap_or(0))?);
            }
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let kernels = &self.context.kernels;
        let pipeline = if two_byte {
            &kernels.where_b16
        } else {
            &kernels.where_b32
        };
        let groups = n.div_ceil(THREADS).min(MAX_GROUPS) as u32;
        self.profile_shape(|| format!("where n={n}"), 0);
        pipeline.dispatch(
            self,
            &[
                w.cond.buffer.buffer,
                w.t.buffer.buffer,
                w.f.buffer.buffer,
                w.out.buffer,
            ],
            &bytes,
            [groups, 1, 1],
        );
        for buffer in [w.cond.buffer, w.t.buffer, w.f.buffer, w.out] {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

impl Recorder<'_> {
    // the map into a contiguous output, its int8 blocks written and cached for the matvec that reads it; whether it
    // ran (a decode-size run of whole blocks, into its own buffer)
    fn map_q8(&self, map: &Map<'_>, b: Operand<'_>, n: usize, params: [u32; 2]) -> Result<bool> {
        let mut stride = 1;
        let contiguous = map.dims.iter().zip(map.out.strides).rev().all(|(&d, &s)| {
            let ok = d == 1 || s == stride;
            stride *= d;
            ok
        });
        if !n.is_multiple_of(crate::kernels::BLOCK_VALUES)
            || n > crate::kernels::FUSED_Q8_MAX
            || !contiguous
            || [map.a.buffer, b.buffer]
                .into_iter()
                .any(|x| Arc::ptr_eq(x, map.out.buffer))
        {
            return Ok(false);
        }
        let q8 = crate::residual::FusedQ8::new(1, n);
        let blocks = Arc::new(Buffer::new(map.out.buffer.device(), q8.bytes)?);
        let bytes = push_bytes(map, b, n, params, &[q8.s_off, q8.shift])?;
        let threads = n;
        self.profile_shape(|| format!("{:?} n={n} q8", map.op), 0);
        self.context.kernels.map_q8.dispatch(
            self,
            &[
                map.a.buffer.buffer,
                b.buffer.buffer,
                map.out.buffer.buffer,
                blocks.buffer,
                blocks.buffer,
            ],
            &bytes,
            [threads.div_ceil(THREADS) as u32, 1, 1],
        );
        self.context.remember_quantized(
            map.out.buffer,
            map.out.offset,
            n,
            &blocks,
            q8.s_off,
            q8.residual(),
        );
        for buffer in [map.a.buffer, b.buffer, map.out.buffer, &blocks] {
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
        Ok(Arc::new(Buffer::with_f32(context.device(), values)?))
    }

    // u32s compare as integers (f32 would tie 2^24 and 2^24 + 1), into bytes past a word's end
    #[test]
    fn u32_compares_are_exact() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        let x: [u32; 5] = [1 << 24, (1 << 24) + 1, 7, u32::MAX, 0];
        let y: [u32; 5] = [(1 << 24) + 1, 1 << 24, 7, u32::MAX - 1, 1];
        let words = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let a = Arc::new(Buffer::with_bytes(context.device(), &words(&x))?);
        let b = Arc::new(Buffer::with_bytes(context.device(), &words(&y))?);
        let out = Arc::new(Buffer::new(
            context.device(),
            x.len().next_multiple_of(CMP_WORD),
        )?);
        let operand = |buffer| Operand {
            buffer,
            offset: 0,
            strides: &[1],
        };
        for (op, want) in [
            (MapOp::Lt, [1, 0, 0, 0, 1]),
            (MapOp::Ge, [0, 1, 1, 1, 0]),
            (MapOp::Eq, [0, 0, 1, 0, 0]),
        ] {
            let map = Map {
                op,
                dims: &[x.len()],
                a: operand(&a),
                b: Some(operand(&b)),
                out: operand(&out),
                params: [0.0; 2],
            };
            context.record(|r| r.cmp(&map, CmpOperands::U32))?;
            assert_eq!(&out.read()?[..x.len()], &want, "{op:?}");
        }
        Ok(())
    }

    // u32 maps compute as integers past f32's 2^24, affine's factors whole
    #[test]
    fn u32_maps_are_exact() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        let x: [u32; 4] = [(1 << 24) + 1, 3, 1 << 30, 0];
        let y: [u32; 4] = [2, (1 << 24) + 3, 5, 7];
        let words = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let a = Arc::new(Buffer::with_bytes(context.device(), &words(&x))?);
        let b = Arc::new(Buffer::with_bytes(context.device(), &words(&y))?);
        let out = Arc::new(Buffer::new(context.device(), x.len() * 4)?);
        let operand = |buffer| Operand {
            buffer,
            offset: 0,
            strides: &[1],
        };
        type Case = (MapOp, [u32; 2], fn(u32, u32) -> u32);
        let cases: [Case; 3] = [
            (MapOp::Affine, [3, 7], |x, _| x * 3 + 7),
            (MapOp::Add, [0; 2], |x, y| x + y),
            (MapOp::Sub, [0; 2], u32::wrapping_sub),
        ];
        for (op, params, f) in cases {
            let map = Map {
                op,
                dims: &[x.len()],
                a: operand(&a),
                b: (op != MapOp::Affine).then(|| operand(&b)),
                out: operand(&out),
                params: [0.0; 2],
            };
            context.record(|r| r.map_u32(&map, params))?;
            let bytes = out.read()?;
            let got: Vec<u32> = bytes.as_chunks::<4>().0[..x.len()]
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            let want: Vec<u32> = x.iter().zip(&y).map(|(&x, &y)| f(x, y)).collect();
            assert_eq!(got, want, "{op:?}");
        }
        Ok(())
    }

    // f32 to u32 as Rust's `as`: truncated toward zero, negatives and NaN to 0, past u32 to its max
    #[test]
    fn u32_casts_saturate() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        let x = [
            2.9f32,
            -3.5,
            f32::NAN,
            5e9,
            4294967040.0,
            0.0,
            f32::INFINITY,
        ];
        let src = buffer(&context, &x)?;
        let out = Arc::new(Buffer::new(context.device(), x.len() * 4)?);
        context.record(|r| r.to_u32((&src, 0), x.len(), &out))?;
        let bytes = out.read()?;
        let got: Vec<u32> = bytes.as_chunks::<4>().0[..x.len()]
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let want: Vec<u32> = x.iter().map(|&v| v as u32).collect();
        assert_eq!(got, want);
        Ok(())
    }

    // f32s narrowed to f16 round to nearest even as the CPU does, through the 16-bit kernels' conversion and the
    // matrix-core input one: ties both ways, a step below and above each, subnormals, f16's range edge and NaN
    #[test]
    fn f16_narrowing_rounds_to_nearest_even() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        // -18344.027 sits 0.027 past a tie, toward the larger step
        let mut x = vec![
            -18344.027f32,
            1.0 + 2f32.powi(-11),
            1.0 + 3.0 * 2f32.powi(-11),
            2049.0,
            2051.0,
            65504.0,
            65519.0,
            65520.0,
            -70000.0,
            2f32.powi(-25),
            3.0 * 2f32.powi(-25),
            2f32.powi(-14) - 2f32.powi(-25),
            6e-8,
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NAN,
        ];
        x.extend((0..2000).map(|i| ((i * 7919 % 4001) as f32 - 2000.0) * 0.37719));
        let want: Vec<u16> = x
            .iter()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect();
        let src = buffer(&context, &x)?;
        let narrowed = Arc::new(Buffer::new(
            context.device(),
            x.len().next_multiple_of(2) * 2,
        )?);
        // the first value off as (value, got, want), a NaN matching any NaN (payloads differ by build)
        let first_off = |b: &Arc<Buffer>| -> Result<Option<(f32, u16, u16)>> {
            let bytes = b.read()?;
            let nan = |h: u16| half::f16::from_bits(h).is_nan();
            Ok(bytes.as_chunks::<2>().0[..x.len()]
                .iter()
                .map(|h| u16::from_le_bytes(*h))
                .zip(&want)
                .zip(&x)
                .find(|((g, w), _)| g != *w && !(nan(*g) && nan(**w)))
                .map(|((g, w), v)| (*v, g, *w)))
        };
        context
            .record(|r| r.convert_half((&src, 0), x.len(), &narrowed, false, crate::Half::F16))?;
        assert_eq!(first_off(&narrowed)?, None, "the 16-bit kernels' narrowing");
        let mut fed = false;
        context.record(|r| {
            fed = r.narrow_f16((&src, 0), x.len(), &narrowed)?;
            Ok(())
        })?;
        if fed {
            assert_eq!(
                first_off(&narrowed)?,
                None,
                "the matrix-core input conversion"
            );
        }
        Ok(())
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
        let input = Arc::new(Buffer::new(context.device(), N * 4)?);
        let mid = Arc::new(Buffer::new(context.device(), N * 4)?);
        let out = Arc::new(Buffer::new(context.device(), N * 4)?);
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
        let out = Arc::new(Buffer::new(context.device(), 64 * 4)?);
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
        let src = Arc::new(Buffer::with_bytes(context.device(), &bytes)?);
        let out = Arc::new(Buffer::new(context.device(), (words.len() + 4) * 4)?);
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
        let src = Arc::new(Buffer::new(context.device(), WORDS * 4)?);
        let out = Arc::new(Buffer::new(context.device(), WORDS * 4)?);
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
