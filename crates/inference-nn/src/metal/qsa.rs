//! QSA's kernels on Metal, behind the ops of `cuda::qsa`.

use candle_metal_kernels::metal::ComputeCommandEncoder;
use inference_tensor::backend::BackendStorage;
use inference_tensor::{DType, Layout, MetalDevice, MetalStorage, Result, Storage, Tensor};
use objc2_metal::MTLSize;

use super::KernelSource;

static KERNELS: KernelSource =
    KernelSource::new("QSA", include_str!("../../kernels/metal/qsa.metal"));

// threads selecting one row's cells, a multiple of every simdgroup's width
const SELECT_THREADS: usize = 1024;
const MIN_SIMD_WIDTH: usize = 16;
// a uint3 a simdgroup, in a uint4's room
const SUM_BYTES: usize = 4 * size_of::<u32>();
// what a copy moves at once, widest first; each has its kernels in qsa.metal
const UNIT_BYTES: [usize; 4] = [16, 4, 2, 1];

/// A tensor's storage as a custom op gets it.
pub(crate) type Operand<'a> = (&'a MetalStorage, &'a Layout);

// as `SelectDims` in qsa.metal lays it out
#[repr(C)]
struct SelectDims {
    pools: u32,
    width: u32,
    k: u32,
    ratio: u32,
}

// as `PlanDims` in qsa.metal lays it out
#[repr(C)]
struct PlanDims {
    table_width: u32,
    block_size: u32,
    ratio: u32,
    k: u32,
    width: u32,
}

// as `GatherDims` in qsa.metal lays it out
#[repr(C)]
struct GatherDims {
    width: u32,
    table_width: u32,
    heads: u32,
    parts: u32,
    block_size: u32,
    run: u32,
    slots: u32,
}

// as `WriteDims` in qsa.metal lays it out
#[repr(C)]
struct WriteDims {
    heads: u32,
    block_size: u32,
    head_size: u32,
}

fn int(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(inference_tensor::Error::wrap)
}

fn size(width: usize, height: usize, depth: usize) -> MTLSize {
    MTLSize {
        width,
        height,
        depth,
    }
}

fn byte_offset((storage, layout): Operand<'_>) -> usize {
    layout.start_offset() * storage.dtype().size_in_bytes()
}

fn output(device: &MetalDevice, count: usize, dtype: DType) -> Result<MetalStorage> {
    let buffer = device.new_buffer(count, dtype, "qsa")?;
    Ok(MetalStorage::new(buffer, device.clone(), count, dtype))
}

// The widest unit that `bytes` and every offset are whole multiples of.
fn copy_unit(bytes: usize, offsets: [usize; 2]) -> usize {
    *UNIT_BYTES
        .iter()
        .find(|&&unit| {
            [bytes, offsets[0], offsets[1]]
                .iter()
                .all(|b| b % unit == 0)
        })
        .expect("the narrowest unit is a byte")
}

/// Each row's kept cells, `(rows, width)` u32, from its f32 `(rows, pools)` scores and u32 `(rows,)` position.
pub(crate) fn select_cells(
    scores: Operand<'_>,
    positions: Operand<'_>,
    [rows, pools, width]: [usize; 3],
    k: usize,
    ratio: usize,
) -> Result<MetalStorage> {
    let device = scores.0.device();
    let cells = output(device, rows * width, DType::U32)?;
    if rows == 0 {
        return Ok(cells);
    }
    // no scores are an empty buffer, too small to bind; the kernel then reads none
    let scores = if pools == 0 { positions } else { scores };
    let pipeline = KERNELS.pipeline(device.device(), "qsa_select_cells")?;
    let threads = SELECT_THREADS.min(pipeline.max_total_threads_per_threadgroup());
    let encoder = device.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_label("qsa-select-cells");
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(scores.0.buffer()), byte_offset(scores));
    encoder.set_input_buffer(1, Some(positions.0.buffer()), byte_offset(positions));
    encoder.set_output_buffer(2, Some(cells.buffer()), 0);
    encoder.set_bytes(
        3,
        &SelectDims {
            pools: int(pools)?,
            width: int(width)?,
            k: int(k)?,
            ratio: int(ratio)?,
        },
    );
    encoder.set_threadgroup_memory_length(0, SELECT_THREADS / MIN_SIMD_WIDTH * SUM_BYTES);
    encoder.dispatch_thread_groups(size(rows, 1, 1), size(threads, 1, 1));
    Ok(cells)
}

/// The shape of a decode step's plan: `width` values a row, from the row's `table_width` pages.
pub(crate) struct PlanShape {
    pub(crate) rows: usize,
    pub(crate) table_width: usize,
    pub(crate) width: usize,
    pub(crate) block_size: usize,
    pub(crate) ratio: usize,
    pub(crate) k: usize,
}

/// Each row's decode plan, `(rows, width)` u32, from its block table and context length.
pub(crate) fn decode_plan(
    table: Operand<'_>,
    context_lens: Operand<'_>,
    shape: &PlanShape,
) -> Result<MetalStorage> {
    let device = table.0.device();
    let plan = output(device, shape.rows * shape.width, DType::U32)?;
    if shape.rows == 0 {
        return Ok(plan);
    }
    let pipeline = KERNELS.pipeline(device.device(), "qsa_decode_plan")?;
    let threads = pipeline.max_total_threads_per_threadgroup();
    let encoder = device.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_label("qsa-decode-plan");
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(table.0.buffer()), byte_offset(table));
    encoder.set_input_buffer(1, Some(context_lens.0.buffer()), byte_offset(context_lens));
    encoder.set_output_buffer(2, Some(plan.buffer()), 0);
    encoder.set_bytes(
        3,
        &PlanDims {
            table_width: int(shape.table_width)?,
            block_size: int(shape.block_size)?,
            ratio: int(shape.ratio)?,
            k: int(shape.k)?,
            width: int(shape.width)?,
        },
    );
    encoder.dispatch_threads(
        size(shape.width, shape.rows, 1),
        size(threads.min(shape.width), 1, 1),
    );
    Ok(plan)
}

/// Copies between caches of `(pages, heads, parts, block_size, run)` values: each of `rows` rows' `width` cells, read
/// through its `table_width` pages, into `pages` pages of its own.
pub(crate) struct GatherShape {
    pub(crate) rows: usize,
    pub(crate) width: usize,
    pub(crate) table_width: usize,
    pub(crate) pages: usize,
    pub(crate) heads: usize,
    pub(crate) parts: usize,
    pub(crate) block_size: usize,
    pub(crate) run: usize,
}

pub(crate) fn gather_cells(
    cache: Operand<'_>,
    table: Operand<'_>,
    cells: Operand<'_>,
    shape: &GatherShape,
) -> Result<MetalStorage> {
    let (device, dtype) = (cache.0.device(), cache.0.dtype());
    let slots = shape.pages * shape.block_size;
    let count = shape.rows * slots * shape.heads * shape.parts * shape.run;
    let out = output(device, count, dtype)?;
    if count == 0 {
        return Ok(out);
    }
    let run_bytes = shape.run * dtype.size_in_bytes();
    let unit = copy_unit(run_bytes, [byte_offset(cache), 0]);
    let run = run_bytes / unit;
    let pipeline = KERNELS.pipeline(device.device(), &format!("qsa_gather_cells_{unit}"))?;
    let threads = pipeline.max_total_threads_per_threadgroup();
    let encoder = device.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_label("qsa-gather-cells");
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(cache.0.buffer()), byte_offset(cache));
    encoder.set_input_buffer(1, Some(table.0.buffer()), byte_offset(table));
    encoder.set_input_buffer(2, Some(cells.0.buffer()), byte_offset(cells));
    encoder.set_output_buffer(3, Some(out.buffer()), 0);
    encoder.set_bytes(
        4,
        &GatherDims {
            width: int(shape.width)?,
            table_width: int(shape.table_width)?,
            heads: int(shape.heads)?,
            parts: int(shape.parts)?,
            block_size: int(shape.block_size)?,
            run: int(run)?,
            slots: int(slots)?,
        },
    );
    let units = shape.parts * run;
    let across = units.min(threads);
    encoder.dispatch_threads(
        size(units, slots * shape.heads, shape.rows),
        size(across, (threads / across).min(slots * shape.heads), 1),
    );
    Ok(out)
}

/// Writes `(tokens, heads, head_size)` rows into a cache of whole rows, `(pages, heads, block_size, head_size)`, at the
/// i64 `slots`; a negative slot is padding and is skipped.
pub(crate) fn write_rows(rows: &Tensor, cache: &Tensor, slots: &Tensor) -> Result<()> {
    let (tokens, heads, head_size) = rows.dims3()?;
    let (_, cache_heads, block_size, cache_head_size) = cache.dims4()?;
    if (heads, head_size) != (cache_heads, cache_head_size)
        || slots.dims1()? < tokens
        || slots.dtype() != DType::I64
        || !cache.is_contiguous()
    {
        inference_tensor::bail!(
            "rows {:?} and {:?} {:?} slots do not fit the cache {:?}",
            rows.shape(),
            slots.shape(),
            slots.dtype(),
            cache.shape()
        );
    }
    if rows.elem_count() == 0 {
        return Ok(());
    }
    let rows = rows.to_dtype(cache.dtype())?.contiguous()?;
    let slots = slots.contiguous()?;
    let device = cache.device().as_metal_device()?;
    let (rows, slots, cache) = (
        rows.storage_and_layout(),
        slots.storage_and_layout(),
        cache.storage_and_layout(),
    );
    let (Storage::Metal(rows_s), Storage::Metal(slots_s), Storage::Metal(cache_s)) =
        (&*rows.0, &*slots.0, &*cache.0)
    else {
        inference_tensor::bail!("a Metal cache takes rows and slots on Metal");
    };
    let (rows, slots, cache) = ((rows_s, rows.1), (slots_s, slots.1), (cache_s, cache.1));
    let row_bytes = head_size * cache.0.dtype().size_in_bytes();
    let unit = copy_unit(row_bytes, [byte_offset(rows), byte_offset(cache)]);
    let row = row_bytes / unit;
    let pipeline = KERNELS.pipeline(device.device(), &format!("qsa_write_rows_{unit}"))?;
    let threads = pipeline.max_total_threads_per_threadgroup();
    let encoder = device.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_label("qsa-write-rows");
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(rows.0.buffer()), byte_offset(rows));
    encoder.set_input_buffer(1, Some(slots.0.buffer()), byte_offset(slots));
    encoder.set_output_buffer(2, Some(cache.0.buffer()), byte_offset(cache));
    encoder.set_bytes(
        3,
        &WriteDims {
            heads: int(heads)?,
            block_size: int(block_size)?,
            head_size: int(row)?,
        },
    );
    let across = (heads * row).min(threads);
    encoder.dispatch_threads(
        size(heads * row, tokens, 1),
        size(across, (threads / across).min(tokens), 1),
    );
    Ok(())
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
mod tests {
    use inference_tensor::{DType, Device, Result, Tensor, WithDType};

    use crate::attention::SdpaParams;
    use crate::cuda::qsa::{
        QSA_PADDED_ROW, qsa_cells_width, qsa_decode_plan, qsa_gather_cells, qsa_select_cells,
    };
    use crate::paged_attention::{GatheredAttention, PagedAttention};

    inference_tensor::gpu_cases!(
        metal_cases,
        [
            selection_matches_the_reference_past_and_within_the_budget,
            selection_orders_ties_and_special_values_as_the_reference,
            selection_reads_views_and_empty_inputs,
            decode_plans_match_the_reference,
            gathers_match_the_reference_in_every_layout,
            written_rows_match_the_cpu_cache,
            gathered_attention_matches_attention_over_the_kept_cells,
        ]
    );

    // spreads an index over 0..`below`
    fn scatter(i: usize, below: usize) -> usize {
        (i.wrapping_mul(2_654_435_761) >> 7) % below
    }

    fn check_cells(
        what: &str,
        scores: &Tensor,
        positions: &Tensor,
        (k, ratio): (usize, usize),
    ) -> Result<()> {
        let metal = Device::new_metal(0)?;
        let want = qsa_select_cells(scores, positions, k, ratio)?;
        let got = qsa_select_cells(
            &scores.to_device(&metal)?,
            &positions.to_device(&metal)?,
            k,
            ratio,
        )?;
        assert_eq!(got.dims(), want.dims(), "{what}");
        let (got, want) = (got.to_vec2::<u32>()?, want.to_vec2::<u32>()?);
        for (row, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(got, want, "{what}: k {k}, ratio {ratio}, row {row}");
        }
        Ok(())
    }

    // rows that see fewer blocks than the budget, as many, one more and all, with and without a tail, among padding
    fn selection_matches_the_reference_past_and_within_the_budget() -> Result<()> {
        for (pools, k, ratio) in [
            (1, 1, 4),
            (2, 1, 1),
            (31, 3, 2),
            (64, 64, 4),
            (65, 64, 4),
            (1024, 7, 8),
            (1025, 1000, 4),
            (3000, 512, 4),
            (70_000, 512, 4),
        ] {
            let last = pools * ratio + ratio - 2;
            let mut positions = [0, k * ratio - 1, k * ratio, (k + 1) * ratio - 1, last / 2]
                .iter()
                .map(|&p| p.min(last) as u32)
                .collect::<Vec<_>>();
            positions.extend([QSA_PADDED_ROW, last as u32]);
            // relu sums: many zeros, few exact ties
            let scores = Tensor::randn(0f32, 1., (positions.len(), pools), &Device::Cpu)?.relu()?;
            for rows in [1, positions.len()] {
                // the last ones, past the budget
                let from = positions.len() - rows;
                let positions = Tensor::new(&positions[from..], &Device::Cpu)?;
                let scores = scores.narrow(0, from, rows)?.copy()?;
                check_cells(&format!("{pools} pools"), &scores, &positions, (k, ratio))?;
            }
        }
        Ok(())
    }

    fn selection_orders_ties_and_special_values_as_the_reference() -> Result<()> {
        const POOLS: usize = 2500;
        const SPECIAL: [f32; 12] = [
            0.0,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1e-40,
            -1e-40,
            f32::MAX,
            f32::MIN,
            1.0,
            1.000_000_1,
            -1.0,
        ];
        let positions = Tensor::new(&[9_999u32, 8_001, 4_500, 10_002], &Device::Cpu)?;
        let rows = positions.elem_count();
        let table = |value: &dyn Fn(usize) -> f32| {
            let values = (0..rows * POOLS).map(value).collect::<Vec<_>>();
            Tensor::from_vec(values, (rows, POOLS), &Device::Cpu)
        };
        let negative_nan = f32::from_bits(f32::NAN.to_bits() | 1 << 31);
        for (what, scores) in [
            ("one value", table(&|_| 0.0)?),
            ("few values", table(&|i| scatter(i, 5) as f32)?),
            (
                "special values",
                table(&|i| SPECIAL[scatter(i, SPECIAL.len())])?,
            ),
            (
                "NaN and -inf",
                table(&|i| [f32::NAN, f32::NEG_INFINITY, negative_nan][scatter(i, 3)])?,
            ),
            (
                "any bits",
                table(&|i| f32::from_bits((i as u32).wrapping_mul(2_654_435_761)))?,
            ),
        ] {
            for k in [1, 2, 40, 1000, 1100] {
                check_cells(what, &scores, &positions, (k, 4))?;
            }
        }
        Ok(())
    }

    fn selection_reads_views_and_empty_inputs() -> Result<()> {
        let metal = Device::new_metal(0)?;
        let (rows, pools, k, ratio) = (3, 50, 5, 4);
        let scores = Tensor::randn(0f32, 1., (rows + 3, pools), &Device::Cpu)?;
        let positions = Tensor::new(&[7u32, 7, 201, 90, QSA_PADDED_ROW, 7], &Device::Cpu)?;
        let views = |scores: &Tensor, positions: &Tensor| -> Result<Vec<Vec<u32>>> {
            let positions = positions.narrow(0, 2, rows)?;
            let offset = scores.narrow(0, 2, rows)?;
            let strided = scores.t()?.contiguous()?.t()?.narrow(0, 2, rows)?;
            let cells = qsa_select_cells(&offset, &positions, k, ratio)?.to_vec2()?;
            assert_eq!(
                cells,
                qsa_select_cells(&strided, &positions, k, ratio)?.to_vec2::<u32>()?
            );
            Ok(cells)
        };
        assert_eq!(
            views(&scores.to_device(&metal)?, &positions.to_device(&metal)?)?,
            views(&scores, &positions)?
        );

        // a context shorter than a block has no scores, and a batch may have no rows
        let positions = Tensor::new(&[2u32, 0, QSA_PADDED_ROW], &Device::Cpu)?;
        let none = Tensor::zeros((rows, 0), DType::F32, &Device::Cpu)?;
        check_cells("no pools", &none, &positions, (k, ratio))?;
        let cells = qsa_select_cells(
            &Tensor::zeros((0, pools), DType::F32, &metal)?,
            &Tensor::zeros(0, DType::U32, &metal)?,
            k,
            ratio,
        )?;
        assert_eq!(cells.dims(), [0, qsa_cells_width(k, ratio)]);
        Ok(())
    }

    fn decode_plans_match_the_reference() -> Result<()> {
        let metal = Device::new_metal(0)?;
        let (block_size, ratio, k, width) = (32, 4, 8, 80);
        let lens = [1u32, 3, 4, 31, 33, 36, 128, 2_000, 2_555, 2_560];
        let table = (0..(lens.len() + 1) * width)
            .map(|i| scatter(i, 5_000) as u32)
            .collect::<Vec<_>>();
        let table = Tensor::from_vec(table, (lens.len() + 1, width), &Device::Cpu)?;
        let lens = Tensor::new(&lens, &Device::Cpu)?;
        for pools in [1, width * block_size / ratio] {
            let plan = |device: &Device| -> Result<Vec<Vec<u32>>> {
                let table = table.to_device(device)?.narrow(0, 1, lens.elem_count())?;
                let lens = lens.to_device(device)?;
                qsa_decode_plan(&table, &lens, block_size, ratio, k, pools)?.to_vec2()
            };
            assert_eq!(plan(&metal)?, plan(&Device::Cpu)?, "{pools} pools");
        }
        Ok(())
    }

    fn gathers_match_the_reference_in_every_layout() -> Result<()> {
        fn check<T: WithDType>(dims: &[usize], value: impl Fn(usize) -> T) -> Result<()> {
            const ROWS: usize = 3;
            const TABLE_WIDTH: usize = 6;
            const WIDTH: usize = 19;
            const PAGES: usize = 3;
            let metal = Device::new_metal(0)?;
            let (pages, block_size) = (dims[0], dims[dims.len() - 2]);
            let count = dims.iter().product::<usize>();
            let cache = Tensor::from_vec((0..count).map(value).collect(), dims, &Device::Cpu)?;
            let table = (0..ROWS * TABLE_WIDTH)
                .map(|i| scatter(i, pages - 1) as u32)
                .collect::<Vec<_>>();
            let table = Tensor::from_vec(table, (ROWS, TABLE_WIDTH), &Device::Cpu)?;
            let cells = (0..ROWS * WIDTH)
                .map(|i| scatter(i, TABLE_WIDTH * block_size) as u32)
                .collect::<Vec<_>>();
            let cells = Tensor::from_vec(cells, (ROWS, WIDTH), &Device::Cpu)?;
            let gather = |device: &Device| -> Result<Vec<T>> {
                // past a first page, as a layer's view of a pool starts
                let cache = cache.to_device(device)?.narrow(0, 1, pages - 1)?;
                let (table, cells) = (table.to_device(device)?, cells.to_device(device)?);
                qsa_gather_cells(&cache, &table, &cells, PAGES)?
                    .flatten_all()?
                    .to_vec1()
            };
            assert!(
                gather(&metal)? == gather(&Device::Cpu)?,
                "{dims:?} {:?}",
                T::DTYPE
            );
            Ok(())
        }
        // rows of 1, 2, 4 and 16-byte units, one head and two; then vLLM's keys and values
        check(&[9, 2, 8, 35], |i| scatter(i, 251) as u8)?;
        check(&[9, 2, 8, 72], |i| scatter(i, 251) as u8)?;
        check(&[9, 1, 8, 37], |i| scatter(i, 30_011) as i16)?;
        check(&[9, 2, 8, 2], |i| {
            half::bf16::from_bits(scatter(i, 30_011) as u16)
        })?;
        check(&[9, 2, 8, 64], |i| i as f32)?;
        check(&[9, 2, 16, 8, 4], |i| i as f32)?;
        check(&[9, 2, 8, 8, 8], |i| {
            half::f16::from_bits(scatter(i, 30_011) as u16)
        })?;
        check(&[9, 2, 64, 8, 1], |i| {
            half::f16::from_bits(scatter(i, 30_011) as u16)
        })?;
        check(&[9, 2, 64, 8, 1], |i| i as f32)
    }

    fn written_rows_match_the_cpu_cache() -> Result<()> {
        let metal = Device::new_metal(0)?;
        let (tokens, pages, block_size) = (7, 5, 4);
        // a page's last cell, padding, and cells out of order
        let slots = Tensor::new(&[19i64, -1, 0, 7, 6, -1, 12], &Device::Cpu)?;
        for (heads, head_size, dtype) in [
            (1, 2, DType::F16),
            (1, 5, DType::BF16),
            (1, 128, DType::BF16),
            (2, 3, DType::F32),
            (2, 64, DType::F32),
        ] {
            // f32 rows round to a half cache, as the CPU's do
            let rows = Tensor::randn(0f32, 1., (tokens + 1, heads, head_size), &Device::Cpu)?;
            let before = Tensor::randn(
                0f32,
                1.,
                (pages + 1, heads, block_size, head_size),
                &Device::Cpu,
            )?
            .to_dtype(dtype)?;
            let write = |device: &Device| -> Result<Vec<f32>> {
                let cache = before.to_device(device)?.copy()?;
                let rows = rows.to_device(device)?.narrow(0, 1, tokens)?;
                let written = cache.narrow(0, 1, pages)?;
                let slots = slots.to_device(device)?;
                if device.is_metal() {
                    super::write_rows(&rows, &written, &slots)?;
                } else {
                    let scratch = written.copy()?;
                    inference_paged_attn::reshape_and_cache(
                        &rows, &rows, None, None, &written, &scratch, &slots,
                    )?;
                }
                cache.to_dtype(DType::F32)?.flatten_all()?.to_vec1()
            };
            let (got, want) = (write(&metal)?, write(&Device::Cpu)?);
            assert_eq!(got, want, "{heads} heads of {head_size}, {dtype:?}");
        }
        Ok(())
    }

    // `PagedAttention::attend_gathered` against softmax attention over each row's cells, on the CPU in f32
    fn gathered_attention_matches_attention_over_the_kept_cells() -> Result<()> {
        const TOKENS: usize = 90;
        const BLOCK: usize = 32;
        const PAGES: usize = 4;
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const ROWS: usize = 3;
        const WIDTH: usize = 35;
        const KEPT: [u32; ROWS] = [35, 1, 20];
        let metal = Device::new_metal(0)?;
        // 32 is a head size the paged kernel does not take
        for (d, dtype, cache_dtype, tolerance) in [
            (64, DType::F32, DType::F32, 1e-5),
            (32, DType::F32, DType::F32, 1e-5),
            (128, DType::F16, DType::F16, 5e-3),
            (256, DType::BF16, DType::BF16, 4e-2),
            // Metal's FP8 encoder flushes some values up to 2^-6 to 0
            (64, DType::F32, DType::F8E4M3, 2e-2),
        ] {
            let random = |shape: &[usize]| Tensor::randn(0f32, 1., shape, &Device::Cpu);
            let (k, v) = (
                random(&[1, KV_HEADS, TOKENS, d])?,
                random(&[1, KV_HEADS, TOKENS, d])?,
            );
            let q = random(&[ROWS, HEADS, 1, d])?;
            let cells = (0..ROWS * WIDTH)
                .map(|i| scatter(i, TOKENS) as u32)
                .collect::<Vec<_>>();
            let cells = Tensor::from_vec(cells, (ROWS, WIDTH), &Device::Cpu)?;
            let params = SdpaParams {
                n_kv_groups: HEADS / KV_HEADS,
                softmax_scale: 1.0 / (d as f32).sqrt(),
                softcap: None,
                sliding_window: None,
                sinks: None,
                chunk: None,
            };

            // what the cache holds
            let stored = |t: &Tensor| t.to_dtype(cache_dtype)?.to_dtype(DType::F32);
            let (k_stored, v_stored) = (stored(&k)?, stored(&v)?);
            // the tokens lie in pages 2, 0 and 3
            let table = [2u32, 0, 3];
            let slots = (0..TOKENS)
                .map(|t| i64::from(table[t / BLOCK]) * BLOCK as i64 + (t % BLOCK) as i64)
                .collect::<Vec<_>>();
            let x = 16 / cache_dtype.size_in_bytes();
            let key_cache = Tensor::zeros((PAGES, KV_HEADS, d / x, BLOCK, x), cache_dtype, &metal)?;
            let value_cache = Tensor::zeros((PAGES, KV_HEADS, d, BLOCK), cache_dtype, &metal)?;
            let attention = PagedAttention::new(&metal)?;
            let on_metal = |t: &Tensor| t.to_device(&metal)?.to_dtype(dtype);
            attention.write_rows(
                &on_metal(&k)?,
                &on_metal(&v)?,
                &key_cache,
                &value_cache,
                &Tensor::new(slots.as_slice(), &metal)?,
            )?;
            let pages = WIDTH.div_ceil(BLOCK);
            let got = attention
                .attend_gathered(GatheredAttention {
                    query: &on_metal(&q)?,
                    cells: &cells.to_device(&metal)?,
                    kept: &Tensor::new(&KEPT, &metal)?,
                    block_table: &Tensor::new(&[table; ROWS], &metal)?,
                    compact_table: &Tensor::arange(0u32, (ROWS * pages) as u32, &metal)?
                        .reshape((ROWS, pages))?,
                    key_cache: &key_cache,
                    value_cache: &value_cache,
                    sdpa_params: &params,
                    shared_rows: false,
                })?
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?;
            assert_eq!(got.dims(), [ROWS, HEADS, 1, d]);
            for (row, &kept) in KEPT.iter().enumerate() {
                let kept = cells.get(row)?.narrow(0, 0, kept as usize)?;
                for head in 0..HEADS {
                    let of = |t: &Tensor| {
                        t.get(0)?
                            .get(head / params.n_kv_groups)?
                            .index_select(&kept, 0)
                    };
                    let scores = (q.get(row)?.get(head)?.matmul(&of(&k_stored)?.t()?)?
                        * f64::from(params.softmax_scale))?;
                    let want =
                        inference_tensor::nn::ops::softmax(&scores, 1)?.matmul(&of(&v_stored)?)?;
                    let error = (got.get(row)?.get(head)? - want)?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?;
                    assert!(
                        error <= tolerance,
                        "heads of {d}, {dtype:?} over {cache_dtype:?}: row {row} head {head} is {error} off"
                    );
                }
            }
        }
        Ok(())
    }

    // the selection against the CPU's, and with its attention against attention over every key
    #[test]
    #[ignore = "a benchmark"]
    fn selection_speed() -> Result<()> {
        const RUNS: usize = 5;
        const HEADS: usize = 16;
        const KV_HEADS: usize = 2;
        const D: usize = 256;
        const BLOCK: usize = 32;
        const K: usize = 512;
        const RATIO: usize = 4;
        let metal = Device::new_metal(0)?;
        let ms = |run: &dyn Fn() -> Result<Tensor>| -> Result<f64> {
            let mut best = f64::INFINITY;
            for _ in 0..RUNS {
                let start = std::time::Instant::now();
                let out = run()?;
                out.device().synchronize()?;
                best = best.min(start.elapsed().as_secs_f64() * 1e3);
            }
            Ok(best)
        };
        let attention = PagedAttention::new(&metal)?;
        for tokens in [8_192, 32_768, 131_072] {
            let pages = tokens / BLOCK;
            let cache = Tensor::randn(0f32, 1., (pages, KV_HEADS, D / 8, BLOCK, 8), &metal)?
                .to_dtype(DType::F16)?;
            let values = cache.reshape((pages, KV_HEADS, D, BLOCK))?;
            for rows in [1, 64] {
                let scores = Tensor::randn(0f32, 1., (rows, tokens / RATIO), &Device::Cpu)?;
                let positions = Tensor::full(tokens as u32 - 1, rows, &Device::Cpu)?;
                let on_cpu = ms(&|| qsa_select_cells(&scores, &positions, K, RATIO))?;
                let (scores, positions) = (scores.to_device(&metal)?, positions.to_device(&metal)?);
                let on_metal = ms(&|| qsa_select_cells(&scores, &positions, K, RATIO))?;

                let query =
                    Tensor::randn(0f32, 1., (rows, HEADS, 1, D), &metal)?.to_dtype(DType::F16)?;
                let table = Tensor::arange(0u32, pages as u32, &metal)?
                    .unsqueeze(0)?
                    .repeat((rows, 1))?;
                let lens = Tensor::full(tokens as u32, rows, &metal)?;
                let kept = Tensor::full((K * RATIO) as u32, rows, &metal)?;
                let compact = qsa_cells_width(K, RATIO).div_ceil(BLOCK);
                let compact_table = Tensor::arange(0u32, (rows * compact) as u32, &metal)?
                    .reshape((rows, compact))?;
                let params = SdpaParams {
                    n_kv_groups: HEADS / KV_HEADS,
                    softmax_scale: 1.0 / (D as f32).sqrt(),
                    softcap: None,
                    sliding_window: None,
                    sinks: None,
                    chunk: None,
                };
                let sparse = ms(&|| {
                    attention.attend_gathered(GatheredAttention {
                        query: &query,
                        cells: &qsa_select_cells(&scores, &positions, K, RATIO)?,
                        kept: &kept,
                        block_table: &table,
                        compact_table: &compact_table,
                        key_cache: &cache,
                        value_cache: &values,
                        sdpa_params: &params,
                        shared_rows: false,
                    })
                })?;
                let every_key = ms(&|| {
                    inference_paged_attn::paged_attention(
                        &query.reshape((rows, HEADS, D))?,
                        None,
                        None,
                        &cache,
                        &values,
                        &table,
                        &lens,
                        None,
                        tokens,
                        params.softmax_scale,
                        1.0,
                        None,
                        None,
                    )
                })?;
                eprintln!(
                    "{tokens} tokens, {rows} rows: select {on_metal:.2} ms (CPU {on_cpu:.2}), with its attention \
                     {sparse:.2}, attention over every key {every_key:.2}"
                );
            }
        }
        Ok(())
    }
}
