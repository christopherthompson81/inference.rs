use std::collections::HashMap;

use inference_tensor::{DType, Device, IndexOp, Result, Tensor};

use super::{NO_SOFTCAP, copy_blocks, gather_kv_cache, paged_attention, reshape_and_cache};

const KV_HEADS: usize = 2;
const HEADS: usize = 4;
const HEAD_SIZE: usize = 32;
const BLOCK_SIZE: usize = 4;
const BLOCKS: usize = 8;
// a Vulkan prompt row against the CPU, relative: the f32 kernel, and matrix cores (f16 Q, K, V and P; 1.0e-4 seen)
const VULKAN_PREFILL_TOLERANCE: f32 = 1e-4;
const VULKAN_MATRIX_CORE_PREFILL_TOLERANCE: f32 = 1e-3;
// the wide (head 256) build stages keys and values as f16
const VULKAN_WIDE_PREFILL_TOLERANCE: f32 = 2e-3;
// a sliding window shorter than the prompt test's context, its start mid-split for every row
const PREFILL_TEST_WINDOW: usize = 700;
// the widest heads the prompt attention's f32 kernel and its matrix-core builds take
const SCALAR_PREFILL_MAX_HEAD: usize = 256;
const MATRIX_CORE_PREFILL_MAX_HEAD: usize = 512;
// the decode kernels' f32 sums against the CPU's, and against a plain f32 loop summing in another order
const VULKAN_DECODE_TOLERANCE: f32 = 1e-4;
const WINDOW_REFERENCE_TOLERANCE: f32 = 1e-3;
// a quantized cache's rows against their dequantized values, absolute: decode in f32, and the prompt on matrix cores,
// which round the dequantized rows to f16 (1.4e-3 seen)
const QUANT_DECODE_TOLERANCE: f32 = 1e-3;
const QUANT_PREFILL_TOLERANCE: f32 = 3e-3;

// the vector kernels over a cache of rows against the portable ones over an f32 cache: rounding, then the half types'
const ROWS_TOLERANCES: [(DType, f32); 3] =
    [(DType::F32, 2e-6), (DType::F16, 1e-3), (DType::BF16, 1e-2)];

// softcap, ALiBi slopes, sinks
type DecodeCase<'a> = (f32, &'a [f32], Option<&'a [f32]>);

struct Fixture {
    key_cache: Tensor,
    value_cache: Tensor,
    keys: Tensor,
    values: Tensor,
    // each sequence's blocks, out of order so a wrong table read shows
    tables: Vec<Vec<u32>>,
    lens: Vec<usize>,
}

fn rand(shape: &[usize], seed: u64) -> Result<Tensor> {
    let n = shape.iter().product::<usize>();
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let data = (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(data, shape, &Device::Cpu)
}

fn fixture(dtype: DType) -> Result<Fixture> {
    let x = 16 / dtype.size_in_bytes();
    let key_cache = Tensor::zeros(
        (BLOCKS, KV_HEADS, HEAD_SIZE / x, BLOCK_SIZE, x),
        dtype,
        &Device::Cpu,
    )?;
    let value_cache = Tensor::zeros(
        (BLOCKS, KV_HEADS, HEAD_SIZE, BLOCK_SIZE),
        dtype,
        &Device::Cpu,
    )?;
    let tables = vec![vec![5, 2], vec![7, 0, 3]];
    let lens = vec![6, 9];
    let tokens = lens.iter().sum::<usize>();
    let keys = rand(&[tokens, KV_HEADS, HEAD_SIZE], 1)?.to_dtype(dtype)?;
    let values = rand(&[tokens, KV_HEADS, HEAD_SIZE], 2)?.to_dtype(dtype)?;
    let mut slots = Vec::new();
    for (table, &len) in tables.iter().zip(&lens) {
        slots.extend(
            (0..len).map(|t| (table[t / BLOCK_SIZE] as usize * BLOCK_SIZE + t % BLOCK_SIZE) as i64),
        );
    }
    // a padding row past the real ones must leave the cache alone
    let pad_keys = Tensor::cat(&[&keys, &keys.i(0..1)?], 0)?;
    let pad_values = Tensor::cat(&[&values, &values.i(0..1)?], 0)?;
    slots.push(-1);
    let slot_mapping = Tensor::new(slots.as_slice(), &Device::Cpu)?;
    reshape_and_cache(
        &pad_keys,
        &pad_values,
        None,
        None,
        &key_cache,
        &value_cache,
        &slot_mapping,
    )?;
    Ok(Fixture {
        key_cache,
        value_cache,
        keys,
        values,
        tables,
        lens,
    })
}

fn table_tensor(tables: &[Vec<u32>]) -> Result<Tensor> {
    let width = tables.iter().map(Vec::len).max().unwrap_or(0);
    let flat = tables
        .iter()
        .flat_map(|t| t.iter().copied().chain(std::iter::repeat(0)).take(width))
        .collect::<Vec<_>>();
    Tensor::from_vec(flat, (tables.len(), width), &Device::Cpu)
}

fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()
}

#[test]
fn gather_recovers_the_written_rows() -> Result<()> {
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        let f = fixture(dtype)?;
        let mut cu = vec![0u32];
        for &len in &f.lens {
            cu.push(cu.last().unwrap() + len as u32);
        }
        let tokens = *cu.last().unwrap() as usize;
        let (k, v) = gather_kv_cache(
            &f.key_cache,
            &f.value_cache,
            None,
            None,
            &table_tensor(&f.tables)?,
            &Tensor::new(cu.as_slice(), &Device::Cpu)?,
            tokens,
            DType::F32,
        )?;
        assert_eq!(max_diff(&k, &f.keys)?, 0.0, "{dtype:?} keys");
        assert_eq!(max_diff(&v, &f.values)?, 0.0, "{dtype:?} values");
    }
    Ok(())
}

// softmax(scale * q k^T, capped, sloped, with a sink) v over each sequence's rows, one query row per sequence
fn reference_decode(
    f: &Fixture,
    q: &Tensor,
    scale: f32,
    softcap: f32,
    slopes: &[f32],
    sinks: &[f32],
) -> Result<Tensor> {
    let mut rows = Vec::new();
    let mut start = 0;
    for (seq, &len) in f.lens.iter().enumerate() {
        let keys = f.keys.i(start..start + len)?.to_dtype(DType::F32)?;
        let values = f.values.i(start..start + len)?.to_dtype(DType::F32)?;
        for head in 0..HEADS {
            let kv = head / (HEADS / KV_HEADS);
            let qh = q.i((seq, head))?.to_dtype(DType::F32)?;
            let k = keys.i((.., kv))?;
            let v = values.i((.., kv))?;
            let mut s = (k.matmul(&qh.unsqueeze(1)?)?.squeeze(1)? * scale as f64)?;
            if softcap != 1.0 {
                s = ((s / softcap as f64)?.tanh()? * softcap as f64)?;
            }
            let pos = Tensor::arange(0f32, len as f32, &Device::Cpu)?;
            s = (s + ((pos - (len as f64 - 1.0))? * slopes[head] as f64)?)?;
            let s = s.to_vec1::<f32>()?;
            let max = s.iter().copied().fold(sinks[head], f32::max);
            let e = s.iter().map(|x| (x - max).exp()).collect::<Vec<_>>();
            let sum = e.iter().sum::<f32>() + (sinks[head] - max).exp();
            let p = Tensor::new(
                e.iter().map(|x| x / sum).collect::<Vec<_>>().as_slice(),
                &Device::Cpu,
            )?;
            rows.push(p.unsqueeze(0)?.matmul(&v)?.squeeze(0)?);
        }
        start += len;
    }
    Tensor::stack(&rows, 0)?.reshape((f.lens.len(), HEADS, HEAD_SIZE))
}

#[test]
fn paged_decode_matches_softmax_attention() -> Result<()> {
    let scale = 1.0 / (HEAD_SIZE as f32).sqrt();
    let no_slopes = vec![0f32; HEADS];
    let slopes = vec![0.5f32, 0.25, 0.125, 0.0625];
    // a sink far below every score adds nothing
    let no_sinks = vec![-1e30f32; HEADS];
    let sinks = vec![0.3f32, -0.2, 1.0, 0.0];
    for dtype in [DType::F32, DType::BF16] {
        let f = fixture(dtype)?;
        let q = rand(&[f.lens.len(), HEADS, HEAD_SIZE], 3)?.to_dtype(dtype)?;
        let lens = Tensor::new(
            f.lens
                .iter()
                .map(|&l| l as u32)
                .collect::<Vec<_>>()
                .as_slice(),
            &Device::Cpu,
        )?;
        let tables = table_tensor(&f.tables)?;
        let cases: [DecodeCase<'_>; 4] = [
            (1.0, &no_slopes, None),
            (5.0, &no_slopes, None),
            (1.0, &slopes, None),
            (1.0, &no_slopes, Some(&sinks)),
        ];
        for (softcap, case_slopes, case_sinks) in cases {
            let alibi = Tensor::new(case_slopes, &Device::Cpu)?;
            let sink_t = case_sinks
                .map(|s| Tensor::new(s, &Device::Cpu))
                .transpose()?;
            let got = paged_attention(
                &q,
                None,
                None,
                &f.key_cache,
                &f.value_cache,
                &tables,
                &lens,
                Some(&alibi),
                *f.lens.iter().max().unwrap(),
                scale,
                softcap,
                sink_t.as_ref(),
                None,
            )?;
            assert_eq!(got.dtype(), dtype);
            let want = reference_decode(
                &f,
                &q,
                scale,
                softcap,
                case_slopes,
                case_sinks.unwrap_or(&no_sinks),
            )?;
            let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
            let diff = max_diff(&got, &want)?;
            assert!(
                diff < tol,
                "{dtype:?} softcap {softcap} sinks {}: {diff}",
                case_sinks.is_some()
            );
        }
    }
    Ok(())
}

// contexts of one position, a partial block and several kv chunks, over blocks in reverse order
#[test]
fn rows_attend_and_gather_as_the_portable_kernels() -> Result<()> {
    const BLOCK: usize = 32;
    const LENS: [usize; 3] = [700, 45, 1];
    let cpu = &Device::Cpu;
    let tokens = LENS.iter().sum::<usize>();
    let blocks = LENS.iter().map(|len| len.div_ceil(BLOCK)).sum::<usize>();
    let mut free = (0..blocks as u32).rev();
    let tables: Vec<Vec<u32>> = (LENS.iter())
        .map(|len| free.by_ref().take(len.div_ceil(BLOCK)).collect())
        .collect();
    let slots = (tables.iter().zip(LENS))
        .flat_map(|(table, len)| {
            (0..len).map(|t| i64::from(table[t / BLOCK]) * BLOCK as i64 + (t % BLOCK) as i64)
        })
        .collect::<Vec<_>>();
    let slots = Tensor::new(slots.as_slice(), cpu)?;
    let ends = LENS.iter().scan(0, |end, &len| {
        *end += len as u32;
        Some(*end)
    });
    let ends = Tensor::new([0].into_iter().chain(ends).collect::<Vec<_>>(), cpu)?;
    let table = table_tensor(&tables)?;
    let lens = Tensor::new(&LENS.map(|len| len as u32), cpu)?;
    let slopes = Tensor::new(&[0.5f32, 0.25, 0.125, 0.0625, 0.03, 0.015, 0.01, 0.0], cpu)?;
    let sinks = Tensor::new(&[0.3f32, -0.2, 1.0, 0.0, 5.0, -3.0, 0.5, 2.0], cpu)?;
    let heads = slopes.dim(0)?;

    for head_size in [64, 136] {
        let key = (rand(&[tokens, KV_HEADS, head_size], 11)? * 2.0)?;
        let value = rand(&[tokens, KV_HEADS, head_size], 12)?;
        let q = (rand(&[LENS.len(), heads, head_size], 13)? * 2.0)?;
        let write =
            |k: &Tensor, v: &Tensor| reshape_and_cache(&key, &value, None, None, k, v, &slots);
        let gather = |k: &Tensor, v: &Tensor| {
            gather_kv_cache(k, v, None, None, &table, &ends, tokens, DType::F32)
        };
        let chunks = Tensor::zeros((blocks, KV_HEADS, head_size / 4, BLOCK, 4), DType::F32, cpu)?;
        let columns = Tensor::zeros((blocks, KV_HEADS, head_size, BLOCK), DType::F32, cpu)?;
        write(&chunks, &columns)?;
        for (dtype, tolerance) in ROWS_TOLERANCES {
            let k_rows = Tensor::zeros((blocks, KV_HEADS, BLOCK, head_size), dtype, cpu)?;
            let v_rows = k_rows.copy()?;
            write(&k_rows, &v_rows)?;
            let (k, v) = gather(&k_rows, &v_rows)?;
            for (got, wrote) in [(k, &key), (v, &value)] {
                assert_eq!(max_diff(&got, &wrote.to_dtype(dtype)?)?, 0.0, "{dtype:?}");
            }
            for (softcap, slopes, sinks) in [
                (NO_SOFTCAP, None, None),
                (5.0, None, None),
                (NO_SOFTCAP, Some(&slopes), None),
                (NO_SOFTCAP, None, Some(&sinks)),
            ] {
                let scale = 1.0 / (head_size as f32).sqrt();
                let attend = |k: &Tensor, v: &Tensor| {
                    paged_attention(
                        &q, None, None, k, v, &table, &lens, slopes, LENS[0], scale, softcap,
                        sinks, None,
                    )
                };
                let diff = max_diff(&attend(&k_rows, &v_rows)?, &attend(&chunks, &columns)?)?;
                assert!(
                    diff < tolerance,
                    "{dtype:?} head size {head_size} softcap {softcap} slopes {} sinks {}: {diff}",
                    slopes.is_some(),
                    sinks.is_some()
                );
            }
        }
    }
    Ok(())
}

// A decode step's attention over blocks of rows against the same rows in one run, as the plain cache keeps them.
#[test]
#[ignore = "benchmark"]
fn row_decode_throughput() -> Result<()> {
    const LAYERS: usize = 28;
    const BLOCK: usize = 32;
    const STEPS: usize = 40;
    let (heads, kv_heads, head_size) = (16, 8, 128);
    let cpu = &Device::Cpu;
    let q = rand(&[1, heads, head_size], 1)?;
    for len in [128usize, 1024, 3072, 8192] {
        let layouts = [len, BLOCK].map(|block| {
            let blocks = len / block;
            let row = rand(&[blocks, kv_heads, block, head_size], 2)?.to_dtype(DType::F16)?;
            let caches = (0..LAYERS)
                .map(|_| Ok((row.copy()?, row.copy()?)))
                .collect::<Result<Vec<_>>>()?;
            Ok::<_, inference_tensor::Error>((
                caches,
                table_tensor(&[(0..blocks as u32).collect()])?,
            ))
        });
        let lens = Tensor::new(&[len as u32], cpu)?;
        let mut best = [f64::INFINITY; 2];
        for _ in 0..STEPS {
            for (layout, best) in layouts.iter().zip(&mut best) {
                let (caches, table) = layout.as_ref().unwrap();
                let start = std::time::Instant::now();
                for (k, v) in caches {
                    paged_attention(
                        &q, None, None, k, v, table, &lens, None, len, 0.09, NO_SOFTCAP, None, None,
                    )?;
                }
                *best = best.min(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        println!(
            "{len} positions: one run {:.2} ms, blocks {:.2} ms",
            best[0], best[1]
        );
    }
    Ok(())
}

#[test]
fn copy_blocks_duplicates_the_source_block() -> Result<()> {
    let f = fixture(DType::F32)?;
    let mut key_cache = f.key_cache.copy()?;
    let mut value_cache = f.value_cache.copy()?;
    copy_blocks(
        vec![&mut key_cache],
        vec![&mut value_cache],
        &HashMap::from([(5, vec![1, 4])]),
    )?;
    for dst in [1, 4] {
        assert_eq!(max_diff(&key_cache.i(dst)?, &f.key_cache.i(5)?)?, 0.0);
        assert_eq!(max_diff(&value_cache.i(dst)?, &f.value_cache.i(5)?)?, 0.0);
    }
    assert_eq!(max_diff(&key_cache.i(2)?, &f.key_cache.i(2)?)?, 0.0);
    Ok(())
}

// each test process builds every pipeline, so these share one
inference_tensor::gpu_cases!(
    vulkan_cases,
    [
        vulkan_paged_attention_matches_the_cpu,
        vulkan_half_rows_write_an_f16_cache_as_their_f32_values,
        vulkan_half_decode_rounds_the_f32_queries_output,
        vulkan_paged_attention_splits_long_contexts,
        vulkan_paged_decode_keeps_to_its_window,
        vulkan_f16_paged_decode_matches_the_cache_at_every_chunk_size,
        vulkan_nvfp4_cache_rows_match_the_reference,
        vulkan_quantized_cache_scores_as_its_dequantized_rows,
        vulkan_qsa_rows_attend_their_kept_cells,
        vulkan_quantized_cache_rows_match_the_cpu,
        vulkan_gathers_quantized_rows_of_ragged_sequences,
    ]
);

// Vulkan's cache writes and decode attention against the CPU's: the same rows written to both caches, then one query
// a sequence through block tables that skip around the cache, at head 64 and at Qwen3.5's 256 (its wide kernel), 4
// and 8 query heads a kv head, and at head 512 with 8 (Gemma 4 26B-A4B) and 16 (Gemma 4 12B, split over workgroups)
fn vulkan_paged_attention_matches_the_cpu() -> Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    // the 512-wide build stages its tiles as f16, so an f32 cache's case takes an f16 rounding
    for (heads, head, tolerance) in [
        (4usize, 64usize, VULKAN_DECODE_TOLERANCE),
        (8, 256, VULKAN_DECODE_TOLERANCE),
        (16, 256, VULKAN_DECODE_TOLERANCE),
        (16, 512, VULKAN_WIDE_PREFILL_TOLERANCE),
        (32, 512, VULKAN_WIDE_PREFILL_TOLERANCE),
    ] {
        vulkan_paged_attention_case(&vk, heads, head, tolerance)?;
    }
    Ok(())
}

fn vulkan_paged_attention_case(
    vk: &Device,
    heads: usize,
    head: usize,
    tolerance: f32,
) -> Result<()> {
    const BLOCKS: usize = 6;
    const BLOCK: usize = 4;
    const KV_HEADS: usize = 2;
    const X: usize = 4;
    const TOKENS: usize = 13;
    let rows = |scale: f64| -> Result<Tensor> {
        Tensor::randn(0f32, 1., (TOKENS, KV_HEADS, head), &Device::Cpu)? * scale
    };
    let (key, value) = (rows(1.0)?, rows(0.5)?);
    // seq 0 fills blocks 4 and 1 (tokens 0..7), seq 1 blocks 2 and 5 (6 tokens), one slot skipped
    let slots: Vec<i64> = (0..7)
        .map(|i| [4, 1][i / BLOCK] * BLOCK as i64 + (i % BLOCK) as i64)
        .chain([-1])
        .chain((0..5).map(|i| [2, 5][i / BLOCK] * BLOCK as i64 + (i % BLOCK) as i64))
        .collect();
    let slots = Tensor::new(slots.as_slice(), &Device::Cpu)?;
    let caches = |device: &Device| -> Result<(Tensor, Tensor)> {
        Ok((
            Tensor::zeros((BLOCKS, KV_HEADS, head / X, BLOCK, X), DType::F32, device)?,
            Tensor::zeros((BLOCKS, KV_HEADS, head, BLOCK), DType::F32, device)?,
        ))
    };
    let (kc, vc) = caches(&Device::Cpu)?;
    let (vkc, vvc) = caches(vk)?;
    reshape_and_cache(&key, &value, None, None, &kc, &vc, &slots)?;
    reshape_and_cache(
        &key.to_device(vk)?,
        &value.to_device(vk)?,
        None,
        None,
        &vkc,
        &vvc,
        &slots.to_device(vk)?,
    )?;
    assert_eq!(
        vkc.flatten_all()?.to_vec1::<f32>()?,
        kc.flatten_all()?.to_vec1::<f32>()?
    );
    assert_eq!(
        vvc.flatten_all()?.to_vec1::<f32>()?,
        vc.flatten_all()?.to_vec1::<f32>()?
    );
    let q = Tensor::randn(0f32, 1., (2, heads, head), &Device::Cpu)?;
    let tables = Tensor::new(&[[4u32, 1], [2, 5]], &Device::Cpu)?;
    let lens = Tensor::new(&[7u32, 5], &Device::Cpu)?;
    let scale = 1.0 / (head as f32).sqrt();
    let want = paged_attention(
        &q, None, None, &kc, &vc, &tables, &lens, None, 7, scale, NO_SOFTCAP, None, None,
    )?;
    let got = paged_attention(
        &q.to_device(vk)?,
        None,
        None,
        &vkc,
        &vvc,
        &tables.to_device(vk)?,
        &lens.to_device(vk)?,
        None,
        7,
        scale,
        NO_SOFTCAP,
        None,
        None,
    )?;
    for (g, w) in got
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .zip(want.flatten_all()?.to_vec1::<f32>()?)
    {
        assert!(
            (g - w).abs() <= tolerance * w.abs().max(1.0),
            "head {head}: {g} vs {w}"
        );
    }
    Ok(())
}

// bf16 and f16 rows written into a Vulkan f16 cache land as their f32 values do, bit for bit
fn vulkan_half_rows_write_an_f16_cache_as_their_f32_values() -> Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const BLOCKS: usize = 4;
    const BLOCK: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD: usize = 64;
    const X: usize = 8;
    const TOKENS: usize = 9;
    let rows = |scale: f64| -> Result<Tensor> {
        (Tensor::randn(0f32, 1., (TOKENS, KV_HEADS, HEAD), &Device::Cpu)? * scale)?.to_device(&vk)
    };
    let (key, value) = (rows(1.0)?, rows(0.5)?);
    let slots: Vec<i64> = (0..TOKENS as i64)
        .map(|i| if i == 3 { -1 } else { 13 - i })
        .collect();
    let slots = Tensor::new(slots.as_slice(), &vk)?;
    let write = |key: &Tensor, value: &Tensor| -> Result<(Vec<u16>, Vec<u16>)> {
        let kc = Tensor::zeros((BLOCKS, KV_HEADS, HEAD / X, BLOCK, X), DType::F16, &vk)?;
        let vc = Tensor::zeros((BLOCKS, KV_HEADS, HEAD, BLOCK), DType::F16, &vk)?;
        reshape_and_cache(key, value, None, None, &kc, &vc, &slots)?;
        let bits = |t: &Tensor| -> Result<Vec<u16>> {
            Ok(t.flatten_all()?
                .to_vec1::<half::f16>()?
                .iter()
                .map(|v| v.to_bits())
                .collect())
        };
        Ok((bits(&kc)?, bits(&vc)?))
    };
    for dtype in [DType::BF16, DType::F16] {
        let (key, value) = (key.to_dtype(dtype)?, value.to_dtype(dtype)?);
        let wide = |t: &Tensor| t.to_dtype(DType::F32);
        assert_eq!(
            write(&key, &value)?,
            write(&wide(&key)?, &wide(&value)?)?,
            "{dtype:?}"
        );
    }
    Ok(())
}

// a bf16 or f16 query's decode over a Vulkan f16 cache gives its f32 values' output rounded to its dtype, bit for bit,
// through the plain, stream and wide stream builds
fn vulkan_half_decode_rounds_the_f32_queries_output() -> Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const BLOCKS: usize = 6;
    const BLOCK: usize = 16;
    const KV_HEADS: usize = 2;
    const HEADS: usize = 8;
    const X: usize = 8;
    const TOKENS: usize = 40;
    for head in [64usize, 128, 256] {
        let rows = |scale: f64| -> Result<Tensor> {
            (Tensor::randn(0f32, 1., (TOKENS, KV_HEADS, head), &Device::Cpu)? * scale)?
                .to_device(&vk)
        };
        let (key, value) = (rows(1.0)?, rows(0.5)?);
        let slots: Vec<i64> = (0..TOKENS as i64)
            .map(|i| (i + BLOCK as i64) % (BLOCKS * BLOCK) as i64)
            .collect();
        let slots = Tensor::new(slots.as_slice(), &vk)?;
        let kc = Tensor::zeros((BLOCKS, KV_HEADS, head / X, BLOCK, X), DType::F16, &vk)?;
        let vc = Tensor::zeros((BLOCKS, KV_HEADS, head, BLOCK), DType::F16, &vk)?;
        reshape_and_cache(&key, &value, None, None, &kc, &vc, &slots)?;
        let q = Tensor::randn(0f32, 1., (2, HEADS, head), &Device::Cpu)?.to_device(&vk)?;
        let tables = Tensor::new(&[[1u32, 2, 3], [1, 2, 0]], &vk)?;
        let lens = Tensor::new(&[TOKENS as u32, 23], &vk)?;
        let scale = 1.0 / (head as f32).sqrt();
        let decode = |q: &Tensor| {
            paged_attention(
                q, None, None, &kc, &vc, &tables, &lens, None, TOKENS, scale, NO_SOFTCAP, None,
                None,
            )
        };
        for dtype in [DType::BF16, DType::F16] {
            let q = q.to_dtype(dtype)?;
            let got = decode(&q)?;
            assert_eq!(got.dtype(), dtype);
            let want = decode(&q.to_dtype(DType::F32)?)?.to_dtype(dtype)?;
            // widened, equal values are equal 16-bit ones
            let values = |t: &Tensor| t.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>();
            assert!(values(&got)? == values(&want)?, "{dtype:?} head {head}");
        }
    }
    Ok(())
}

// Nemotron-H's attention shape (32 heads over 2 kv heads, head 128) over contexts spanning several of the Vulkan
// kernel's chunks, one ending partway through a block, through a shuffled block table twice as wide as either needs
fn vulkan_paged_attention_splits_long_contexts() -> Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const BLOCK: usize = 16;
    const KV_HEADS: usize = 2;
    const HEADS: usize = 32;
    const HEAD: usize = 128;
    const X: usize = 4;
    const LENS: [u32; 2] = [700, 257];
    const MAX_BLOCKS: usize = 88;
    let blocks = 2 * MAX_BLOCKS;
    let kc = Tensor::randn(
        0f32,
        1.,
        (blocks, KV_HEADS, HEAD / X, BLOCK, X),
        &Device::Cpu,
    )?;
    let vc = Tensor::randn(0f32, 1., (blocks, KV_HEADS, HEAD, BLOCK), &Device::Cpu)?;
    // sequence s takes blocks s, s + 2, ..., in reverse
    let tables: Vec<u32> = (0..2u32)
        .flat_map(|s| (0..MAX_BLOCKS as u32).rev().map(move |b| 2 * b + s))
        .collect();
    let tables = Tensor::from_vec(tables, (2, MAX_BLOCKS), &Device::Cpu)?;
    let lens = Tensor::new(&LENS, &Device::Cpu)?;
    let q = Tensor::randn(0f32, 1., (2, HEADS, HEAD), &Device::Cpu)?;
    let scale = 1.0 / (HEAD as f32).sqrt();
    let max_context = LENS[0] as usize;
    let want = paged_attention(
        &q,
        None,
        None,
        &kc,
        &vc,
        &tables,
        &lens,
        None,
        max_context,
        scale,
        NO_SOFTCAP,
        None,
        None,
    )?;
    let on = |t: &Tensor| t.to_device(&vk);
    let got = paged_attention(
        &on(&q)?,
        None,
        None,
        &on(&kc)?,
        &on(&vc)?,
        &on(&tables)?,
        &on(&lens)?,
        None,
        max_context,
        scale,
        NO_SOFTCAP,
        None,
        None,
    )?;
    for (g, w) in got
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .zip(want.flatten_all()?.to_vec1::<f32>()?)
    {
        assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "{g} vs {w}");
    }
    Ok(())
}

// a sliding window over contexts spanning several of the decode kernel's chunks, its start mid-chunk and mid-block,
// and one context shorter than the window, through a shuffled block table, against each row scored from the cache
fn vulkan_paged_decode_keeps_to_its_window() -> Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    windowed_decode_case(&vk, DType::F32, 2, 32, 128, Some(100))
}

// an f16 cache's in-place decode at each of its chunk sizes (128 positions over the whole context, 64 at a 400 window,
// 32 at a 100 one) and both of Gemma 4's head sizes, at its window layers' 2 query heads a kv head and its global
// layers' 16 (split over two workgroups)
fn vulkan_f16_paged_decode_matches_the_cache_at_every_chunk_size() -> Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    for (kv_heads, head) in [(8, 256), (8, 512), (1, 512)] {
        for window in [None, Some(400), Some(100)] {
            windowed_decode_case(&vk, DType::F16, kv_heads, 16, head, window)?;
        }
    }
    Ok(())
}

fn windowed_decode_case(
    vk: &Device,
    dtype: DType,
    kv_heads: usize,
    heads: usize,
    head: usize,
    window: Option<usize>,
) -> Result<()> {
    const BLOCK: usize = 16;
    const LENS: [usize; 3] = [700, 257, 60];
    const MAX_BLOCKS: usize = 44;
    // 16 bytes a key row: 4 f32 dimensions or 8 f16 ones
    let x = 16 / dtype.size_in_bytes();
    let blocks = LENS.len() * MAX_BLOCKS;
    let kc = Tensor::randn(
        0f32,
        1.,
        (blocks, kv_heads, head / x, BLOCK, x),
        &Device::Cpu,
    )?
    .to_dtype(dtype)?;
    let vc =
        Tensor::randn(0f32, 1., (blocks, kv_heads, head, BLOCK), &Device::Cpu)?.to_dtype(dtype)?;
    // sequence s takes blocks s, s + 3, ..., in reverse
    let table: Vec<u32> = (0..LENS.len() as u32)
        .flat_map(|s| (0..MAX_BLOCKS as u32).rev().map(move |b| 3 * b + s))
        .collect();
    let q = Tensor::randn(0f32, 1., (LENS.len(), heads, head), &Device::Cpu)?;
    let scale = 1.0 / (head as f32).sqrt();
    let on = |t: &Tensor| t.to_device(vk);
    let tables = Tensor::from_vec(table.clone(), (LENS.len(), MAX_BLOCKS), &Device::Cpu)?;
    let lens = Tensor::new(&LENS.map(|l| l as u32), &Device::Cpu)?;
    let got = paged_attention(
        &on(&q)?,
        None,
        None,
        &on(&kc)?,
        &on(&vc)?,
        &on(&tables)?,
        &on(&lens)?,
        None,
        LENS[0],
        scale,
        NO_SOFTCAP,
        None,
        window,
    )?
    .to_vec3::<f32>()?;
    let (k, v, q) = (
        kc.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        vc.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        q.to_vec3::<f32>()?,
    );
    for (seq, &len) in LENS.iter().enumerate() {
        let positions = window.map_or(0, |w| len.saturating_sub(w))..len;
        for h in 0..heads {
            let kvh = h / (heads / kv_heads);
            let at = |p: usize| {
                (
                    table[seq * MAX_BLOCKS + p / BLOCK] as usize * kv_heads + kvh,
                    p % BLOCK,
                )
            };
            let key = |p: usize, d: usize| {
                let (bh, off) = at(p);
                k[((bh * (head / x) + d / x) * BLOCK + off) * x + d % x]
            };
            let value = |p: usize, d: usize| {
                let (bh, off) = at(p);
                v[(bh * head + d) * BLOCK + off]
            };
            let scores: Vec<f32> = positions
                .clone()
                .map(|p| (0..head).map(|d| q[seq][h][d] * key(p, d)).sum::<f32>() * scale)
                .collect();
            let max = scores.iter().copied().fold(f32::MIN, f32::max);
            let e: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = e.iter().sum();
            for (d, &g) in got[seq][h].iter().enumerate() {
                let want: f32 = positions
                    .clone()
                    .zip(&e)
                    .map(|(p, w)| w * value(p, d))
                    .sum::<f32>()
                    / sum;
                assert!(
                    (g - want).abs() <= WINDOW_REFERENCE_TOLERANCE * want.abs().max(1.0),
                    "{dtype:?} head {head} window {window:?} seq {seq} head {h} dim {d}: {g} vs {want}"
                );
            }
        }
    }
    Ok(())
}

// a prompt chunk's rows against a long cached prefix on Vulkan (f32 and f16 caches), each row causal over its own
// length, against the CPU kernel scoring each row as its own query: Nemotron-H's shape, a context over several of the kernel's splits ending
// partway through a block, rows off its workgroup's 8, a shuffled block table
#[test]
fn vulkan_paged_prefill_matches_each_row_scored_alone() -> Result<()> {
    // the f32 kernel; its matrix-core twin is the next test
    // SAFETY: nextest runs each test in its own process, and nothing has read the environment yet
    unsafe { std::env::set_var(inference_tensor::vulkan::NO_MATRIX_CORES_ENV, "1") };
    paged_prefill_rows_score_alone(VULKAN_PREFILL_TOLERANCE, SCALAR_PREFILL_MAX_HEAD)
}

// on matrix cores where the device has them, an iGPU's too: Q, K, V and P in f16, as CUDA's flash kernels take them
#[test]
fn vulkan_matrix_core_paged_prefill_matches_each_row_scored_alone() -> Result<()> {
    // SAFETY: nextest runs each test in its own process, and nothing has read the environment yet
    unsafe { std::env::set_var(inference_tensor::vulkan::IGPU_MATRIX_CORES_ENV, "1") };
    paged_prefill_rows_score_alone(
        VULKAN_MATRIX_CORE_PREFILL_TOLERANCE,
        MATRIX_CORE_PREFILL_MAX_HEAD,
    )
}

// a prompt chunk's rows that each keep only some cached positions (QSA's selection, as bits): each row against a CPU
// softmax over the positions it keeps within its causal length; the f32 kernel, its matrix-core twin next
#[test]
fn vulkan_masked_paged_prefill_scores_each_row_over_its_kept_positions() -> Result<()> {
    // SAFETY: nextest runs each test in its own process, and nothing has read the environment yet
    unsafe { std::env::set_var(inference_tensor::vulkan::NO_MATRIX_CORES_ENV, "1") };
    masked_prefill_case(VULKAN_WIDE_PREFILL_TOLERANCE.max(VULKAN_PREFILL_TOLERANCE))
}

#[test]
fn vulkan_matrix_core_masked_paged_prefill_scores_each_row_over_its_kept_positions() -> Result<()> {
    // SAFETY: nextest runs each test in its own process, and nothing has read the environment yet
    unsafe { std::env::set_var(inference_tensor::vulkan::IGPU_MATRIX_CORES_ENV, "1") };
    masked_prefill_case(VULKAN_WIDE_PREFILL_TOLERANCE.max(VULKAN_MATRIX_CORE_PREFILL_TOLERANCE))
}

fn masked_prefill_case(tolerance: f32) -> Result<()> {
    const BLOCK: usize = 16;
    const KV_HEADS: usize = 2;
    const HEADS: usize = 16;
    const HEAD: usize = 256;
    const CONTEXT: usize = 700;
    const ROWS: usize = 37;
    // f16 caches hold 8 dimensions a key row
    const X: usize = 8;
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    let blocks = CONTEXT.div_ceil(BLOCK);
    let table: Vec<u32> = (0..blocks as u32)
        .map(|b| (b * 5 + 2) % blocks as u32)
        .collect();
    let kc = Tensor::randn(
        0f32,
        1.,
        (blocks, KV_HEADS, HEAD / X, BLOCK, X),
        &Device::Cpu,
    )?
    .to_dtype(DType::F16)?;
    let vc = Tensor::randn(0f32, 1., (blocks, KV_HEADS, HEAD, BLOCK), &Device::Cpu)?
        .to_dtype(DType::F16)?;
    let q = Tensor::randn(0f32, 1., (ROWS, HEADS, HEAD), &Device::Cpu)?;
    let scale = 1.0 / (HEAD as f32).sqrt();
    // a row keeps about a third of its positions, and always its own
    let words = CONTEXT.div_ceil(32);
    let mut bits = vec![0u32; ROWS * words];
    let mut seed = 0x2545_f491_u32;
    for r in 0..ROWS {
        let len = CONTEXT - ROWS + r + 1;
        for p in 0..CONTEXT {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            if seed.is_multiple_of(3) || p == len - 1 {
                bits[r * words + p / 32] |= 1 << (p % 32);
            }
        }
    }
    let got = inference_tensor::vulkan::paged_prefill(&inference_tensor::vulkan::PagedPrefill {
        window: None,
        q: &q.to_device(&vk)?,
        key_cache: &kc.to_device(&vk)?,
        value_cache: &vc.to_device(&vk)?,
        block_table: &Tensor::new(table.as_slice(), &vk)?,
        context: CONTEXT,
        scale,
        keep: Some(&Tensor::from_vec(bits.clone(), (ROWS, words), &vk)?),
        sinks: None,
        softcap: None,
        bidirectional: false,
    })?
    .flatten_all()?
    .to_vec1::<f32>()?;
    let (kc, vc, q) = (
        kc.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        vc.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        q.flatten_all()?.to_vec1::<f32>()?,
    );
    let key = |p: usize, kvh: usize, d: usize| {
        let b = table[p / BLOCK] as usize;
        kc[((((b * KV_HEADS + kvh) * (HEAD / X) + d / X) * BLOCK) + p % BLOCK) * X + d % X]
    };
    let value = |p: usize, kvh: usize, d: usize| {
        let b = table[p / BLOCK] as usize;
        vc[(((b * KV_HEADS + kvh) * HEAD + d) * BLOCK) + p % BLOCK]
    };
    for r in 0..ROWS {
        let len = CONTEXT - ROWS + r + 1;
        let kept: Vec<usize> = (0..len)
            .filter(|&p| bits[r * words + p / 32] >> (p % 32) & 1 == 1)
            .collect();
        for h in 0..HEADS {
            let kvh = h / (HEADS / KV_HEADS);
            let qv = &q[(r * HEADS + h) * HEAD..(r * HEADS + h + 1) * HEAD];
            let s: Vec<f32> = kept
                .iter()
                .map(|&p| (0..HEAD).map(|d| qv[d] * key(p, kvh, d)).sum::<f32>() * scale)
                .collect();
            let max = s.iter().copied().fold(f32::MIN, f32::max);
            let e: Vec<f32> = s.iter().map(|x| (x - max).exp()).collect();
            let sum: f32 = e.iter().sum();
            for d in 0..HEAD {
                let want = kept
                    .iter()
                    .zip(&e)
                    .map(|(&p, w)| w * value(p, kvh, d))
                    .sum::<f32>()
                    / sum;
                let g = got[(r * HEADS + h) * HEAD + d];
                assert!(
                    (g - want).abs() <= tolerance * want.abs().max(1.0),
                    "row {r} head {h} dim {d}: {g} vs {want}"
                );
            }
        }
    }
    Ok(())
}

// the widest heads each prompt build takes: the f32 kernel's, and the matrix cores' 512
fn paged_prefill_rows_score_alone(tolerance: f32, max_head: usize) -> Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    // Nemotron-H's heads, and 256-wide ones on the wide build (Qwen3.6-35B-A3B's 16 over 2 kv heads among them)
    for (heads, head, tolerance) in [
        (32usize, 128usize, tolerance),
        (12, 256, VULKAN_WIDE_PREFILL_TOLERANCE.max(tolerance)),
        (16, 256, VULKAN_WIDE_PREFILL_TOLERANCE.max(tolerance)),
        (16, 512, VULKAN_WIDE_PREFILL_TOLERANCE.max(tolerance)),
        // Gemma 4 12B's full layers: 16 query heads a kv head
        (32, 512, VULKAN_WIDE_PREFILL_TOLERANCE.max(tolerance)),
    ] {
        if head > max_head {
            continue;
        }
        // 16-position blocks are two a tile; 32-position ones (Gemma 4's) one
        for (window, block) in [None, Some(PREFILL_TEST_WINDOW)]
            .into_iter()
            .flat_map(|w| [(w, 16), (w, 32)])
        {
            paged_prefill_rows_score_alone_case(&vk, heads, head, window, block, tolerance)?;
        }
    }
    Ok(())
}

// a windowed row's reference is Vulkan's decode of it alone (vulkan_paged_decode_keeps_to_its_window checks that
// against the cache), the CPU kernel taking no window
fn paged_prefill_rows_score_alone_case(
    vk: &Device,
    heads: usize,
    head: usize,
    window: Option<usize>,
    block: usize,
    tolerance: f32,
) -> Result<()> {
    const KV_HEADS: usize = 2;
    const CONTEXT: usize = 2500;
    const ROWS: usize = 70;
    let max_blocks = CONTEXT.div_ceil(block);
    let blocks = max_blocks + 3;
    // f32 caches hold 4 dimensions a key row, f16 ones 8 (16 bytes either way)
    for (dtype, x) in [(DType::F32, 4usize), (DType::F16, 8)] {
        let kc = Tensor::randn(
            0f32,
            1.,
            (blocks, KV_HEADS, head / x, block, x),
            &Device::Cpu,
        )?
        .to_dtype(dtype)?;
        let vc = Tensor::randn(0f32, 1., (blocks, KV_HEADS, head, block), &Device::Cpu)?
            .to_dtype(dtype)?;
        let table: Vec<u32> = (0..max_blocks as u32)
            .map(|b| (b * 7 + 3) % blocks as u32)
            .rev()
            .collect();
        let mut seen = table.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), max_blocks, "a block a position range");
        let q = Tensor::randn(0f32, 1., (ROWS, heads, head), &Device::Cpu)?;
        let scale = 1.0 / (head as f32).sqrt();
        let tables = Tensor::from_vec(table.repeat(ROWS), (ROWS, max_blocks), &Device::Cpu)?;
        let lens: Vec<u32> = (0..ROWS).map(|r| (CONTEXT - ROWS + r + 1) as u32).collect();
        let on = |t: &Tensor| t.to_device(vk);
        let lens = Tensor::new(lens.as_slice(), &Device::Cpu)?;
        let want = match window {
            None => paged_attention(
                &q, None, None, &kc, &vc, &tables, &lens, None, CONTEXT, scale, NO_SOFTCAP, None,
                None,
            )?,
            Some(_) => paged_attention(
                &on(&q)?,
                None,
                None,
                &on(&kc)?,
                &on(&vc)?,
                &on(&tables)?,
                &on(&lens)?,
                None,
                CONTEXT,
                scale,
                NO_SOFTCAP,
                None,
                window,
            )?
            .to_device(&Device::Cpu)?,
        };
        let got =
            inference_tensor::vulkan::paged_prefill(&inference_tensor::vulkan::PagedPrefill {
                window,
                q: &on(&q)?,
                key_cache: &on(&kc)?,
                value_cache: &on(&vc)?,
                block_table: &Tensor::new(table.as_slice(), vk)?,
                context: CONTEXT,
                scale,
                keep: None,
                sinks: None,
                softcap: None,
                bidirectional: false,
            })?;
        for (g, w) in got
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .zip(want.flatten_all()?.to_vec1::<f32>()?)
        {
            assert!(
                (g - w).abs() <= tolerance * w.abs().max(1.0),
                "{dtype:?} head {head} window {window:?}: {g} vs {w}"
            );
        }
    }
    Ok(())
}

// kv_quant's round trip on the host: each 32-group rotated, quantized at `bits` against an f16 scale, and rotated back
fn fake_quantize(rows: &[f32], bits: u32) -> Vec<f32> {
    fn hadamard(v: &mut [f32]) {
        let mut s = 1;
        while s < v.len() {
            for i in 0..v.len() {
                if i & s == 0 {
                    let (a, b) = (v[i], v[i | s]);
                    v[i] = a + b;
                    v[i | s] = a - b;
                }
            }
            s <<= 1;
        }
        let norm = 1.0 / (v.len() as f32).sqrt();
        v.iter_mut().for_each(|x| *x *= norm);
    }
    let mid = (1u32 << (bits - 1)) as f32;
    let qmax = ((1u32 << bits) - 1) as f32;
    let mut out = rows.to_vec();
    for group in out.chunks_mut(32) {
        hadamard(group);
        let scale = group.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-10);
        let stored = half::f16::from_f32(scale).to_f32();
        for x in group.iter_mut() {
            let q = (*x / scale).mul_add(mid, mid).floor().clamp(0.0, qmax);
            *x = (q + 0.5 - mid) / mid * stored;
        }
        hadamard(group);
    }
    out
}

fn vulkan_nvfp4_cache_rows_match_the_reference() -> Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    nvfp4_cache_rows_match_the_reference(&vk)
}

// A device's NVFP4 cache write against kv_quant's CPU reference, byte for byte: scattered slots, a skipped one, K and V,
// and groups that are zero, tiny (subnormal scales), wide and NaN
fn nvfp4_cache_rows_match_the_reference(device: &Device) -> Result<()> {
    const BLOCK: usize = 16;
    const KV_HEADS: usize = 2;
    const HEAD: usize = 256;
    const TOKENS: usize = 9;
    let blocks = 4;
    let slots: Vec<i64> = vec![5, 17, 33, -1, 0, 63, 40, 18, 2];
    let mut values: Vec<f32> = Tensor::randn(0f32, 3., (2, TOKENS, KV_HEADS, HEAD), &Device::Cpu)?
        .flatten_all()?
        .to_vec1()?;
    // token 1's first head: a zero group, a tiny one, a wide one, a NaN
    let at = HEAD * KV_HEADS;
    values[at..at + 16].fill(0.0);
    values[at + 16..at + 32].iter_mut().for_each(|v| *v *= 1e-4);
    values[at + 32..at + 48]
        .iter_mut()
        .for_each(|v| *v *= 900.0);
    values[at + 48] = f32::NAN;
    let half = TOKENS * KV_HEADS * HEAD;
    let k = Tensor::from_vec(values[..half].to_vec(), (TOKENS, KV_HEADS, HEAD), device)?;
    let v = Tensor::from_vec(values[half..].to_vec(), (TOKENS, KV_HEADS, HEAD), device)?;
    let units = crate::kv_quant::nvfp4_row_bytes(HEAD) / 2;
    let cache = || {
        Tensor::zeros(
            (blocks, KV_HEADS, BLOCK, units),
            crate::kv_quant::NVFP4_CACHE_DTYPE,
            device,
        )
    };
    let (kc, vc) = (cache()?, cache()?);
    let slot_t = Tensor::new(slots.as_slice(), device)?;
    crate::reshape_and_cache(&k, &v, None, None, &kc, &vc, &slot_t)?;
    for (rows, cache) in [(&values[..half], &kc), (&values[half..], &vc)] {
        let got: Vec<u8> = cache
            .flatten_all()?
            .to_vec1::<i16>()?
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .collect();
        let row_bytes = units * 2;
        for (t, &slot) in slots.iter().enumerate() {
            for h in 0..KV_HEADS {
                let cell = if slot < 0 {
                    continue;
                } else {
                    (slot as usize / BLOCK * KV_HEADS + h) * BLOCK + slot as usize % BLOCK
                };
                let want =
                    crate::kv_quant::nvfp4_quantize(&rows[(t * KV_HEADS + h) * HEAD..][..HEAD]);
                assert_eq!(
                    &got[cell * row_bytes..][..row_bytes],
                    want.as_slice(),
                    "token {t} head {h}"
                );
            }
        }
    }
    Ok(())
}

// a bf16 query's attention bitwise its f32 values' rounded to bf16
fn assert_bf16_as_f32(wide: &Tensor, narrow: &Tensor, what: &str) -> Result<()> {
    assert_eq!(narrow.dtype(), DType::BF16, "{what}");
    let bits = |t: &Tensor| -> Result<Vec<u16>> {
        Ok(t.flatten_all()?
            .to_vec1::<half::bf16>()?
            .iter()
            .map(|v| v.to_bits())
            .collect())
    };
    assert_eq!(
        bits(&wide.to_dtype(DType::BF16)?)?,
        bits(narrow)?,
        "{what}: bf16 query"
    );
    Ok(())
}

// 128-wide heads take the KHR matrix-core prompt kernel, 256-wide ones the cm2 one where the device has it
fn vulkan_quantized_cache_scores_as_its_dequantized_rows() -> Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    for head in [128, 256] {
        quantized_cache_case(&vk, head)?;
    }
    for head in [64, 128, 256] {
        quantized_cache_scores_case(&vk, (HEADS, KV_HEADS, head), 300)?;
    }
    Ok(())
}

// QSA's kept cells on the matrix cores, f16 and q8 caches: each of a prompt chunk's last rows attends to its own kept
// cells (aligned groups of four positions, then its tail), gathered (read in place through its block-table row) and
// masked (the cells as each row's kept bits over the whole context)
fn vulkan_qsa_rows_attend_their_kept_cells() -> Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const BLOCK: usize = 16;
    const KV_HEADS: usize = 2;
    const HEADS: usize = 16;
    const HEAD: usize = 256;
    const CONTEXT: usize = 1500;
    const ROWS: usize = 24;
    const RATIO: usize = 4;
    const KEPT_GROUPS: usize = 40;
    let group = HEADS / KV_HEADS;
    let width = KEPT_GROUPS * RATIO + RATIO - 1;
    let max_blocks = CONTEXT.div_ceil(BLOCK);
    let blocks = max_blocks + 3;
    let table: Vec<u32> = (0..max_blocks as u32)
        .map(|b| (b * 7 + 3) % blocks as u32)
        .collect();
    let slots: Vec<i64> = (0..CONTEXT)
        .map(|t| (table[t / BLOCK] as usize * BLOCK + t % BLOCK) as i64)
        .collect();
    let k = Tensor::randn(0f32, 1., (CONTEXT, KV_HEADS, HEAD), &Device::Cpu)?;
    let v = Tensor::randn(0f32, 1., (CONTEXT, KV_HEADS, HEAD), &Device::Cpu)?;
    let q = Tensor::randn(0f32, 1., (ROWS, HEADS, HEAD), &Device::Cpu)?;
    let scale = 1.0 / (HEAD as f32).sqrt();
    // row r at position len - 1: every 5th complete group from an offset, then the tail
    let mut cells = vec![0u32; ROWS * width];
    let mut kept = vec![0u32; ROWS];
    for r in 0..ROWS {
        let len = CONTEXT - ROWS + r + 1;
        let complete = len / RATIO;
        let mut row: Vec<u32> = (0..KEPT_GROUPS)
            .map(|i| (r + i * 5) % complete)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .flat_map(|g| (0..RATIO).map(move |m| (g * RATIO + m) as u32))
            .collect();
        row.extend((complete * RATIO..len).map(|p| p as u32));
        kept[r] = row.len() as u32;
        // past the kept cells, the first one again (as QSA's selection pads)
        row.resize(width, row[0]);
        cells[r * width..(r + 1) * width].copy_from_slice(&row);
    }
    let tables = Tensor::from_vec(table.repeat(ROWS), (ROWS, max_blocks), &Device::Cpu)?;
    let cells_t = Tensor::from_vec(cells.clone(), (ROWS, width), &Device::Cpu)?;
    let kept_t = Tensor::new(kept.as_slice(), &Device::Cpu)?;
    let on = |t: &Tensor| t.to_device(&vk);
    let cpu_slots = Tensor::new(slots.as_slice(), &Device::Cpu)?;
    for bits in [None, Some(8u32)] {
        let (kv, vv) = match bits {
            Some(b) => {
                let fake = |t: &Tensor| -> Result<Tensor> {
                    let values = fake_quantize(&t.flatten_all()?.to_vec1::<f32>()?, b);
                    Tensor::from_vec(values, t.shape(), &Device::Cpu)
                };
                (fake(&k)?, fake(&v)?)
            }
            // the cache rounds to f16
            None => (
                k.to_dtype(DType::F16)?.to_dtype(DType::F32)?,
                v.to_dtype(DType::F16)?.to_dtype(DType::F32)?,
            ),
        };
        let (kv, vv) = (kv.to_vec3::<f32>()?, vv.to_vec3::<f32>()?);
        let qs = q.to_vec3::<f32>()?;
        let mut want = vec![0f32; ROWS * HEADS * HEAD];
        for r in 0..ROWS {
            let row = &cells[r * width..r * width + kept[r] as usize];
            for h in 0..HEADS {
                let kvh = h / group;
                let scores: Vec<f32> = row
                    .iter()
                    .map(|&p| {
                        let key = &kv[p as usize][kvh];
                        qs[r][h].iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = e.iter().sum();
                for (&p, w) in row.iter().zip(&e) {
                    let value = &vv[p as usize][kvh];
                    for d in 0..HEAD {
                        want[(r * HEADS + h) * HEAD + d] += w / sum * value[d];
                    }
                }
            }
        }
        let want = Tensor::from_vec(want, (ROWS, HEADS, HEAD), &Device::Cpu)?;
        let (kc, vc) = match bits {
            Some(b) => {
                let rows = Tensor::zeros(
                    (blocks, KV_HEADS, BLOCK, crate::kv_quant::row_bytes(HEAD, b)),
                    DType::U8,
                    &vk,
                )?;
                (rows.clone(), rows.zeros_like()?)
            }
            None => (
                Tensor::zeros((blocks, KV_HEADS, HEAD / 8, BLOCK, 8), DType::F16, &vk)?,
                Tensor::zeros((blocks, KV_HEADS, HEAD, BLOCK), DType::F16, &vk)?,
            ),
        };
        reshape_and_cache(&on(&k)?, &on(&v)?, None, None, &kc, &vc, &on(&cpu_slots)?)?;
        let got =
            inference_tensor::vulkan::qsa_rows_attention(&inference_tensor::vulkan::QsaRows {
                q: &on(&q)?,
                key_cache: &kc,
                value_cache: &vc,
                block_tables: &on(&tables)?,
                cells: &on(&cells_t)?,
                kept: &on(&kept_t)?,
                scale,
            })?;
        let Some(got) = got else {
            eprintln!("skipping: no cm2 kernels on this device");
            return Ok(());
        };
        let keep = inference_tensor::vulkan::qsa_keep_bits(&on(&cells_t)?, CONTEXT)?;
        let masked_of = |q: &Tensor| {
            inference_tensor::vulkan::paged_prefill(&inference_tensor::vulkan::PagedPrefill {
                window: None,
                q: &on(q)?,
                key_cache: &kc,
                value_cache: &vc,
                block_table: &Tensor::new(table.as_slice(), &vk)?,
                context: CONTEXT,
                scale,
                keep: Some(&keep),
                sinks: None,
                softcap: None,
                bidirectional: false,
            })
        };
        let masked = masked_of(&q)?;
        // a bf16 query attends as its f32 values do, the output rounded to bf16
        let q16 = q.to_dtype(DType::BF16)?;
        let gathered_of = |q: &Tensor| -> Result<Tensor> {
            Ok(
                inference_tensor::vulkan::qsa_rows_attention(&inference_tensor::vulkan::QsaRows {
                    q: &on(q)?,
                    key_cache: &kc,
                    value_cache: &vc,
                    block_tables: &on(&tables)?,
                    cells: &on(&cells_t)?,
                    kept: &on(&kept_t)?,
                    scale,
                })?
                .expect("ran in f32"),
            )
        };
        let wide = q16.to_dtype(DType::F32)?;
        assert_bf16_as_f32(&gathered_of(&wide)?, &gathered_of(&q16)?, "gathered")?;
        assert_bf16_as_f32(&masked_of(&wide)?, &masked_of(&q16)?, "masked")?;
        for (name, got) in [("gathered", got), ("masked", masked)] {
            let diff = max_diff(&got.to_device(&Device::Cpu)?, &want)?;
            assert!(
                diff <= QUANT_PREFILL_TOLERANCE,
                "{bits:?} {name}: max diff {diff}"
            );
        }
    }
    Ok(())
}

fn quantized_cache_case(vk: &Device, head: usize) -> Result<()> {
    const BLOCK: usize = 16;
    const KV_HEADS: usize = 2;
    const HEADS: usize = 16;
    const CONTEXT: usize = 1500;
    // past the 64 rows from which Vulkan reads a quantized prompt's context through an f16 copy
    const ROWS: usize = 72;
    let max_blocks = CONTEXT.div_ceil(BLOCK);
    let blocks = max_blocks + 3;
    let table: Vec<u32> = (0..max_blocks as u32)
        .map(|b| (b * 7 + 3) % blocks as u32)
        .collect();
    let slots: Vec<i64> = (0..CONTEXT)
        .map(|t| (table[t / BLOCK] as usize * BLOCK + t % BLOCK) as i64)
        .collect();
    // seeded: unseeded draws put the q3/q5 decode past its tolerance about once a full suite
    let k = rand(&[CONTEXT, KV_HEADS, head], 11)?;
    let v = rand(&[CONTEXT, KV_HEADS, head], 12)?;
    let q = rand(&[ROWS, HEADS, head], 13)?;
    let scale = 1.0 / (head as f32).sqrt();
    let tables = Tensor::from_vec(table.repeat(ROWS), (ROWS, max_blocks), &Device::Cpu)?;
    let lens: Vec<u32> = (0..ROWS).map(|r| (CONTEXT - ROWS + r + 1) as u32).collect();
    let lens = Tensor::new(lens.as_slice(), &Device::Cpu)?;
    let nvfp4 = crate::kv_quant::NVFP4_BITS;
    // odd widths cross word boundaries, and K and V may differ; then NVFP4 rows
    for (k_bits, v_bits) in [(8u32, 8u32), (4, 4), (3, 5), (nvfp4, nvfp4)] {
        let fake = |t: &Tensor, bits| -> Result<Tensor> {
            let values = t.flatten_all()?.to_vec1::<f32>()?;
            let faked = if bits == nvfp4 {
                values
                    .chunks(head)
                    .flat_map(|row| {
                        crate::kv_quant::nvfp4_dequantize(
                            &crate::kv_quant::nvfp4_quantize(row),
                            head,
                        )
                    })
                    .collect()
            } else {
                fake_quantize(&values, bits)
            };
            Tensor::from_vec(faked, t.shape(), &Device::Cpu)
        };
        let (kc, vc) = (
            Tensor::zeros(
                (blocks, KV_HEADS, head / 4, BLOCK, 4),
                DType::F32,
                &Device::Cpu,
            )?,
            Tensor::zeros((blocks, KV_HEADS, head, BLOCK), DType::F32, &Device::Cpu)?,
        );
        let cpu_slots = Tensor::new(slots.as_slice(), &Device::Cpu)?;
        reshape_and_cache(
            &fake(&k, k_bits)?,
            &fake(&v, v_bits)?,
            None,
            None,
            &kc,
            &vc,
            &cpu_slots,
        )?;
        let want = paged_attention(
            &q, None, None, &kc, &vc, &tables, &lens, None, CONTEXT, scale, NO_SOFTCAP, None, None,
        )?;

        let rows = |bits| {
            if bits == nvfp4 {
                let units = crate::kv_quant::nvfp4_row_bytes(head) / 2;
                let dtype = crate::kv_quant::NVFP4_CACHE_DTYPE;
                return Tensor::zeros((blocks, KV_HEADS, BLOCK, units), dtype, vk);
            }
            Tensor::zeros(
                (
                    blocks,
                    KV_HEADS,
                    BLOCK,
                    crate::kv_quant::row_bytes(head, bits),
                ),
                DType::U8,
                vk,
            )
        };
        let (qk, qv) = (rows(k_bits)?, rows(v_bits)?);
        let on = |t: &Tensor| t.to_device(vk);
        reshape_and_cache(&on(&k)?, &on(&v)?, None, None, &qk, &qv, &on(&cpu_slots)?)?;
        // bf16 rows quantize as their f32 values do
        let (k16, v16) = (k.to_dtype(DType::BF16)?, v.to_dtype(DType::BF16)?);
        // u8 or i16 units, exact as f32
        let written = |k: &Tensor, v: &Tensor| -> Result<(Vec<f32>, Vec<f32>)> {
            let (wk, wv) = (rows(k_bits)?, rows(v_bits)?);
            reshape_and_cache(&on(k)?, &on(v)?, None, None, &wk, &wv, &on(&cpu_slots)?)?;
            let bytes = |t: &Tensor| -> Result<Vec<f32>> {
                t.to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()
            };
            Ok((bytes(&wk)?, bytes(&wv)?))
        };
        assert!(
            written(&k16.to_dtype(DType::F32)?, &v16.to_dtype(DType::F32)?)?
                == written(&k16, &v16)?,
            "q{k_bits}/q{v_bits} bf16 rows"
        );
        let prefill =
            inference_tensor::vulkan::paged_prefill(&inference_tensor::vulkan::PagedPrefill {
                window: None,
                q: &on(&q)?,
                key_cache: &qk,
                value_cache: &qv,
                block_table: &Tensor::new(table.as_slice(), vk)?,
                context: CONTEXT,
                scale,
                keep: None,
                sinks: None,
                softcap: None,
                bidirectional: false,
            })?;
        let decode = paged_attention(
            &on(&q)?,
            None,
            None,
            &qk,
            &qv,
            &on(&tables)?,
            &on(&lens)?,
            None,
            CONTEXT,
            scale,
            NO_SOFTCAP,
            None,
            None,
        )?;
        // one sequence alone leaves the device underfilled, which takes Vulkan's shorter decode chunks
        let last = ROWS - 1;
        let lone = paged_attention(
            &on(&q.narrow(0, last, 1)?)?,
            None,
            None,
            &qk,
            &qv,
            &on(&tables.narrow(0, last, 1)?)?,
            &on(&lens.narrow(0, last, 1)?)?,
            None,
            CONTEXT,
            scale,
            NO_SOFTCAP,
            None,
            None,
        )?;
        // a bf16 query decodes as its f32 values do, the output rounded to bf16 (the rotations read and write bf16)
        let q16 = q.to_dtype(DType::BF16)?;
        let wide_q = q16.to_dtype(DType::F32)?;
        let [wide, narrow] = [wide_q.clone(), q16.clone()].map(|q| {
            paged_attention(
                &on(&q)?,
                None,
                None,
                &qk,
                &qv,
                &on(&tables)?,
                &on(&lens)?,
                None,
                CONTEXT,
                scale,
                NO_SOFTCAP,
                None,
                None,
            )
        });
        assert_bf16_as_f32(&wide?, &narrow?, &format!("q{k_bits}/q{v_bits} decode"))?;
        let prefill_of = |q: &Tensor| {
            inference_tensor::vulkan::paged_prefill(&inference_tensor::vulkan::PagedPrefill {
                window: None,
                q: &on(q)?,
                key_cache: &qk,
                value_cache: &qv,
                block_table: &Tensor::new(table.as_slice(), vk)?,
                context: CONTEXT,
                scale,
                keep: None,
                sinks: None,
                softcap: None,
                bidirectional: false,
            })
        };
        assert_bf16_as_f32(&prefill_of(&wide_q)?, &prefill_of(&q16)?, "prefill")?;
        let lone_diff = max_diff(&lone.to_device(&Device::Cpu)?, &want.narrow(0, last, 1)?)?;
        assert!(
            lone_diff <= QUANT_DECODE_TOLERANCE,
            "q{k_bits}/q{v_bits} lone decode: max diff {lone_diff}"
        );
        for (name, got, tolerance) in [
            ("prefill", prefill, QUANT_PREFILL_TOLERANCE),
            ("decode", decode, QUANT_DECODE_TOLERANCE),
        ] {
            let diff = max_diff(&got.to_device(&Device::Cpu)?, &want)?;
            assert!(
                diff <= tolerance,
                "q{k_bits}/q{v_bits} {name}: max diff {diff}"
            );
        }
    }
    Ok(())
}

// a quantized cache of `bits` (NVFP4 at kv_quant::NVFP4_BITS) for `head`-wide rows on `device`
fn quant_cache(
    device: &Device,
    blocks: usize,
    heads: usize,
    block: usize,
    head: usize,
    bits: u32,
) -> Result<Tensor> {
    if bits == crate::kv_quant::NVFP4_BITS {
        let units = crate::kv_quant::nvfp4_row_bytes(head) / 2;
        return Tensor::zeros(
            (blocks, heads, block, units),
            crate::kv_quant::NVFP4_CACHE_DTYPE,
            device,
        );
    }
    let row = crate::kv_quant::row_bytes(head, bits);
    Tensor::zeros((blocks, heads, block, row), DType::U8, device)
}

// rows as a cache of `bits` reads them back, through the independent host reference
fn dequantized(t: &Tensor, bits: u32, head: usize) -> Result<Tensor> {
    let values = t.flatten_all()?.to_vec1::<f32>()?;
    let faked = if bits == crate::kv_quant::NVFP4_BITS {
        values
            .chunks(head)
            .flat_map(|row| {
                crate::kv_quant::nvfp4_dequantize(&crate::kv_quant::nvfp4_quantize(row), head)
            })
            .collect()
    } else {
        fake_quantize(&values, bits)
    };
    Tensor::from_vec(faked, t.shape(), &Device::Cpu)
}

#[test]
fn quantized_cache_scores_as_its_dequantized_rows() -> Result<()> {
    for head in [64, 128] {
        quantized_cache_scores_case(&Device::Cpu, (HEADS, KV_HEADS, head), 300)?;
    }
    Ok(())
}

// A device's quantized caches against dense attention on the CPU over their dequantized rows: decode (softcap, sinks
// and, except on Vulkan, ALiBi), the gather a prompt reads, and a block copy; scattered slots, a skipped one, K and V
// at other widths
fn quantized_cache_scores_case(
    device: &Device,
    (heads, kv_heads, head): (usize, usize, usize),
    context: usize,
) -> Result<()> {
    const BLOCK: usize = 16;
    const ROWS: usize = 3;
    // the host reference sums the rotations in another order
    const GATHER_TOLERANCE: f32 = 1e-5;
    let cpu = &Device::Cpu;
    let nvfp4 = crate::kv_quant::NVFP4_BITS;
    let max_blocks = context.div_ceil(BLOCK);
    let blocks = max_blocks + 3;
    let table: Vec<u32> = (0..max_blocks as u32)
        .map(|b| (b * 7 + 3) % blocks as u32)
        .collect();
    let mut slots: Vec<i64> = (0..context)
        .map(|t| (table[t / BLOCK] as usize * BLOCK + t % BLOCK) as i64)
        .collect();
    slots.push(-1);
    let k = rand(&[context + 1, kv_heads, head], 21)?;
    let v = rand(&[context + 1, kv_heads, head], 22)?;
    let q = rand(&[ROWS, heads, head], 23)?;
    let scale = 1.0 / (head as f32).sqrt();
    let tables = Tensor::from_vec(table.repeat(ROWS), (ROWS, max_blocks), cpu)?;
    let lens: Vec<u32> = (0..ROWS).map(|r| (context - 2 * r) as u32).collect();
    let lens = Tensor::new(lens.as_slice(), cpu)?;
    let slot_t = Tensor::new(slots.as_slice(), cpu)?;
    let per_head = |values: [f32; 4]| {
        let values: Vec<f32> = values.into_iter().cycle().take(heads).collect();
        Tensor::new(values.as_slice(), cpu)
    };
    let slopes = per_head([0.01, -0.02, 0.0, 0.03])?;
    let sinks = per_head([0.5, -1.0, 2.0, 0.0])?;
    let on = |t: &Tensor| t.to_device(device);
    let back = |t: Tensor| t.to_device(cpu);
    for (k_bits, v_bits) in [(8u32, 8u32), (4, 4), (3, 5), (2, 7), (nvfp4, nvfp4)] {
        let what = format!("head {head} q{k_bits}/q{v_bits}");
        let (kd, vd) = (
            dequantized(&k, k_bits, head)?,
            dequantized(&v, v_bits, head)?,
        );
        let x = 16 / DType::F32.size_in_bytes();
        let (kc, vc) = (
            Tensor::zeros((blocks, kv_heads, head / x, BLOCK, x), DType::F32, cpu)?,
            Tensor::zeros((blocks, kv_heads, head, BLOCK), DType::F32, cpu)?,
        );
        reshape_and_cache(&kd, &vd, None, None, &kc, &vc, &slot_t)?;
        let (qk, qv) = (
            quant_cache(device, blocks, kv_heads, BLOCK, head, k_bits)?,
            quant_cache(device, blocks, kv_heads, BLOCK, head, v_bits)?,
        );
        crate::reshape_and_cache(&on(&k)?, &on(&v)?, None, None, &qk, &qv, &on(&slot_t)?)?;
        for (softcap, alibi, sinks) in [
            (NO_SOFTCAP, None, None),
            (30.0, (!device.is_vulkan()).then_some(&slopes), Some(&sinks)),
        ] {
            let want = paged_attention(
                &q, None, None, &kc, &vc, &tables, &lens, alibi, context, scale, softcap, sinks,
                None,
            )?;
            let (alibi, sinks) = (alibi.map(on).transpose()?, sinks.map(on).transpose()?);
            let attend = |q: &Tensor| {
                back(crate::paged_attention(
                    &on(q)?,
                    None,
                    None,
                    &qk,
                    &qv,
                    &on(&tables)?,
                    &on(&lens)?,
                    alibi.as_ref(),
                    context,
                    scale,
                    softcap,
                    sinks.as_ref(),
                    None,
                )?)
            };
            let diff = max_diff(&attend(&q)?, &want)?;
            assert!(
                diff <= QUANT_DECODE_TOLERANCE,
                "{what} decode: max diff {diff}"
            );
            let q16 = q.to_dtype(DType::BF16)?;
            assert_bf16_as_f32(&attend(&q16.to_dtype(DType::F32)?)?, &attend(&q16)?, &what)?;
        }
        let table_t = Tensor::from_vec(table.clone(), (1, max_blocks), cpu)?;
        let cu = Tensor::new(&[0u32, context as u32], cpu)?;
        let (gk, gv) = crate::gather_kv_cache_quant(
            &qk,
            &qv,
            &on(&table_t)?,
            &on(&cu)?,
            context,
            head,
            DType::F32,
        )?;
        // a device's write may round a value halfway between two codes to the other one: its gather is held to the
        // CPU's of the same bytes, and the CPU's to the reference
        let (want_k, want_v) = if device.is_cpu() {
            (kd.narrow(0, 0, context)?, vd.narrow(0, 0, context)?)
        } else {
            super::gather_kv_cache_quant(
                &back(qk.clone())?,
                &back(qv.clone())?,
                &table_t,
                &cu,
                context,
                head,
                DType::F32,
            )?
        };
        for dtype in [DType::BF16, DType::F16] {
            let (k16, v16) = crate::gather_kv_cache_quant(
                &qk,
                &qv,
                &on(&table_t)?,
                &on(&cu)?,
                context,
                head,
                dtype,
            )?;
            for (got, full) in [(k16, &gk), (v16, &gv)] {
                assert_eq!(got.dtype(), dtype);
                let once = back(full.clone())?.to_dtype(dtype)?;
                let diff = max_diff(
                    &back(got)?.to_dtype(DType::F32)?,
                    &once.to_dtype(DType::F32)?,
                )?;
                assert_eq!(diff, 0.0, "{what} gathered as {dtype:?}");
            }
        }
        for (got, want, side) in [(gk, &want_k, "K"), (gv, &want_v, "V")] {
            let diff = max_diff(&back(got)?, want)?;
            assert!(
                diff <= GATHER_TOLERANCE,
                "{what} gathered {side}: max diff {diff}"
            );
        }
        // the first table block copied over a block no sequence holds
        let (src, dst) = (
            table[0] as usize,
            (0..blocks).find(|b| !table.contains(&(*b as u32))).unwrap(),
        );
        let (mut ck, mut cv) = (qk.copy()?, qv.copy()?);
        crate::copy_blocks(
            vec![&mut ck],
            vec![&mut cv],
            &HashMap::from([(src, vec![dst])]),
        )?;
        for c in [&ck, &cv] {
            let as_f32 = back(c.clone())?.to_dtype(DType::F32)?;
            assert_eq!(
                max_diff(&as_f32.i(src)?, &as_f32.i(dst)?)?,
                0.0,
                "{what} block copy"
            );
        }
    }
    Ok(())
}

fn vulkan_quantized_cache_rows_match_the_cpu() -> Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    let k = (rand(&[QUANT_ROWS, KV_HEADS, QUANT_ROWS_HEAD], 31)? * 3.0)?;
    let v = rand(&[QUANT_ROWS, KV_HEADS, QUANT_ROWS_HEAD], 32)?;
    quantized_cache_rows_match_the_cpu(&vk, &k, &v)
}

// sequences of other lengths, one with no rows, their blocks out of order
fn vulkan_gathers_quantized_rows_of_ragged_sequences() -> Result<()> {
    const BLOCK: usize = 16;
    const BLOCKS: usize = 4;
    const HEAD: usize = 64;
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    let cpu = &Device::Cpu;
    let on = |t: &Tensor| t.to_device(&vk);
    let k = rand(&[BLOCKS * BLOCK, KV_HEADS, HEAD], 41)?;
    let v = rand(&[BLOCKS * BLOCK, KV_HEADS, HEAD], 42)?;
    let slots = Tensor::arange(0i64, (BLOCKS * BLOCK) as i64, cpu)?;
    let tables = Tensor::new(&[[2u32, 0], [1, 1], [3, 1], [0, 3]], cpu)?;
    let starts = Tensor::new(&[0u32, 21, 21, 53, 60], cpu)?;
    let nvfp4 = crate::kv_quant::NVFP4_BITS;
    for (k_bits, v_bits) in [(8, 8), (3, 5), (nvfp4, nvfp4)] {
        let cache = |bits| quant_cache(cpu, BLOCKS, KV_HEADS, BLOCK, HEAD, bits);
        let (kc, vc) = (cache(k_bits)?, cache(v_bits)?);
        reshape_and_cache(&k, &v, None, None, &kc, &vc, &slots)?;
        let gather = |k: &Tensor, v: &Tensor, tables: &Tensor, starts: &Tensor| {
            crate::gather_kv_cache_quant(k, v, tables, starts, 60, HEAD, DType::F32)
        };
        let want = gather(&kc, &vc, &tables, &starts)?;
        let got = gather(&on(&kc)?, &on(&vc)?, &on(&tables)?, &on(&starts)?)?;
        for (got, want) in [(got.0, want.0), (got.1, want.1)] {
            let diff = max_diff(&got.to_device(cpu)?, &want)?;
            assert!(diff <= 1e-6, "q{k_bits}/q{v_bits}: max diff {diff}");
        }
    }
    Ok(())
}

const QUANT_ROWS: usize = 9;
const QUANT_ROWS_HEAD: usize = 128;

// A device's quantized rows are the CPU's, byte for byte: every width, K and V apart, scattered slots and a skipped one
fn quantized_cache_rows_match_the_cpu(device: &Device, k: &Tensor, v: &Tensor) -> Result<()> {
    const BLOCK: usize = 16;
    let blocks = 4;
    let slots: Vec<i64> = vec![5, 17, 33, -1, 0, 63, 40, 18, 2];
    let slot_t = Tensor::new(slots.as_slice(), &Device::Cpu)?;
    let bytes = |t: &Tensor| -> Result<Vec<f32>> {
        t.to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
    };
    for (k_bits, v_bits) in [
        (2u32, 3u32),
        (4, 5),
        (6, 7),
        (8, 8),
        (crate::kv_quant::NVFP4_BITS, crate::kv_quant::NVFP4_BITS),
    ] {
        let caches = |device: &Device| -> Result<(Tensor, Tensor)> {
            Ok((
                quant_cache(device, blocks, KV_HEADS, BLOCK, QUANT_ROWS_HEAD, k_bits)?,
                quant_cache(device, blocks, KV_HEADS, BLOCK, QUANT_ROWS_HEAD, v_bits)?,
            ))
        };
        let (ck, cv) = caches(&Device::Cpu)?;
        reshape_and_cache(k, v, None, None, &ck, &cv, &slot_t)?;
        let (gk, gv) = caches(device)?;
        let on = |t: &Tensor| t.to_device(device);
        crate::reshape_and_cache(&on(k)?, &on(v)?, None, None, &gk, &gv, &on(&slot_t)?)?;
        assert!(bytes(&ck)? == bytes(&gk)?, "q{k_bits} K rows");
        assert!(bytes(&cv)? == bytes(&gv)?, "q{v_bits} V rows");
    }
    Ok(())
}

#[cfg(feature = "metal")]
inference_tensor::gpu_cases!(
    metal_quant_cases,
    [
        metal_quantized_cache_scores_as_its_dequantized_rows,
        metal_quantized_cache_rows_match_the_cpu,
        metal_nvfp4_cache_rows_match_the_reference,
        metal_attends_nan_rows_as_nan,
    ]
);

// a query head a kv head, groups split over workgroups evenly and not, every head width's threadgroup, and contexts
// within a partition of the kernel and over several
#[cfg(feature = "metal")]
fn metal_quantized_cache_scores_as_its_dequantized_rows() -> Result<()> {
    let metal = Device::new_metal(0)?;
    for (shape, context) in [
        ((2, 2, 64), 300),
        ((6, 2, 128), 1500),
        ((10, 2, 192), 520),
        ((8, 1, 256), 1300),
        ((4, 2, 512), 700),
    ] {
        quantized_cache_scores_case(&metal, shape, context)?;
    }
    Ok(())
}

#[cfg(feature = "metal")]
fn metal_quantized_cache_rows_match_the_cpu() -> Result<()> {
    const SEEDS: u64 = 24;
    const GROUP: usize = crate::kv_quant::GROUP;
    let metal = Device::new_metal(0)?;
    let shape = [QUANT_ROWS, KV_HEADS, QUANT_ROWS_HEAD];
    for seed in 0..SEEDS {
        let scale = (seed as f64 - 12.0).exp2();
        let (k, v) = (
            (rand(&shape, 2 * seed)? * scale)?,
            rand(&shape, 2 * seed + 1)?,
        );
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            quantized_cache_rows_match_the_cpu(&metal, &k.to_dtype(dtype)?, &v.to_dtype(dtype)?)?;
        }
    }
    // groups of zeros, of subnormals, past f16's range, with an infinity and with a NaN
    let mut values = rand(&shape, 33)?.flatten_all()?.to_vec1::<f32>()?;
    values[..GROUP].fill(0.0);
    let groups = values[GROUP..4 * GROUP].as_chunks_mut::<GROUP>().0;
    for (group, scale) in groups.iter_mut().zip([1e-39, 1e5, 1.0]) {
        group.iter_mut().for_each(|v| *v *= scale);
    }
    values[3 * GROUP] = f32::INFINITY;
    values[4 * GROUP + 5] = f32::NAN;
    let odd = Tensor::from_vec(values, &shape[..], &Device::Cpu)?;
    quantized_cache_rows_match_the_cpu(&metal, &odd, &odd.neg()?)
}

#[cfg(feature = "metal")]
fn metal_nvfp4_cache_rows_match_the_reference() -> Result<()> {
    nvfp4_cache_rows_match_the_reference(&Device::new_metal(0)?)
}

// an NVFP4 group holding a NaN or an infinity reads back as NaN, which attention and the gather must not hide
#[cfg(feature = "metal")]
fn metal_attends_nan_rows_as_nan() -> Result<()> {
    const HEAD: usize = 64;
    let metal = Device::new_metal(0)?;
    let mut rows = vec![6f32; HEAD];
    rows[3] = f32::INFINITY;
    let rows = Tensor::from_vec(rows, (1, 1, HEAD), &metal)?;
    let cache = || quant_cache(&metal, 1, 1, 8, HEAD, crate::kv_quant::NVFP4_BITS);
    let (k, v) = (cache()?, cache()?);
    let slot = Tensor::new(&[0i64], &metal)?;
    crate::reshape_and_cache(&rows, &rows, None, None, &k, &v, &slot)?;
    let table = Tensor::new(&[[0u32]], &metal)?;
    let q = rows.ones_like()?;
    let len = Tensor::new(&[1u32], &metal)?;
    let out = crate::paged_attention(
        &q, None, None, &k, &v, &table, &len, None, 1, 1.0, NO_SOFTCAP, None, None,
    )?;
    let out = out.flatten_all()?.to_vec1::<f32>()?;
    assert!(out.iter().all(|v| v.is_nan()), "{out:?}");
    let ends = Tensor::new(&[0u32, 1], &metal)?;
    let (gathered, _) = crate::gather_kv_cache_quant(&k, &v, &table, &ends, 1, HEAD, DType::F32)?;
    let gathered = gathered.flatten_all()?.to_vec1::<f32>()?;
    assert!(gathered[..16].iter().all(|v| v.is_nan()), "{gathered:?}");
    assert_eq!(gathered[16..], [6.0; HEAD - 16]);
    Ok(())
}

#[cfg(feature = "metal")]
inference_tensor::gpu_cases!(
    metal_float_cases,
    [
        metal_paged_attention_matches_the_cpu,
        metal_paged_attention_keeps_a_nan,
        metal_paged_attention_rejects_what_it_cannot_run,
    ]
);

// A device's float cache holding `rows` (K and V) at `slots`, and NaN elsewhere.
#[cfg(feature = "metal")]
struct FloatCache {
    k: Tensor,
    v: Tensor,
    // an FP8 cache's K and V scales
    scales: Option<[Tensor; 2]>,
}

#[cfg(feature = "metal")]
impl FloatCache {
    const FP8_SCALES: [f32; 2] = [0.02, 0.01];

    fn new(
        device: &Device,
        (blocks, block): (usize, usize),
        (cache_dtype, row_dtype): (DType, DType),
        rows: [&Tensor; 2],
        slots: &Tensor,
    ) -> Result<Self> {
        let (_, kv_heads, head) = rows[0].dims3()?;
        let x = 16 / cache_dtype.size_in_bytes();
        let empty = |shape: &[usize]| {
            Tensor::full(f32::NAN, shape, &Device::Cpu)?
                .to_dtype(cache_dtype)?
                .to_device(device)
        };
        let scale = |scale: f32| Tensor::new(&[scale], device);
        let [k_scale, v_scale] = Self::FP8_SCALES;
        let cache = Self {
            k: empty(&[blocks, kv_heads, head / x, block, x])?,
            v: empty(&[blocks, kv_heads, head, block])?,
            scales: (cache_dtype == DType::F8E4M3)
                .then(|| Ok::<_, inference_tensor::Error>([scale(k_scale)?, scale(v_scale)?]))
                .transpose()?,
        };
        let on = |rows: &Tensor| rows.to_dtype(row_dtype)?.to_device(device);
        let (k_scale, v_scale) = cache.scales();
        crate::reshape_and_cache(
            &on(rows[0])?,
            &on(rows[1])?,
            k_scale,
            v_scale,
            &cache.k,
            &cache.v,
            &slots.to_device(device)?,
        )?;
        Ok(cache)
    }

    fn scales(&self) -> (Option<&Tensor>, Option<&Tensor>) {
        self.scales.as_ref().map(|[k, v]| (k, v)).unzip()
    }
}

// every cache type and count of query heads a kv head, contexts beside the kernel's partitions (512 tokens), blocks
// and runs (8), and none at all, with the scoring terms alone and together
#[cfg(feature = "metal")]
fn metal_paged_attention_matches_the_cpu() -> Result<()> {
    let cpu = &Device::Cpu;
    let metal = Device::new_metal(0)?;
    // heads, kv heads, head size, block size
    let shapes = [
        (2, 2, 80, 16),
        (4, 2, 128, 32),
        (6, 2, 112, 8),
        (8, 2, 96, 16),
        (12, 2, 64, 32),
        (8, 1, 256, 32),
        (3, 1, 192, 32),
        (2, 2, 512, 8),
        // enough threadgroups for the smaller ones
        (32, 32, 64, 32),
    ];
    let lens: [&[usize]; 2] = [
        &[512, 505, 33, 32, 7, 1, 0],
        &[1025, 1024, 513, 512, 9, 1, 0],
    ];
    for (heads, kv_heads, head, block) in shapes {
        for lens in lens {
            let tokens = lens.iter().sum::<usize>();
            let blocks = lens.iter().map(|len| len.div_ceil(block)).sum::<usize>();
            let mut free = (0..blocks as u32).rev();
            let tables: Vec<Vec<u32>> = lens
                .iter()
                .map(|len| free.by_ref().take(len.div_ceil(block)).collect())
                .collect();
            let slots: Vec<i64> = tables
                .iter()
                .zip(lens)
                .flat_map(|(table, &len)| {
                    (0..len)
                        .map(|t| i64::from(table[t / block]) * block as i64 + (t % block) as i64)
                })
                .collect();
            let slots = Tensor::new(slots.as_slice(), cpu)?;
            let table = table_tensor(&tables)?;
            let context_lens = lens.iter().map(|&len| len as u32).collect::<Vec<_>>();
            let context_lens = Tensor::new(context_lens.as_slice(), cpu)?;
            let k = (rand(&[tokens, kv_heads, head], 41)? * 2.0)?;
            let v = rand(&[tokens, kv_heads, head], 42)?;
            let q = (rand(&[lens.len(), heads, head], 43)? * 2.0)?;
            let per_head = |values: [f32; 5]| {
                let values = values.into_iter().cycle().take(heads).collect::<Vec<_>>();
                Tensor::new(values.as_slice(), cpu)
            };
            let slopes = per_head([0.01, 0.5, 0.0, 0.03, 0.125])?;
            let sinks = per_head([0.5, -1.0, 5.0, 0.0, 2.0])?;
            let scale = 1.0 / (head as f32).sqrt();
            let on = |t: &Tensor| t.to_device(&metal);
            for (cache_dtype, dtype) in [
                (DType::F32, DType::F32),
                (DType::F16, DType::F16),
                (DType::BF16, DType::BF16),
                (DType::F8E4M3, DType::F32),
                (DType::F8E4M3, DType::BF16),
            ] {
                let cache = FloatCache::new(
                    &metal,
                    (blocks, block),
                    (cache_dtype, dtype),
                    [&k, &v],
                    &slots,
                )?;
                // its values as stored, before an FP8 cache's scales
                let stored = |t: &Tensor| t.to_device(cpu)?.to_dtype(DType::F32);
                let (stored_k, stored_v) = (stored(&cache.k)?, stored(&cache.v)?);
                let [k_scale, v_scale] = if cache_dtype == DType::F8E4M3 {
                    FloatCache::FP8_SCALES
                } else {
                    [1.0; 2]
                };
                let q = q.to_dtype(dtype)?;
                let terms = [
                    (NO_SOFTCAP, None, None),
                    (3.0, Some(&slopes), Some(&sinks)),
                    (3.0, None, None),
                    (NO_SOFTCAP, Some(&slopes), None),
                    (NO_SOFTCAP, None, Some(&sinks)),
                ];
                // the terms do not depend on the types, so one tries each alone
                let tried = if dtype == cache_dtype && dtype == DType::BF16 {
                    5
                } else {
                    2
                };
                for (softcap, slopes, sinks) in terms.into_iter().take(tried) {
                    let want = paged_attention(
                        &q.to_dtype(DType::F32)?,
                        None,
                        None,
                        &stored_k,
                        &stored_v,
                        &table,
                        &context_lens,
                        slopes,
                        lens[0],
                        scale * k_scale,
                        softcap,
                        sinks,
                        None,
                    )?;
                    let want = (want * f64::from(v_scale))?;
                    let got = crate::paged_attention(
                        &on(&q)?,
                        cache.scales().0,
                        cache.scales().1,
                        &cache.k,
                        &cache.v,
                        &on(&table)?,
                        &on(&context_lens)?,
                        slopes.map(on).transpose()?.as_ref(),
                        lens[0],
                        scale,
                        softcap,
                        sinks.map(on).transpose()?.as_ref(),
                        None,
                    )?;
                    assert_eq!(got.dtype(), dtype);
                    let (_, tolerance) = ROWS_TOLERANCES
                        .into_iter()
                        .find(|(of, _)| *of == dtype)
                        .unwrap();
                    let diff = max_diff(&got.to_device(cpu)?, &want)?;
                    // a NaN fails too
                    assert!(
                        diff <= tolerance,
                        "{heads}/{kv_heads} heads of {head}, blocks of {block}, contexts {lens:?}, {cache_dtype:?} \
                         cache, {dtype:?} queries, softcap {softcap}, slopes {}, sinks {}: {diff}",
                        slopes.is_some(),
                        sinks.is_some()
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "metal")]
fn metal_paged_attention_keeps_a_nan() -> Result<()> {
    const HEAD: usize = 64;
    const BLOCK: usize = 8;
    let metal = Device::new_metal(0)?;
    let ones = Tensor::ones((2, 1, HEAD), DType::F32, &Device::Cpu)?;
    let nan = Tensor::cat(&[&ones.i(..1)?, &(ones.i(..1)? * f64::NAN)?], 0)?;
    let slots = Tensor::new(&[0i64, 1], &Device::Cpu)?;
    let table = Tensor::new(&[[0u32]], &metal)?;
    let len = Tensor::new(&[2u32], &metal)?;
    for cache_dtype in [DType::F32, DType::F16, DType::BF16, DType::F8E4M3] {
        let dtype = if cache_dtype == DType::F8E4M3 {
            DType::F32
        } else {
            cache_dtype
        };
        for heads in [1, 4] {
            let q = Tensor::ones((1, heads, HEAD), dtype, &metal)?;
            for (rows, softcap) in [
                ([&nan, &ones], NO_SOFTCAP),
                ([&nan, &ones], 5.0),
                ([&ones, &nan], NO_SOFTCAP),
            ] {
                let cache =
                    FloatCache::new(&metal, (1, BLOCK), (cache_dtype, dtype), rows, &slots)?;
                let out = crate::paged_attention(
                    &q,
                    cache.scales().0,
                    cache.scales().1,
                    &cache.k,
                    &cache.v,
                    &table,
                    &len,
                    None,
                    2,
                    1.0,
                    softcap,
                    None,
                    None,
                )?;
                let out = out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                assert!(
                    out.iter().all(|x| x.is_nan()),
                    "{cache_dtype:?}, {heads} heads, softcap {softcap}: {out:?}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "metal")]
fn metal_paged_attention_rejects_what_it_cannot_run() -> Result<()> {
    let metal = Device::new_metal(0)?;
    let table = Tensor::new(&[[0u32]], &metal)?;
    let len = Tensor::new(&[1u32], &metal)?;
    // query heads over 2 kv heads, head size, block size, the queries' type over an f16 cache
    for (heads, head, block, dtype, reason) in [
        (3, 64, 32, DType::F16, "3 query heads over 2 kv heads"),
        (1, 64, 32, DType::F16, "1 query heads over 2 kv heads"),
        (2, 48, 32, DType::F16, "`head_size` must be one of"),
        (2, 64, 4, DType::F16, "block size must be one of"),
        (2, 64, 32, DType::BF16, "BF16 queries over F16 keys"),
    ] {
        let k = Tensor::zeros((1, 2, head / 8, block, 8), DType::F16, &metal)?;
        let v = Tensor::zeros((1, 2, head, block), DType::F16, &metal)?;
        let q = Tensor::zeros((1, heads, head), dtype, &metal)?;
        let error = crate::paged_attention(
            &q, None, None, &k, &v, &table, &len, None, 1, 1.0, NO_SOFTCAP, None, None,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains(reason), "{error}");
    }
    Ok(())
}
