//! fattn against an F32 reference across its kernels (mma, vec, tile), head dims, masks, softcap and sinks.

use anyhow::Result;
use inference_fattn::{FattnOptions, causal_mask, flash_attn, supported};
use inference_tensor::{D, DType, Device, Tensor};

const BATCH: usize = 2;
pub(super) const N_HEAD: usize = 8;
// MLA's absorbed head dim, where V is the leading 512 dims of K
const MLA_HEAD_DIM: usize = 576;
// Max |fattn - reference| / max |reference| per input dtype. The mma path computes in f16 either way, and a bf16
// result is rounded to bf16 on the way out.
pub(super) const TOLERANCE: [(DType, f32); 2] = [(DType::F16, 4e-3), (DType::BF16, 1e-2)];

#[derive(Clone, Copy, PartialEq)]
pub(super) enum QLayout {
    Contiguous,
    // a transposed (non-contiguous) view
    Transposed,
    // an odd offset and row stride, which the kernels' vector loads cannot take as is
    Misaligned,
    // contiguous, but starting at an odd element
    OffsetContiguous,
}

#[derive(Clone, Copy)]
pub(super) struct Case {
    pub(super) batch: usize,
    pub(super) head_dim: usize,
    pub(super) head_dim_v: usize,
    pub(super) n_head_kv: usize,
    pub(super) seq_q: usize,
    pub(super) seq_kv: usize,
    pub(super) causal: bool,
    pub(super) softcap: f32,
    pub(super) sinks: bool,
    pub(super) q_layout: QLayout,
    pub(super) f32_q: bool,
}

pub(super) fn case(head_dim: usize, n_head_kv: usize, seq_q: usize, seq_kv: usize) -> Case {
    Case {
        batch: BATCH,
        head_dim,
        head_dim_v: head_dim,
        n_head_kv,
        seq_q,
        seq_kv,
        causal: true,
        softcap: 0.,
        sinks: false,
        q_layout: QLayout::Contiguous,
        f32_q: false,
    }
}

pub(super) fn cuda() -> Option<Device> {
    let dev = Device::new_cuda(0).ok();
    if dev.is_none() {
        eprintln!("SKIP: no CUDA device");
    }
    dev
}

// Repeat K/V heads for GQA, then softmax(softcap(scale * q k^T) + mask) v, with sinks as extra per-head logits.
pub(super) fn reference(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    sinks: Option<&Tensor>,
    case: &Case,
    scale: f32,
) -> Result<Tensor> {
    let groups = N_HEAD / case.n_head_kv;
    let expand = |t: &Tensor| -> Result<Tensor> {
        let (b, s, h, d) = t.dims4()?;
        Ok(t.to_dtype(DType::F32)?
            .unsqueeze(3)?
            .expand((b, s, h, groups, d))?
            .reshape((b, s, h * groups, d))?)
    };
    let q = q.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?;
    let k = expand(k)?.transpose(1, 2)?.contiguous()?;
    let v = expand(v)?.transpose(1, 2)?.contiguous()?;
    let mut att = (q.matmul(&k.t()?)? * scale as f64)?;
    if case.softcap > 0. {
        att = ((att / case.softcap as f64)?.tanh()? * case.softcap as f64)?;
    }
    if let Some(mask) = mask {
        // one of every head, or its own of each
        let mask = match mask.rank() {
            4 => mask.clone(),
            _ => mask.unsqueeze(1)?,
        };
        att = att.broadcast_add(&mask.to_dtype(DType::F32)?)?;
    }
    let att = match sinks {
        Some(sinks) => {
            let (b, h, sq, _) = att.dims4()?;
            let sink = sinks.reshape((1, h, 1, 1))?.broadcast_as((b, h, sq, 1))?;
            let logits = Tensor::cat(&[&att, &sink.contiguous()?], D::Minus1)?;
            let probs = inference_tensor::nn::ops::softmax(&logits, D::Minus1)?;
            probs.narrow(D::Minus1, 0, case.seq_kv)?.contiguous()?
        }
        None => inference_tensor::nn::ops::softmax(&att, D::Minus1)?,
    };
    Ok(att.matmul(&v)?.transpose(1, 2)?)
}

fn check(case: Case) -> Result<()> {
    let Some(dev) = cuda() else { return Ok(()) };
    let scale = 1. / (case.head_dim as f32).sqrt();
    for (dtype, tolerance) in TOLERANCE {
        let rand =
            |s: usize, h: usize, d: usize| Tensor::randn(0f32, 1., (case.batch, s, h, d), &dev);
        let q_dtype = if case.f32_q { DType::F32 } else { dtype };
        // views are taken after the cast, which would otherwise make q contiguous
        let q = match case.q_layout {
            QLayout::Contiguous => rand(case.seq_q, N_HEAD, case.head_dim)?.to_dtype(q_dtype)?,
            QLayout::Transposed => Tensor::randn(
                0f32,
                1.,
                (case.batch, N_HEAD, case.seq_q, case.head_dim),
                &dev,
            )?
            .to_dtype(q_dtype)?
            .transpose(1, 2)?,
            QLayout::Misaligned => rand(case.seq_q, N_HEAD, case.head_dim + 1)?
                .to_dtype(q_dtype)?
                .narrow(3, 1, case.head_dim)?,
            QLayout::OffsetContiguous => {
                let n = case.batch * case.seq_q * N_HEAD * case.head_dim;
                Tensor::randn(0f32, 1., n + 1, &dev)?
                    .to_dtype(q_dtype)?
                    .narrow(0, 1, n)?
                    .reshape((case.batch, case.seq_q, N_HEAD, case.head_dim))?
            }
        };
        let k = rand(case.seq_kv, case.n_head_kv, case.head_dim)?.to_dtype(dtype)?;
        let v = if case.head_dim == MLA_HEAD_DIM {
            k.narrow(3, 0, case.head_dim_v)?
        } else {
            rand(case.seq_kv, case.n_head_kv, case.head_dim_v)?.to_dtype(dtype)?
        };
        let mask = case
            .causal
            .then(|| causal_mask(case.seq_q, case.seq_kv, &dev))
            .transpose()?;
        let sinks = case
            .sinks
            .then(|| Tensor::randn(0f32, 1., N_HEAD, &dev))
            .transpose()?;
        let opts = FattnOptions {
            scale,
            softcap: case.softcap,
            mask: mask.clone(),
            sinks: sinks.clone(),
            ..Default::default()
        };
        // a causal case runs twice: with the mask tensor, and with the kernel's implicit causal mask
        let implicit = FattnOptions {
            causal: true,
            mask: None,
            ..opts.clone()
        };
        let runs: &[&FattnOptions] = if case.causal {
            &[&opts, &implicit]
        } else {
            &[&opts]
        };
        for opts in runs {
            assert!(inference_fattn::supported(&q, &k, &v, opts)?);
            let got = flash_attn(&q, &k, &v, opts)?;
            assert_eq!(got.dtype(), q.dtype());
            assert_eq!(
                got.dims4()?,
                (case.batch, case.seq_q, N_HEAD, case.head_dim_v)
            );
            let want = reference(&q, &k, &v, mask.as_ref(), sinks.as_ref(), &case, scale)?;
            let diff = (got.to_dtype(DType::F32)? - &want)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            let peak = want.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
            assert!(
                diff <= tolerance * peak,
                "hd {}/{} kv_heads {} q {} kv {} {dtype:?}: max diff {diff}, peak {peak}",
                case.head_dim,
                case.head_dim_v,
                case.n_head_kv,
                case.seq_q,
                case.seq_kv
            );
        }
    }
    Ok(())
}

inference_tensor::gpu_cases!(
    cuda_cases,
    [
        broadcast_mask_kv_max_scan,
        decode_mma,
        decode_vec,
        encoder_without_a_mask,
        head_dim_512_with_gqa,
        implicit_chunks,
        implicit_sliding_window,
        long_prefill_converts_bf16_kv_first,
        mla_shaped_head_dims,
        prefill,
        prefill_after_a_cached_prefix,
        prefill_tile,
        rejects_a_mask_with_causal_or_a_window,
        rejects_mismatched_operands,
        sinks,
        softcap,
        stream_k_fixups,
        strided_misaligned_and_f32_queries
    ]
);

// Broadcast masks (mb < batch) with K->ne[1] a multiple of FATTN_KQ_STRIDE run flash_attn_mask_to_KV_max;
// wrapping sequence % ne33 keeps both single-slice (mb = 1) and multi-slice (mb = 2 -> batch 4) masks in bounds.
fn broadcast_mask_kv_max_scan() -> Result<()> {
    let Some(dev) = cuda() else { return Ok(()) };
    let (batch, seq_q, seq_kv, head_dim, n_head_kv) = (4, 8, 512, 128, 2);
    let q =
        Tensor::randn(0f32, 0.5, (batch, seq_q, N_HEAD, head_dim), &dev)?.to_dtype(DType::F16)?;
    let k = Tensor::randn(0f32, 0.5, (batch, seq_kv, n_head_kv, head_dim), &dev)?
        .to_dtype(DType::F16)?;
    let v = Tensor::randn(0f32, 0.5, (batch, seq_kv, n_head_kv, head_dim), &dev)?
        .to_dtype(DType::F16)?;
    let scale = 1. / (head_dim as f32).sqrt();
    let c = Case {
        batch,
        ..case(head_dim, n_head_kv, seq_q, seq_kv)
    };
    for mb in [1usize, 2] {
        // distinct visible spans per mask slice (first slice masks the entire second 256-key tile)
        let data: Vec<f32> = (0..mb)
            .flat_map(|b| {
                let visible = if b == 0 { 128 } else { 400 };
                (0..seq_q).flat_map(move |_| {
                    (0..seq_kv).map(move |j| if j < visible { 0. } else { f32::NEG_INFINITY })
                })
            })
            .collect();
        let mask = Tensor::from_vec(data, (mb, seq_q, seq_kv), &dev)?.to_dtype(DType::F16)?;
        let opts = FattnOptions {
            scale,
            mask: Some(mask.clone()),
            ..Default::default()
        };
        let got = flash_attn(&q, &k, &v, &opts)?.to_dtype(DType::F32)?;
        // reference() expects batch-matched or 1-batch masks, so tile mb = 2 to batch = 4
        let ref_mask = if mb == 1 {
            mask
        } else {
            Tensor::cat(&[&mask, &mask], 0)?
        };
        let want = reference(&q, &k, &v, Some(&ref_mask), None, &c, scale)?;
        let diff = (got - &want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        let peak = want.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        assert!(
            diff <= 4e-3 * peak,
            "broadcast mask mb {mb}: max diff {diff}, peak {peak}"
        );
    }
    Ok(())
}

fn decode_mma() -> Result<()> {
    for hd in [64, 128, 256] {
        check(case(hd, 2, 1, 512))?;
        check(case(hd, 2, 1, 300))?;
    }
    Ok(())
}

fn decode_vec() -> Result<()> {
    // batch 1 and GQA 1: no GQA optimisation, so Ampere picks the vector kernel
    for hd in [64, 128, 256] {
        check(Case {
            batch: 1,
            ..case(hd, N_HEAD, 1, 512)
        })?;
    }
    for (q_layout, f32_q) in [(QLayout::Transposed, false), (QLayout::Contiguous, true)] {
        check(Case {
            batch: 1,
            q_layout,
            f32_q,
            ..case(128, N_HEAD, 1, 512)
        })?;
    }
    Ok(())
}

fn prefill() -> Result<()> {
    for hd in [64, 80, 96, 112, 128, 256] {
        check(case(hd, 2, 200, 200))?;
    }
    Ok(())
}

fn prefill_tile() -> Result<()> {
    // head dims 40 and 72 (SigLIP) run the tile kernel even with tensor cores
    for hd in [40, 72] {
        check(Case {
            causal: false,
            ..case(hd, N_HEAD, 128, 128)
        })?;
    }
    for (q_layout, f32_q) in [(QLayout::Transposed, false), (QLayout::Contiguous, true)] {
        check(Case {
            causal: false,
            q_layout,
            f32_q,
            ..case(72, N_HEAD, 128, 128)
        })?;
    }
    Ok(())
}

fn prefill_after_a_cached_prefix() -> Result<()> {
    check(case(128, 8, 37, 512))
}

fn encoder_without_a_mask() -> Result<()> {
    // without GQA only the last KV tile is bounds-checked: one full tile, then many with a partial last
    for seq in [100, 1000] {
        check(Case {
            causal: false,
            ..case(64, N_HEAD, seq, seq)
        })?;
    }
    check(case(128, N_HEAD, 300, 300))
}

fn head_dim_512_with_gqa() -> Result<()> {
    // GQA-batched causal prefill and decode: aligned and unaligned KV (ncols2 > 1 with tail oob_check)
    check(case(512, 2, 64, 512))?;
    check(case(512, 2, 37, 300))?;
    check(case(512, 2, 1, 512))?;
    // maskless GQA decode: aligned, unaligned, and sub-tile KV (implicit mask -> ncols2 > 1)
    for k_len in [1, 17, 300, 512] {
        check(Case {
            causal: false,
            ..case(512, 1, 1, k_len)
        })?;
    }
    // group-1 (MHA) bidirectional and causal prompts, plus decode (-> ncols2 = 1)
    check(Case {
        causal: false,
        ..case(512, N_HEAD, 128, 128)
    })?;
    check(Case {
        causal: false,
        ..case(512, N_HEAD, 300, 300)
    })?;
    check(case(512, N_HEAD, 128, 128))?;
    check(Case {
        causal: false,
        ..case(512, N_HEAD, 1, 300)
    })
}

fn mla_shaped_head_dims() -> Result<()> {
    // 192/128 and 576/512 need the GQA optimisation (mask, KV padded to 256, GQA >= 8); 576 takes v as a view of k
    check(Case {
        head_dim_v: 128,
        ..case(192, 1, 32, 512)
    })?;
    check(Case {
        head_dim_v: 512,
        ..case(576, 1, 16, 512)
    })?;
    check(Case {
        head_dim_v: 512,
        ..case(576, 1, 1, 512)
    })
}

fn softcap() -> Result<()> {
    check(Case {
        softcap: 30.,
        ..case(128, 2, 100, 256)
    })?;
    check(Case {
        softcap: 30.,
        ..case(256, 2, 1, 256)
    })
}

fn sinks() -> Result<()> {
    check(Case {
        sinks: true,
        ..case(64, 8, 50, 256)
    })?;
    check(Case {
        sinks: true,
        ..case(64, 8, 1, 256)
    })
}

fn stream_k_fixups() -> Result<()> {
    // batch 1 with few output tiles: stream-k splits tiles across blocks and a fixup kernel writes the result
    for (hd, seq) in [(256, 512), (128, 256), (64, 1024)] {
        check(Case {
            batch: 1,
            ..case(hd, 2, seq, seq)
        })?;
    }
    Ok(())
}

fn long_prefill_converts_bf16_kv_first() -> Result<()> {
    // past 512 Q rows the mma kernel takes f16 copies of bf16 K/V rather than converting in its tile loads
    check(case(128, 2, 600, 600))?;
    check(case(256, 8, 640, 1024))
}

fn strided_misaligned_and_f32_queries() -> Result<()> {
    check(Case {
        q_layout: QLayout::Transposed,
        ..case(128, 2, 64, 256)
    })?;
    check(Case {
        q_layout: QLayout::Misaligned,
        ..case(128, 2, 64, 256)
    })?;
    check(Case {
        q_layout: QLayout::OffsetContiguous,
        ..case(128, 2, 64, 256)
    })?;
    check(Case {
        q_layout: QLayout::OffsetContiguous,
        f32_q: true,
        ..case(64, N_HEAD, 1, 256)
    })?;
    check(Case {
        f32_q: true,
        ..case(128, 2, 64, 256)
    })
}

fn rejects_mismatched_operands() -> Result<()> {
    let Some(dev) = cuda() else { return Ok(()) };
    let t = |h: usize, d: usize| Tensor::zeros((1, 8, h, d), DType::F16, &dev);
    let opts = FattnOptions {
        scale: 1.,
        ..Default::default()
    };
    // n_head 8 over 3 KV heads would trip a process-aborting GGML_ASSERT without the Rust-side check
    assert!(flash_attn(&t(8, 64)?, &t(3, 64)?, &t(3, 64)?, &opts).is_err());
    assert!(flash_attn(&t(8, 64)?, &t(2, 128)?, &t(2, 64)?, &opts).is_err());
    let bad_mask = FattnOptions {
        mask: Some(Tensor::zeros((1, 8, 7), DType::F16, &dev)?),
        ..opts.clone()
    };
    assert!(flash_attn(&t(8, 64)?, &t(2, 64)?, &t(2, 64)?, &bad_mask).is_err());
    let mla = |d: usize| Tensor::zeros((1, 8, 1, d), DType::F16, &dev);
    let separate_v = flash_attn(&t(8, MLA_HEAD_DIM)?, &mla(MLA_HEAD_DIM)?, &mla(512)?, &opts);
    assert!(separate_v.is_err());
    let odd_k = Tensor::zeros((1, 8, 2, 65), DType::F16, &dev)?.narrow(3, 1, 64)?;
    assert!(flash_attn(&t(8, 64)?, &odd_k, &t(2, 64)?, &opts).is_err());
    let f32_mask = FattnOptions {
        mask: Some(Tensor::zeros((1, 8, 8), DType::F32, &dev)?),
        ..opts.clone()
    };
    assert!(flash_attn(&t(8, 64)?, &t(2, 64)?, &t(2, 64)?, &f32_mask).is_err());
    // softcap exists only at head dims 128, 256 and 512, in every kernel
    let softcap = FattnOptions {
        softcap: 30.,
        ..opts
    };
    assert!(!supported(&t(8, 64)?, &t(2, 64)?, &t(2, 64)?, &softcap)?);
    assert!(flash_attn(&t(8, 64)?, &t(2, 64)?, &t(2, 64)?, &softcap).is_err());
    assert!(supported(&t(8, 128)?, &t(2, 128)?, &t(2, 128)?, &softcap)?);
    Ok(())
}

fn implicit_sliding_window() -> Result<()> {
    // the kernel's implicit mask with window_left against the reference over the same window as a tensor
    let Some(dev) = cuda() else { return Ok(()) };
    // the non-causal rows bound only the left side: a draft block at the end of its keys sees all of itself
    let runs = [
        (64usize, 300usize, 40usize, true),
        (1, 512, 100, true),
        (200, 200, 7, true),
        (16, 300, 40, false),
    ];
    for (seq_q, seq_kv, window, causal) in runs {
        let c = case(128, 2, seq_q, seq_kv);
        let q =
            Tensor::randn(0f32, 1., (BATCH, seq_q, N_HEAD, 128), &dev)?.to_dtype(DType::BF16)?;
        let k = Tensor::randn(0f32, 1., (BATCH, seq_kv, 2, 128), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::randn(0f32, 1., (BATCH, seq_kv, 2, 128), &dev)?.to_dtype(DType::BF16)?;
        let offset = seq_kv - seq_q;
        let window_mask: Vec<f32> = (0..seq_q)
            .flat_map(|i| {
                (0..seq_kv).map(move |j| {
                    let qp = i + offset;
                    if (!causal || j <= qp) && (j > qp || qp - j <= window) {
                        0.
                    } else {
                        f32::NEG_INFINITY
                    }
                })
            })
            .collect();
        let mask = Tensor::from_vec(window_mask, (1, seq_q, seq_kv), &dev)?.to_dtype(DType::F16)?;
        let scale = 1. / (128f32).sqrt();
        let opts = FattnOptions {
            scale,
            causal,
            window_left: Some(window),
            ..Default::default()
        };
        let got = flash_attn(&q, &k, &v, &opts)?.to_dtype(DType::F32)?;
        let want = reference(&q, &k, &v, Some(&mask), None, &c, scale)?;
        let diff = (got - &want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        let peak = want.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        assert!(
            diff <= 1e-2 * peak,
            "window {window} q {seq_q} kv {seq_kv}: max diff {diff}, peak {peak}"
        );
    }
    Ok(())
}

fn implicit_chunks() -> Result<()> {
    // the kernel's chunked mask (each query sees only its own chunk of positions) against the same mask as a tensor
    let Some(dev) = cuda() else { return Ok(()) };
    // (seq_q, seq_kv, chunk, causal): decode at a chunk's first row, prefill across many chunks, a non-causal block
    let runs = [
        (1usize, 513usize, 64usize, true),
        (1, 512, 64, true),
        (64, 300, 40, true),
        (200, 200, 7, true),
        (16, 300, 40, false),
    ];
    for (seq_q, seq_kv, chunk, causal) in runs {
        let c = case(128, 2, seq_q, seq_kv);
        let q =
            Tensor::randn(0f32, 1., (BATCH, seq_q, N_HEAD, 128), &dev)?.to_dtype(DType::BF16)?;
        let k = Tensor::randn(0f32, 1., (BATCH, seq_kv, 2, 128), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::randn(0f32, 1., (BATCH, seq_kv, 2, 128), &dev)?.to_dtype(DType::BF16)?;
        let offset = seq_kv - seq_q;
        let chunk_mask: Vec<f32> = (0..seq_q)
            .flat_map(|i| {
                (0..seq_kv).map(move |j| {
                    let qp = i + offset;
                    if (!causal || j <= qp) && j / chunk == qp / chunk {
                        0.
                    } else {
                        f32::NEG_INFINITY
                    }
                })
            })
            .collect();
        let mask = Tensor::from_vec(chunk_mask, (1, seq_q, seq_kv), &dev)?.to_dtype(DType::F16)?;
        let scale = 1. / (128f32).sqrt();
        let opts = FattnOptions {
            scale,
            causal,
            chunk: Some(chunk),
            ..Default::default()
        };
        let got = flash_attn(&q, &k, &v, &opts)?.to_dtype(DType::F32)?;
        let want = reference(&q, &k, &v, Some(&mask), None, &c, scale)?;
        let diff = (got - &want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        let peak = want.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        assert!(
            diff <= 1e-2 * peak,
            "chunk {chunk} q {seq_q} kv {seq_kv}: max diff {diff}, peak {peak}"
        );
    }
    Ok(())
}

fn rejects_a_mask_with_causal_or_a_window() -> Result<()> {
    let Some(dev) = cuda() else { return Ok(()) };
    let t = |s: usize, h: usize| Tensor::zeros((1, s, h, 64), DType::BF16, &dev);
    let both = FattnOptions {
        scale: 1.,
        causal: true,
        mask: Some(causal_mask(8, 8, &dev)?),
        ..Default::default()
    };
    assert!(flash_attn(&t(8, 8)?, &t(8, 2)?, &t(8, 2)?, &both).is_err());
    let window_and_mask = FattnOptions {
        scale: 1.,
        window_left: Some(4),
        mask: Some(causal_mask(8, 8, &dev)?),
        ..Default::default()
    };
    assert!(flash_attn(&t(8, 8)?, &t(8, 2)?, &t(8, 2)?, &window_and_mask).is_err());
    let chunk_and_mask = FattnOptions {
        chunk: Some(4),
        window_left: None,
        ..window_and_mask.clone()
    };
    assert!(flash_attn(&t(8, 8)?, &t(8, 2)?, &t(8, 2)?, &chunk_and_mask).is_err());
    // causal needs the queries to be the last positions of the keys
    let causal = FattnOptions {
        scale: 1.,
        causal: true,
        ..Default::default()
    };
    assert!(flash_attn(&t(9, 8)?, &t(8, 2)?, &t(8, 2)?, &causal).is_err());
    Ok(())
}
