use std::sync::Arc;

use inference_tensor::{DType, Device, Result, Tensor, op_matrix::spread};

use super::{AfqBits, AfqGroupSize, AfqLayer, ops};
use crate::{GluActivationType, QuantMethod, try_fused_gate_up_metal, try_fused_qkv_metal};

const BITS: [AfqBits; 5] = [
    AfqBits::Two,
    AfqBits::Three,
    AfqBits::Four,
    AfqBits::Six,
    AfqBits::Eight,
];
const GROUPS: [AfqGroupSize; 3] = [AfqGroupSize::Low, AfqGroupSize::Med, AfqGroupSize::High];
// each dtype and the largest relative error of one rounding to it
const DTYPES: [(DType, f64); 3] = [
    (DType::F32, 1.0 / (1u64 << 24) as f64),
    (DType::F16, 1.0 / (1u64 << 11) as f64),
    (DType::BF16, 1.0 / (1u64 << 8) as f64),
];
// the kernels' f32 sums, against the magnitudes summed
const F32_SUMS: f64 = 1e-6;
const EXPERTS: usize = 5;
// |d act / dx| of every activation stays below it
const ACT_SLOPE: f64 = 1.13;

inference_tensor::gpu_cases!(
    metal_cases,
    [
        products_match_the_exact_ones,
        strided_and_offset_inputs,
        inputs_of_another_dtype,
        gathers_match_the_exact_products,
        a_gather_adds_each_experts_bias,
        fused_gate_up_matches_the_exact_product,
        fused_qkv_matches_the_exact_products,
        fused_paths_leave_tracked_and_mixed_layers_alone,
        weights_decode_to_their_codes,
        quantizing_is_as_close_as_on_the_cpu,
    ]
);

// every bit width with every dtype, and every bit width with every group size
fn combinations() -> impl Iterator<Item = (AfqBits, AfqGroupSize, DType, f64)> {
    BITS.into_iter().enumerate().flat_map(|(i, bits)| {
        DTYPES
            .into_iter()
            .enumerate()
            .map(move |(j, (dtype, unit))| (bits, GROUPS[(i + j) % GROUPS.len()], dtype, unit))
    })
}

fn wide(t: &Tensor) -> Result<Vec<f64>> {
    t.to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1()
}

fn activations(dims: &[usize], dtype: DType, device: &Device, seed: u64) -> Result<Tensor> {
    Tensor::from_vec(spread(dims.iter().product(), seed), dims, &Device::Cpu)?
        .to_dtype(dtype)?
        .to_device(device)
}

/// An AFQ layer of random codes, with its weight worked out in f64.
struct Exact {
    layer: Arc<dyn QuantMethod>,
    weight: Vec<f64>,
    // |code * scale| + |bias|, which bounds what rounding a weight costs
    size: Vec<f64>,
    rows: usize,
    cols: usize,
}

impl Exact {
    fn new(
        (bits, group): (AfqBits, AfqGroupSize),
        dtype: DType,
        dims: &[usize],
        bias: Option<Tensor>,
        device: &Device,
        seed: u64,
    ) -> Result<Self> {
        let [.., rows, cols] = *dims else {
            unreachable!()
        };
        let (width, per_group) = (bits as usize, group as usize);
        let elems = dims.iter().product::<usize>();
        let words: Vec<u32> = spread(elems * width / 32, seed)
            .into_iter()
            .zip(spread(elems * width / 32, seed + 1))
            .map(|(a, b)| (((a + 1.0) * 32768.0) as u32) << 16 | ((b + 1.0) * 32768.0) as u32)
            .collect();
        let levels = ((1u32 << width) - 1) as f32;
        let scales: Vec<f32> = spread(elems / per_group, seed + 2)
            .into_iter()
            .map(|v| v.signum() * (0.5 + v.abs() / 2.0) / levels)
            .collect();
        let biases: Vec<f32> = scales
            .iter()
            .zip(spread(elems / per_group, seed + 3))
            .map(|(s, v)| -s * levels * (0.5 + v / 8.0))
            .collect();
        let shaped = |last: usize| [&dims[..dims.len() - 1], &[last]].concat();
        let on_host = |v: Vec<f32>| {
            Tensor::from_vec(v, shaped(cols / per_group), &Device::Cpu)?.to_dtype(dtype)
        };
        let (scales, biases) = (on_host(scales)?, on_host(biases)?);
        let (wide_scales, wide_biases) = (wide(&scales)?, wide(&biases)?);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (mut weight, mut size) = (Vec::with_capacity(elems), Vec::with_capacity(elems));
        for i in 0..elems {
            let code = (0..width).fold(0u32, |code, b| {
                let bit = i * width + b;
                code | u32::from(bytes[bit / 8] >> (bit % 8) & 1) << b
            });
            let scaled = f64::from(code) * wide_scales[i / per_group];
            weight.push(scaled + wide_biases[i / per_group]);
            size.push(scaled.abs() + wide_biases[i / per_group].abs());
        }
        let words = Tensor::from_vec(words, shaped(cols * width / 32), device)?;
        let layer = AfqLayer::from_parts(
            words,
            scales.to_device(device)?,
            biases.to_device(device)?,
            bias,
            bits,
            group,
        );
        Ok(Self {
            layer: Arc::new(layer),
            weight,
            size,
            rows,
            cols,
        })
    }

    // `x`'s rows through `expert`'s weight, each product with the magnitudes it sums
    fn products(&self, x: &[f64], expert: usize) -> Vec<(f64, f64)> {
        let first = expert * self.rows * self.cols;
        x.chunks_exact(self.cols)
            .flat_map(|x| (0..self.rows).map(move |r| (x, first + r * self.cols)))
            .map(|(x, at)| {
                let weights = self.weight[at..].iter().zip(&self.size[at..]);
                x.iter()
                    .zip(weights)
                    .fold((0.0, 0.0), |(y, s), (x, (w, size))| {
                        (y + x * w, s + x.abs() * size)
                    })
            })
            .collect()
    }
}

// what a product may be off: its own rounding, the f32 sums and, where a tile holds the weights in the layer's dtype,
// their rounding too (a split product's parts round as much again)
fn allowed((y, sizes): (f64, f64), unit: f64, tiled: bool) -> f64 {
    let weights = if tiled { 2.0 * unit } else { 0.0 };
    unit * y.abs() + (weights + F32_SUMS) * sizes
}

fn check(case: &str, got: &Tensor, want: &[f64], allowed: &[f64]) -> Result<()> {
    let got = wide(got)?;
    assert_eq!(got.len(), want.len(), "{case}");
    let worst = (0..want.len())
        .map(|i| {
            (
                (got[i] - want[i]).abs() / allowed[i].max(f64::MIN_POSITIVE),
                i,
            )
        })
        .fold((0.0, 0), |a, b| if b.0 <= a.0 { a } else { b });
    let bad = (0..want.len()).filter(|&i| {
        let off = (got[i] - want[i]).abs();
        off.is_nan() || off > allowed[i]
    });
    let bad = bad.count();
    if bad > 0 {
        let (off, i) = worst;
        inference_tensor::bail!(
            "{case}: {bad} of {} values are off, #{i} by {off:.2} times the limit: {} for {}",
            want.len(),
            got[i],
            want[i]
        );
    }
    Ok(())
}

fn check_products(
    case: &str,
    got: &Tensor,
    want: &[(f64, f64)],
    unit: f64,
    tiled: bool,
) -> Result<()> {
    let values: Vec<f64> = want.iter().map(|w| w.0).collect();
    let limits: Vec<f64> = want.iter().map(|&w| allowed(w, unit, tiled)).collect();
    check(case, got, &values, &limits)
}

// every case off its limit, not only the first
fn none_missed(missed: Vec<String>) -> Result<()> {
    if missed.is_empty() {
        return Ok(());
    }
    inference_tensor::bail!("{} products are off:\n{}", missed.len(), missed.join("\n"))
}

fn products_match_the_exact_ones() -> Result<()> {
    let device = Device::new_metal(0)?;
    let mut missed = Vec::new();
    for (seed, (bits, group, dtype, unit)) in (0..).step_by(100).zip(combinations()) {
        let g = group as usize;
        // the input's leading dims, the weight's (out, in), and whether a tile holds the weights
        let mut shapes: Vec<(&[usize], usize, usize, bool)> = vec![
            // a few rows of any width, the last block of outputs partial, and less than one block
            (&[1, 1], 13, 3 * g, false),
            (&[2, 3], 13, 3 * g, false),
            (&[1, 2], 5, 3 * g, false),
            // multiples of 512 columns
            (&[1, 2], 24, 512, false),
            (&[1, 1], 8, 1024, false),
            // tiles, whole and partial, and the taller ones from 64 rows on
            (&[1, 33], 64, 3 * g, true),
            (&[2, 20], 45, 3 * g, true),
            (&[1, 65], 64, 3 * g, true),
            (&[1, 70], 33, 2 * g, true),
            // columns split between threadgroups
            (&[1], 7, 6 * g, true),
            (&[19], 45, 4 * g, true),
            (&[33], 64, 4 * g, true),
            // 128 columns, one quadgroup's share
            (&[1, 3], 70, 128, false),
        ];
        if g <= 64 {
            shapes.push((&[1, 1], 9, 64, false));
        }
        for (lead, out, cols, tiled) in shapes {
            let case = format!("{bits:?} by {g} {dtype:?}, {lead:?} rows of {cols} to {out}");
            let exact = Exact::new((bits, group), dtype, &[out, cols], None, &device, seed)?;
            let x = activations(&[lead, &[cols]].concat(), dtype, &device, seed + 50)?;
            let got = exact.layer.forward(&x)?;
            assert_eq!(got.dims(), [lead, &[out]].concat(), "{case}");
            assert_eq!(got.dtype(), dtype, "{case}");
            let want = exact.products(&wide(&x)?, 0);
            missed.extend(
                check_products(&case, &got, &want, unit, tiled)
                    .err()
                    .map(|e| e.to_string()),
            );
        }
    }
    none_missed(missed)
}

fn strided_and_offset_inputs() -> Result<()> {
    let device = Device::new_metal(0)?;
    let (dtype, unit) = DTYPES[0];
    let quant = (AfqBits::Four, AfqGroupSize::Low);
    let gate = Exact::new(quant, dtype, &[32, 96], None, &device, 1)?;
    let up = Exact::new(quant, dtype, &[32, 96], None, &device, 5)?;
    for rows in [3, 20] {
        let base = activations(&[1, rows + 2, 96], dtype, &device, 9)?;
        let inputs = [
            ("offset", base.narrow(1, 2, rows)?),
            (
                "transposed",
                activations(&[1, 96, rows], dtype, &device, 10)?.transpose(1, 2)?,
            ),
            (
                "broadcast",
                base.narrow(1, 1, 1)?.broadcast_as((1, rows, 96))?,
            ),
        ];
        for (layout, x) in inputs {
            let case = format!("{rows} {layout} rows");
            let host = wide(&x)?;
            let want = gate.products(&host, 0);
            check_products(&case, &gate.layer.forward(&x)?, &want, unit, true)?;
            // split among threadgroups
            check_products(
                &case,
                &gate.layer.forward(&x.squeeze(0)?)?,
                &want,
                unit,
                true,
            )?;
            if let Some((q, k, _)) =
                try_fused_qkv_metal(&x, &*gate.layer, &*up.layer, &*gate.layer)?
            {
                check_products(&case, &q, &want, unit, true)?;
                check_products(&case, &k, &up.products(&host, 0), unit, true)?;
            }
        }
    }
    Ok(())
}

fn inputs_of_another_dtype() -> Result<()> {
    const COLS: usize = 192;
    let device = Device::new_metal(0)?;
    let quant = (AfqBits::Eight, AfqGroupSize::Med);
    for ((layer_dtype, layer_unit), (dtype, unit)) in
        [(DTYPES[2], DTYPES[0]), (DTYPES[0], DTYPES[2])]
    {
        let unit = f64::max(unit, layer_unit);
        let exact = Exact::new(quant, layer_dtype, &[EXPERTS, 13, COLS], None, &device, 1)?;
        let one = Exact::new(quant, layer_dtype, &[13, COLS], None, &device, 1)?;
        let x = activations(&[1, 3, COLS], dtype, &device, 7)?;
        let got = one.layer.forward(&x)?;
        assert_eq!(got.dtype(), dtype);
        let case = format!("{dtype:?} through {layer_dtype:?}");
        let host = wide(&x)?;
        check_products(&case, &got, &one.products(&host, 0), unit, false)?;
        let ids = Tensor::from_vec(vec![4u32, 0, 2], (3, 1), &device)?;
        let got = exact.layer.gather_forward(&x.transpose(0, 1)?, &ids)?;
        assert_eq!(got.dtype(), dtype);
        let want: Vec<_> = [4, 0, 2]
            .into_iter()
            .zip(host.as_chunks::<COLS>().0)
            .flat_map(|(expert, x)| exact.products(x, expert))
            .collect();
        check_products(&case, &got, &want, unit, false)?;
    }
    Ok(())
}

// (batch, tokens, routes) of the gathers
const ROUTED: (usize, usize, usize) = (2, 3, 3);

fn routes() -> Vec<u32> {
    let (b, s, k) = ROUTED;
    (0..b * s * k)
        .map(|i| ((i * 7 + i / k) % EXPERTS) as u32)
        .collect()
}

// every shape an expert stack is asked for: a token's row for all its routes or one per route, the batch kept or not
fn gather_inputs(x: &Tensor, own_rows: bool) -> Result<Vec<(Tensor, Vec<usize>)>> {
    let (b, s, k) = ROUTED;
    let cols = x.elem_count() / (b * s * if own_rows { k } else { 1 });
    Ok(if own_rows {
        vec![
            (x.reshape((b * s, k, cols))?, vec![b * s, k]),
            (x.reshape((b, s, k, cols))?, vec![b, s, k]),
            (x.reshape((b, s, k, 1, cols))?, vec![b, s, k]),
        ]
    } else {
        vec![
            (x.reshape((b * s, 1, cols))?, vec![b * s, k]),
            (x.reshape((b, s, 1, 1, cols))?, vec![b, s, k]),
        ]
    })
}

fn gathers_match_the_exact_products() -> Result<()> {
    let metal = Device::new_metal(0)?;
    let (b, s, k) = ROUTED;
    let mut missed = Vec::new();
    for (seed, (bits, group, dtype, unit)) in (0..).step_by(100).zip(combinations()) {
        let g = group as usize;
        // any width, multiples of 512 columns, and the narrow ones a lone product has a kernel for
        for (out, cols) in [(13, 3 * g), (24, 512), (9, 128)] {
            for own_rows in [false, true] {
                let rows = b * s * if own_rows { k } else { 1 };
                let x = activations(&[rows, cols], dtype, &Device::Cpu, seed + 50)?;
                let host = wide(&x)?;
                for device in [&metal, &Device::Cpu] {
                    // the reference decodes every expert in f32, so one combination shows its routing
                    if device.is_cpu() && seed > 0 {
                        continue;
                    }
                    let dims = [EXPERTS, out, cols];
                    let exact = Exact::new((bits, group), dtype, &dims, None, device, seed)?;
                    let want: Vec<_> = routes()
                        .iter()
                        .enumerate()
                        .flat_map(|(slot, &e)| {
                            let row = if own_rows { slot } else { slot / k };
                            exact.products(&host[row * cols..(row + 1) * cols], e as usize)
                        })
                        .collect();
                    for (x, ids) in gather_inputs(&x.to_device(device)?, own_rows)? {
                        let case = format!(
                            "{bits:?} by {g} {dtype:?}, {:?} through {ids:?} to {out}",
                            x.dims()
                        );
                        let ids = Tensor::from_vec(routes(), ids, device)?;
                        let checked = exact.layer.gather_forward(&x, &ids).and_then(|got| {
                            check_products(&case, &got, &want, unit, device.is_cpu())
                        });
                        missed.extend(checked.err().map(|e| format!("{case}: {e}")));
                    }
                }
            }
        }
    }
    none_missed(missed)
}

fn a_gather_adds_each_experts_bias() -> Result<()> {
    const OUT: usize = 13;
    const COLS: usize = 96;
    let (b, s, k) = ROUTED;
    let (dtype, unit) = DTYPES[0];
    for device in [Device::new_metal(0)?, Device::Cpu] {
        let bias = activations(&[EXPERTS, OUT], dtype, &device, 20)?;
        let host_bias = wide(&bias)?;
        let quant = (AfqBits::Four, AfqGroupSize::Low);
        let exact = Exact::new(quant, dtype, &[EXPERTS, OUT, COLS], Some(bias), &device, 1)?;
        let x = activations(&[b * s, COLS], dtype, &device, 7)?;
        let host = wide(&x)?;
        let mut want = Vec::new();
        for (slot, &e) in routes().iter().enumerate() {
            let row = slot / k;
            let products = exact.products(&host[row * COLS..(row + 1) * COLS], e as usize);
            let bias = &host_bias[e as usize * OUT..];
            want.extend(
                products
                    .iter()
                    .zip(bias)
                    .map(|(p, b)| (p.0 + b, p.1 + b.abs())),
            );
        }
        for (x, ids) in gather_inputs(&x, false)? {
            let case = format!("{:?} through {ids:?}", x.dims());
            let ids = Tensor::from_vec(routes(), ids, &device)?;
            let got = exact.layer.gather_forward(&x, &ids)?;
            check_products(&case, &got, &want, unit, true)?;
        }
    }
    Ok(())
}

fn act(activation: GluActivationType, x: f64) -> f64 {
    match activation {
        GluActivationType::Silu => x / (1.0 + (-x).exp()),
        GluActivationType::Gelu => {
            let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
            0.5 * x * (1.0 + inner.tanh())
        }
        GluActivationType::GeluErf => {
            0.5 * x * (1.0 + inference_tensor::cpu::erf::erf_f64(x / std::f64::consts::SQRT_2))
        }
        GluActivationType::Relu => x.max(0.0),
        GluActivationType::Sigmoid => 1.0 / (1.0 + (-x).exp()),
    }
}

fn fused_gate_up_matches_the_exact_product() -> Result<()> {
    let device = Device::new_metal(0)?;
    let acts = [
        GluActivationType::Silu,
        GluActivationType::Gelu,
        GluActivationType::GeluErf,
        GluActivationType::Relu,
    ];
    for (n, (bits, group, dtype, unit)) in combinations().enumerate() {
        let (seed, g) = (100 * n as u64, group as usize);
        for (i, (lead, out)) in [([1, 16], 64), ([2, 20], 45)].into_iter().enumerate() {
            let activation = acts[(n + i) % acts.len()];
            let case = format!("{bits:?} by {g} {dtype:?} {activation:?}, {lead:?} rows to {out}");
            let cols = 3 * g;
            let layer = |seed| Exact::new((bits, group), dtype, &[out, cols], None, &device, seed);
            let (gate, up) = (layer(seed)?, layer(seed + 10)?);
            let x = activations(&[lead[0], lead[1], cols], dtype, &device, seed + 50)?;
            let got = try_fused_gate_up_metal(&x, &*gate.layer, &*up.layer, activation)?;
            let Some(got) = got else {
                inference_tensor::bail!("{case}: not fused");
            };
            assert_eq!(got.dims(), [lead[0], lead[1], out], "{case}");
            let host = wide(&x)?;
            let (gates, ups) = (gate.products(&host, 0), up.products(&host, 0));
            let (mut want, mut limits) = (Vec::new(), Vec::new());
            for (g, u) in gates.into_iter().zip(ups) {
                let (off_g, off_u) = (allowed(g, unit, true), allowed(u, unit, true));
                let gated = act(activation, g.0);
                want.push(gated * u.0);
                limits.push(
                    unit * (gated * u.0).abs()
                        + (ACT_SLOPE * off_g + F32_SUMS) * (u.0.abs() + off_u)
                        + gated.abs() * off_u,
                );
            }
            check(&case, &got, &want, &limits)?;
        }
    }
    Ok(())
}

fn fused_qkv_matches_the_exact_products() -> Result<()> {
    let device = Device::new_metal(0)?;
    for (seed, (bits, group, dtype, unit)) in (0..).step_by(100).zip(combinations()) {
        let cols = 3 * group as usize;
        let layer =
            |out: usize, seed| Exact::new((bits, group), dtype, &[out, cols], None, &device, seed);
        let (q, k, v) = (
            layer(96, seed)?,
            layer(32, seed + 10)?,
            layer(64, seed + 20)?,
        );
        // whole tiles and partial ones
        for lead in [[1, 32], [2, 9]] {
            let x = activations(&[lead[0], lead[1], cols], dtype, &device, seed + 50)?;
            let host = wide(&x)?;
            let Some(got) = try_fused_qkv_metal(&x, &*q.layer, &*k.layer, &*v.layer)? else {
                inference_tensor::bail!("{bits:?} by {group:?} {dtype:?}: not fused");
            };
            for (name, got, exact) in [("q", got.0, &q), ("k", got.1, &k), ("v", got.2, &v)] {
                let case = format!("{name} of {bits:?} by {group:?} {dtype:?}, {lead:?} rows");
                assert_eq!(got.dims(), [lead[0], lead[1], exact.rows], "{case}");
                check_products(&case, &got, &exact.products(&host, 0), unit, true)?;
            }
        }
    }
    Ok(())
}

fn fused_paths_leave_tracked_and_mixed_layers_alone() -> Result<()> {
    let device = Device::new_metal(0)?;
    let quant = (AfqBits::Four, AfqGroupSize::Low);
    let layer = || Exact::new(quant, DType::F32, &[32, 96], None, &device, 1);
    let (a, b) = (layer()?.layer, layer()?.layer);
    let x = activations(&[1, 20, 96], DType::F32, &device, 7)?;
    let fused = |x: &Tensor| -> Result<(bool, bool)> {
        Ok((
            try_fused_gate_up_metal(x, &*a, &*b, GluActivationType::Silu)?.is_some(),
            try_fused_qkv_metal(x, &*a, &*b, &*b)?.is_some(),
        ))
    };
    assert_eq!(fused(&x)?, (true, true));
    // the kernels read the scales as the activations' dtype
    assert_eq!(fused(&x.to_dtype(DType::BF16)?)?, (false, false));
    // a fused product would skip the statistics
    b.begin_track_stats()?;
    assert_eq!(fused(&x)?, (false, false));
    Ok(())
}

fn weights_decode_to_their_codes() -> Result<()> {
    let device = Device::new_metal(0)?;
    for bits in BITS {
        for group in GROUPS {
            for (dtype, unit) in DTYPES {
                let case = format!("{bits:?} by {group:?} {dtype:?}");
                let exact = Exact::new((bits, group), dtype, &[7, 384], None, &device, 3)?;
                // the scaled code's rounding and the sum's
                let limits: Vec<f64> = exact.size.iter().map(|s| 2.0 * unit * s).collect();
                let got = exact.layer.dequantize_w()?;
                check(&case, &got, &exact.weight, &limits)?;

                let ids = [6u32, 0, 3];
                let rows = Tensor::from_vec(vec![1u32, 6, 0, 3], 4, &device)?.narrow(0, 1, 3)?;
                let got = exact.layer.embedding_forward(&rows, dtype)?;
                let pick = |v: &[f64]| -> Vec<f64> {
                    let row = |&id: &u32| v[id as usize * 384..][..384].to_vec();
                    ids.iter().flat_map(row).collect()
                };
                check(&case, &got, &pick(&exact.weight), &pick(&limits))?;
            }
        }
    }
    Ok(())
}

fn quantizing_is_as_close_as_on_the_cpu() -> Result<()> {
    // Metal anchors a group's levels at its largest value, the CPU at its smallest
    const FACTOR: f64 = 1.1;
    let device = Device::new_metal(0)?;
    let mut worse = Vec::new();
    for bits in BITS {
        for group in GROUPS {
            for (dtype, _) in DTYPES {
                let w = activations(&[33, 384], dtype, &Device::Cpu, 11)?;
                // a group of zeros has no span to scale by
                let zeros = w.narrow(0, 0, 1)?.zeros_like()?;
                let w = Tensor::cat(&[&w, &zeros], 0)?;
                let dense = wide(&w)?;
                let distance = |device: &Device| -> Result<f64> {
                    let (q, scales, biases) =
                        ops::afq_quantize_op(&w.to_device(device)?, group, bits)?;
                    let layer = AfqLayer::from_parts(
                        q.to_device(&Device::Cpu)?,
                        scales.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
                        biases.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
                        None,
                        bits,
                        group,
                    );
                    let own = wide(&layer.dequantize_w()?)?;
                    let square = own.iter().zip(&dense).map(|(a, b)| (a - b).powi(2));
                    Ok((square.sum::<f64>() / dense.len() as f64).sqrt())
                };
                let (metal, cpu) = (distance(&device)?, distance(&Device::Cpu)?);
                if metal.is_nan() || metal > FACTOR * cpu {
                    worse.push(format!(
                        "{bits:?} by {group:?} {dtype:?}: {metal} for {cpu}"
                    ));
                }
            }
        }
    }
    assert!(worse.is_empty(), "{worse:#?}");
    Ok(())
}
