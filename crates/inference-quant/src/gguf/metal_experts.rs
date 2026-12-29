//! A mixture's routes over a stack of GGUF experts on Metal, read from the blocks.

use inference_tensor::quantized::QTensor;
use inference_tensor::{
    DType, MetalStorage, Result, Shape, Storage, Tensor, backend::BackendStorage,
};

use crate::metal_kernels::{
    GgufExpertRoutes, GgufExperts, Kernels, call_gguf_experts_mm, call_gguf_experts_mv,
    gguf_expert_tile_sizes, supports_gguf_experts, supports_gguf_experts_mm,
    supports_gguf_experts_mv,
};

// mean routes an expert from which decoding its blocks once for them beats a matvec a route
const GROUPED_MIN_ROUTES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Kernel {
    PerRoute,
    Grouped,
}

/// Each route's product with its expert of an `(experts, rows, cols)` stack: `x` is `(tokens, 1 or k, cols)`, `ids`
/// `(tokens, k)`, the output `(tokens, k, rows)` in f32. `None` where no kernel decodes the stack's type.
pub(super) fn expert_products(
    stack: &QTensor,
    x: &Tensor,
    ids: &Tensor,
    kernel: Option<Kernel>,
) -> Result<Option<Tensor>> {
    let (experts, rows, cols) = stack.shape().dims3()?;
    let (tokens, xs_per_token, x_cols) = x.dims3()?;
    let (_, per_token) = ids.dims2()?;
    let Some(blocks) = stack.metal_storage() else {
        return Ok(None);
    };
    let ty = blocks.kernel_dtype();
    let count = tokens * per_token;
    if !supports_gguf_experts(ty) || count == 0 {
        return Ok(None);
    }
    if x_cols != cols {
        inference_tensor::bail!("experts of {cols} columns got rows of {x_cols}");
    }
    let x = x.to_dtype(DType::F32)?.contiguous()?;
    let ids = ids.to_dtype(DType::U32)?.contiguous()?;
    let ((x_storage, x_layout), (id_storage, id_layout)) =
        (x.storage_and_layout(), ids.storage_and_layout());
    let (Storage::Metal(x_storage), Storage::Metal(id_storage)) = (&*x_storage, &*id_storage)
    else {
        inference_tensor::bail!("{ty:?} experts on Metal need their rows and ids there");
    };
    let device = x_storage.device().clone();
    let w = GgufExperts {
        ty,
        blocks: blocks.buffer(),
        experts,
        rows,
        cols,
        row_bytes: cols / ty.block_size() * ty.type_size(),
    };
    let routes = GgufExpertRoutes {
        x: (
            x_storage.buffer(),
            x_layout.start_offset() * DType::F32.size_in_bytes(),
        ),
        xs_per_token,
        ids: (
            id_storage.buffer(),
            id_layout.start_offset() * DType::U32.size_in_bytes(),
        ),
        tokens,
        per_token,
    };
    let per_route = supports_gguf_experts_mv(ty, rows);
    let grouped = supports_gguf_experts_mm(device.device(), Kernels::global(), experts)
        .map_err(inference_tensor::Error::wrap)?;
    let kernel = match (per_route, grouped) {
        (true, true) => kernel.unwrap_or(if count < GROUPED_MIN_ROUTES * experts {
            Kernel::PerRoute
        } else {
            Kernel::Grouped
        }),
        (true, false) => Kernel::PerRoute,
        (false, true) => Kernel::Grouped,
        (false, false) => return Ok(None),
    };
    let out = device.new_buffer(count * rows, DType::F32, "gguf-experts")?;
    match kernel {
        Kernel::PerRoute => {
            let encoder = device.command_encoder()?;
            encoder.set_label("gguf-experts");
            call_gguf_experts_mv(
                device.device(),
                &encoder,
                device.kernels(),
                &w,
                &routes,
                &out,
            )
        }
        Kernel::Grouped => {
            let (sorted, tiles) = gguf_expert_tile_sizes(experts, count);
            let sorted = device.new_buffer(sorted, DType::U32, "gguf-expert-routes")?;
            let tiles = device.new_buffer(tiles, DType::U32, "gguf-expert-tiles")?;
            let encoder = device.command_encoder()?;
            encoder.set_label("gguf-experts");
            call_gguf_experts_mm(
                device.device(),
                &encoder,
                Kernels::global(),
                &w,
                &routes,
                &sorted,
                &tiles,
                &out,
            )
        }
    }
    .map_err(inference_tensor::Error::wrap)?;
    Ok(Some(Tensor::from((
        Storage::Metal(MetalStorage::new(out, device, count * rows, DType::F32)),
        Shape::from((tokens, per_token, rows)),
    ))))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use inference_tensor::quantized::{CPU_EXACT_ENV, GgmlDType, QTensor};
    use inference_tensor::{DType, Device, IndexOp, Result, Tensor};

    use super::{Kernel, expert_products};
    use crate::gguf::cpu::qtensor_indexed_moe_forward;

    const TYPES: [GgmlDType; 12] = [
        GgmlDType::Q2K,
        GgmlDType::Q3K,
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::Q8_0,
        GgmlDType::Q4_0,
        GgmlDType::Q4_1,
        GgmlDType::Q5_0,
        GgmlDType::Q5_1,
        GgmlDType::Q8_1,
        GgmlDType::Q8K,
    ];
    const EXPERTS: usize = 6;
    const ROUTES: usize = 3;
    // of the summed term sizes: the grouped kernel's weights are f16
    const TOLERANCE: f32 = 1.5e-4;
    const EXACT_TOLERANCE: f32 = 2e-6;

    #[derive(Clone, Copy, Debug)]
    enum Routing {
        Spread,
        // one expert takes a route of every token, others few or none
        Skewed,
    }

    fn picks(tokens: usize, routing: Routing) -> Vec<u32> {
        let pick = |token: usize, route: usize| match routing {
            Routing::Spread => (token * 5 + token / 4 + route) % EXPERTS,
            Routing::Skewed if route == 0 => 4,
            Routing::Skewed => (token % 7 / 6) * route,
        };
        (0..tokens * ROUTES)
            .map(|j| pick(j / ROUTES, j % ROUTES) as u32)
            .collect()
    }

    // `t` as a view into a larger tensor on `device`, off its start in both the first dimensions
    fn view_of(t: &Tensor, device: &Device) -> Result<Tensor> {
        let (rows, second) = (t.dim(0)?, t.dim(1)?);
        let wide = t.pad_with_zeros(0, 2, 1)?.pad_with_zeros(1, 1, 0)?;
        wide.to_device(device)?
            .narrow(0, 2, rows)?
            .narrow(1, 1, second)
    }

    fn assert_near(got: &Tensor, want: &Tensor, limit: f32, label: &str) -> Result<()> {
        let got = got.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let off = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(off < limit, "{label}: off by {off}, limit {limit}");
        Ok(())
    }

    // one test: the variable is read once a process
    #[test]
    fn metal_experts_run_from_their_blocks() -> Result<()> {
        unsafe { std::env::set_var(CPU_EXACT_ENV, "1") };
        let (host, metal) = (Device::Cpu, Device::new_metal(0)?);
        for dtype in TYPES {
            // whole groups of rows for the matvec, then not
            for (rows, cols) in [(64, 512), (136, 256), (70, 768), (7, 256)] {
                let w = Tensor::randn(0f32, 1., (EXPERTS, rows, cols), &host)?;
                let on_host = Arc::new(QTensor::quantize(&w, dtype)?);
                let dense = on_host.dequantize(&host)?;
                let stack = Arc::new(QTensor::quantize_onto(&w, dtype, &metal)?);
                for (tokens, routing, per) in [
                    (1, Routing::Spread, 1),
                    (1, Routing::Spread, ROUTES),
                    (9, Routing::Skewed, 1),
                    (40, Routing::Spread, ROUTES),
                    (150, Routing::Skewed, ROUTES),
                    (150, Routing::Skewed, 1),
                ] {
                    let label = format!("{dtype:?} {rows}x{cols}, {tokens} {routing:?} x{per}");
                    let picks = picks(tokens, routing);
                    let x = Tensor::randn(0f32, 1., (tokens, per, cols), &host)?;
                    let products = |x: &Tensor, dense: &Tensor| {
                        let rows_of = (0..tokens * ROUTES)
                            .map(|j| {
                                let row = x.i(j / ROUTES)?.narrow(0, j % ROUTES % per, 1)?;
                                row.matmul(&dense.get(picks[j] as usize)?.t()?)
                            })
                            .collect::<Result<Vec<_>>>()?;
                        Tensor::cat(&rows_of, 0)?.reshape((tokens, ROUTES, rows))
                    };
                    let want = products(&x, &dense)?;
                    let terms = products(&x.abs()?, &dense.abs()?)?.max_all()?;
                    let terms = terms.to_scalar::<f32>()?;
                    let ids = Tensor::from_vec(picks, (tokens, ROUTES), &host)?;
                    let exact = qtensor_indexed_moe_forward(&on_host, &x, &ids)?;
                    assert_near(&exact, &want, EXACT_TOLERANCE * terms, &label)?;

                    let on_metal = (x.to_device(&metal)?, ids.to_device(&metal)?);
                    let views = (view_of(&x, &metal)?, view_of(&ids, &metal)?);
                    for (x, ids) in [&on_metal, &views] {
                        for kernel in [None, Some(Kernel::PerRoute), Some(Kernel::Grouped)] {
                            let got = expert_products(&stack, x, ids, kernel)?
                                .unwrap_or_else(|| panic!("{label} has no kernel"));
                            assert_eq!(got.dims(), &[tokens, ROUTES, rows]);
                            assert_near(
                                &got,
                                &want,
                                TOLERANCE * terms,
                                &format!("{label} {kernel:?}"),
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // the shapes and dtypes the experts call with
    #[test]
    fn metal_gathers_keep_the_shape_and_dtype() -> Result<()> {
        const DIMS: (usize, usize) = (64, 256);
        const BATCH: (usize, usize) = (2, 20);
        let (host, metal) = (Device::Cpu, Device::new_metal(0)?);
        let ((rows, cols), (b, s)) = (DIMS, BATCH);
        let w = Tensor::randn(0f32, 1., (EXPERTS, rows, cols), &host)?;
        let stack = Arc::new(QTensor::quantize_onto(&w, GgmlDType::Q4K, &metal)?);
        let ids = Tensor::from_vec(picks(b * s, Routing::Spread), (b, s, ROUTES), &metal)?;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for (per, dims) in [
                (1, vec![b, s, 1, 1, cols]),
                (ROUTES, vec![b, s, ROUTES, cols]),
            ] {
                let x = Tensor::randn(0f32, 1., (b * s, per, cols), &metal)?.to_dtype(dtype)?;
                let flat_ids = ids.reshape((b * s, ROUTES))?;
                let want = expert_products(&stack, &x, &flat_ids, None)?.expect("a kernel");
                let got = qtensor_indexed_moe_forward(&stack, &x.reshape(dims)?, &ids)?;
                assert_eq!(
                    (got.dtype(), got.dims()),
                    (dtype, &[b, s, ROUTES, rows][..])
                );
                let off = (got.reshape(want.shape())? - want.to_dtype(dtype)?)?;
                let off = off.to_dtype(DType::F32)?.abs()?.max_all()?;
                assert_eq!(
                    off.to_scalar::<f32>()?,
                    0.0,
                    "{dtype:?}, {per} rows a token"
                );
            }
        }
        Ok(())
    }

    // milliseconds a call by kernel over token counts, for `GROUPED_MIN_ROUTES`
    #[test]
    #[ignore = "a benchmark"]
    fn metal_expert_kernel_times() -> Result<()> {
        const SHAPES: [(usize, usize, usize); 2] = [(64, 1024, 2048), (256, 512, 2048)];
        const PER_TOKEN: usize = 8;
        const CALLS: usize = 20;
        let metal = Device::new_metal(0)?;
        for (experts, rows, cols) in SHAPES {
            let w = Tensor::randn(0f32, 1., (experts, rows, cols), &Device::Cpu)?;
            for dtype in [GgmlDType::Q3K, GgmlDType::Q4K, GgmlDType::Q6K] {
                let stack = QTensor::quantize_onto(&w, dtype, &metal)?;
                for tokens in [1usize, 8, 16, 32, 64, 128, 256, 512] {
                    let x = Tensor::randn(0f32, 1., (tokens, 1, cols), &metal)?;
                    let (_, ids) = Tensor::rand(0f32, 1., (tokens, experts), &Device::Cpu)?
                        .sort_last_dim(true)?;
                    let ids = ids
                        .narrow(1, 0, PER_TOKEN)?
                        .contiguous()?
                        .to_device(&metal)?;
                    let mut line = format!("{experts} {dtype:?} {tokens:>5} tokens:");
                    for kernel in [Kernel::PerRoute, Kernel::Grouped] {
                        let mut best = f64::INFINITY;
                        for _ in 0..3 {
                            metal.synchronize()?;
                            let start = std::time::Instant::now();
                            for _ in 0..CALLS {
                                expert_products(&stack, &x, &ids, Some(kernel))?.expect("a kernel");
                            }
                            metal.synchronize()?;
                            best = best.min(start.elapsed().as_secs_f64() * 1e3 / CALLS as f64);
                        }
                        line += &format!("  {kernel:?} {best:.3} ms");
                    }
                    println!("{line}");
                }
            }
        }
        Ok(())
    }
}
