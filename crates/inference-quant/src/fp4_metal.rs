//! NVFP4 and MXFP4 products on Metal, from a checkpoint's tensors or llama.cpp's blocks.

use inference_tensor::{
    D, DType, Layout, MetalStorage, Result, Shape, Storage, StorageRef, Tensor,
    backend::BackendStorage,
};

use crate::metal_kernels::{
    Fp4Format, Fp4Inputs, Fp4Layout, Fp4Weight, Kernels, call_fp4_mm, call_fp4_mv,
    call_nvfp4_round_inputs, gguf_expert_tile_sizes, supports_gguf_experts_mm,
};

// inputs from which decoding a weight once for up to 32 of them beats once for every 4
const TILED_MIN_INPUTS: usize = 13;
// routes from which it beats a matvec each, as a mean over the experts
const TILED_MIN_ROUTES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kernel {
    Matvec,
    Tiled,
}

/// The tensors a weight's codes and block scales are in.
#[derive(Clone, Copy)]
pub(crate) enum Codes<'a> {
    /// llama.cpp's blocks, as flat U8.
    Gguf(&'a Tensor),
    /// `[.., rows, cols / 2]` U8, and `[.., rows, cols / 16]` F8E4M3 or for MXFP4 `[.., rows, cols / 32]` U8.
    Parts {
        weight: &'a Tensor,
        scales: &'a Tensor,
    },
}

/// `experts` matrices (1 for a dense layer) and what their products take, in f32, before they round to the input's
/// dtype.
#[derive(Clone, Copy)]
pub(crate) struct Weight<'a> {
    pub format: Fp4Format,
    pub codes: Codes<'a>,
    /// experts, rows and columns
    pub dims: (usize, usize, usize),
    pub scale: f32,
    /// F32, one a row of every expert or one an expert
    pub scales: Option<&'a Tensor>,
    /// one a row of every expert
    pub bias: Option<&'a Tensor>,
    /// F32, one or one an expert: rounds the inputs to FP4 (W4A4)
    pub input_scales: Option<&'a Tensor>,
}

struct Held<'a>(StorageRef<'a>, &'a Layout);

impl<'a> Held<'a> {
    fn new(t: &'a Tensor) -> Self {
        let (storage, layout) = t.storage_and_layout();
        Self(storage, layout)
    }

    fn metal(&self) -> Result<&MetalStorage> {
        match &*self.0 {
            Storage::Metal(storage) => Ok(storage),
            _ => inference_tensor::bail!("FP4 products on Metal need their tensors there"),
        }
    }

    fn buffer(&self) -> Result<(&candle_metal_kernels::metal::Buffer, usize)> {
        let storage = self.metal()?;
        let offset = self.1.start_offset() * storage.dtype().size_in_bytes();
        Ok((storage.buffer(), offset))
    }
}

fn flat_f32(t: Option<&Tensor>) -> Result<Option<Tensor>> {
    t.map(|t| t.flatten_all()?.to_dtype(DType::F32)?.contiguous())
        .transpose()
}

/// `x` `(.., cols)` by a dense weight, in `x`'s dtype.
pub(crate) fn matmul(w: &Weight, x: &Tensor) -> Result<Tensor> {
    if w.dims.0 != 1 {
        inference_tensor::bail!("{} stacked FP4 experts need each input's routes", w.dims.0);
    }
    let mut dims = x.dims().to_vec();
    match dims.last_mut() {
        Some(last) if *last == w.dims.2 => *last = w.dims.1,
        _ => inference_tensor::bail!("FP4 weight of {} columns got inputs {dims:?}", w.dims.2),
    }
    let count = x.elem_count() / w.dims.2;
    products(w, &x.reshape((count, w.dims.2))?, None, 1, None)?.reshape(dims)
}

/// Each route's product with its expert, `(tokens, k, rows)` in `x`'s dtype: `x` is `(tokens, 1 or k, cols)` and `ids`
/// `(tokens, k)`.
pub(crate) fn gather(w: &Weight, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
    let (tokens, k) = ids.dims2()?;
    let (inputs, per_token, cols) = x.dims3()?;
    if inputs != tokens || (per_token != 1 && per_token != k) || cols != w.dims.2 {
        inference_tensor::bail!(
            "FP4 experts of {} columns got inputs {:?} for ids {:?}",
            w.dims.2,
            x.dims(),
            ids.dims()
        );
    }
    let x = x.reshape((tokens * per_token, cols))?;
    products(w, &x, Some(ids), k / per_token, None)?.reshape((tokens, k, w.dims.1))
}

fn products(
    w: &Weight,
    x: &Tensor,
    ids: Option<&Tensor>,
    per_input: usize,
    kernel: Option<Kernel>,
) -> Result<Tensor> {
    let (experts, rows, cols) = w.dims;
    let ids = ids
        .map(|ids| ids.flatten_all()?.to_dtype(DType::U32)?.contiguous())
        .transpose()?;
    if let Some(globals) = w.input_scales {
        let rounded = round_inputs(x, globals, ids.as_ref(), per_input)?;
        let w = Weight {
            input_scales: None,
            ..*w
        };
        return products(&w, &rounded, ids.as_ref(), 1, kernel)?.to_dtype(x.dtype());
    }
    let count = ids.as_ref().map_or(x.dim(0)?, Tensor::elem_count);
    let dtype = x.dtype();
    if count == 0 {
        return Tensor::zeros((0, rows), dtype, x.device());
    }
    let x = x.contiguous()?;
    let (scales, bias) = (flat_f32(w.scales)?, flat_f32(w.bias)?);
    let (codes, block_scales) = match w.codes {
        Codes::Gguf(blocks) => (blocks.contiguous()?, None),
        Codes::Parts { weight, scales } => (weight.contiguous()?, Some(scales.contiguous()?)),
    };
    let (codes, block_scales) = (Held::new(&codes), block_scales.as_ref().map(Held::new));
    let held = Held::new(&x);
    let device = held.metal()?.device().clone();
    let held_ids = ids.as_ref().map(Held::new);
    let held_scales = scales.as_ref().map(Held::new);
    let held_bias = bias.as_ref().map(Held::new);
    let strides = if scales
        .as_ref()
        .is_some_and(|s| s.elem_count() == experts * rows)
    {
        [rows, 1]
    } else {
        [1, 0]
    };
    let weight = Fp4Weight {
        format: w.format,
        layout: match &block_scales {
            None => Fp4Layout::Gguf(codes.buffer()?),
            Some(scales) => Fp4Layout::Parts {
                codes: codes.buffer()?,
                scales: scales.buffer()?,
            },
        },
        experts,
        rows,
        cols,
        scale: w.scale,
        row_scales: match &held_scales {
            Some(scales) => Some((scales.buffer()?, strides)),
            None => None,
        },
        bias: held_bias.as_ref().map(Held::buffer).transpose()?,
    };
    let inputs = Fp4Inputs {
        x: held.buffer()?,
        dtype,
        count,
        per_input,
        ids: held_ids.as_ref().map(Held::buffer).transpose()?,
    };
    let kernels = Kernels::global();
    let (min, tiles) = match inputs.ids {
        None => (TILED_MIN_INPUTS, true),
        Some(_) => (
            TILED_MIN_ROUTES * experts,
            supports_gguf_experts_mm(device.device(), kernels, experts)
                .map_err(inference_tensor::Error::wrap)?,
        ),
    };
    let kernel = match kernel {
        Some(kernel) => kernel,
        None if tiles && count >= min => Kernel::Tiled,
        None => Kernel::Matvec,
    };
    let out = device.new_buffer(count * rows, dtype, "fp4")?;
    let scratch = match (kernel, &inputs.ids) {
        (Kernel::Tiled, Some(_)) => {
            let (sorted, tiles) = gguf_expert_tile_sizes(experts, count);
            Some((
                device.new_buffer(sorted, DType::U32, "fp4-routes")?,
                device.new_buffer(tiles, DType::U32, "fp4-tiles")?,
            ))
        }
        _ => None,
    };
    let encoder = device.command_encoder()?;
    encoder.set_label("fp4");
    match kernel {
        Kernel::Matvec => call_fp4_mv(device.device(), &encoder, kernels, &weight, &inputs, &out),
        Kernel::Tiled => call_fp4_mm(
            device.device(),
            &encoder,
            kernels,
            &weight,
            &inputs,
            scratch
                .as_ref()
                .map(|(sorted, tiles)| (&**sorted, &**tiles)),
            &out,
        ),
    }
    .map_err(inference_tensor::Error::wrap)?;
    drop(encoder);
    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out, device, count * rows, dtype)),
        Shape::from((count, rows)),
    )))
}

// the inputs as W4A4 rounds them, in f32: `(inputs, cols)`, or a row for every route, as each expert has its own scale
fn round_inputs(
    x: &Tensor,
    globals: &Tensor,
    ids: Option<&Tensor>,
    per_input: usize,
) -> Result<Tensor> {
    let cols = x.dim(D::Minus1)?;
    let count = ids.map_or(x.dim(0)?, Tensor::elem_count);
    let (x, globals) = (x.contiguous()?, globals.contiguous()?);
    let (held, held_globals) = (Held::new(&x), Held::new(&globals));
    let held_ids = ids.map(Held::new);
    let device = held.metal()?.device().clone();
    let out = device.new_buffer(count * cols, DType::F32, "nvfp4-inputs")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("nvfp4-inputs");
    call_nvfp4_round_inputs(
        device.device(),
        &encoder,
        Kernels::global(),
        &Fp4Inputs {
            x: held.buffer()?,
            dtype: x.dtype(),
            count,
            per_input,
            ids: held_ids.as_ref().map(Held::buffer).transpose()?,
        },
        cols,
        held_globals.buffer()?,
        &out,
    )
    .map_err(inference_tensor::Error::wrap)?;
    drop(encoder);
    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out, device, count * cols, DType::F32)),
        Shape::from((count, cols)),
    )))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use float8::F8E4M3;
    use inference_tensor::quantized::CPU_EXACT_ENV;
    use inference_tensor::{DType, Device, IndexOp, Result, Tensor};

    use super::{Kernel, TILED_MIN_INPUTS, products};
    use crate::gguf::kernel::GgufType;
    use crate::gguf::raw::{GgufRawMatMul, RawGgufTensor};
    use crate::{MXFP4Layer, Nvfp4ActivationMode, Nvfp4Layer, Nvfp4LayerParts, QuantMethod};

    const EXPERTS: usize = 5;
    const ROUTES: usize = 3;
    const DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::BF16];
    const KERNELS: [Option<Kernel>; 3] = [None, Some(Kernel::Matvec), Some(Kernel::Tiled)];
    // E4M3's bytes from zero through its subnormals to 448, its largest
    const SCALE_BYTES: usize = 0x7F;
    // F32 sums in another order, of their terms' summed sizes
    const TOLERANCE: f32 = 2e-6;

    fn bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as u8
            })
            .collect()
    }

    fn global(i: usize) -> f32 {
        1e-4 * (1.0 + (i % 11) as f32 / 7.0)
    }

    #[derive(Clone, Copy, Debug)]
    struct Shape {
        experts: Option<usize>,
        rows: usize,
        cols: usize,
    }

    impl Shape {
        fn dims(self, last: usize) -> Vec<usize> {
            self.experts.into_iter().chain([self.rows, last]).collect()
        }

        fn count(self) -> usize {
            self.experts.unwrap_or(1) * self.rows
        }
    }

    fn bias(shape: Shape, dtype: DType) -> Result<Tensor> {
        let dims = shape.experts.into_iter().chain([shape.rows]);
        Tensor::randn(0f32, 1., dims.collect::<Vec<_>>(), &Device::Cpu)?.to_dtype(dtype)
    }

    fn checkpoint_layer(
        shape: Shape,
        biased: bool,
        rounds_inputs: bool,
        dtype: DType,
    ) -> Result<Nvfp4Layer> {
        let host = &Device::Cpu;
        let count = shape.count();
        let scales = bytes(count * shape.cols / 16, 5)
            .into_iter()
            .map(|b| F8E4M3::from_bits((usize::from(b) % SCALE_BYTES) as u8))
            .collect::<Vec<_>>();
        let input_scale = match shape.experts {
            Some(experts) => Tensor::from_vec(
                (0..experts).map(|e| 0.003 + 0.001 * e as f32).collect(),
                experts,
                host,
            )?,
            None => Tensor::new(0.004f32, host)?,
        };
        Nvfp4Layer::from_parts(Nvfp4LayerParts {
            weight: Tensor::from_vec(
                bytes(count * shape.cols / 2, 3),
                shape.dims(shape.cols / 2),
                host,
            )?,
            scales: Tensor::from_vec(scales, shape.dims(shape.cols / 16), host)?,
            global_scales: Tensor::from_vec(
                (0..count).map(global).collect(),
                shape.dims(1)[..shape.dims(1).len() - 1].to_vec(),
                host,
            )?,
            input_scale: rounds_inputs.then_some(input_scale),
            activation: if rounds_inputs {
                Nvfp4ActivationMode::DynamicBlock
            } else {
                Nvfp4ActivationMode::None
            },
            bias: biased.then(|| bias(shape, dtype)).transpose()?,
            dtype,
        })
    }

    // the blocks a GGUF holds, under a scale a row, an expert or a tensor
    fn gguf_layer(shape: Shape, biased: bool, scales: usize) -> Result<GgufRawMatMul> {
        let host = &Device::Cpu;
        let ty = GgufType::Nvfp4;
        let mut blocks = bytes(shape.count() * shape.cols / 64 * ty.type_size(), 7);
        for block in blocks.chunks_exact_mut(ty.type_size()) {
            for scale in &mut block[..4] {
                *scale = (usize::from(*scale) % SCALE_BYTES) as u8;
            }
        }
        let raw = RawGgufTensor::new(ty, &shape.dims(shape.cols), blocks, host)?;
        let bias = biased.then(|| bias(shape, DType::F32)).transpose()?;
        let layer = GgufRawMatMul::new(raw, bias);
        let of = |n: usize| (0..n).map(global).collect::<Vec<_>>();
        Ok(match (scales, shape.experts) {
            (0, _) => layer.with_output_scale(Some(global(3))),
            (1, Some(e)) => layer.with_expert_scales(Some(Tensor::from_vec(of(e), e, host)?)),
            (_, Some(e)) => layer.with_expert_scales(Some(Tensor::from_vec(
                of(shape.count()),
                (e, shape.rows),
                host,
            )?)),
            (_, None) => {
                layer.with_row_scales(Some(Tensor::from_vec(of(shape.rows), shape.rows, host)?))
            }
        })
    }

    // the same values as a GGUF's blocks, whose exact CPU products both are held to, and as a checkpoint's tensors
    fn mxfp4_layers(
        shape: Shape,
        biased: bool,
    ) -> Result<(Arc<dyn QuantMethod>, Arc<dyn QuantMethod>)> {
        // 2^-24 to 2, which half cannot hold for every code
        const SCALE_BYTES: std::ops::RangeInclusive<u8> = 103..=128;
        let ty = GgufType::Mxfp4;
        let mut blocks = bytes(shape.count() * shape.cols / 32 * ty.type_size(), 7);
        for block in blocks.chunks_exact_mut(ty.type_size()) {
            block[0] = SCALE_BYTES.start() + block[0] % SCALE_BYTES.len() as u8;
        }
        let bias = biased.then(|| bias(shape, DType::F32)).transpose()?;
        let dims = shape.dims(shape.cols);
        let checkpoint = MXFP4Layer::from_gguf_blocks(&blocks, &dims, bias.clone())?;
        let raw = RawGgufTensor::new(ty, &dims, blocks, &Device::Cpu)?;
        Ok((
            Arc::new(GgufRawMatMul::new(raw, bias)),
            Arc::new(checkpoint),
        ))
    }

    fn on_metal(layer: &Arc<dyn QuantMethod>, metal: &Device) -> Result<Arc<dyn QuantMethod>> {
        layer.clone().apply_isq(
            None,
            metal.clone(),
            &std::sync::atomic::AtomicUsize::new(0),
            None,
            crate::QuantizeOntoGuard::new(),
        )
    }

    /// The largest error past the output's own rounding, over the products' summed term sizes.
    fn error(got: &Tensor, want: &Tensor, terms: &Tensor) -> Result<f32> {
        let half_ulps = match got.dtype() {
            DType::F16 => 2f32.powi(-10),
            DType::BF16 => 2f32.powi(-7),
            _ => 0.0,
        };
        let floats = |t: &Tensor| {
            t.to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let (got, want, terms) = (floats(got)?, floats(want)?, floats(terms)?);
        assert_eq!((got.len(), want.len()), (terms.len(), terms.len()));
        let mut worst = 0f32;
        for ((g, w), t) in got.iter().zip(&want).zip(&terms) {
            assert!(g.is_finite() && w.is_finite(), "{g} for {w}");
            worst = worst.max(((g - w).abs() - half_ulps * w.abs()).max(0.0) / t);
        }
        Ok(worst)
    }

    // large enough that F16 sums of the unscaled products overflow, as a 16-bit intermediate would
    fn inputs(rows: usize, cols: usize) -> Result<Tensor> {
        Tensor::randn(0f32, 30., (rows, cols), &Device::Cpu)
    }

    // `on_gpu` against its weight on the host, `layer`
    fn check_dense(
        layer: &dyn QuantMethod,
        on_gpu: &dyn QuantMethod,
        metal: &Device,
        label: &str,
    ) -> Result<()> {
        let dims = layer.weight_dims().expect("a weight");
        let (rows, cols) = (dims[0], dims[1]);
        let sizes = layer.dequantize_w()?.to_dtype(DType::F32)?.abs()?;
        for dtype in DTYPES {
            for count in [1, 2, 3, 8, 13, 33, 70] {
                let x = inputs(count, cols)?.to_dtype(dtype)?;
                let want = layer.forward(&x)?;
                let terms = x.to_dtype(DType::F32)?.abs()?.matmul(&sizes.t()?)?;
                let terms = (terms + 1.0)?;
                // a view off its buffer's start
                let wide = x.pad_with_zeros(0, 2, 1)?.to_device(metal)?;
                let got = on_gpu.forward(&wide.narrow(0, 2, count)?.unsqueeze(1)?)?;
                assert_eq!((got.dtype(), got.dims()), (dtype, &[count, 1, rows][..]));
                let off = error(&got, &want, &terms)?;
                assert!(off <= TOLERANCE, "{label} {dtype:?} x{count}: off by {off}");
            }
        }
        Ok(())
    }

    // one test: the variable is read once a process
    #[test]
    fn metal_products_match_the_exact_cpu() -> Result<()> {
        unsafe { std::env::set_var(CPU_EXACT_ENV, "1") };
        let metal = Device::new_metal(0)?;
        for (rows, cols) in [(1, 64), (7, 192), (70, 1088), (136, 512)] {
            let shape = Shape {
                experts: None,
                rows,
                cols,
            };
            for (biased, scales) in [(false, 0), (true, 0), (false, 1), (true, 1)] {
                let layer: Arc<dyn QuantMethod> = Arc::new(gguf_layer(shape, biased, scales)?);
                let label = format!("{shape:?} {biased} {scales}");
                check_dense(&*layer, &*on_metal(&layer, &metal)?, &metal, &label)?;
            }
        }
        // a checkpoint's widths need only be whole groups of 16
        for (rows, cols) in [(1, 16), (3, 48), (70, 1040), (136, 512)] {
            let shape = Shape {
                experts: None,
                rows,
                cols,
            };
            for (biased, rounds) in [(false, false), (true, false), (false, true), (true, true)] {
                let layer = checkpoint_layer(shape, biased, rounds, DType::F32)?;
                let layer: Arc<dyn QuantMethod> = Arc::new(layer);
                let label = format!("{shape:?} bias {biased}, W4A4 {rounds}");
                check_dense(&*layer, &*on_metal(&layer, &metal)?, &metal, &label)?;
            }
        }
        for (rows, cols) in [(1, 32), (7, 96), (70, 1056), (136, 512)] {
            let shape = Shape {
                experts: None,
                rows,
                cols,
            };
            for biased in [false, true] {
                let (gguf, checkpoint) = mxfp4_layers(shape, biased)?;
                for (layer, name) in [(&gguf, "GGUF"), (&checkpoint, "checkpoint")] {
                    let label = format!("MXFP4 {name} {shape:?} bias {biased}");
                    check_dense(&*gguf, &*on_metal(layer, &metal)?, &metal, &label)?;
                }
            }
        }
        experts_match_the_exact_cpu(&metal)
    }

    fn experts_match_the_exact_cpu(metal: &Device) -> Result<()> {
        for (rows, cols) in [(1, 64), (70, 192), (136, 576)] {
            let shape = Shape {
                experts: Some(EXPERTS),
                rows,
                cols,
            };
            let narrow = Shape {
                cols: cols - 16,
                ..shape
            };
            let (mxfp4_gguf, mxfp4_checkpoint) = mxfp4_layers(shape, true)?;
            let layers: [Arc<dyn QuantMethod>; 6] = [
                Arc::new(gguf_layer(shape, false, 0)?),
                Arc::new(gguf_layer(shape, false, 1)?),
                Arc::new(gguf_layer(shape, true, 2)?),
                Arc::new(checkpoint_layer(shape, false, false, DType::F32)?),
                Arc::new(checkpoint_layer(narrow, true, false, DType::F32)?),
                Arc::new(checkpoint_layer(narrow, false, true, DType::F32)?),
            ];
            let pairs = layers
                .iter()
                .map(|layer| (layer, layer))
                .chain([(&mxfp4_gguf, &mxfp4_gguf), (&mxfp4_gguf, &mxfp4_checkpoint)]);
            for (which, (layer, moved)) in pairs.enumerate() {
                let on_gpu = on_metal(moved, metal)?;
                let cols = layer.weight_dims().expect("a weight")[2];
                let sizes = layer.dequantize_w()?.to_dtype(DType::F32)?.abs()?;
                // few routes and many, one expert taking most of them
                for (tokens, per) in [(1, 1), (2, ROUTES), (40, 1), (90, ROUTES)] {
                    let ids = (0..tokens * ROUTES)
                        .map(|j| if j % 3 == 0 { 4 } else { (j * 5 + j / 4) % EXPERTS } as u32)
                        .collect::<Vec<_>>();
                    let x = inputs(tokens * per, cols)?.reshape((tokens, per, cols))?;
                    let terms = (0..tokens * ROUTES)
                        .map(|j| {
                            let row = x.i((j / ROUTES, j % ROUTES % per))?.abs()?;
                            sizes.i(ids[j] as usize)?.matmul(&row.unsqueeze(1)?)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let terms = (Tensor::cat(&terms, 0)? + 1.0)?;
                    let ids = Tensor::from_vec(ids, (tokens, ROUTES), &Device::Cpu)?;
                    for dtype in DTYPES {
                        let x = x.to_dtype(dtype)?;
                        let want = layer.gather_forward(&x, &ids)?;
                        let got =
                            on_gpu.gather_forward(&x.to_device(metal)?, &ids.to_device(metal)?)?;
                        assert_eq!(
                            (got.dtype(), got.dims()),
                            (dtype, &[tokens, ROUTES, rows][..])
                        );
                        let off = error(&got, &want, &terms)?;
                        assert!(
                            off <= TOLERANCE,
                            "layer {which} {shape:?} {dtype:?} {tokens}x{per}: off by {off}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    // every scale byte with every code comes out as the CPU's value, through both products
    #[test]
    fn metal_decodes_every_scale_and_code() -> Result<()> {
        const SCALES: usize = 256;
        let (host, metal) = (Device::Cpu, Device::new_metal(0)?);
        let codes = [0x10u8, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe].repeat(SCALES);
        let scales = (0..=u8::MAX).map(F8E4M3::from_bits).collect::<Vec<_>>();
        let layer = Nvfp4Layer::from_parts(Nvfp4LayerParts {
            weight: Tensor::from_vec(codes, (SCALES, 8), &host)?,
            scales: Tensor::from_vec(scales, (SCALES, 1), &host)?,
            global_scales: Tensor::ones(SCALES, DType::F32, &host)?,
            input_scale: None,
            activation: Nvfp4ActivationMode::None,
            bias: None,
            dtype: DType::F32,
        })?;
        let want = layer.dequantize_w()?.t()?.flatten_all()?.to_vec1::<f32>()?;
        let layer = Nvfp4Layer::from_parts(Nvfp4LayerParts {
            weight: layer.parts.weight.to_device(&metal)?,
            scales: layer.parts.scales.to_device(&metal)?,
            global_scales: layer.parts.global_scales.to_device(&metal)?,
            ..layer.parts
        })?;
        let blocks = (0..SCALES)
            .flat_map(|s| {
                let group = [0x80u8, 0x91, 0xa2, 0xb3, 0xc4, 0xd5, 0xe6, 0xf7];
                std::iter::repeat_n(s as u8, 4).chain(group.repeat(4))
            })
            .collect::<Vec<_>>();
        let raw = RawGgufTensor::new(GgufType::Nvfp4, &[SCALES, 64], blocks, &host)?;
        let gguf_want = raw.dequantize(&host)?.t()?.flatten_all()?;
        let gguf_want = gguf_want.to_vec1::<f32>()?;
        let gguf_rows = raw.to_device(&metal)?.dequantize(&metal)?.t()?;
        let same = |got: &Tensor, want: &[f32], label: &str| -> Result<()> {
            let got = got.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                let nan = g.is_nan() && w.is_nan();
                assert!(nan || g == w, "{label} scale {}: {g} for {w}", i % SCALES);
            }
            Ok(())
        };
        same(&gguf_rows, &gguf_want, "gguf rows")?;
        let gguf = Arc::new(GgufRawMatMul::new(raw, None)) as Arc<dyn QuantMethod>;
        let gguf = on_metal(&gguf, &metal)?;
        let one_hot = |n: usize| Tensor::eye(n, DType::F32, &metal);
        for kernel in KERNELS {
            let got = products(&layer.metal_weight()?, &one_hot(16)?, None, 1, kernel)?;
            // a NaN weight makes its whole row NaN, so only its presence is compared
            same(&got, &want, &format!("{kernel:?}"))?;
        }
        same(&gguf.forward(&one_hot(64)?)?, &gguf_want, "gguf, tiled")?;
        for i in 0..64 {
            let x = one_hot(64)?.narrow(0, i, 1)?;
            same(
                &gguf.forward(&x)?,
                &gguf_want[SCALES * i..][..SCALES],
                "gguf",
            )?;
        }
        Ok(())
    }

    // every exponent byte with every code, under inputs that reach past F16 and near F32's ends
    #[test]
    fn metal_decodes_every_mxfp4_scale_and_code() -> Result<()> {
        const SCALES: usize = 256;
        const COLS: usize = 32;
        // Metal takes subnormals, weights and products alike, as zero
        const SMALLEST: f32 = f32::MIN_POSITIVE;
        unsafe { std::env::set_var(CPU_EXACT_ENV, "1") };
        let metal = Device::new_metal(0)?;
        // every code twice, in both halves of a byte
        let blocks = (0..=u8::MAX)
            .flat_map(|e| std::iter::once(e).chain((0..16).map(|j| j | ((15 - j) << 4))))
            .collect::<Vec<_>>();
        let dims = [SCALES, COLS];
        let checkpoint = MXFP4Layer::from_gguf_blocks(&blocks, &dims, None)?;
        let raw = RawGgufTensor::new(GgufType::Mxfp4, &dims, blocks, &Device::Cpu)?;
        let gguf: Arc<dyn QuantMethod> = Arc::new(GgufRawMatMul::new(raw, None));
        let checkpoint: Arc<dyn QuantMethod> = Arc::new(checkpoint);
        for (layer, label) in [(gguf, "gguf"), (checkpoint, "checkpoint")] {
            let on_gpu = on_metal(&layer, &metal)?;
            for size in [1.0, 2f32.powi(20), 2f32.powi(-20)] {
                let x = (Tensor::eye(COLS, DType::F32, &Device::Cpu)? * f64::from(size))?;
                let want = layer.forward(&x)?.flatten_all()?.to_vec1::<f32>()?;
                let x = x.to_device(&metal)?;
                let tiled = on_gpu.forward(&x)?;
                let rows = (0..COLS)
                    .map(|i| on_gpu.forward(&x.narrow(0, i, 1)?))
                    .collect::<Result<Vec<_>>>()?;
                for (got, kernel) in [(tiled, "tiled"), (Tensor::cat(&rows, 0)?, "matvec")] {
                    let got = got.flatten_all()?.to_vec1::<f32>()?;
                    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                        let same = g == w || (g.is_nan() && w.is_nan());
                        let flushed = g == 0.0 && w.abs().min(w.abs() / size) < SMALLEST;
                        let (e, col) = (i % SCALES, i / SCALES);
                        assert!(
                            same || flushed,
                            "{label} {kernel}, scale {e} column {col} by {size}: {g} for {w}"
                        );
                    }
                }
            }
        }
        // infinities keep their code's sign, which the zeros beside them above hide: -1, 1 and 0 under E8M0's NaN
        let blocks =
            [0xaau8, 0x22, 0x00].map(|codes| [&[u8::MAX][..], &[codes; COLS / 2]].concat());
        let layer = MXFP4Layer::from_gguf_blocks(&blocks.concat(), &[blocks.len(), COLS], None)?;
        let layer: Arc<dyn QuantMethod> = Arc::new(layer);
        let on_gpu = on_metal(&layer, &metal)?;
        for count in [1, TILED_MIN_INPUTS] {
            let x = Tensor::ones((count, COLS), DType::F32, &metal)?;
            let got = on_gpu.forward(&x)?.to_vec2::<f32>()?;
            for row in got {
                assert_eq!(row[..2], [f32::NEG_INFINITY, f32::INFINITY], "x{count}");
                assert!(row[2].is_nan(), "x{count}: {}", row[2]);
            }
        }
        Ok(())
    }

    // a weight of ones on its diagonal hands back the W4A4 inputs: the CPU's bits, for ties, zeros, tiny and
    // saturating values
    #[test]
    fn metal_rounds_inputs_as_the_cpu() -> Result<()> {
        const COLS: usize = 64;
        const ROWS: usize = 400;
        let (host, metal) = (Device::Cpu, Device::new_metal(0)?);
        let mut codes = vec![0u8; COLS * COLS / 2];
        for i in 0..COLS {
            codes[i * COLS / 2 + i / 2] = 2 << (4 * (i % 2));
        }
        // E4M3's 2^-9 steps to its 448, and past both
        let step = [1e-6f32, 1e-3, 0.0137, 0.25, 1.0, 33.0, 4000.0];
        let mut values = inputs(ROWS, COLS)?.flatten_all()?.to_vec1::<f32>()?;
        for (i, v) in values.iter_mut().enumerate() {
            let group = i / 16;
            *v *= step[group % step.len()];
            match group % 5 {
                0 => *v = (*v * 4.0).round() / 4.0,
                1 if group % 3 == 0 => *v = 0.0,
                _ => (),
            }
        }
        for global in [1.0f32, 0.0137, 3.7] {
            let layer = |device: &Device| {
                Nvfp4Layer::from_parts(Nvfp4LayerParts {
                    weight: Tensor::from_vec(codes.clone(), (COLS, COLS / 2), device)?,
                    scales: Tensor::from_vec(
                        vec![F8E4M3::from_f32(1.0); COLS * COLS / 16],
                        (COLS, COLS / 16),
                        device,
                    )?,
                    global_scales: Tensor::ones(COLS, DType::F32, device)?,
                    input_scale: Some(Tensor::new(global, device)?),
                    activation: Nvfp4ActivationMode::DynamicBlock,
                    bias: None,
                    dtype: DType::F32,
                })
            };
            let (on_host, on_gpu) = (layer(&host)?, layer(&metal)?);
            for dtype in DTYPES {
                let x = Tensor::from_vec(values.clone(), (ROWS, COLS), &host)?.to_dtype(dtype)?;
                let x = x.clamp(-60000f32, 60000f32)?;
                let want = on_host.forward(&x)?.to_dtype(DType::F32)?;
                let got = on_gpu.forward(&x.to_device(&metal)?)?;
                let got = got.to_device(&host)?.to_dtype(DType::F32)?;
                let off = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert_eq!(off, 0.0, "{dtype:?} under {global}");
            }
        }
        Ok(())
    }

    // milliseconds a call, beside Q4_0 at the same shape
    #[test]
    #[ignore = "a benchmark"]
    fn metal_fp4_times() -> Result<()> {
        use inference_tensor::quantized::{GgmlDType, QTensor};
        const CALLS: usize = 20;
        let (host, metal) = (Device::Cpu, Device::new_metal(0)?);
        let best = |f: &dyn Fn() -> Result<Tensor>| -> Result<f64> {
            let mut best = f64::INFINITY;
            for _ in 0..4 {
                metal.synchronize()?;
                let start = std::time::Instant::now();
                for _ in 0..CALLS {
                    f()?;
                }
                metal.synchronize()?;
                best = best.min(start.elapsed().as_secs_f64() * 1e3 / CALLS as f64);
            }
            Ok(best)
        };
        for (experts, rows, cols, per_token) in [(None, 4096, 4096, 1), (Some(64), 1024, 2048, 8)] {
            let shape = Shape {
                experts,
                rows,
                cols,
            };
            let dense = Tensor::randn(0f32, 1., shape.dims(shape.cols), &host)?;
            let q4 = QTensor::quantize_onto(&dense, GgmlDType::Q4_0, &metal)?;
            let q4: Arc<dyn QuantMethod> = Arc::new(crate::GgufMatMul::from_qtensor(q4, None)?);
            let mx = GgufType::Mxfp4;
            let blocks = vec![0x77; shape.count() * shape.cols / mx.block_size() * mx.type_size()];
            let mxfp4 =
                crate::MXFP4Layer::from_gguf_blocks(&blocks, &shape.dims(shape.cols), None)?;
            let (codes, scales, _) = mxfp4.parts();
            let mxfp4 =
                MXFP4Layer::from_parts(codes.to_device(&metal)?, scales.to_device(&metal)?, None);
            let raw = GgufRawMatMul::new(
                RawGgufTensor::new(mx, &shape.dims(shape.cols), blocks, &host)?,
                None,
            );
            let mxfp4_gguf = on_metal(&(Arc::new(raw) as _), &metal)?;
            let gguf = on_metal(&(Arc::new(gguf_layer(shape, false, 0)?) as _), &metal)?;
            let layer = |rounds| -> Result<Nvfp4Layer> {
                let Nvfp4LayerParts {
                    weight,
                    scales,
                    global_scales,
                    input_scale,
                    activation,
                    dtype,
                    ..
                } = checkpoint_layer(shape, false, rounds, DType::F32)?.parts;
                Nvfp4Layer::from_parts(Nvfp4LayerParts {
                    weight: weight.to_device(&metal)?,
                    scales: scales.to_device(&metal)?,
                    global_scales: global_scales.to_device(&metal)?,
                    input_scale: input_scale.map(|s| s.to_device(&metal)).transpose()?,
                    activation,
                    bias: None,
                    dtype,
                })
            };
            let (a16, a4) = (layer(false)?, layer(true)?);
            for tokens in [1, 2, 4, 5, 8, 32, 128, 512] {
                let x = Tensor::randn(0f32, 1., (tokens, shape.cols), &metal)?;
                let x = x.to_dtype(DType::BF16)?;
                let ids = match shape.experts {
                    Some(experts) => {
                        let (_, ids) = Tensor::rand(0f32, 1., (tokens, experts), &host)?
                            .sort_last_dim(true)?;
                        let ids = ids.narrow(1, 0, per_token)?.contiguous()?;
                        Some(ids.to_dtype(DType::U32)?.to_device(&metal)?)
                    }
                    None => None,
                };
                let run = |layer: &dyn QuantMethod| {
                    best(&|| match &ids {
                        Some(ids) => layer.gather_forward(&x.unsqueeze(1)?, ids),
                        None => layer.forward(&x),
                    })
                };
                let w = mxfp4.metal_weight()?;
                let of = |kernel| best(&|| products(&w, &x, ids.as_ref(), per_token, Some(kernel)));
                // brings the GPU up to speed
                run(&*q4)?;
                println!(
                    "{:?} x{tokens}: MXFP4 matvec {:.3}, tiled {:.3}; GGUF {:.3}, W4A16 {:.3}, W4A4 {:.3}, MXFP4 {:.3}, MXFP4 GGUF {:.3}, Q4_0 {:.3}",
                    (experts, rows, cols),
                    of(Kernel::Matvec)?,
                    of(Kernel::Tiled)?,
                    run(&*gguf)?,
                    run(&a16)?,
                    run(&a4)?,
                    run(&mxfp4)?,
                    run(&*mxfp4_gguf)?,
                    run(&*q4)?,
                );
            }
        }
        Ok(())
    }
}
