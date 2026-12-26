//! 1D and 2D Convolutions
//!
use crate::{Device, Error, Result, Tensor, op::BackpropOp, op::Op};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamsConv1D {
    pub(crate) b_size: usize,
    // Maybe we should have a version without l_in as this bit depends on the input and not only on
    // the weights.
    pub(crate) l_in: usize,
    pub(crate) c_out: usize,
    pub(crate) c_in: usize,
    pub(crate) k_size: usize,
    pub(crate) padding: usize,
    pub(crate) stride: usize,
    pub(crate) dilation: usize,
    // `c_in` and `c_out` count one group's channels
    pub(crate) groups: usize,
}

impl ParamsConv1D {
    pub(crate) fn l_out(&self) -> usize {
        (self.l_in + 2 * self.padding - self.dilation * (self.k_size - 1) - 1) / self.stride + 1
    }

    pub(crate) fn out_dims(&self) -> Vec<usize> {
        let l_out = self.l_out();
        vec![self.b_size, self.c_out * self.groups, l_out]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamsConvTranspose1D {
    pub(crate) b_size: usize,
    pub(crate) l_in: usize,
    pub(crate) c_out: usize,
    pub(crate) c_in: usize,
    pub(crate) k_size: usize,
    pub(crate) padding: usize,
    pub(crate) output_padding: usize,
    pub(crate) stride: usize,
    pub(crate) dilation: usize,
}

impl ParamsConvTranspose1D {
    pub(crate) fn l_out(&self) -> usize {
        (self.l_in - 1) * self.stride - 2 * self.padding
            + self.dilation * (self.k_size - 1)
            + self.output_padding
            + 1
    }

    pub(crate) fn out_dims(&self) -> Vec<usize> {
        let l_out = self.l_out();
        vec![self.b_size, self.c_out, l_out]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamsConv2D {
    pub(crate) b_size: usize,
    pub(crate) i_h: usize,
    pub(crate) i_w: usize,
    pub(crate) k_h: usize,
    pub(crate) k_w: usize,
    pub(crate) c_out: usize,
    pub(crate) c_in: usize,
    pub(crate) padding: usize,
    pub(crate) stride: usize,
    pub(crate) dilation: usize,
    // `c_in` and `c_out` count one group's channels
    pub(crate) groups: usize,
}

impl ParamsConv2D {
    pub(crate) fn out_h(&self) -> usize {
        (self.i_h + 2 * self.padding - self.dilation * (self.k_h - 1) - 1) / self.stride + 1
    }

    pub(crate) fn out_w(&self) -> usize {
        (self.i_w + 2 * self.padding - self.dilation * (self.k_w - 1) - 1) / self.stride + 1
    }

    pub(crate) fn out_dims(&self) -> Vec<usize> {
        vec![
            self.b_size,
            self.c_out * self.groups,
            self.out_h(),
            self.out_w(),
        ]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamsConvTranspose2D {
    pub(crate) b_size: usize,
    pub(crate) i_h: usize,
    pub(crate) i_w: usize,
    pub(crate) k_h: usize,
    pub(crate) k_w: usize,
    pub(crate) c_out: usize,
    pub(crate) c_in: usize,
    pub(crate) padding: usize,
    pub(crate) output_padding: usize,
    pub(crate) stride: usize,
    pub(crate) dilation: usize,
}

impl ParamsConvTranspose2D {
    pub(crate) fn out_h(&self) -> usize {
        (self.i_h - 1) * self.stride + self.dilation * (self.k_h - 1) + self.output_padding + 1
            - 2 * self.padding
    }

    pub(crate) fn out_w(&self) -> usize {
        (self.i_w - 1) * self.stride + self.dilation * (self.k_w - 1) + self.output_padding + 1
            - 2 * self.padding
    }

    pub(crate) fn out_dims(&self) -> Vec<usize> {
        vec![self.b_size, self.c_out, self.out_h(), self.out_w()]
    }
}

impl Tensor {
    // CUDA runs many small groups in one direct kernel (few wide groups are faster as per-group GEMMs, 3090: 2x256 ch
    // 10x slower direct, 32x16 7x faster), and Metal conv1d's alike (M5: 2x256 ch 1.6x slower, 32x16 7x faster, 1024x1
    // 300x); CPU only depthwise (256 ch 36x faster, 8x8 ch 3x slower); Vulkan's direct conv2d any (a group a call had
    // read the whole input back each); the conv backprop ops carry no group count, so tracked graphs split
    fn native_grouped_conv(&self, kernel: &Self, groups: usize, c_in_per_group: usize) -> bool {
        let native = match self.device() {
            Device::Cuda(_) => groups >= c_in_per_group,
            Device::Cpu => c_in_per_group == 1,
            Device::Vulkan(_) => true,
            Device::Metal(_) => kernel.rank() == 3 && groups >= c_in_per_group,
        };
        native && !self.track_op() && !kernel.track_op()
    }

    fn conv1d_single_group(&self, kernel: &Self, params: &ParamsConv1D) -> Result<Self> {
        let storage =
            self.storage()
                .conv1d(self.layout(), &kernel.storage(), kernel.layout(), params)?;
        let op = BackpropOp::new2(self, kernel, |arg, kernel| Op::Conv1D {
            arg,
            kernel,
            padding: params.padding,
            stride: params.stride,
            dilation: params.dilation,
        });
        let out_dims = params.out_dims();
        Ok(crate::tensor::from_storage(storage, out_dims, op, false))
    }

    /// Applies a 1D convolution over the input tensor.
    pub fn conv1d(
        &self,
        kernel: &Self,
        padding: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self> {
        let (c_out, c_in_k, k_size) = kernel.dims3()?;
        let (b_size, c_in, l_in) = self.dims3()?;
        if c_in != c_in_k * groups {
            Err(Error::Conv1dInvalidArgs {
                inp_shape: self.shape().clone(),
                k_shape: kernel.shape().clone(),
                padding,
                stride,
                msg: "the number of in-channels on the input doesn't match the kernel size",
            }
            .bt())?
        }
        if c_out % groups != 0 {
            crate::bail!("out_channel {c_out} is not divisible by the number of groups {groups}")
        }
        if l_in + 2 * padding < dilation * k_size.saturating_sub(1) + 1 {
            Err(Error::Conv1dInvalidArgs {
                inp_shape: self.shape().clone(),
                k_shape: kernel.shape().clone(),
                padding,
                stride,
                msg: "the padded input is shorter than the dilated kernel",
            }
            .bt())?
        }

        let params = ParamsConv1D {
            b_size,
            l_in,
            c_out: c_out / groups,
            c_in: c_in / groups,
            k_size,
            padding,
            stride,
            dilation,
            groups,
        };
        if groups == 1 || self.native_grouped_conv(kernel, groups, c_in_k) {
            self.conv1d_single_group(kernel, &params)
        } else {
            let params = ParamsConv1D {
                groups: 1,
                ..params
            };
            let blocks = self.chunk(groups, 1)?;
            let kernel = kernel.chunk(groups, 0)?;
            let blocks = blocks
                .iter()
                .zip(&kernel)
                .map(|(block, kernel)| block.conv1d_single_group(kernel, &params))
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&blocks, 1)
        }
    }

    fn conv_transpose1d_single_group(
        &self,
        kernel: &Self,
        params: &ParamsConvTranspose1D,
    ) -> Result<Self> {
        // padding only crops the full output, so a padded conv takes the backends' col2im path and is cut down after
        if params.padding > 0 && params.output_padding <= params.padding && params.dilation == 1 {
            let full = ParamsConvTranspose1D {
                padding: 0,
                output_padding: 0,
                ..params.clone()
            };
            return self.conv_transpose1d_single_group(kernel, &full)?.narrow(
                2,
                params.padding,
                params.l_out(),
            );
        }
        let storage = self.storage().conv_transpose1d(
            self.layout(),
            &kernel.storage(),
            kernel.layout(),
            params,
        )?;
        let op = BackpropOp::new2(self, kernel, |arg, kernel| Op::ConvTranspose1D {
            arg,
            kernel,
            padding: params.padding,
            output_padding: params.output_padding,
            stride: params.stride,
            dilation: params.dilation,
        });
        let out_dims = params.out_dims();
        Ok(crate::tensor::from_storage(storage, out_dims, op, false))
    }

    /// Applies a 1D transposed convolution over the input tensor.
    pub fn conv_transpose1d(
        &self,
        kernel: &Self,
        padding: usize,
        output_padding: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self> {
        let (c_in_k, c_out, k_size) = kernel.dims3()?;
        let (b_size, c_in, l_in) = self.dims3()?;
        if c_in != c_in_k {
            crate::bail!("in_channel mismatch between input ({c_in}) and kernel ({c_in_k})")
        }
        if c_in % groups != 0 {
            crate::bail!("in_channel {c_in} is not divisible by the number of groups")
        }
        let params = ParamsConvTranspose1D {
            b_size,
            l_in,
            k_size,
            c_out,
            c_in: c_in / groups,
            padding,
            output_padding,
            stride,
            dilation,
        };
        if groups == 1 {
            self.conv_transpose1d_single_group(kernel, &params)
        } else {
            let blocks = self.chunk(groups, 1)?;
            let kernel = kernel.chunk(groups, 0)?;
            let blocks = blocks
                .iter()
                .zip(&kernel)
                .map(|(block, kernel)| block.conv_transpose1d_single_group(kernel, &params))
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&blocks, 1)
        }
    }

    fn conv2d_single_group(&self, kernel: &Self, params: &ParamsConv2D) -> Result<Self> {
        let storage =
            self.storage()
                .conv2d(self.layout(), &kernel.storage(), kernel.layout(), params)?;
        let op = BackpropOp::new2(self, kernel, |arg, kernel| Op::Conv2D {
            arg,
            kernel,
            padding: params.padding,
            stride: params.stride,
            dilation: params.dilation,
        });
        let out_dims = params.out_dims();
        Ok(crate::tensor::from_storage(storage, out_dims, op, false))
    }

    pub fn conv2d(
        &self,
        kernel: &Self,
        padding: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self> {
        let (b_size, c_in, i_h, i_w) = self.dims4()?;
        let (c_out, c_in_k, k_h, k_w) = kernel.dims4()?;
        if c_in != c_in_k * groups {
            crate::bail!(
                "in_channel mismatch between input ({c_in}, groups {groups}) and kernel ({c_in_k})"
            )
        }
        if c_out % groups != 0 {
            crate::bail!("out_channel {c_out} is not divisible by the number of groups {groups}")
        }
        // a pointwise conv is a matmul, which Vulkan runs on its matrix cores: its direct kernel reads every input
        // channel again an output (a 780M's Parakeet subsampling, 256 channels: 450 ms a call)
        if self.device().is_vulkan()
            && (k_h, k_w, stride, padding, groups) == (1, 1, 1, 0, 1)
            && !self.track_op()
            && !kernel.track_op()
        {
            let xs = self.reshape((b_size, c_in, i_h * i_w))?;
            let w = kernel.reshape((c_out, c_in))?.broadcast_left(b_size)?;
            return w.matmul(&xs)?.reshape((b_size, c_out, i_h, i_w));
        }
        let params = ParamsConv2D {
            b_size,
            i_h,
            i_w,
            k_h,
            k_w,
            c_out: c_out / groups,
            c_in: c_in / groups,
            padding,
            stride,
            dilation,
            groups,
        };
        if groups == 1 || self.native_grouped_conv(kernel, groups, c_in_k) {
            self.conv2d_single_group(kernel, &params)
        } else {
            let params = ParamsConv2D {
                groups: 1,
                ..params
            };
            let blocks = self.chunk(groups, 1)?;
            let kernel = kernel.chunk(groups, 0)?;
            let blocks = blocks
                .iter()
                .zip(&kernel)
                .map(|(block, kernel)| block.conv2d_single_group(kernel, &params))
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&blocks, 1)
        }
    }

    /// Applies a 2D transposed convolution over the input tensor.
    pub fn conv_transpose2d(
        &self,
        kernel: &Self,
        padding: usize,
        output_padding: usize,
        stride: usize,
        dilation: usize,
    ) -> Result<Self> {
        let (b_size, c_in, i_h, i_w) = self.dims4()?;
        let (c_in_k, c_out, k_h, k_w) = kernel.dims4()?;
        if c_in != c_in_k {
            crate::bail!("in_channel mismatch between input ({c_in}) and kernel ({c_in_k})")
        }
        let params = ParamsConvTranspose2D {
            b_size,
            i_h,
            i_w,
            k_h,
            k_w,
            c_out,
            c_in,
            padding,
            output_padding,
            stride,
            dilation,
        };
        let storage = self.storage().conv_transpose2d(
            self.layout(),
            &kernel.storage(),
            kernel.layout(),
            &params,
        )?;
        let op = BackpropOp::new2(self, kernel, |arg, kernel| Op::ConvTranspose2D {
            arg,
            kernel,
            padding: params.padding,
            output_padding: params.output_padding,
            stride: params.stride,
            dilation: params.dilation,
        });
        let out_dims = params.out_dims();
        Ok(crate::tensor::from_storage(storage, out_dims, op, false))
    }
}

#[cfg(test)]
mod tests {
    use crate::{DType, Device, Result, Tensor};

    // (dtype, max error relative to the reference's peak): a few rounding steps of the dtype
    const DTYPES: [(DType, f32); 3] = [
        (DType::F32, 1e-5),
        (DType::F16, 2e-3),
        (DType::BF16, 1.6e-2),
    ];

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        a.to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .sub(b)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()
    }

    crate::gpu_cases!(
        cuda_cases,
        [
            conv_transpose1d_matches_a_direct_loop,
            dense_conv_on_cuda_matches_the_cpu,
            grouped_conv1d_on_cuda_matches_the_per_group_split,
            grouped_conv2d_on_cuda_matches_the_per_group_split
        ]
    );

    fn grouped_conv1d_on_cuda_matches_the_per_group_split() -> Result<()> {
        let Ok(cuda) = Device::new_cuda(0) else {
            return Ok(());
        };
        grouped_conv1d_matches_the_cpu(&cuda)
    }

    fn grouped_conv1d_matches_the_cpu(device: &Device) -> Result<()> {
        // (channels, groups, out per group, kernel, padding, stride, dilation)
        let cases = [
            (64, 64, 1, 15, 7, 1, 1),
            (32, 32, 2, 5, 4, 2, 2),
            (24, 4, 3, 3, 1, 1, 1),
        ];
        for (c, groups, m, k, padding, stride, dilation) in cases {
            // A transposed input is not contiguous
            let x = Tensor::randn(0f32, 1., (2, 37, c), &Device::Cpu)?.transpose(1, 2)?;
            let w = Tensor::randn(0f32, 1., (groups * m, c / groups, k), &Device::Cpu)?;
            let expected = x.conv1d(&w, padding, stride, dilation, groups)?;
            for (dtype, tolerance) in DTYPES {
                let (xc, wc) = (
                    x.to_dtype(dtype)?.to_device(device)?,
                    w.to_dtype(dtype)?.to_device(device)?,
                );
                let got = xc.conv1d(&wc, padding, stride, dilation, groups)?;
                assert_eq!(got.dims(), expected.dims());
                let diff = max_abs_diff(&got, &expected)?;
                let peak = expected.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
                assert!(
                    diff <= tolerance * peak,
                    "{dtype:?} c={c} groups={groups}: {diff} (peak {peak})"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn grouped_conv1d_on_metal_matches_the_cpu() -> Result<()> {
        let Ok(metal) = Device::new_metal(0) else {
            return Ok(());
        };
        grouped_conv1d_matches_the_cpu(&metal)?;
        // (padding, stride, dilation, length): windows wholly in the padding, dilated taps past both ends
        let cases = [(6, 1, 1, 4), (9, 2, 3, 7), (0, 3, 2, 31), (4, 1, 1, 200)];
        for (padding, stride, dilation, l) in cases {
            // (groups, in per group, out per group)
            for (groups, c_in, c_out) in [(12, 1, 1), (4, 3, 2)] {
                // the input starts at an offset, and neither tensor is contiguous
                let x = Tensor::randn(0f32, 1., (3, l, groups * c_in), &Device::Cpu)?;
                let w = Tensor::randn(0f32, 1., (5, c_in, groups * c_out), &Device::Cpu)?;
                let place = |t: &Tensor, dtype| t.to_dtype(dtype)?.to_device(&metal);
                let input = |x: Tensor| x.transpose(1, 2)?.narrow(0, 1, 2);
                let expected = input(x.clone())?.conv1d(
                    &w.transpose(0, 2)?.contiguous()?,
                    padding,
                    stride,
                    dilation,
                    groups,
                )?;
                let peak = expected.abs()?.max_all()?.to_scalar::<f32>()?;
                for (dtype, tolerance) in DTYPES {
                    let xs = input(place(&x, dtype)?)?;
                    let ws = place(&w, dtype)?.transpose(0, 2)?;
                    assert!(xs.native_grouped_conv(&ws, groups, c_in));
                    let got = xs.conv1d(&ws, padding, stride, dilation, groups)?;
                    assert_eq!((got.dims(), got.dtype()), (expected.dims(), dtype));
                    let diff = max_abs_diff(&got, &expected)?;
                    assert!(
                        diff <= tolerance * peak,
                        "{dtype:?} {groups}x{c_in} p{padding} s{stride} d{dilation} l{l}: {diff} (peak {peak})"
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn convs_with_strided_kernels_on_metal_match_the_cpu() -> Result<()> {
        type Conv = fn(&Tensor, &Tensor) -> Result<Tensor>;
        let Ok(metal) = Device::new_metal(0) else {
            return Ok(());
        };
        let x1 = Tensor::randn(0f32, 1., (3, 4, 11), &Device::Cpu)?;
        let x2 = Tensor::randn(0f32, 1., (3, 4, 9, 7), &Device::Cpu)?;
        // stored with the channels swapped and one row more than `kernel` keeps
        let conv1 = Tensor::randn(0f32, 1., (4, 7, 3), &Device::Cpu)?;
        let conv2 = Tensor::randn(0f32, 1., (4, 7, 3, 2), &Device::Cpu)?;
        let transposed1 = Tensor::randn(0f32, 1., (6, 5, 3), &Device::Cpu)?;
        let transposed2 = Tensor::randn(0f32, 1., (6, 5, 3, 3), &Device::Cpu)?;
        let kernel = |w: &Tensor| w.transpose(0, 1)?.narrow(0, 1, w.dim(1)? - 1);
        let cases: [(&str, &Tensor, &Tensor, Conv); 5] = [
            ("conv1d", &x1, &conv1, |x, w| x.conv1d(w, 1, 2, 1, 1)),
            ("conv2d", &x2, &conv2, |x, w| x.conv2d(w, 1, 2, 1, 1)),
            ("conv_transpose1d", &x1, &transposed1, |x, w| {
                x.conv_transpose1d(w, 0, 0, 2, 1, 1)
            }),
            ("padded conv_transpose1d", &x1, &transposed1, |x, w| {
                x.conv_transpose1d(w, 1, 1, 2, 1, 1)
            }),
            ("conv_transpose2d", &x2, &transposed2, |x, w| {
                x.conv_transpose2d(w, 1, 1, 2, 1)
            }),
        ];
        let mut failures = Vec::new();
        for (name, x, w, conv) in cases {
            let expected = conv(x, &kernel(w)?.contiguous()?)?;
            let peak = expected.abs()?.max_all()?.to_scalar::<f32>()?;
            for (dtype, tolerance) in DTYPES {
                let place = |t: &Tensor| t.to_dtype(dtype)?.to_device(&metal);
                let ws = kernel(&place(w)?)?;
                assert!(!ws.layout().is_contiguous() && ws.layout().start_offset() > 0);
                let got = conv(&place(x)?, &ws)?;
                assert_eq!((got.dims(), got.dtype()), (expected.dims(), dtype));
                let diff = max_abs_diff(&got, &expected)?;
                if diff.is_nan() || diff > tolerance * peak {
                    failures.push(format!("{name} {dtype:?}: {diff} (peak {peak})"));
                }
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
        Ok(())
    }

    fn direct_conv1d(
        x: &[Vec<Vec<f32>>],
        w: &[Vec<Vec<f32>>],
        (padding, stride, dilation): (usize, usize, usize),
    ) -> Vec<Vec<Vec<f32>>> {
        let (l, k) = (x[0][0].len(), w[0][0].len());
        let l_out = (l + 2 * padding - dilation * (k - 1) - 1) / stride + 1;
        x.iter()
            .map(|xb| {
                w.iter()
                    .map(|wo| {
                        (0..l_out)
                            .map(|o| {
                                let mut acc = 0f32;
                                for (xc, wc) in xb.iter().zip(wo) {
                                    for (t, wt) in wc.iter().enumerate() {
                                        let i =
                                            (o * stride + t * dilation) as isize - padding as isize;
                                        if (0..l as isize).contains(&i) {
                                            acc += xc[i as usize] * wt;
                                        }
                                    }
                                }
                                acc
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn cpu_conv1d_matches_a_direct_loop() -> Result<()> {
        // (padding, stride, dilation, length): taps reaching past both ends, strides that skip the tail
        let cases = [
            (0, 1, 1, 9),
            (2, 1, 1, 9),
            (5, 2, 3, 23),
            (3, 3, 1, 10),
            (7, 1, 5, 6),
            (0, 4, 2, 31),
        ];
        for (padding, stride, dilation, l) in cases {
            // a transposed input is not contiguous
            let x = Tensor::randn(0f32, 1., (2, l, 3), &Device::Cpu)?.transpose(1, 2)?;
            let w = Tensor::randn(0f32, 1., (4, 3, 3), &Device::Cpu)?;
            let got = x
                .conv1d(&w, padding, stride, dilation, 1)?
                .to_vec3::<f32>()?;
            let want = direct_conv1d(&x.to_vec3()?, &w.to_vec3()?, (padding, stride, dilation));
            assert_eq!(got.len(), want.len());
            for (g, e) in got
                .iter()
                .flatten()
                .flatten()
                .zip(want.iter().flatten().flatten())
            {
                assert!(
                    (g - e).abs() < 1e-5,
                    "p{padding} s{stride} d{dilation} l{l}: {g} vs {e}"
                );
            }
            assert_eq!(got[0][0].len(), want[0][0].len());
        }
        Ok(())
    }

    fn direct_conv_transpose1d(
        x: &[Vec<Vec<f32>>],
        w: &[Vec<Vec<f32>>],
        (padding, output_padding, stride, dilation): (usize, usize, usize, usize),
    ) -> Vec<Vec<Vec<f32>>> {
        let (l, c_out, k) = (x[0][0].len(), w[0].len(), w[0][0].len());
        let l_out = (l - 1) * stride + dilation * (k - 1) + output_padding + 1 - 2 * padding;
        x.iter()
            .map(|xb| {
                let mut out = vec![vec![0f32; l_out]; c_out];
                for (xc, wc) in xb.iter().zip(w) {
                    for (i, xi) in xc.iter().enumerate() {
                        for (o, wo) in wc.iter().enumerate() {
                            for (t, wt) in wo.iter().enumerate() {
                                let j = (i * stride + t * dilation) as isize - padding as isize;
                                if (0..l_out as isize).contains(&j) {
                                    out[o][j as usize] += xi * wt;
                                }
                            }
                        }
                    }
                }
                out
            })
            .collect()
    }

    // Padded transposed convs take col2im and a crop, over batches and several input channels; dilated ones don't
    fn conv_transpose1d_matches_a_direct_loop() -> Result<()> {
        // (kernel, padding, output padding, stride, dilation)
        let cases = [
            (20, 5, 0, 10, 1),
            (12, 3, 0, 6, 1),
            (3, 1, 1, 2, 1),
            (4, 1, 0, 2, 1),
            (5, 1, 2, 3, 1),
            (3, 2, 0, 1, 2),
            (3, 0, 0, 2, 1),
            (5, 0, 0, 2, 1),
        ];
        let mut devices = vec![Device::Cpu];
        devices.extend(Device::new_cuda(0).ok());
        for (k, padding, output_padding, stride, dilation) in cases {
            let x = Tensor::randn(0f32, 1., (2, 3, 9), &Device::Cpu)?;
            let w = Tensor::randn(0f32, 1., (3, 4, k), &Device::Cpu)?;
            let want = direct_conv_transpose1d(
                &x.to_vec3()?,
                &w.to_vec3()?,
                (padding, output_padding, stride, dilation),
            );
            for device in &devices {
                let got = x
                    .to_device(device)?
                    .conv_transpose1d(
                        &w.to_device(device)?,
                        padding,
                        output_padding,
                        stride,
                        dilation,
                        1,
                    )?
                    .to_vec3::<f32>()?;
                assert_eq!(
                    got[0][0].len(),
                    want[0][0].len(),
                    "k{k} p{padding} op{output_padding}"
                );
                for (g, e) in got
                    .iter()
                    .flatten()
                    .flatten()
                    .zip(want.iter().flatten().flatten())
                {
                    assert!(
                        (g - e).abs() < 1e-4,
                        "{device:?} k{k} p{padding} op{output_padding} s{stride} d{dilation}: {g} vs {e}"
                    );
                }
            }
        }
        Ok(())
    }

    // The direct loop per group, then concatenated: the grouped split hands each chunk a kernel with a start offset
    #[test]
    fn cpu_conv1d_with_strided_or_grouped_kernels_matches_a_direct_loop() -> Result<()> {
        let x = Tensor::randn(0f32, 1., (2, 4, 11), &Device::Cpu)?;
        let w = Tensor::randn(0f32, 1., (6, 3, 4), &Device::Cpu)?.transpose(1, 2)?;
        let got = x.conv1d(&w, 1, 2, 1, 1)?.to_vec3::<f32>()?;
        let want = direct_conv1d(&x.to_vec3()?, &w.to_vec3()?, (1, 2, 1));
        for (g, e) in got
            .iter()
            .flatten()
            .flatten()
            .zip(want.iter().flatten().flatten())
        {
            assert!((g - e).abs() < 1e-5, "strided kernel: {g} vs {e}");
        }
        let wg = Tensor::randn(0f32, 1., (6, 2, 3), &Device::Cpu)?;
        let got = x.conv1d(&wg, 1, 1, 1, 2)?;
        let halves = (0..2)
            .map(|g| {
                let xs = x.narrow(1, 2 * g, 2)?.to_vec3::<f32>()?;
                let ws = wg.narrow(0, 3 * g, 3)?.to_vec3::<f32>()?;
                Ok(direct_conv1d(&xs, &ws, (1, 1, 1)))
            })
            .collect::<Result<Vec<_>>>()?;
        let got = got.to_vec3::<f32>()?;
        for (bi, batch) in got.iter().enumerate() {
            for (o, row) in batch.iter().enumerate() {
                for (g, e) in row.iter().zip(&halves[o / 3][bi][o % 3]) {
                    assert!((g - e).abs() < 1e-5, "grouped: {g} vs {e}");
                }
            }
        }
        Ok(())
    }

    // The AVX2 direct kernel's range: kernels of 5 and up, partial channel tiles and time steps, several time blocks
    #[test]
    fn cpu_wide_kernel_conv1d_matches_a_direct_loop() -> Result<()> {
        // (k_size, padding, dilation, length): taps past both ends, lengths that leave partial tiles
        let cases = [
            (5, 2, 1, 9),
            (5, 0, 1, 70),
            (11, 25, 5, 150),
            (7, 9, 3, 40),
            (11, 0, 2, 31),
            (5, 0, 1, 5),
        ];
        for (k, padding, dilation, l) in cases {
            for transposed_kernel in [false, true] {
                // a transposed input is not contiguous, and narrowing it starts it at an offset
                let x = Tensor::randn(0f32, 1., (3, l, 4), &Device::Cpu)?
                    .transpose(1, 2)?
                    .narrow(0, 1, 2)?;
                let w = if transposed_kernel {
                    Tensor::randn(0f32, 1., (13, k, 4), &Device::Cpu)?.transpose(1, 2)?
                } else {
                    Tensor::randn(0f32, 1., (13, 4, k), &Device::Cpu)?
                };
                let got = x.conv1d(&w, padding, 1, dilation, 1)?.to_vec3::<f32>()?;
                let want = direct_conv1d(&x.to_vec3()?, &w.to_vec3()?, (padding, 1, dilation));
                assert_eq!(got[0][0].len(), want[0][0].len());
                for (g, e) in got
                    .iter()
                    .flatten()
                    .flatten()
                    .zip(want.iter().flatten().flatten())
                {
                    assert!(
                        (g - e).abs() < 1e-4,
                        "k{k} p{padding} d{dilation} l{l}: {g} vs {e}"
                    );
                }
            }
        }
        // two groups: each group's kernel chunk reaches the direct kernel at its own offset
        let x = Tensor::randn(0f32, 1., (2, 4, 30), &Device::Cpu)?;
        let w = Tensor::randn(0f32, 1., (6, 2, 5), &Device::Cpu)?;
        let got = x.conv1d(&w, 2, 1, 1, 2)?.to_vec3::<f32>()?;
        for g in 0..2 {
            let want = direct_conv1d(
                &x.narrow(1, 2 * g, 2)?.to_vec3()?,
                &w.narrow(0, 3 * g, 3)?.to_vec3()?,
                (2, 1, 1),
            );
            for (bi, batch) in want.iter().enumerate() {
                for (o, row) in batch.iter().enumerate() {
                    for (got, want) in got[bi][3 * g + o].iter().zip(row) {
                        assert!((got - want).abs() < 1e-4, "group {g}: {got} vs {want}");
                    }
                }
            }
        }
        let short = Tensor::zeros((1, 4, 3), DType::F32, &Device::Cpu)?;
        let wide = Tensor::zeros((2, 4, 5), DType::F32, &Device::Cpu)?;
        assert!(short.conv1d(&wide, 0, 1, 1, 1).is_err());
        Ok(())
    }

    #[test]
    fn grouped_conv_rejects_out_channels_that_do_not_split_into_groups() -> Result<()> {
        let x = Tensor::zeros((1, 4, 8), DType::F32, &Device::Cpu)?;
        assert!(
            x.conv1d(
                &Tensor::zeros((6, 1, 3), DType::F32, &Device::Cpu)?,
                1,
                1,
                1,
                4
            )
            .is_err()
        );
        let x = x.unsqueeze(3)?;
        assert!(
            x.conv2d(
                &Tensor::zeros((2, 1, 3, 1), DType::F32, &Device::Cpu)?,
                1,
                1,
                1,
                4
            )
            .is_err()
        );
        Ok(())
    }

    // im2col + GEMM, or cuDNN under its feature; strided input, padding, stride and dilation
    fn dense_conv_on_cuda_matches_the_cpu() -> Result<()> {
        let Ok(cuda) = Device::new_cuda(0) else {
            return Ok(());
        };
        let x2 = Tensor::randn(0f32, 1., (2, 19, 17, 24), &Device::Cpu)?.permute((0, 3, 1, 2))?;
        let w2 = Tensor::randn(0f32, 1., (16, 24, 3, 3), &Device::Cpu)?;
        let x1 = Tensor::randn(0f32, 1., (2, 41, 24), &Device::Cpu)?.transpose(1, 2)?;
        let w1 = Tensor::randn(0f32, 1., (16, 24, 5), &Device::Cpu)?;
        for (padding, stride, dilation) in [(1, 1, 1), (2, 2, 1), (2, 1, 2)] {
            let expected2 = x2.conv2d(&w2, padding, stride, dilation, 1)?;
            let expected1 = x1.conv1d(&w1, padding, stride, dilation, 1)?;
            for (dtype, tolerance) in DTYPES {
                let on = |t: &Tensor| t.to_dtype(dtype)?.to_device(&cuda);
                for (got, expected) in [
                    (
                        on(&x2)?.conv2d(&on(&w2)?, padding, stride, dilation, 1)?,
                        &expected2,
                    ),
                    (
                        on(&x1)?.conv1d(&on(&w1)?, padding, stride, dilation, 1)?,
                        &expected1,
                    ),
                ] {
                    assert_eq!(got.dims(), expected.dims());
                    let diff = max_abs_diff(&got, expected)?;
                    let peak = expected.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
                    assert!(
                        diff <= tolerance * peak,
                        "{dtype:?} {:?} p{padding} s{stride} d{dilation}: {diff} (peak {peak})",
                        expected.dims()
                    );
                }
            }
        }
        Ok(())
    }

    fn grouped_conv2d_on_cuda_matches_the_per_group_split() -> Result<()> {
        let Ok(cuda) = Device::new_cuda(0) else {
            return Ok(());
        };
        // (channels, groups, out per group, kernel, padding, stride, dilation)
        let cases = [
            (64, 64, 1, 3, 1, 1, 1),
            (16, 16, 2, 5, 2, 2, 1),
            (12, 4, 2, 3, 2, 1, 2),
        ];
        for (c, groups, m, k, padding, stride, dilation) in cases {
            let x = Tensor::randn(0f32, 1., (2, 13, 11, c), &Device::Cpu)?.permute((0, 3, 1, 2))?;
            let w = Tensor::randn(0f32, 1., (groups * m, c / groups, k, k), &Device::Cpu)?;
            let expected = x.conv2d(&w, padding, stride, dilation, groups)?;
            for (dtype, tolerance) in DTYPES {
                let (xc, wc) = (
                    x.to_dtype(dtype)?.to_device(&cuda)?,
                    w.to_dtype(dtype)?.to_device(&cuda)?,
                );
                let got = xc.conv2d(&wc, padding, stride, dilation, groups)?;
                assert_eq!(got.dims(), expected.dims());
                let diff = max_abs_diff(&got, &expected)?;
                let peak = expected.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
                assert!(
                    diff <= tolerance * peak,
                    "{dtype:?} c={c} groups={groups}: {diff} (peak {peak})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn depthwise_conv_on_cpu_matches_the_per_group_split() -> Result<()> {
        // (channels, out per group, kernel, padding, stride, dilation)
        let cases = [(8, 1, 3, 1, 2, 1), (6, 2, 5, 3, 1, 2), (4, 1, 3, 0, 3, 1)];
        for (c, m, k, padding, stride, dilation) in cases {
            let x2 =
                Tensor::randn(0f32, 1., (2, 13, 11, c), &Device::Cpu)?.permute((0, 3, 1, 2))?;
            let w2 = Tensor::randn(0f32, 1., (c * m, 1, k, k), &Device::Cpu)?;
            let x1 = Tensor::randn(0f32, 1., (2, 37, c), &Device::Cpu)?.transpose(1, 2)?;
            let w1 = Tensor::randn(0f32, 1., (c * m, 1, k), &Device::Cpu)?;
            for (dtype, tolerance) in DTYPES {
                let [x2, w2, x1, w1] = [&x2, &w2, &x1, &w1].map(|t| t.to_dtype(dtype));
                let (x2, w2, x1, w1) = (x2?, w2?, x1?, w1?);
                // A tracked input takes the per-group split, in f32 since CPU matmul has no bf16
                let f32_var = |t: &Tensor| crate::Var::from_tensor(&t.to_dtype(DType::F32)?);
                let (x2v, x1v, w2f, w1f) = (
                    f32_var(&x2)?,
                    f32_var(&x1)?,
                    w2.to_dtype(DType::F32)?,
                    w1.to_dtype(DType::F32)?,
                );
                let pairs = [
                    (
                        x2.conv2d(&w2, padding, stride, dilation, c)?,
                        x2v.as_tensor().conv2d(&w2f, padding, stride, dilation, c)?,
                    ),
                    (
                        x1.conv1d(&w1, padding, stride, dilation, c)?,
                        x1v.as_tensor().conv1d(&w1f, padding, stride, dilation, c)?,
                    ),
                ];
                for (got, split) in pairs {
                    assert_eq!(got.dims(), split.dims());
                    let diff = max_abs_diff(&got, &split)?;
                    let peak = split.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
                    assert!(
                        diff <= tolerance * peak,
                        "{dtype:?} {:?} c={c}: {diff} (peak {peak})",
                        got.dims()
                    );
                }
            }
        }
        Ok(())
    }

    fn time_ms(cuda: &Device, iters: u32, f: impl Fn() -> Result<Tensor>) -> Result<f64> {
        f()?;
        cuda.synchronize()?;
        let start = std::time::Instant::now();
        for _ in 0..iters {
            f()?;
        }
        cuda.synchronize()?;
        Ok(start.elapsed().as_secs_f64() * 1e3 / f64::from(iters))
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_depthwise_conv_split_vs_direct() -> Result<()> {
        const ITERS: u32 = 20;
        let cuda = Device::new_cuda(0)?;
        let x2 = Tensor::randn(0f32, 1., (1, 640, 32, 32), &cuda)?.to_dtype(DType::BF16)?;
        let w2 = Tensor::randn(0f32, 1., (640, 1, 3, 3), &cuda)?.to_dtype(DType::BF16)?;
        let x1 = Tensor::randn(0f32, 1., (1, 1024, 1500), &cuda)?.to_dtype(DType::BF16)?;
        let w1 = Tensor::randn(0f32, 1., (1024, 1, 15), &cuda)?.to_dtype(DType::BF16)?;
        // A tracked input takes the per-group split
        let (x2v, x1v) = (crate::Var::from_tensor(&x2)?, crate::Var::from_tensor(&x1)?);
        let split2 = time_ms(&cuda, ITERS, || x2v.as_tensor().conv2d(&w2, 1, 1, 1, 640))?;
        let direct2 = time_ms(&cuda, ITERS, || x2.conv2d(&w2, 1, 1, 1, 640))?;
        let split1 = time_ms(&cuda, ITERS, || x1v.as_tensor().conv1d(&w1, 7, 1, 1, 1024))?;
        let direct1 = time_ms(&cuda, ITERS, || x1.conv1d(&w1, 7, 1, 1, 1024))?;
        println!("conv2d dw 3x3 640ch 32x32 bf16: split {split2:.3} ms, routed {direct2:.3} ms");
        println!("conv1d dw k15 1024ch L1500 bf16: split {split1:.3} ms, routed {direct1:.3} ms");
        for (groups, c) in [(2usize, 512usize), (8, 512), (32, 512)] {
            let xg = Tensor::randn(0f32, 1., (1, c, 32, 32), &cuda)?.to_dtype(DType::BF16)?;
            let wg =
                Tensor::randn(0f32, 1., (c, c / groups, 3, 3), &cuda)?.to_dtype(DType::BF16)?;
            let xgv = crate::Var::from_tensor(&xg)?;
            let split = time_ms(&cuda, ITERS, || {
                xgv.as_tensor().conv2d(&wg, 1, 1, 1, groups)
            })?;
            let direct = time_ms(&cuda, ITERS, || xg.conv2d(&wg, 1, 1, 1, groups))?;
            println!(
                "conv2d 3x3 {c}ch groups {groups} 32x32 bf16: split {split:.3} ms, routed {direct:.3} ms"
            );
        }
        Ok(())
    }

    // The dense shapes of the conv-heavy towers; depthwise ones take the direct grouped kernel either way
    #[test]
    #[ignore = "benchmark"]
    fn bench_dense_conv() -> Result<()> {
        const ITERS: u32 = 20;
        let cuda = Device::new_cuda(0)?;
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            let cases2d = [
                (
                    "conv2d 3x3 256->256 @64x64",
                    (1, 256, 64, 64),
                    (256, 256, 3, 3),
                    1,
                    1,
                ),
                (
                    "conv2d 1x1 640->1280 @32x32",
                    (1, 640, 32, 32),
                    (1280, 640, 1, 1),
                    0,
                    1,
                ),
                (
                    "conv2d patch14 3->1152 @896",
                    (1, 3, 896, 896),
                    (1152, 3, 14, 14),
                    0,
                    14,
                ),
            ];
            for (name, x, w, padding, stride) in cases2d {
                let x = Tensor::randn(0f32, 1., x, &cuda)?.to_dtype(dtype)?;
                let w = Tensor::randn(0f32, 1., w, &cuda)?.to_dtype(dtype)?;
                let ms = time_ms(&cuda, ITERS, || x.conv2d(&w, padding, stride, 1, 1))?;
                println!("{dtype:?} {name}: {ms:.3} ms");
            }
            let x = Tensor::randn(0f32, 1., (1, 128, 3000), &cuda)?.to_dtype(dtype)?;
            let w = Tensor::randn(0f32, 1., (512, 128, 3), &cuda)?.to_dtype(dtype)?;
            let ms = time_ms(&cuda, ITERS, || x.conv1d(&w, 1, 1, 1, 1))?;
            println!("{dtype:?} conv1d k3 128->512 L3000: {ms:.3} ms");
        }
        Ok(())
    }
}
