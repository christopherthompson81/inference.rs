use super::{Case, Inputs, check_gaps, cpu_gemm_sums_in_f16, sweep};
use crate::quantized::{CPU_EXACT_ENV, cpu_exact};
use crate::{D, DType, Device, Result, Tensor, nn::ops};

// rows and an odd width past one workgroup's, and a row longer than one workgroup reduces in a pass
const ROWS: usize = 37;
const WIDTH: usize = 129;
const LONG_ROW: usize = 5000;
const EPS: f32 = 1e-5;
// F16 products summed in f16 (`cpu_gemm_sums_in_f16`): 1.5x the error an Apple M5 measures, which grows as the square
// root of the depth summed (about 1.5e-4 sqrt(k), more on a short row)
const F16_GEMM_LIMITS: &[(&str, f32)] = &[
    ("cumsum_last", 4.7e-3),
    ("matmul_7_rows", 5.4e-3),
    ("matmul_130_rows", 6e-3),
    ("matmul_odd_widths", 7.7e-3),
    ("matmul_weight_transposed", 4.5e-3),
    ("matmul_batched", 2.7e-3),
    ("matmul_broadcast_batch", 2.4e-3),
    ("conv1d", 2.1e-3),
    ("conv1d_stride_dilation", 2.6e-3),
    ("conv2d", 3.9e-3),
    ("conv2d_stride", 3.8e-3),
];

fn x(i: &Inputs) -> Result<Tensor> {
    i.x(&[ROWS, WIDTH], 1)
}

fn y(i: &Inputs) -> Result<Tensor> {
    i.x(&[ROWS, WIDTH], 2)
}

fn positive(i: &Inputs) -> Result<Tensor> {
    i.positive(&[ROWS, WIDTH], 3)
}

macro_rules! unary {
    ($($name:literal => |$t:ident| $body:expr),+ $(,)?) => {
        [$(Case::new($name, |i| { let $t = x(i)?; $body })),+]
    };
}

macro_rules! positive_unary {
    ($($name:literal => |$t:ident| $body:expr),+ $(,)?) => {
        [$(Case::new($name, |i| { let $t = positive(i)?; $body })),+]
    };
}

fn elementwise() -> Vec<Case> {
    let mut cases = Vec::new();
    cases.extend(unary![
        "exp" => |t| t.exp(),
        "sin" => |t| t.sin(),
        "cos" => |t| t.cos(),
        "tanh" => |t| t.tanh(),
        "neg" => |t| t.neg(),
        "sqr" => |t| t.sqr(),
        "abs" => |t| t.abs(),
        "gelu" => |t| t.gelu(),
        "gelu_erf" => |t| t.gelu_erf(),
        "erf" => |t| t.erf(),
        "relu" => |t| t.relu(),
        "silu" => |t| t.silu(),
        "ceil" => |t| (t * 4.0)?.ceil(),
        "floor" => |t| (t * 4.0)?.floor(),
        "round" => |t| (t * 4.0)?.round(),
        "sign" => |t| t.sign(),
        "sigmoid" => |t| ops::sigmoid(&t),
        "affine" => |t| t.affine(1.5, -0.25),
        "elu" => |t| t.elu(0.7),
        "clamp" => |t| t.clamp(-0.5f32, 0.5f32),
        "exp_transposed" => |t| t.t()?.exp(),
        "exp_narrowed" => |t| t.narrow(1, 3, 100)?.exp(),
    ]);
    cases.extend(positive_unary![
        "log" => |t| t.log(),
        "sqrt" => |t| t.sqrt(),
        "recip" => |t| t.recip(),
        "powf" => |t| t.powf(1.7),
    ]);
    cases.extend([
        Case::new("add", |i| x(i)? + y(i)?),
        Case::new("sub", |i| x(i)? - y(i)?),
        Case::new("mul", |i| x(i)? * y(i)?),
        Case::new("div", |i| x(i)? / positive(i)?),
        Case::new("maximum", |i| x(i)?.maximum(&y(i)?)),
        Case::new("minimum", |i| x(i)?.minimum(&y(i)?)),
        Case::new("add_row_broadcast", |i| {
            x(i)?.broadcast_add(&i.x(&[1, WIDTH], 4)?)
        }),
        Case::new("mul_column_broadcast", |i| {
            x(i)?.broadcast_mul(&i.x(&[ROWS, 1], 4)?)
        }),
        Case::new("add_transposed", |i| {
            x(i)?.t()?.add(&i.x(&[WIDTH, ROWS], 4)?)
        }),
        Case::new("eq", |i| {
            x(i)?.eq(&x(i)?.affine(1.0, 0.0)?.maximum(0.0f32)?)
        }),
        Case::new("lt", |i| x(i)?.lt(&y(i)?)),
        Case::new("ge", |i| x(i)?.ge(&y(i)?)),
        Case::new("where_cond", |i| {
            i.mask(&[ROWS, WIDTH], 5)?.where_cond(&x(i)?, &y(i)?)
        }),
    ]);
    cases
}

fn reductions() -> Vec<Case> {
    vec![
        Case::new("sum_last", |i| x(i)?.sum_keepdim(D::Minus1)),
        Case::new("max_last", |i| x(i)?.max_keepdim(D::Minus1)),
        Case::new("min_last", |i| x(i)?.min_keepdim(D::Minus1)),
        Case::new("argmax_last", |i| {
            i.distinct(&[ROWS, WIDTH], 6)?.argmax_keepdim(D::Minus1)
        }),
        Case::new("sum_first", |i| x(i)?.sum_keepdim(0)),
        Case::new("max_first", |i| x(i)?.max_keepdim(0)),
        Case::new("sum_long_row", |i| {
            i.x(&[2, LONG_ROW], 7)?.sum_keepdim(D::Minus1)
        }),
        Case::new("max_long_row", |i| {
            i.x(&[2, LONG_ROW], 7)?.max_keepdim(D::Minus1)
        }),
        Case::new("cumsum_last", |i| x(i)?.cumsum(D::Minus1)),
        Case::new("softmax_last", |i| ops::softmax_last_dim(&x(i)?)),
        Case::new("softmax_first", |i| ops::softmax(&x(i)?, 0)),
        Case::new("log_softmax_last", |i| ops::log_softmax(&x(i)?, D::Minus1)),
        Case::new("rms_norm", |i| {
            ops::rms_norm(&x(i)?, &i.positive(&[WIDTH], 8)?, EPS)
        }),
        Case::new("layer_norm", |i| {
            ops::layer_norm(&x(i)?, &i.positive(&[WIDTH], 8)?, &i.x(&[WIDTH], 9)?, EPS)
        }),
        Case::new("arg_sort_asc", |i| {
            i.distinct(&[ROWS, 100], 10)?.arg_sort_last_dim(true)
        }),
        Case::new("arg_sort_desc", |i| {
            i.distinct(&[ROWS, 100], 10)?.arg_sort_last_dim(false)
        }),
        Case::new("sort_values", |i| {
            Ok(i.distinct(&[ROWS, 100], 10)?.sort_last_dim(true)?.0)
        }),
    ]
}

fn conversions() -> Vec<Case> {
    vec![
        Case::new("to_f32", |i| x(i)?.to_dtype(DType::F32)).converting(),
        Case::new("to_bf16", |i| x(i)?.to_dtype(DType::BF16)).converting(),
        Case::new("to_f16", |i| x(i)?.to_dtype(DType::F16)).converting(),
        Case::new("from_u32", |i| {
            i.ids(&[ROWS, WIDTH], 1000, 11)?.to_dtype(i.dtype())
        })
        .converting(),
        Case::new("from_u8", |i| {
            i.mask(&[ROWS, WIDTH], 12)?.to_dtype(i.dtype())
        })
        .converting(),
        Case::new("to_u32", |i| {
            i.ids(&[ROWS, WIDTH], 200, 11)?
                .to_dtype(i.dtype())?
                .to_dtype(DType::U32)
        })
        .converting(),
    ]
}

fn matmul(i: &Inputs, m: usize, k: usize, n: usize) -> Result<Tensor> {
    i.x(&[m, k], 13)?.matmul(&i.x(&[k, n], 14)?)
}

fn matmuls() -> Vec<Case> {
    vec![
        Case::new("matmul_1_row", |i| matmul(i, 1, 512, 384)),
        Case::new("matmul_7_rows", |i| matmul(i, 7, 512, 384)),
        Case::new("matmul_130_rows", |i| matmul(i, 130, 512, 384)),
        Case::new("matmul_odd_widths", |i| matmul(i, 5, 1001, 77)),
        Case::new("matmul_weight_transposed", |i| {
            i.x(&[33, 256], 13)?.matmul(&i.x(&[192, 256], 14)?.t()?)
        }),
        Case::new("matmul_batched", |i| {
            i.x(&[4, 33, 64], 13)?.matmul(&i.x(&[4, 64, 48], 14)?)
        }),
        Case::new("matmul_broadcast_batch", |i| {
            i.x(&[4, 33, 64], 13)?
                .broadcast_matmul(&i.x(&[64, 48], 14)?)
        }),
    ]
}

fn indexing() -> Vec<Case> {
    vec![
        Case::new("contiguous_transposed", |i| x(i)?.t()?.contiguous()),
        Case::new("cat_last", |i| {
            Tensor::cat(&[x(i)?, i.x(&[ROWS, 31], 15)?], 1)
        }),
        Case::new("cat_first", |i| {
            Tensor::cat(&[x(i)?, i.x(&[5, WIDTH], 15)?], 0)
        }),
        Case::new("index_select_rows", |i| {
            x(i)?.index_select(&i.ids(&[50], ROWS as u32, 16)?, 0)
        }),
        Case::new("index_select_columns", |i| {
            x(i)?.index_select(&i.ids(&[50], WIDTH as u32, 16)?, 1)
        }),
        Case::new("gather_last", |i| {
            x(i)?.gather(&i.ids(&[ROWS, 20], WIDTH as u32, 17)?, 1)
        }),
        Case::new("scatter_last", |i| {
            let ids: Vec<u32> = (0..ROWS * 20).map(|j| (j % 20 * 3 + 1) as u32).collect();
            let ids = Tensor::from_vec(ids, (ROWS, 20), i.device())?;
            x(i)?.scatter(&ids, &i.x(&[ROWS, 20], 18)?, 1)
        }),
        Case::new("scatter_add_last", |i| {
            x(i)?.scatter_add(
                &i.ids(&[ROWS, 20], WIDTH as u32, 17)?,
                &i.x(&[ROWS, 20], 18)?,
                1,
            )
        }),
        Case::new("index_add_rows", |i| {
            x(i)?.index_add(&i.ids(&[50], ROWS as u32, 16)?, &i.x(&[50, WIDTH], 19)?, 0)
        }),
        Case::new("zeros_like", |i| x(i)?.zeros_like()),
        Case::new("ones_like", |i| x(i)?.ones_like()),
    ]
}

fn convolutions() -> Vec<Case> {
    vec![
        Case::new("conv1d", |i| {
            i.x(&[2, 16, 50], 20)?
                .conv1d(&i.x(&[24, 16, 3], 21)?, 1, 1, 1, 1)
        }),
        Case::new("conv1d_stride_dilation", |i| {
            i.x(&[2, 16, 50], 20)?
                .conv1d(&i.x(&[24, 16, 3], 21)?, 2, 2, 2, 1)
        }),
        Case::new("conv1d_depthwise", |i| {
            i.x(&[2, 16, 50], 20)?
                .conv1d(&i.x(&[16, 1, 5], 21)?, 2, 1, 1, 16)
        }),
        Case::new("conv_transpose1d", |i| {
            i.x(&[2, 16, 25], 20)?
                .conv_transpose1d(&i.x(&[16, 12, 4], 21)?, 1, 0, 2, 1, 1)
        }),
        Case::new("conv2d", |i| {
            i.x(&[2, 8, 17, 19], 22)?
                .conv2d(&i.x(&[12, 8, 3, 3], 23)?, 1, 1, 1, 1)
        }),
        Case::new("conv2d_stride", |i| {
            i.x(&[2, 8, 17, 19], 22)?
                .conv2d(&i.x(&[12, 8, 3, 3], 23)?, 1, 2, 1, 1)
        }),
        Case::new("conv2d_1x1", |i| {
            i.x(&[2, 8, 17, 19], 22)?
                .conv2d(&i.x(&[12, 8, 1, 1], 23)?, 0, 1, 1, 1)
        }),
        Case::new("conv2d_depthwise", |i| {
            i.x(&[2, 8, 17, 19], 22)?
                .conv2d(&i.x(&[8, 1, 3, 3], 23)?, 1, 1, 1, 8)
        }),
        Case::new("conv_transpose2d", |i| {
            i.x(&[2, 8, 9, 10], 22)?
                .conv_transpose2d(&i.x(&[8, 6, 4, 4], 23)?, 1, 0, 2, 1)
        }),
        Case::new("avg_pool2d", |i| {
            i.x(&[2, 8, 16, 18], 24)?.avg_pool2d_with_stride(2, 2)
        }),
        Case::new("max_pool2d", |i| {
            i.distinct(&[2, 8, 16, 18], 24)?
                .max_pool2d_with_stride(3, 2)
        }),
        Case::new("upsample_nearest2d", |i| {
            i.x(&[2, 8, 9, 10], 25)?.upsample_nearest2d(18, 20)
        }),
        Case::new("upsample_bilinear2d", |i| {
            i.x(&[2, 8, 9, 10], 25)?.upsample_bilinear2d(17, 23, false)
        }),
        Case::new("upsample_bilinear2d_corners", |i| {
            i.x(&[2, 8, 9, 10], 25)?.upsample_bilinear2d(17, 23, true)
        }),
    ]
}

fn all() -> Vec<Case> {
    [
        elementwise(),
        reductions(),
        conversions(),
        matmuls(),
        indexing(),
        convolutions(),
    ]
    .concat()
}

fn gap_list(backend: &str) -> String {
    format!(
        "{}/src/op_matrix/{backend}.gaps",
        env!("CARGO_MANIFEST_DIR")
    )
}

#[test]
fn cpu_op_matrix_matches_its_gap_list() {
    let mut cases = all();
    if cpu_gemm_sums_in_f16() {
        for (name, limit) in F16_GEMM_LIMITS {
            let at = cases.iter().position(|c| c.name == *name);
            let at = at.unwrap_or_else(|| panic!("no case {name}"));
            cases[at] = cases[at].clone().with_dtype_tolerance(DType::F16, *limit);
        }
    }
    check_gaps(&sweep(&Device::Cpu, &cases), &gap_list("cpu"));
}

#[test]
fn exact_cpu_op_matrix_matches_its_gap_list() {
    // SAFETY: nextest gives each test its own process
    unsafe { std::env::set_var(CPU_EXACT_ENV, "1") };
    assert!(
        cpu_exact(),
        "the switch was read before this test: run it alone"
    );
    check_gaps(&sweep(&Device::Cpu, &all()), &gap_list("cpu"));
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_op_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    check_gaps(&sweep(&device, &all()), &gap_list("cuda"));
}

#[cfg(feature = "metal")]
#[test]
fn metal_op_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_metal(0) else {
        eprintln!("skipping: no Metal device");
        return;
    };
    check_gaps(&sweep(&device, &all()), &gap_list("metal"));
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_op_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_vulkan(0) else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let vendor = super::vendor(&device);
    check_gaps(
        &sweep(&device, &all()),
        &gap_list(&format!("vulkan-{vendor}")),
    );
}
