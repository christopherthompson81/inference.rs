use inference_nn::layers::Activation;
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};

use super::decoder::{EPS, HEADS, MAX_FRAMES, RATIOS, SEMANTIC, STEPS, THETA, WINDOW};
use super::{
    CausalConv, Names, Seanet, SeanetShape, Transformer, TransformerShape, TransformerState, tables,
};

/// Samples in a frame of codes, at 24 kHz.
pub const FRAME: usize = 1920;

struct Codebook {
    table: Tensor,
    // half of each row's squared length
    bias: Tensor,
}

/// One half of the quantizer: each codebook takes the nearest row to what those before it left.
struct Quantizer {
    input: Linear,
    books: Vec<Codebook>,
}

impl Quantizer {
    fn new(count: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let books = tables(count, None, vb)?.into_iter().map(|table| {
            let bias = (table.sqr()?.sum(D::Minus1)? * 0.5)?;
            Ok(Codebook { table, bias })
        });
        let input = vb.get_unchecked("input_proj.weight")?.squeeze(2)?;
        Ok(Self {
            input: Linear::new(input, None),
            books: books.collect::<Result<_>>()?,
        })
    }

    // of `(frames, width)`, the codes of each book
    fn encode(&self, xs: &Tensor) -> Result<Vec<Tensor>> {
        let mut left = self.input.forward(xs)?;
        let mut codes = Vec::with_capacity(self.books.len());
        for book in &self.books {
            let nearness = left.matmul(&book.table.t()?)?.broadcast_sub(&book.bias)?;
            let code = nearness.argmax(D::Minus1)?;
            left = (left - book.table.index_select(&code, 0)?)?;
            codes.push(code);
        }
        Ok(codes)
    }
}

/// 24 kHz samples to Mimi's codes, from the codec's own file.
pub struct Encoder {
    seanet: Seanet,
    transformer: Transformer,
    downsample: CausalConv,
    first: Quantizer,
    rest: Quantizer,
    device: Device,
}

/// What the encoder keeps of the samples it has read.
#[derive(Default)]
pub struct EncoderStream {
    seanet: Vec<Option<Tensor>>,
    transformer: TransformerState,
    downsample: Option<Tensor>,
}

impl Encoder {
    /// Writes the first `codebooks` of those the file holds. `vb` reads in F32.
    pub fn new(codebooks: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let device = vb.device().clone();
        let seanet = vb.pp("encoder.model");
        let (filters, _, kernel) = seanet.get_unchecked("0.conv.conv.weight")?.dims3()?;
        let layers = vb.pp("encoder_transformer.transformer.layers");
        let (intermediate, hidden) = layers.get_unchecked("0.linear1.weight")?.dims2()?;
        let quantizer = vb.pp("quantizer");
        Ok(Self {
            seanet: Seanet::encoder(
                &SeanetShape {
                    dimension: hidden,
                    filters,
                    ratios: &RATIOS,
                    residual_layers: 1,
                    dilation_growth: 2,
                    kernel,
                    residual_kernel: 3,
                    last_kernel: 3,
                    compress: 2,
                    names: Names::Moshi,
                },
                &seanet,
            )?,
            transformer: Transformer::new(
                &TransformerShape {
                    hidden,
                    intermediate,
                    layers: (0..)
                        .take_while(|i| layers.contains_tensor(&format!("{i}.norm1.weight")))
                        .count(),
                    heads: HEADS,
                    kv_heads: HEADS,
                    head_dim: hidden / HEADS,
                    act: Activation::Gelu,
                    gated: false,
                    eps: EPS,
                    theta: THETA,
                    max_positions: MAX_FRAMES * STEPS,
                    window: Some(WINDOW),
                },
                Names::Moshi,
                &vb.pp("encoder_transformer.transformer"),
                &device,
            )?,
            downsample: CausalConv::with(
                hidden,
                hidden,
                (2 * STEPS, STEPS, 1, 1),
                false,
                true,
                &vb.pp("downsample.conv.conv.conv"),
            )?,
            first: Quantizer::new(SEMANTIC, &quantizer.pp("rvq_first"))?,
            rest: Quantizer::new(codebooks - SEMANTIC, &quantizer.pp("rvq_rest"))?,
            device,
        })
    }

    /// The codes of `samples`, whole frames that follow those `stream` has read: for each frame, one per codebook.
    pub fn push(&self, stream: &mut EncoderStream, samples: &[f32]) -> Result<Vec<Vec<u32>>> {
        if !samples.len().is_multiple_of(FRAME) {
            inference_tensor::bail!("Mimi reads whole frames of {FRAME} samples");
        }
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        if stream.transformer.read / STEPS + samples.len() / FRAME > MAX_FRAMES {
            inference_tensor::bail!("Mimi encodes up to {MAX_FRAMES} frames of one recording");
        }
        let xs = Tensor::from_slice(samples, (1, 1, samples.len()), &self.device)?;
        let xs = self.seanet.step(&xs, &mut stream.seanet)?;
        let xs = xs.transpose(1, 2)?.contiguous()?;
        let xs = self.transformer.run(&xs, Some(&mut stream.transformer))?;
        let xs = xs.transpose(1, 2)?.contiguous()?;
        let xs = self.downsample.step(&xs, &mut stream.downsample)?;
        let xs = xs.squeeze(0)?.t()?.contiguous()?.to_dtype(DType::F32)?;
        let mut codes = self.first.encode(&xs)?;
        codes.extend(self.rest.encode(&xs)?);
        Tensor::stack(&codes, 1)?
            .to_dtype(DType::U32)?
            .to_vec2::<u32>()
    }
}
