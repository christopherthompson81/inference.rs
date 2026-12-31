use inference_nn::layers::Activation;
use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Result, Tensor};

use super::{
    FrameUpsample, Names, Rvq, Seanet, SeanetShape, Transformer, TransformerShape,
    TransformerState, tables,
};

// the first codebook is quantized apart from the rest
pub(super) const SEMANTIC: usize = 1;
pub(super) const RATIOS: [usize; 4] = [8, 6, 5, 4];
pub(super) const HEADS: usize = 8;
pub(super) const WINDOW: usize = 250;
pub(super) const EPS: f64 = 1e-5;
pub(super) const THETA: f64 = 10_000.0;
/// The transformer's steps for a frame of codes.
pub(super) const STEPS: usize = 2;
pub(super) const MAX_FRAMES: usize = 1 << 15;

/// Mimi's codes to 24 kHz samples, from the codec's own file.
pub struct Decoder {
    first: Rvq,
    rest: Rvq,
    codebooks: usize,
    upsample: FrameUpsample,
    transformer: Transformer,
    seanet: Seanet,
    device: Device,
}

/// What the decoder keeps of the frames it has read.
#[derive(Default)]
pub struct DecoderStream {
    frame: Option<Tensor>,
    transformer: TransformerState,
    seanet: Vec<Option<Tensor>>,
}

impl Decoder {
    /// Reads the first `codebooks` of those the file holds.
    pub fn new(codebooks: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let device = vb.device().clone();
        let quantizer = vb.pp("quantizer");
        let rvq = |count, half: &str| {
            let vb = quantizer.pp(half);
            let table = tables(1, None, &vb)?[0].dims2()?;
            let out = vb.get_unchecked("output_proj.weight")?.dim(0)?;
            Rvq::new(count, table, out, &vb)
        };
        let seanet = vb.pp("decoder.model");
        let (widest, hidden, kernel) = seanet.get_unchecked("0.conv.conv.weight")?.dims3()?;
        let layers = vb.pp("decoder_transformer.transformer.layers");
        let (intermediate, _) = layers.get_unchecked("0.linear1.weight")?.dims2()?;
        Ok(Self {
            first: rvq(SEMANTIC, "rvq_first")?,
            rest: rvq(codebooks - SEMANTIC, "rvq_rest")?,
            codebooks,
            upsample: FrameUpsample::new(hidden, STEPS, &vb.pp("upsample.convtr.convtr.convtr"))?,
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
                &vb.pp("decoder_transformer.transformer"),
                &device,
            )?,
            seanet: Seanet::decoder(
                &SeanetShape {
                    dimension: hidden,
                    filters: widest >> RATIOS.len(),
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
            device,
        })
    }

    /// The samples of `frames`, a code per codebook each, which follow those `stream` has read.
    pub fn push(&self, stream: &mut DecoderStream, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        if stream.transformer.read / STEPS + frames.len() > MAX_FRAMES {
            inference_tensor::bail!("Mimi decodes up to {MAX_FRAMES} frames of one recording");
        }
        let codes = (0..self.codebooks)
            .flat_map(|book| frames.iter().map(move |frame| frame[book]))
            .collect::<Vec<_>>();
        let codes = Tensor::from_vec(codes, (self.codebooks, frames.len()), &self.device)?;
        let semantic = self.first.decode(&codes.narrow(0, 0, SEMANTIC)?)?;
        let acoustic = codes.narrow(0, SEMANTIC, self.codebooks - SEMANTIC)?;
        let xs = (semantic + self.rest.decode(&acoustic)?)?;
        let xs = self.upsample.step(&xs, &mut stream.frame)?;
        let xs = xs.transpose(1, 2)?.contiguous()?;
        let xs = self.transformer.run(&xs, Some(&mut stream.transformer))?;
        let xs = xs.transpose(1, 2)?.contiguous()?;
        self.seanet
            .step(&xs, &mut stream.seanet)?
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1()
    }
}
