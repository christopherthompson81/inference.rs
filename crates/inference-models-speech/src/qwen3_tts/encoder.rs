//! The 12 Hz codec's encoder, a Mimi (transformers' `MimiModel.encode`): a causal SEANet encoder, a causal
//! transformer, a stride-2 downsampler, and split residual vector quantization to the talker's codebooks.

use inference_nn::layers::Activation;
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::Module;
use inference_tensor::{Device, Result, Tensor};

use super::config::CodecEncoderConfig;
use crate::mimi::{CausalConv, Names, Seanet, SeanetShape, Transformer, TransformerShape};

const CLUSTER_USAGE_EPS: f64 = 1e-5;
// Mimi's 25 Hz transformer frames become the talker's 12.5 Hz ones
const DOWNSAMPLE_STRIDE: usize = 2;

struct Rvq {
    input_proj: Tensor,
    // each codebook's centroids and their squared norms
    codebooks: Vec<(Tensor, Tensor)>,
}

impl Rvq {
    fn new(count: usize, cfg: &CodecEncoderConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let dim = cfg.vector_quantization_hidden_dimension;
        let codebooks = (0..count)
            .map(|i| {
                let vb = vb.pp("layers").pp(i).pp("codebook");
                let usage = vb.get(cfg.codebook_size, "cluster_usage")?;
                let sum = vb.get((cfg.codebook_size, cfg.codebook_dim), "embed_sum")?;
                let embed = sum.broadcast_div(
                    &usage
                        .clamp(CLUSTER_USAGE_EPS, f64::INFINITY)?
                        .unsqueeze(1)?,
                )?;
                let norms = embed.sqr()?.sum(1)?;
                Ok((embed, norms))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            input_proj: vb
                .get((dim, cfg.hidden_size, 1), "input_proj.weight")?
                .squeeze(2)?,
            codebooks,
        })
    }

    // `(frames, hidden)` to each codebook's nearest centroids, `count` rows of `frames`
    fn encode(&self, xs: &Tensor, count: usize) -> Result<Vec<Vec<u32>>> {
        let mut residual = xs.matmul(&self.input_proj.t()?)?;
        let mut codes = Vec::with_capacity(count);
        for (embed, norms) in self.codebooks.iter().take(count) {
            // argmin |x - e|^2 = argmax 2 x.e - |e|^2
            let dots = (residual.matmul(&embed.t()?)? * 2.0)?;
            let indices = dots.broadcast_sub(&norms.unsqueeze(0)?)?.argmax(1)?;
            residual = (residual - embed.embedding(&indices)?)?;
            codes.push(indices.to_vec1::<u32>()?);
        }
        Ok(codes)
    }
}

pub struct CodecEncoder {
    seanet: Seanet,
    transformer: Transformer,
    downsample: CausalConv,
    semantic: Rvq,
    acoustic: Rvq,
    semantic_count: usize,
    /// Samples per 12.5 Hz frame.
    pub downsample_rate: usize,
}

impl CodecEncoder {
    /// `vb` is the codec checkpoint's `encoder` prefix.
    pub fn new(cfg: &CodecEncoderConfig, vb: &ShardedVarBuilder, device: &Device) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let q = vb.pp("quantizer");
        Ok(Self {
            seanet: Seanet::encoder(
                &SeanetShape {
                    dimension: hidden,
                    filters: cfg.num_filters,
                    ratios: &cfg.upsampling_ratios,
                    residual_layers: cfg.num_residual_layers,
                    dilation_growth: cfg.dilation_growth_rate,
                    kernel: cfg.kernel_size,
                    residual_kernel: cfg.residual_kernel_size,
                    last_kernel: cfg.last_kernel_size,
                    compress: cfg.compress,
                    names: Names::Transformers,
                },
                &vb.pp("encoder").pp("layers"),
            )?,
            transformer: Transformer::new(
                &TransformerShape {
                    hidden,
                    intermediate: cfg.intermediate_size,
                    layers: cfg.num_hidden_layers,
                    heads: cfg.num_attention_heads,
                    kv_heads: cfg.num_key_value_heads,
                    head_dim: cfg.head_dim,
                    act: Activation::Gelu,
                    gated: false,
                    eps: cfg.norm_eps,
                    theta: cfg.rope_theta,
                    max_positions: cfg.max_position_embeddings,
                    // the reference's `sliding_window` never reaches the attention
                    window: None,
                },
                Names::Transformers,
                &vb.pp("encoder_transformer"),
                device,
            )?,
            downsample: CausalConv::with(
                hidden,
                hidden,
                (2 * DOWNSAMPLE_STRIDE, DOWNSAMPLE_STRIDE, 1, 1),
                false,
                true,
                &vb.pp("downsample").pp("conv"),
            )?,
            semantic: Rvq::new(
                cfg.num_semantic_quantizers,
                cfg,
                &q.pp("semantic_residual_vector_quantizer"),
            )?,
            acoustic: Rvq::new(
                cfg.num_quantizers - cfg.num_semantic_quantizers,
                cfg,
                &q.pp("acoustic_residual_vector_quantizer"),
            )?,
            semantic_count: cfg.num_semantic_quantizers,
            downsample_rate: cfg.upsampling_ratios.iter().product::<usize>() * DOWNSAMPLE_STRIDE,
        })
    }

    /// Mono 24 kHz samples to `quantizers` codebooks of codes, `(frames, quantizers)` row-major.
    pub fn encode(&self, pcm: &[f32], quantizers: usize, device: &Device) -> Result<Vec<Vec<u32>>> {
        let xs = Tensor::from_slice(pcm, (1, 1, pcm.len()), device)?;
        let xs = self.seanet.forward(&xs)?;
        let xs = self.transformer.forward(&xs.transpose(1, 2)?)?;
        let xs = self.downsample.forward(&xs.transpose(1, 2)?)?;
        let frames = xs.squeeze(0)?.t()?.contiguous()?;
        let mut books = self.semantic.encode(&frames, self.semantic_count)?;
        books.extend(
            self.acoustic
                .encode(&frames, quantizers - self.semantic_count)?,
        );
        // the reference keeps ceil(samples / downsample_rate) frames
        let keep = pcm.len().div_ceil(self.downsample_rate).min(books[0].len());
        Ok((0..keep)
            .map(|t| books.iter().map(|book| book[t]).collect())
            .collect())
    }
}
