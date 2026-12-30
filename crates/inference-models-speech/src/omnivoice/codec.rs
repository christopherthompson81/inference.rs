//! The Higgs Audio v2 tokenizer (transformers' `HiggsAudioV2TokenizerModel`): 24 kHz audio to and from 25 frames a second
//! of residual codes. A DAC encoder and HuBERT read a clip side by side; a DAC decoder writes one.

use std::path::Path;

use inference_audio::mel::resample_hann;
use inference_tensor::nn::{Conv1d, Conv1dConfig, Linear, Module, VarBuilder, linear};
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::dac::{Decoder, DecoderShape, Encoder, Layout};
use crate::hubert::{Hubert, HubertConfig};

const CONFIG: &str = "config.json";
const WEIGHTS: &str = "model.safetensors";
// the zeros the tokenizer adds on each side of HuBERT's samples
const SEMANTIC_PADDING: usize = 160;

#[derive(Clone, Debug, inference_json::FromJson)]
struct AcousticConfig {
    encoder_hidden_size: usize,
    decoder_hidden_size: usize,
    hidden_size: usize,
    downsampling_ratios: Vec<usize>,
    upsampling_ratios: Vec<usize>,
}

#[derive(Clone, Debug, inference_json::FromJson)]
struct CodecConfig {
    acoustic_model_config: AcousticConfig,
    semantic_model_config: HubertConfig,
    block_dilations: Vec<usize>,
    channel_ratios: Vec<usize>,
    strides: Vec<usize>,
    kernel_size: usize,
    unit_kernel_size: usize,
    codebook_dim: usize,
    codebook_size: usize,
    downsample_factor: usize,
    sample_rate: usize,
    semantic_sample_rate: usize,
}

struct Quantizer {
    project_in: Linear,
    project_out: Linear,
    codes: Tensor,
    norms: Tensor,
}

impl Quantizer {
    fn new(cfg: &CodecConfig, width: usize, vb: &VarBuilder) -> Result<Self> {
        let codes = vb
            .pp("codebook")
            .get((cfg.codebook_size, cfg.codebook_dim), "embed")?;
        Ok(Self {
            project_in: linear(width, cfg.codebook_dim, vb.pp("project_in"))?,
            project_out: linear(cfg.codebook_dim, width, vb.pp("project_out"))?,
            norms: codes.sqr()?.sum(1)?.unsqueeze(0)?,
            codes,
        })
    }

    fn decode(&self, codes: &Tensor) -> Result<Tensor> {
        self.project_out
            .forward(&self.codes.index_select(codes, 0)?)
    }

    // the nearest row for each of `(frames, width)`
    fn encode(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.project_in.forward(xs)?;
        let dots = (xs.matmul(&self.codes.t()?)? * 2.0)?;
        dots.broadcast_sub(&self.norms)?.argmax(D::Minus1)
    }
}

// ELU convolutions over HuBERT's features
struct SemanticEncoder {
    conv: Conv1d,
    blocks: Vec<(Vec<(Conv1d, Conv1d)>, Conv1d)>,
}

impl SemanticEncoder {
    fn new(cfg: &CodecConfig, vb: &VarBuilder) -> Result<Self> {
        let conv = |in_c, out_c, kernel: usize, stride, dilation, bias, vb: VarBuilder| {
            let cfg = Conv1dConfig {
                stride,
                dilation,
                padding: (kernel - 1) / 2 * dilation,
                ..Default::default()
            };
            let bias = if bias {
                Some(vb.get(out_c, "bias")?)
            } else {
                None
            };
            Ok::<_, inference_tensor::Error>(Conv1d::new(
                vb.get((out_c, in_c, kernel), "weight")?,
                bias,
                cfg,
            ))
        };
        let width = cfg.semantic_model_config.hidden_size;
        let mut in_c = width;
        let mut blocks = Vec::with_capacity(cfg.strides.len());
        for (i, (&stride, &ratio)) in cfg.strides.iter().zip(&cfg.channel_ratios).enumerate() {
            let vb = vb.pp("conv_blocks").pp(i);
            let units = cfg
                .block_dilations
                .iter()
                .enumerate()
                .map(|(j, &dilation)| {
                    let vb = vb.pp("res_units").pp(j);
                    Ok((
                        conv(
                            in_c,
                            in_c,
                            cfg.unit_kernel_size,
                            1,
                            dilation,
                            false,
                            vb.pp("conv1"),
                        )?,
                        conv(in_c, in_c, 1, 1, 1, false, vb.pp("conv2"))?,
                    ))
                })
                .collect::<Result<_>>()?;
            let kernel = if stride == 1 { 3 } else { 2 * stride };
            let out_c = width * ratio;
            blocks.push((
                units,
                conv(in_c, out_c, kernel, stride, 1, true, vb.pp("conv"))?,
            ));
            in_c = out_c;
        }
        Ok(Self {
            conv: conv(width, width, cfg.kernel_size, 1, 1, false, vb.pp("conv"))?,
            blocks,
        })
    }
}

impl Module for SemanticEncoder {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut xs = xs.apply(&self.conv)?;
        for (units, conv) in &self.blocks {
            for (first, second) in units {
                let ys = xs.elu(1.0)?.apply(first)?.elu(1.0)?.apply(second)?;
                xs = (xs + ys)?;
            }
            xs = xs.apply(conv)?;
        }
        Ok(xs)
    }
}

pub struct HiggsCodec {
    quantizers: Vec<Quantizer>,
    to_acoustic: Linear,
    decoder: Decoder,
    encoder: Encoder,
    hubert: Hubert,
    semantic: SemanticEncoder,
    merge: Linear,
    semantic_rate: u32,
    semantic_step: usize,
    device: Device,
    pub sample_rate: usize,
    /// Samples a frame.
    pub hop: usize,
}

impl HiggsCodec {
    /// `dir` holds the tokenizer's config and weights; `codebooks` of its quantizers are used. It runs in f32 as published.
    pub fn load(dir: &Path, codebooks: usize, device: &Device) -> anyhow::Result<Self> {
        let cfg: CodecConfig = serde_json::from_str(&std::fs::read_to_string(dir.join(CONFIG))?)?;
        // SAFETY: the weights are read-only for the model's life; a file changed underneath it is undefined
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[dir.join(WEIGHTS)], DType::F32, device)?
        };
        let acoustic = &cfg.acoustic_model_config;
        let width = acoustic.hidden_size + cfg.semantic_model_config.hidden_size;
        let hop = acoustic.downsampling_ratios.iter().product::<usize>();
        let quantizers = (0..codebooks)
            .map(|i| Quantizer::new(&cfg, width, &vb.pp("quantizer").pp("quantizers").pp(i)))
            .collect::<Result<_>>()?;
        let shape = DecoderShape {
            in_c: acoustic.hidden_size,
            out_c: 1,
            channels: acoustic.decoder_hidden_size,
            rates: &acoustic.upsampling_ratios,
            layout: Layout::Transformers,
            whole_odd_strides: true,
        };
        Ok(Self {
            quantizers,
            to_acoustic: linear(width, acoustic.hidden_size, vb.pp("fc2"))?,
            decoder: Decoder::new(&shape, vb.pp("acoustic_decoder"))?,
            encoder: Encoder::new(
                acoustic.encoder_hidden_size,
                &acoustic.downsampling_ratios,
                acoustic.hidden_size,
                vb.pp("acoustic_encoder"),
            )?,
            hubert: Hubert::new(&cfg.semantic_model_config, vb.pp("semantic_model"))?,
            semantic: SemanticEncoder::new(&cfg, &vb.pp("encoder_semantic"))?,
            merge: linear(width, width, vb.pp("fc"))?,
            semantic_rate: u32::try_from(cfg.semantic_sample_rate)?,
            semantic_step: hop * cfg.semantic_sample_rate / cfg.sample_rate / cfg.downsample_factor,
            device: device.clone(),
            sample_rate: cfg.sample_rate,
            hop,
        })
    }

    /// Codes, a row of frames for each codebook, to samples.
    pub fn decode(&self, codes: &[Vec<u32>]) -> Result<Vec<f32>> {
        let mut sum: Option<Tensor> = None;
        for (quantizer, codes) in self.quantizers.iter().zip(codes) {
            let row = quantizer.decode(&Tensor::new(codes.as_slice(), &self.device)?)?;
            sum = Some(match sum {
                Some(sum) => (sum + row)?,
                None => row,
            });
        }
        let Some(sum) = sum else {
            return Ok(Vec::new());
        };
        let xs = self.to_acoustic.forward(&sum)?.t()?.unsqueeze(0)?;
        xs.apply(&self.decoder)?.flatten_all()?.to_vec1()
    }

    /// Whole frames of mono samples at the codec's rate to codes, a row of frames for each codebook.
    pub fn encode(&self, samples: &[f32]) -> Result<Vec<Vec<u32>>> {
        #[allow(clippy::cast_possible_truncation)]
        let semantic = resample_hann(samples, self.sample_rate as u32, self.semantic_rate);
        let semantic = Tensor::from_slice(&semantic, (1, semantic.len()), &self.device)?
            .pad_with_zeros(1, SEMANTIC_PADDING, SEMANTIC_PADDING)?;
        let hidden = self.hubert.mean_hidden(&semantic)?;
        let kept = (0..hidden.dim(1)?)
            .step_by(self.semantic_step)
            .map(|i| i as i64)
            .collect::<Vec<_>>();
        let hidden = hidden.index_select(&Tensor::new(kept, &self.device)?, 1)?;
        let semantic = hidden.transpose(1, 2)?.apply(&self.semantic)?;
        let mut xs = Tensor::from_slice(samples, (1, 1, samples.len()), &self.device)?;
        if self.encoder.frames(samples.len()) != semantic.dim(2)? {
            xs = xs.pad_with_zeros(2, self.hop / 2, self.hop / 2)?;
        }
        let xs = Tensor::cat(&[xs.apply(&self.encoder)?, semantic], 1)?;
        let mut residual = self.merge.forward(&xs.squeeze(0)?.t()?)?;
        self.quantizers
            .iter()
            .map(|quantizer| {
                let codes = quantizer.encode(&residual)?;
                residual = (&residual - quantizer.decode(&codes)?)?;
                codes.to_vec1::<u32>()
            })
            .collect()
    }
}
