//! The two language models: one reads the text and what was spoken and says the first code of the next frame, the other
//! fills in the rest of the frame from what the first one was thinking.

use std::sync::{Mutex, PoisonError};

use inference_nn::decoder::DecoderStack;
use inference_quant::{Shard, ShardedVarBuilder};
use inference_tensor::nn::Linear;
use inference_tensor::nn::Module;
use inference_tensor::{D, DType, Device, Result, Tensor};

use super::codec::Frame;
use super::config::{FishS2Config, Layout};
use crate::stack::{self, StackCache};

/// What the next frame is drawn from.
pub struct Thought {
    /// `(1, 1, width)`
    pub hidden: Tensor,
    /// Of the end, then of every semantic code.
    pub logits: Vec<f32>,
}

/// A frame as it is drawn, still on the device.
pub struct Drawn {
    /// Every code but the first, `(codebooks - 1)`.
    pub rest: Tensor,
    /// How the first model reads the frame, `(1, 1, width)`.
    pub row: Tensor,
}

/// A part of what the first model reads.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Text(Vec<u32>),
    Speech(Vec<Frame>),
}

pub struct Speaker {
    text: DecoderStack,
    // the end's embedding above the semantic codes', which are the logits' weights too
    band: Tensor,
    head: Linear,
    // the codebooks one after another
    codebooks: Tensor,
    codebook_size: usize,
    audio: DecoderStack,
    codes: Tensor,
    code_head: Linear,
    frame: Mutex<StackCache>,
    cfg: FishS2Config,
    dtype: DType,
    device: Device,
}

fn rows(start: usize, len: usize) -> Shard {
    Shard::Offset {
        dim: 0,
        offset: start,
        len,
    }
}

impl Speaker {
    /// `residual` is how many of the codes past the first in a frame the codec knows.
    pub fn new(
        cfg: &FishS2Config,
        layout: Layout,
        residual: usize,
        vb: &ShardedVarBuilder,
        device: &Device,
    ) -> Result<Self> {
        let (text, audio) = (&cfg.text_config, &cfg.audio_decoder_config);
        let (width, codes) = (text.dim, audio.vocab_size);
        let (vb_text, vb_audio) = (vb.pp("text_model.model"), vb.pp("audio_decoder"));
        let spec = text.spec(layout, true);
        let table = vb_text.pp(spec.module_names.embed_tokens);
        let part =
            |start, len| table.get_with_hints((text.vocab_size, width), "weight", rows(start, len));
        let band = Tensor::cat(
            &[
                part(cfg.eos_token_id, 1)?,
                part(cfg.semantic_start_token_id, codes)?,
            ],
            0,
        )?;
        // codes close to each other in likelihood would tie in bf16
        let band = band.to_dtype(DType::F32)?;
        // llama.cpp's converter has cut it already
        let stored = match layout {
            Layout::Fish => codes,
            Layout::Llama => residual,
        };
        let code_head = vb_audio
            .get_with_hints((stored, width), "output.weight", rows(0, residual))?
            .to_dtype(DType::F32)?;
        Ok(Self {
            text: stack::load(&spec, vb_text, device)?,
            head: Linear::new(band.clone(), None),
            band,
            codebooks: vb_audio.get(
                (audio.num_codebooks * codes, width),
                "codebook_embeddings.weight",
            )?,
            codebook_size: codes,
            codes: vb_audio.get((codes, width), "embeddings.weight")?,
            audio: stack::load(&audio.spec(layout, false), vb_audio, device)?,
            code_head: Linear::new(code_head, None),
            frame: Mutex::new(StackCache::new(audio.n_layer, audio.max_seq_len)),
            cfg: cfg.clone(),
            dtype: vb.dtype(),
            device: device.clone(),
        })
    }

    pub fn cache(&self) -> StackCache {
        let text = &self.cfg.text_config;
        StackCache::new(text.n_layer, text.max_seq_len)
    }

    // the semantic token's row and each codebook's, summed and scaled by the root of their number: `(1, frames, width)`
    fn mixed(&self, semantic: &Tensor, codes: &Tensor) -> Result<Tensor> {
        let (frames, codebooks) = codes.dims2()?;
        let token = self.band.index_select(semantic, 0)?;
        let codes = self.codebooks.index_select(&codes.flatten_all()?, 0)?;
        let sum = codes
            .reshape((frames, codebooks, ()))?
            .to_dtype(DType::F32)?
            .sum(1)?;
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / ((codebooks + 1) as f64).sqrt();
        ((sum + token)? * scale)?.unsqueeze(0)?.to_dtype(self.dtype)
    }

    /// How the first model reads `frames`, `(1, frames, width)`.
    pub fn speech(&self, frames: &[Frame]) -> Result<Tensor> {
        let ids = |of: &dyn Fn(usize, u32) -> usize| {
            let ids = frames.iter().flat_map(|frame| frame.iter().enumerate());
            ids.map(|(g, &code)| u32::try_from(of(g, code)))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(inference_tensor::Error::wrap)
        };
        let codes = ids(&|g, code| g * self.codebook_size + code as usize)?;
        let semantic = frames.iter().map(|frame| frame[0] + 1).collect::<Vec<_>>();
        let codes = Tensor::from_vec(codes, (frames.len(), ()), &self.device)?;
        self.mixed(&Tensor::new(semantic, &self.device)?, &codes)
    }

    /// What comes after `row`, `(1, steps, width)`, which follows what `cache` holds.
    pub fn follow(&self, row: Tensor, cache: &mut StackCache) -> Result<Thought> {
        let read = cache.0[0].current_seq_len();
        let hidden = self.text.forward_cached(row, &mut cache.0, read)?;
        let hidden = hidden.narrow(1, hidden.dim(1)? - 1, 1)?;
        let logits = self.head.forward(&hidden.to_dtype(DType::F32)?)?;
        Ok(Thought {
            hidden,
            logits: logits.flatten_all()?.to_vec1::<f32>()?,
        })
    }

    pub fn read(&self, parts: &[Part], cache: &mut StackCache) -> Result<Thought> {
        let rows = parts
            .iter()
            .map(|part| match part {
                Part::Text(ids) => {
                    let ids = Tensor::new(ids.as_slice(), &self.device)?;
                    self.text.embed(&ids.unsqueeze(0)?)
                }
                Part::Speech(frames) => self.speech(frames),
            })
            .collect::<Result<Vec<_>>>()?;
        self.follow(Tensor::cat(&rows, 1)?, cache)
    }

    /// The frame that begins with `semantic`: each later code is the likeliest after those before it.
    pub fn draw(&self, hidden: &Tensor, semantic: u32) -> Result<Drawn> {
        let codebooks = self.cfg.audio_decoder_config.num_codebooks;
        let mut cache = self.frame.lock().unwrap_or_else(PoisonError::into_inner);
        cache.reset();
        let mut code = Tensor::new(&[semantic], &self.device)?;
        let embed = |code: &Tensor| self.codes.index_select(code, 0)?.unsqueeze(0);
        let mut codes = vec![code.clone()];
        let mut xs = Tensor::cat(&[hidden, &embed(&code)?], 1)?;
        let mut read = 0;
        while codes.len() < codebooks {
            let steps = xs.dim(1)?;
            let hidden = self.audio.forward_cached(xs, &mut cache.0, read)?;
            read += steps;
            let last = hidden.narrow(1, steps - 1, 1)?.to_dtype(DType::F32)?;
            let logits = self.code_head.forward(&last)?;
            code = logits.argmax(D::Minus1)?.flatten_all()?;
            xs = embed(&code)?;
            codes.push(code);
        }
        let codes = Tensor::cat(&codes, 0)?;
        #[allow(clippy::cast_possible_truncation)]
        let starts = Tensor::arange_step(
            0u32,
            (codebooks * self.codebook_size) as u32,
            self.codebook_size as u32,
            &self.device,
        )?;
        let token = Tensor::new(&[semantic + 1], &self.device)?;
        Ok(Drawn {
            row: self.mixed(&token, &(&codes + starts)?.unsqueeze(0)?)?,
            rest: codes.narrow(0, 1, codebooks - 1)?,
        })
    }
}
