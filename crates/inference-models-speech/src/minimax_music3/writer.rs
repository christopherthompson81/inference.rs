//! The two decoders that write a song: a Qwen3 that picks each frame's semantic code, and a small one that picks its
//! residual codes one after another from the first one's state.

use inference_nn::decoder::DecoderStack;
use inference_quant::{Shard, ShardedVarBuilder};
use inference_tensor::nn::{Embedding, Linear, Module};
use inference_tensor::{DType, Device, Result, Tensor};

use super::config::{DEPTH_PARTS, DepthConfig, WriterConfig};
use super::prompt::{CODES, FIRST_CODE, SONG_END, unasked};
use crate::mimi::linear;
use crate::stack::{self, StackCache};

// both decoders', where the flow has its own
const GUIDANCE: f64 = 1.5;
// guidance picks among the codes the song's own prompt finds likeliest
const LIKELIEST: usize = 50;
const ROWS: usize = 2;

pub struct Writer {
    stack: DecoderStack,
    // of the song's end and what follows it, up to the last code
    head: Linear,
    depth: Depth,
    cfg: WriterConfig,
    device: Device,
}

struct Depth {
    stack: DecoderStack,
    projection: Linear,
    // the residual codebooks' in turn
    codes: Embedding,
    heads: Vec<Linear>,
    cfg: DepthConfig,
}

impl Depth {
    fn new(cfg: DepthConfig, vb: &ShardedVarBuilder, device: &Device) -> Result<Self> {
        let (width, codes) = (cfg.hidden_size, cfg.audio_vocab_size);
        let residual = cfg.num_codebooks - 1;
        let heads = vb.pp("audio_heads");
        let table = vb.get((residual * codes, width), "audio_embeddings.weight")?;
        Ok(Self {
            stack: stack::load(
                &cfg.spec(),
                vb.clone().with_stored_parts(&DEPTH_PARTS),
                device,
            )?,
            projection: linear(width, width, false, &vb.pp("projection"))?,
            codes: Embedding::new(table, width),
            heads: (0..residual)
                .map(|i| linear(width, codes, false, &heads.pp(i)))
                .collect::<Result<_>>()?,
            cfg,
        })
    }

    /// `(1, 1, width)`
    fn embed(&self, codebook: usize, code: u32) -> Result<Tensor> {
        let row = codebook * self.cfg.audio_vocab_size + code as usize;
        let row = u32::try_from(row).map_err(inference_tensor::Error::wrap)?;
        let row = Tensor::new(&[[row]], self.codes.embeddings().device())?;
        self.codes.forward(&row)
    }
}

/// `(2, .., width)`, the asked row and the unasked, as the asked led further from the unasked.
fn guided(rows: &Tensor) -> Result<[Tensor; 2]> {
    let rows = rows.to_dtype(DType::F32)?;
    let (asked, unasked) = (rows.narrow(0, 0, 1)?, rows.narrow(0, 1, 1)?);
    let guided = (&unasked + ((&asked - &unasked)? * GUIDANCE)?)?;
    Ok([asked, guided])
}

fn values(xs: &Tensor) -> Result<Vec<f32>> {
    xs.flatten_all()?.to_vec1()
}

/// One frame of a song.
pub struct Frame {
    /// The semantic code, then the residual ones.
    pub codes: Vec<u32>,
    /// `(1, codes, width)`: the states each of them was picked from.
    pub states: Tensor,
}

/// Picks a code from the logits of a codebook, 0 the semantic one's.
pub type Pick<'a> = &'a mut dyn FnMut(usize, &[f32]) -> u32;

/// A song being written.
pub struct Writing<'a> {
    writer: &'a Writer,
    cache: StackCache,
    depth_cache: StackCache,
    // `(2, 1, width)`
    state: Tensor,
}

impl Writer {
    pub fn new(
        cfg: WriterConfig,
        vb: &ShardedVarBuilder,
        depth: DepthConfig,
        depth_vb: &ShardedVarBuilder,
        device: &Device,
    ) -> Result<Self> {
        let shape = (cfg.vocab_size, cfg.hidden_size);
        let rows = Shard::Offset {
            dim: 0,
            offset: SONG_END as usize,
            len: (FIRST_CODE + CODES - SONG_END) as usize,
        };
        let head = vb.get_with_hints(shape, "lm_head.weight", rows)?;
        Ok(Self {
            stack: stack::load(&cfg.spec(), vb.pp("model"), device)?,
            head: Linear::new(head.contiguous()?, None),
            depth: Depth::new(depth, depth_vb, device)?,
            cfg,
            device: device.clone(),
        })
    }

    /// The frames that fit after a prompt of so many tokens.
    pub fn room(&self, prompt: usize) -> usize {
        self.cfg.max_position_embeddings.saturating_sub(prompt)
    }

    fn embed(&self, code: u32) -> Result<Tensor> {
        let id = Tensor::new(&[[FIRST_CODE + code]], &self.device)?;
        self.stack.embed(&id)
    }

    pub fn after(&self, prompt: &[u32]) -> Result<Writing<'_>> {
        let ids = [prompt, &unasked(prompt)].concat();
        let ids = Tensor::from_vec(ids, (ROWS, prompt.len()), &self.device)?;
        let cache = |layers, positions| StackCache::new(layers, positions);
        let mut writing = Writing {
            writer: self,
            cache: cache(self.cfg.num_hidden_layers, self.cfg.max_position_embeddings),
            depth_cache: cache(
                self.depth.cfg.num_layers,
                self.depth.cfg.max_position_embeddings,
            ),
            state: Tensor::zeros((ROWS, 1, self.cfg.hidden_size), DType::F32, &Device::Cpu)?,
        };
        writing.read(self.stack.embed(&ids)?)?;
        Ok(writing)
    }
}

impl Writing<'_> {
    fn read(&mut self, xs: Tensor) -> Result<()> {
        let offset = self.cache.0[0].current_seq_len();
        let hidden = self
            .writer
            .stack
            .forward_cached(xs, &mut self.cache.0, offset)?;
        self.state = hidden.narrow(1, hidden.dim(1)? - 1, 1)?;
        Ok(())
    }

    /// The logits of the semantic codes, after that of the song's end.
    pub fn logits(&self) -> Result<Vec<f32>> {
        let [asked, guided] = guided(&self.writer.head.forward(&self.state)?)?;
        let (asked, mut guided) = (values(&asked)?, values(&guided)?);
        let codes = (FIRST_CODE - SONG_END) as usize;
        // the ids between the end and the first code are no part of a song
        let can_be = |i: usize| i == 0 || i >= codes;
        let mut ranked = asked
            .iter()
            .enumerate()
            .filter_map(|(i, logit)| can_be(i).then_some(*logit))
            .collect::<Vec<_>>();
        let (_, least, _) = ranked.select_nth_unstable_by(LIKELIEST - 1, |a, b| b.total_cmp(a));
        let least = *least;
        for (i, logit) in guided.iter_mut().enumerate() {
            if !can_be(i) || asked[i] < least {
                *logit = f32::NEG_INFINITY;
            }
        }
        guided.drain(1..codes);
        Ok(guided)
    }

    /// The frame whose semantic code is `code`.
    pub fn frame(&mut self, code: u32, pick: Pick) -> Result<Frame> {
        let depth = &self.writer.depth;
        self.depth_cache.reset();
        let both = |xs: Tensor| depth.projection.forward(&xs)?.repeat((ROWS, 1, 1));
        let state = self.state.contiguous()?;
        let mut xs = Tensor::cat(
            &[
                &depth.projection.forward(&state)?,
                &both(self.writer.embed(code)?)?,
            ],
            1,
        )?;
        let mut codes = vec![code];
        let mut states = vec![state.narrow(0, 0, 1)?];
        let mut read = 0;
        for (i, head) in depth.heads.iter().enumerate() {
            let len = xs.dim(1)?;
            let hidden = depth
                .stack
                .forward_cached(xs, &mut self.depth_cache.0, read)?;
            read += len;
            let last = hidden.narrow(1, len - 1, 1)?.contiguous()?;
            let [_, logits] = guided(&head.forward(&last)?)?;
            let code = pick(i + 1, &values(&logits)?);
            codes.push(code);
            states.push(last.narrow(0, 0, 1)?);
            if i + 1 == depth.heads.len() {
                break;
            }
            xs = both(depth.embed(i, code)?)?;
        }
        Ok(Frame {
            codes,
            states: Tensor::cat(&states, 1)?,
        })
    }

    /// Goes on after a frame's `codes`.
    pub fn push(&mut self, codes: &[u32]) -> Result<()> {
        let mut sum = self.writer.embed(codes[0])?;
        for (i, &code) in codes[1..].iter().enumerate() {
            sum = (sum + self.writer.depth.embed(i, code)?)?;
        }
        #[allow(clippy::cast_precision_loss)]
        let scale = (codes.len() as f64).powf(-0.5);
        self.read((sum * scale)?.repeat((ROWS, 1, 1))?)
    }
}
