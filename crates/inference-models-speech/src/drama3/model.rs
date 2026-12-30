//! The language model's first codes, and the tower that says the rest of each frame.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use inference_nn::decoder::{
    DecoderSpec, DecoderStack, EMBEDS_ONLY, GateAct, ModuleNames, OutputGate, QkNorm, RopeKind,
};
use inference_nn::layers::RmsNorm;
use inference_nn::model::BackboneReader;
use inference_quant::{QuantMethod, ShardedVarBuilder};
use inference_tensor::nn::Module;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::fish_s2::Frame;
use crate::layers::Activation;
use crate::stack::{self, StackCache};

/// The tower's shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Drama3Config {
    pub dim: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f64,
    pub theta: f32,
    /// The features of a head that turn with the position.
    pub rotary_dim: usize,
    /// The layers before the first that says a code.
    pub shared: usize,
    pub codebooks: usize,
    pub codebook_size: usize,
    pub positions: usize,
}

impl Drama3Config {
    fn spec(&self) -> DecoderSpec {
        DecoderSpec {
            vocab_size: EMBEDS_ONLY,
            hidden_size: self.dim,
            intermediate_size: self.intermediate,
            num_heads: self.heads,
            num_kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            hidden_act: Activation::Silu,
            rms_norm_eps: self.eps,
            rope: RopeKind::Partial {
                theta: self.theta,
                rotary_dim: self.rotary_dim,
                is_gpt_neox: Some(false),
            },
            adjacent_rope: true,
            max_position_embeddings: self.positions,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            output_gate: Some(OutputGate {
                proj: "gate_proj",
                act: GateAct::Sigmoid,
                per_head: false,
                bias: None,
            }),
            module_names: ModuleNames::HF,
            layer_windows: vec![None],
            ..Default::default()
        }
    }
}

// a layer reads a code of the next frame beside what the layer before it was thinking
struct Layer {
    codes: Tensor,
    code_norm: RmsNorm,
    hidden_norm: RmsNorm,
    mix: Arc<dyn QuantMethod>,
    block: DecoderStack,
}

// what a layer is told beside the codes: which rows a frame follows, and the frames they are themselves
struct Known {
    speaks: Tensor,
    said: Option<Tensor>,
}

impl Layer {
    fn new(cfg: &Drama3Config, vb: ShardedVarBuilder, device: &Device) -> Result<Self> {
        let norm = |name| RmsNorm::new(cfg.dim, cfg.eps, vb.pp(name));
        Ok(Self {
            codes: vb.get((cfg.codebook_size, cfg.dim), "codes.weight")?,
            code_norm: norm("code_norm")?,
            hidden_norm: norm("hidden_norm")?,
            mix: inference_quant::linear_no_bias(2 * cfg.dim, cfg.dim, &None, vb.pp("mix"))?,
            block: stack::load(&cfg.spec(), vb.clone(), device)?,
        })
    }

    fn forward(
        &self,
        hidden: &Tensor,
        codes: &Tensor,
        known: Option<&Known>,
        cache: &mut StackCache,
    ) -> Result<Tensor> {
        let read = cache.0[0].current_seq_len();
        let mut codes = self.codes.index_select(codes, 0)?.unsqueeze(0)?;
        if let Some(known) = known {
            codes = codes.broadcast_mul(&known.speaks)?;
            if let Some(said) = &known.said {
                codes = (codes + said)?;
            }
        }
        let codes = self.code_norm.forward(&codes)?;
        let hidden = self.hidden_norm.forward(hidden)?;
        let mixed = self.mix.forward(&Tensor::cat(&[codes, hidden], 2)?)?;
        self.block.forward_cached(mixed, &mut cache.0, read)
    }
}

/// The layers that fill in a frame, and the embeddings of its codes.
pub struct Tower {
    layers: Vec<Layer>,
    // a codebook's page each
    heads: Tensor,
    codebooks: Tensor,
    semantic: Tensor,
    cfg: Drama3Config,
    dtype: DType,
    device: Device,
}

impl Tower {
    pub fn new(cfg: &Drama3Config, vb: &ShardedVarBuilder, device: &Device) -> Result<Self> {
        let said = cfg.codebooks - 1;
        Ok(Self {
            layers: (0..cfg.shared + said)
                .map(|i| Layer::new(cfg, vb.pp("tower").pp(i), device))
                .collect::<Result<_>>()?,
            heads: vb.get((said, cfg.codebook_size, cfg.dim), "heads.weight")?,
            codebooks: vb.get(
                (cfg.codebooks * cfg.codebook_size, cfg.dim),
                "codebooks.weight",
            )?,
            semantic: vb.get((cfg.codebook_size, cfg.dim), "semantic.weight")?,
            cfg: cfg.clone(),
            dtype: vb.dtype(),
            device: device.clone(),
        })
    }

    pub fn config(&self) -> &Drama3Config {
        &self.cfg
    }

    fn ids(&self, ids: Vec<u32>) -> Result<Tensor> {
        let len = ids.len();
        Tensor::from_vec(ids, len, &self.device)
    }

    fn entry(&self, codebook: usize, code: u32) -> u32 {
        u32::try_from(codebook * self.cfg.codebook_size).expect("a table's rows fit") + code
    }

    /// How the language model reads `frames`, by their first two codes: `(1, frames, dim)`.
    fn rows(&self, frames: &[Frame]) -> Result<Tensor> {
        let first = self.ids(frames.iter().map(|frame| frame[0]).collect())?;
        let second = self.ids(frames.iter().map(|frame| self.entry(1, frame[1])).collect())?;
        let first = self.semantic.index_select(&first, 0)?;
        let second = self.codebooks.index_select(&second, 0)?;
        let sum = (first.to_dtype(DType::F32)? + second.to_dtype(DType::F32)?)?;
        (sum * std::f64::consts::FRAC_1_SQRT_2)?
            .unsqueeze(0)?
            .to_dtype(self.dtype)
    }

    // the codes of `frames` the language model does not read, summed: `(1, frames, dim)`
    fn unread(&self, frames: &[&Frame]) -> Result<Tensor> {
        let ids = frames.iter().flat_map(|frame| {
            let codes = frame.iter().enumerate().skip(2);
            codes.map(|(g, &code)| self.entry(g, code))
        });
        self.codebooks
            .index_select(&self.ids(ids.collect())?, 0)?
            .reshape((1, frames.len(), self.cfg.codebooks - 2, self.cfg.dim))?
            .to_dtype(DType::F32)?
            .sum(2)?
            .to_dtype(self.dtype)
    }

    // `(1, rows, 1)`
    fn switch(&self, on: &[bool]) -> Result<Tensor> {
        let on = on
            .iter()
            .map(|&on| if on { 1f32 } else { 0.0 })
            .collect::<Vec<_>>();
        Tensor::from_vec(on, (1, (), 1), &self.device)?.to_dtype(self.dtype)
    }

    fn cache(&self) -> Vec<StackCache> {
        let layers = self.layers.iter();
        layers
            .map(|_| StackCache::new(1, self.cfg.positions))
            .collect()
    }

    // the prompt's rows but the last: `rows` holds the frame of each, where it has one, and the last's after them
    fn read(
        &self,
        hidden: &Tensor,
        rows: &[Option<&Frame>],
        cache: &mut [StackCache],
        look: &mut dyn FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<()> {
        let next = &rows[1..];
        let blank = vec![0; self.cfg.codebooks];
        let said = rows[..next.len()]
            .iter()
            .map(|row| row.is_some())
            .collect::<Vec<_>>();
        let speaks = self.switch(&next.iter().map(|row| row.is_some()).collect::<Vec<_>>())?;
        let mut known = Known { speaks, said: None };
        if said.contains(&true) {
            let frames = rows[..next.len()].iter().map(|row| row.unwrap_or(&blank));
            let unread = self.unread(&frames.collect::<Vec<_>>())?;
            known.said = Some(unread.broadcast_mul(&self.switch(&said)?)?);
        }
        let mut hidden = hidden.clone();
        for (i, (layer, cache)) in self.layers.iter().zip(cache).enumerate() {
            let codebook = i.saturating_sub(self.cfg.shared);
            let codes = next.iter().map(|row| row.unwrap_or(&blank)[codebook]);
            let codes = self.ids(codes.collect())?;
            hidden = layer.forward(&hidden, &codes, Some(&known), cache)?;
            known.said = None;
            look(i, &hidden)?;
        }
        Ok(())
    }

    // the frame that begins with `first`, after the row `hidden` that was the frame `before` if one
    fn tell(
        &self,
        hidden: &Tensor,
        first: u32,
        before: Option<&Frame>,
        cache: &mut [StackCache],
        draw: &mut dyn FnMut(&[f32]) -> u32,
        look: &mut dyn FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<Frame> {
        let mut known = match before {
            Some(frame) => Some(Known {
                speaks: self.switch(&[true])?,
                said: Some(self.unread(&[frame])?),
            }),
            None => None,
        };
        let mut hidden = hidden.clone();
        let mut frame = vec![first];
        for (i, (layer, cache)) in self.layers.iter().zip(cache).enumerate() {
            let code = self.ids(vec![frame[frame.len() - 1]])?;
            hidden = layer.forward(&hidden, &code, known.take().as_ref(), cache)?;
            look(i, &hidden)?;
            if let Some(page) = i.checked_sub(self.cfg.shared) {
                // codes close to each other in likelihood would tie in bf16
                let head = self.heads.get(page)?.to_dtype(DType::F32)?;
                let logits = hidden
                    .to_dtype(DType::F32)?
                    .reshape((1, self.cfg.dim))?
                    .matmul(&head.t()?)?;
                frame.push(draw(&logits.flatten_all()?.to_vec1::<f32>()?));
            }
        }
        Ok(frame)
    }
}

/// What the next frame is drawn from.
pub struct Thought {
    /// `(1, 1, dim)`
    pub hidden: Tensor,
    /// Of the end, then of every semantic code.
    pub logits: Vec<f32>,
}

/// A part of what the language model reads.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Text(Vec<u32>),
    Speech(Vec<Frame>),
}

impl Part {
    pub fn len(&self) -> usize {
        match self {
            Self::Text(ids) => ids.len(),
            Self::Speech(frames) => frames.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct Speaker {
    // one speech at a time: the language model keeps what it read in itself
    backbone: Mutex<BackboneReader>,
    tower: Tower,
    first: u32,
    end: u32,
    positions: usize,
    device: Device,
}

/// A layer of the tower and what it left, for whoever watches.
pub type Told<'a> = &'a mut dyn FnMut(usize, &Tensor) -> Result<()>;

/// A speech as it is spoken.
pub struct Talk<'a> {
    speaker: &'a Speaker,
    backbone: MutexGuard<'a, BackboneReader>,
    cache: Vec<StackCache>,
    thought: Thought,
    frame: Option<Frame>,
    read: usize,
}

impl Speaker {
    /// `first` is the token of the first semantic code, which the others follow, and `end` the one that ends a speech.
    pub fn new(backbone: BackboneReader, tower: Tower, first: u32, end: u32) -> Result<Self> {
        Ok(Self {
            positions: backbone.positions().min(tower.cfg.positions),
            device: backbone.device().clone(),
            backbone: Mutex::new(backbone),
            tower,
            first,
            end,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The rows a speech can have, its prompt's among them.
    pub fn positions(&self) -> usize {
        self.positions
    }

    pub fn tower(&self) -> &Tower {
        &self.tower
    }

    /// How the language model reads `frames`.
    pub fn speech(&self, frames: &[Frame]) -> Result<Tensor> {
        self.tower.rows(frames)
    }

    fn think(&self, backbone: &BackboneReader, hidden: Tensor) -> Result<Thought> {
        let logits = backbone.logits(&hidden)?.flatten_all()?;
        let end = logits.narrow(0, self.end as usize, 1)?;
        let codes = logits.narrow(0, self.first as usize, self.tower.cfg.codebook_size)?;
        Ok(Thought {
            hidden: hidden.to_device(&self.tower.device)?,
            logits: Tensor::cat(&[end, codes], 0)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?,
        })
    }

    pub fn start(&self, parts: &[Part]) -> Result<Talk<'_>> {
        self.start_watched(parts, &mut |_, _| Ok(()))
    }

    /// Reads a prompt, whose rows but the last go through the tower too.
    pub fn start_watched(&self, parts: &[Part], look: Told) -> Result<Talk<'_>> {
        let backbone = self.backbone.lock().unwrap_or_else(PoisonError::into_inner);
        backbone.restart()?;
        let rows = parts
            .iter()
            .filter(|part| !part.is_empty())
            .map(|part| match part {
                Part::Text(ids) => {
                    let ids = Tensor::new(ids.as_slice(), &self.device)?.unsqueeze(0)?;
                    backbone.embed(&ids)?.to_device(&self.device)
                }
                Part::Speech(frames) => self.speech(frames)?.to_device(&self.device),
            })
            .collect::<Result<Vec<_>>>()?;
        let hidden = backbone.read(Tensor::cat(&rows, 1)?, 0)?;
        let read = hidden.dim(1)?;
        let mut cache = self.tower.cache();
        if read > 1 {
            let frames = parts.iter().flat_map(|part| match part {
                Part::Text(ids) => ids.iter().map(|_| None).collect::<Vec<_>>(),
                Part::Speech(frames) => frames.iter().map(Some).collect(),
            });
            let before = hidden.narrow(1, 0, read - 1)?;
            let before = before.to_device(&self.tower.device)?;
            self.tower
                .read(&before, &frames.collect::<Vec<_>>(), &mut cache, look)?;
        }
        let thought = self.think(&backbone, hidden.narrow(1, read - 1, 1)?)?;
        Ok(Talk {
            speaker: self,
            backbone,
            cache,
            thought,
            frame: None,
            read,
        })
    }
}

impl Talk<'_> {
    pub fn thought(&self) -> &Thought {
        &self.thought
    }

    /// The frame that begins with `first`, each later code by `draw` from its logits.
    pub fn tell(&mut self, first: u32, draw: &mut dyn FnMut(&[f32]) -> u32) -> Result<Frame> {
        self.tell_watched(first, draw, &mut |_, _| Ok(()))
    }

    pub fn tell_watched(
        &mut self,
        first: u32,
        draw: &mut dyn FnMut(&[f32]) -> u32,
        look: Told,
    ) -> Result<Frame> {
        let before = self.frame.as_ref();
        let tower = &self.speaker.tower;
        let hidden = &self.thought.hidden;
        let frame = tower.tell(hidden, first, before, &mut self.cache, draw, look)?;
        self.frame = Some(frame.clone());
        Ok(frame)
    }

    /// Reads the frame told last.
    pub fn follow(&mut self) -> Result<()> {
        let Some(frame) = &self.frame else {
            inference_tensor::bail!("there is no frame to read yet");
        };
        let row = self.speaker.speech(std::slice::from_ref(frame))?;
        let row = row.to_device(&self.speaker.device)?;
        let hidden = self.backbone.read(row, self.read)?;
        self.read += 1;
        self.thought = self.speaker.think(&self.backbone, hidden)?;
        Ok(())
    }
}
