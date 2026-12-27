//! What LFM3 speaks with: a small LFM3 that reads a frame's codebooks both ways and spells them in a few passes, each
//! pass a random part of those still hidden (MaskGIT).

use inference_models_speech::{Lfm2AudioSampling, utils::sample_token};
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{DType, Result, Tensor};
use rand::seq::SliceRandom;
use rand_isaac::Isaac64Rng;

use super::config::{AudioNames, SpeechConfig};
use crate::{
    lfm2_audio::speech::{Codebook, FrameSpeller, stored_trunk},
    lfm2_bidirectional::{
        LFM3_NAMES, LFM3_PLAIN_NAMES, LayerNames, LayerShape, Trunk, config_shapes,
    },
    utils::unvarbuilder::UnVarBuilder,
};

pub struct MaskGit {
    from_text: Linear,
    /// what stands for a codebook still hidden, `(1, 1, dim)`
    hidden: Tensor,
    trunk: Trunk,
    codebooks: Vec<Codebook>,
    schedule: Vec<usize>,
    dim: usize,
    end: u32,
    names: AudioNames,
    /// the stack's tensors as the checkpoint names them
    layers: Vec<(String, Tensor)>,
}

impl MaskGit {
    pub fn new(
        cfg: &SpeechConfig,
        width: usize,
        names: &AudioNames,
        vb: &ShardedVarBuilder,
    ) -> anyhow::Result<Self> {
        let (n, depth) = (cfg.codebooks, &cfg.depth);
        anyhow::ensure!(
            cfg.schedule.iter().sum::<usize>() == n && !cfg.schedule.contains(&0),
            "the passes {:?} do not spell {n} codebooks",
            cfg.schedule
        );
        let layer_names: &LayerNames = match depth.use_sandwich_norm {
            true => &LFM3_NAMES,
            false => &LFM3_PLAIN_NAMES,
        };
        let dim = depth.hidden_size;
        let own = names.depth_vb(vb);
        let shapes =
            || -> Box<dyn Iterator<Item = LayerShape<'_>>> { Box::new(config_shapes(depth)) };
        let (trunk, layers) = stored_trunk(shapes, layer_names, &vb.pp(names.depthformer))?;
        let linear = own.pp("depth_linear");
        Ok(Self {
            from_text: Linear::new(
                linear.get((n * dim, width), "weight")?,
                Some(linear.get(n * dim, "bias")?),
            ),
            hidden: own.get(dim, "mask_embedding")?.reshape((1, 1, dim))?,
            trunk,
            codebooks: (0..n)
                .map(|i| {
                    let vb = own.pp("depth_embeddings").pp(i);
                    Codebook::new((cfg.rows, dim), depth.norm_eps, &vb)
                })
                .collect::<Result<_>>()?,
            schedule: cfg.schedule.clone(),
            dim,
            end: u32::try_from(cfg.rows - 1)?,
            names: *names,
            layers,
        })
    }

    /// The codes after `hidden`, `(1, 1, width)`, the codebooks spelled in `order`.
    fn codes(
        &self,
        hidden: &Tensor,
        order: &[usize],
        before: &[Vec<u32>],
        sampling: &Lfm2AudioSampling,
        rng: &mut Isaac64Rng,
    ) -> Result<Vec<u32>> {
        let slots = self
            .from_text
            .forward(hidden)?
            .reshape((1, self.codebooks.len(), self.dim))?;
        let heard = &before[before.len().saturating_sub(sampling.repetition_window)..];
        let mut codes = vec![None; self.codebooks.len()];
        let mut order = order;
        for &pass in &self.schedule {
            let (picked, rest) = order.split_at(pass);
            order = rest;
            let seen = codes
                .iter()
                .zip(&self.codebooks)
                .map(|(code, codebook)| match code {
                    Some(code) => codebook.embed(*code),
                    None => Ok(self.hidden.clone()),
                })
                .collect::<Result<Vec<_>>>()?;
            let ys = self
                .trunk
                .forward((&slots + Tensor::cat(&seen, 1)?)?, None, 0)?;
            let logits = picked
                .iter()
                .map(|&i| self.codebooks[i].logits(&ys.narrow(1, i, 1)?))
                .collect::<Result<Vec<_>>>()?;
            let logits = Tensor::cat(&logits, 0)?
                .to_dtype(DType::F32)?
                .to_vec2::<f32>()?;
            for (&i, mut logits) in picked.iter().zip(logits) {
                penalize(
                    &mut logits,
                    heard.iter().map(|frame| frame[i]),
                    sampling.repetition_penalty,
                );
                let code = sample_token(&logits, sampling.temperature, sampling.top_k, 1.0, rng);
                codes[i] = Some(code);
            }
        }
        Ok(codes.into_iter().flatten().collect())
    }
}

/// The order a frame's codebooks are spelled in.
pub fn spelling_order(codebooks: usize, rng: &mut Isaac64Rng) -> Vec<usize> {
    let mut order = (0..codebooks).collect::<Vec<_>>();
    order.shuffle(rng);
    order
}

/// Makes each code of `heard` less likely by the factor `penalty`, however often it came.
fn penalize(logits: &mut [f32], heard: impl Iterator<Item = u32>, penalty: f32) {
    let heard = heard.collect::<std::collections::BTreeSet<_>>();
    for code in heard {
        let logit = &mut logits[code as usize];
        *logit = match *logit > 0.0 {
            true => *logit / penalty,
            false => *logit * penalty,
        };
    }
}

impl FrameSpeller for MaskGit {
    fn codebooks(&self) -> usize {
        self.codebooks.len()
    }

    fn frame(
        &self,
        hidden: &Tensor,
        before: &[Vec<u32>],
        sampling: &Lfm2AudioSampling,
        rng: &mut Isaac64Rng,
    ) -> Result<Option<Vec<u32>>> {
        let order = spelling_order(self.codebooks.len(), rng);
        let codes = self.codes(hidden, &order, before, sampling, rng)?;
        Ok((!codes.contains(&self.end)).then_some(codes))
    }

    fn residual_tensors(&self, uvb: &UnVarBuilder) {
        let root = UnVarBuilder::new();
        let own = match self.names.depth {
            "" => &root,
            depth => &root.pp(depth),
        };
        own.pp("depth_linear").add(&self.from_text);
        let hidden = self.hidden.flatten_all().expect("a view of one row");
        own.add_tensor("mask_embedding", hidden);
        for (i, codebook) in self.codebooks.iter().enumerate() {
            codebook.residual_tensors(&own.pp("depth_embeddings").pp(i));
        }
        let stack = root.pp(self.names.depthformer);
        stack.extend(self.layers.clone());
        self.trunk.add_norm(&stack.pp("embedding_norm"));
        uvb.extend(root.to_safetensors());
    }
}
