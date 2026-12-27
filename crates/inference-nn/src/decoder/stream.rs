//! A decoder stack's layers built one at a time, on any device, from the checkpoint: for a run that streams a model
//! larger than its device through it (a KL-divergence score, a Hessian collection, exllamav3's way of writing EXL3), the
//! model itself loaded on the host.

use std::ops::Range;
use std::sync::Arc;

use inference_quant::{
    QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder, TrackedModule,
};
use inference_tensor::{DType, Device, IndexOp, Result, Tensor};

use super::{
    CausalLm, DecoderLayer, LayerAttention, LayerFfn, LayerLoad, ModuleNames, PositionTable,
    add_positions,
};
use crate::device_map::{DeviceMapper, DummyDeviceMapper};
use crate::layers::embedding;
use crate::model::{LayerStream, StreamedLayer, WholeRun};
use crate::paged_attention::AttentionImplementation;

/// Text's positions repeat in each plane of the usual M-RoPE.
const MROPE_PLANES: usize = 3;

/// Builds a stack's layer from its weights, whole, for the device `LayerLoad` names.
pub type BuildLayer<A, F> =
    Box<dyn Fn(&LayerLoad<'_>, ShardedVarBuilder) -> Result<DecoderLayer<A, F>> + Send + Sync>;

/// The planes of positions a stack's M-RoPE reads over text.
#[derive(Clone, Copy)]
pub struct TextPlanes {
    pub count: usize,
    /// Whether each plane counts the tokens, or the first alone and the rest are zero.
    pub every_counts: bool,
}

impl Default for TextPlanes {
    fn default() -> Self {
        Self {
            count: MROPE_PLANES,
            every_counts: true,
        }
    }
}

/// What rebuilds a stack's layers.
pub(super) struct LayerRebuild<A, F> {
    pub build: BuildLayer<A, F>,
    /// The layers built and run together: one each, or a layer with those that read what it leaves them.
    pub units: Vec<Range<usize>>,
    pub vb_m: ShardedVarBuilder,
    pub attention: AttentionImplementation,
    pub names: ModuleNames,
    pub quantization_config: Option<QuantizedConfig>,
    pub vocab_size: usize,
    pub embed_dim: usize,
    pub learned_positions: Option<PositionTable>,
    pub hidden_size: usize,
    /// The untied head's prefix, and whether it has a bias.
    pub head: Option<(String, bool)>,
    pub planes: TextPlanes,
    pub has_embed_skip: bool,
}

struct Unit<A, F> {
    layers: Vec<(usize, DecoderLayer<A, F>)>,
    modules: Vec<TrackedModule>,
    planes: TextPlanes,
}

impl<A: LayerAttention, F: LayerFfn> Unit<A, F> {
    fn run(&self, xs: &Tensor, tokens: Option<&[&[u32]]>) -> Result<Tensor> {
        WholeRun::over(xs, tokens, |run| {
            let has_skip = self
                .layers
                .first()
                .is_some_and(|(_, layer)| layer.layer_gains.is_some())
                && xs.rank() == 4;
            let (mut xs, embed_skip) = if has_skip {
                (xs.i((.., .., 0, ..))?, Some(xs.i((.., .., 1, ..))?))
            } else {
                (xs.clone(), None)
            };
            for (layer_idx, layer) in &self.layers {
                let attn = &layer.self_attn;
                let mask = run.mask(attn.sliding_window())?;
                let planes = self.planes.of_text(run)?;
                if let Some(tables) = attn.rope_tables(&planes, run.dtype) {
                    let (cos, sin) = tables?;
                    run.ctx.set_rope_tables(cos, sin);
                }
                let mut cache = attn.needs_cache().then(|| run.cache());
                xs = layer.forward(
                    &xs,
                    embed_skip.as_ref(),
                    &mask,
                    cache.as_mut(),
                    &mut run.ctx,
                    *layer_idx,
                    None,
                )?;
            }
            match embed_skip {
                Some(skip) => Tensor::stack(&[&xs, &skip], 2),
                None => Ok(xs),
            }
        })
    }
}

impl<A: LayerAttention, F: LayerFfn> StreamedLayer for Unit<A, F> {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.run(xs, None)
    }

    fn forward_tokens(&self, xs: &Tensor, tokens: &[&[u32]]) -> Result<Tensor> {
        self.run(xs, Some(tokens))
    }

    fn modules(&self) -> &[TrackedModule] {
        &self.modules
    }
}

impl TextPlanes {
    // `(plane, batch, tokens)` positions
    fn of_text(&self, run: &WholeRun<'_>) -> Result<Tensor> {
        let count = run.positions()?.unsqueeze(0)?;
        if self.every_counts {
            return count.repeat((self.count, 1, 1));
        }
        let rest = Tensor::zeros(
            (self.count - 1, run.batch, run.tokens),
            DType::U32,
            run.device,
        )?;
        Tensor::cat(&[&count, &rest], 0)
    }
}

impl<A: LayerAttention, F: LayerFfn> LayerRebuild<A, F> {
    // unit `unit` on `device` from `vb_m` (the stack's own, or another checkpoint's under the same path), with the
    // modules it added to its tracker taken back out of it
    fn unit(
        &self,
        unit: usize,
        device: &Device,
        vb_m: &ShardedVarBuilder,
    ) -> Result<Box<dyn StreamedLayer>> {
        let mapper = DummyDeviceMapper::new(device.clone());
        let vb_l = vb_m
            .clone()
            .set_device(device.clone())
            .pp(self.names.layers);
        let before = vb_l.tracker().get().len();
        let mut layers = Vec::new();
        for layer_idx in self.units[unit].clone() {
            let comm = mapper.get_comm_for(layer_idx)?;
            let load = LayerLoad {
                mapper: &mapper,
                layer_idx,
                loading_isq: false,
                comm: &comm,
                device,
                attention: &self.attention,
            };
            layers.push((layer_idx, (self.build)(&load, vb_l.pp(layer_idx))?));
        }
        let modules = vb_l.tracker().get().split_off(before);
        Ok(Box::new(Unit {
            layers,
            modules,
            planes: self.planes,
        }))
    }
}

impl<A: LayerAttention, F: LayerFfn> CausalLm<A, F> {
    fn rebuild(&self) -> Result<&LayerRebuild<A, F>> {
        self.stack.rebuild.as_ref().ok_or_else(|| {
            inference_tensor::Error::msg("this decoder stack does not rebuild its layers")
        })
    }

    /// The planes of positions this model gives its M-RoPE over text, for a run that streams its layers.
    pub fn set_text_planes(&mut self, planes: TextPlanes) {
        if let Some(rebuild) = &mut self.stack.rebuild {
            rebuild.planes = planes;
        }
    }

    /// The model as the layers a run builds one at a time, where its stack rebuilds them.
    fn has_embed_skip(&self) -> bool {
        self.stack
            .rebuild
            .as_ref()
            .is_some_and(|rebuild| rebuild.has_embed_skip)
    }

    pub fn layer_stream(&self) -> Option<&dyn LayerStream> {
        self.stack.rebuild.as_ref().map(|_| self as _)
    }
}

// the embeddings of a batch of whole runs
fn from_the_start(xs: Tensor, table: Option<&Tensor>) -> Result<Tensor> {
    let Some(table) = table else {
        return Ok(xs);
    };
    let (batch, tokens, _) = xs.dims3()?;
    let positions = Tensor::arange(0, tokens as u32, xs.device())?.repeat((batch, 1))?;
    add_positions(&xs, table, &positions)
}

impl<A: LayerAttention, F: LayerFfn> LayerStream for CausalLm<A, F> {
    fn num_layers(&self) -> usize {
        self.stack
            .rebuild
            .as_ref()
            .map_or(0, |rebuild| rebuild.units.len())
    }

    fn checkpoint_layers(&self, layer: usize) -> Vec<usize> {
        self.stack.rebuild.as_ref().map_or_else(
            || vec![layer],
            |rebuild| rebuild.units[layer].clone().collect(),
        )
    }

    fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        let table = self.stack.learned_positions.as_ref();
        let xs = from_the_start(self.stack.embed(ids)?, table.map(|(_, table)| table))?;
        let xs = self.stack.spread(xs)?;
        if self.has_embed_skip() {
            Tensor::stack(&[&xs, &xs], 2)
        } else {
            Ok(xs)
        }
    }

    fn build_layer(&self, layer: usize, device: &Device) -> Result<Box<dyn StreamedLayer>> {
        let rebuild = self.rebuild()?;
        rebuild.unit(layer, device, &rebuild.vb_m)
    }

    fn build_layer_from(
        &self,
        layer: usize,
        device: &Device,
        weights: &ShardedVarBuilder,
    ) -> Result<Box<dyn StreamedLayer>> {
        let rebuild = self.rebuild()?;
        rebuild.unit(layer, device, &weights.pp(rebuild.vb_m.prefix()))
    }

    fn embed_from(&self, ids: &[Tensor], weights: &ShardedVarBuilder) -> Result<Vec<Tensor>> {
        let rebuild = self.rebuild()?;
        let table = rebuild.embedding(weights)?;
        let positions = rebuild
            .learned_positions
            .map(|table| table.load(rebuild.hidden_size, &weights.pp(rebuild.vb_m.prefix())))
            .transpose()?;
        ids.iter()
            .map(|ids| {
                let xs = self.stack.embed_with(&*table, ids)?;
                let xs = self.stack.spread(from_the_start(xs, positions.as_ref())?)?;
                if self.has_embed_skip() {
                    Tensor::stack(&[&xs, &xs], 2)
                } else {
                    Ok(xs)
                }
            })
            .collect()
    }

    fn head_from(
        &self,
        device: &Device,
        weights: &ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let rebuild = self.rebuild()?;
        let weights = weights.clone().set_device(device.clone());
        match &rebuild.head {
            Some((prefix, bias)) => ReplicatedLayer::new(
                rebuild.hidden_size,
                rebuild.vocab_size,
                &rebuild.quantization_config,
                *bias,
                weights.pp(prefix),
            ),
            None => rebuild.embedding(&weights),
        }
    }

    fn final_norm(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = if self.has_embed_skip() && xs.rank() == 4 {
            xs.i((.., .., 0, ..))?
        } else {
            xs.clone()
        };
        self.stack
            .collapse_and_norm(&xs.to_device(&self.stack.device)?)
    }

    fn head(&self) -> Arc<dyn QuantMethod> {
        self.lm_head.clone()
    }

    fn finish_logits(&self, logits: Tensor) -> Result<Tensor> {
        self.finish_logits(logits)
    }
}

impl<A, F> LayerRebuild<A, F> {
    fn embedding(&self, weights: &ShardedVarBuilder) -> Result<Arc<dyn QuantMethod>> {
        embedding(
            self.vocab_size,
            self.embed_dim,
            weights.pp(self.vb_m.prefix()).pp(self.names.embed_tokens),
            &self.quantization_config,
        )
    }
}
