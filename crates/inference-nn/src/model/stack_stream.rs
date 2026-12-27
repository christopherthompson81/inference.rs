//! Layers built and run one at a time, for the models with a stack of their own.

use std::ops::Range;
use std::sync::Arc;

use inference_quant::{
    QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder, TrackedModule,
};
use inference_tensor::{DType, Device, Result, Tensor};

use super::{LayerStream, ModelForwardContext, StreamedLayer, TokenWindow, TokenWindowRow};
use crate::attention::{AttentionMask, FlashParams};
use crate::device_map::{DeviceMappedMask, DeviceMapper, DummyDeviceMapper};
use crate::kv_cache::KvCache;
use crate::layers::masker::{CausalMaskConfig, NotACache};
use crate::layers::{CausalMasker, embedding};
use crate::paged_attention::AttentionImplementation;

/// The dim a layer's K/V grows along.
const KV_TOKENS_DIM: usize = 2;

/// Whole sequences through a layer from their first token, with no state before them.
pub struct WholeRun<'a> {
    pub batch: usize,
    pub tokens: usize,
    pub device: &'a Device,
    pub dtype: DType,
    /// Each row's token ids, where the caller has them.
    pub ids: Option<&'a [&'a [u32]]>,
    pub ctx: ModelForwardContext<'a>,
}

impl WholeRun<'_> {
    /// Runs `f` over `xs`, `(batch, tokens, ..)`.
    pub fn over<T>(
        xs: &Tensor,
        ids: Option<&[&[u32]]>,
        f: impl FnOnce(&mut WholeRun<'_>) -> Result<T>,
    ) -> Result<T> {
        let (batch, tokens) = (xs.dim(0)?, xs.dim(1)?);
        let (offsets, context_lens, position_ids) = (
            vec![0; batch],
            vec![(0, tokens); batch],
            vec![tokens; batch],
        );
        let flash = FlashParams::empty(true);
        let token_window = ids.map(|rows| TokenWindow {
            rows: rows
                .iter()
                .map(|row| TokenWindowRow {
                    tokens: row.to_vec(),
                    preceding: 0,
                })
                .collect(),
        });
        f(&mut WholeRun {
            batch,
            tokens,
            device: xs.device(),
            dtype: xs.dtype(),
            ids,
            ctx: ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash)
                .with_token_window(token_window.as_ref()),
        })
    }

    /// The causal mask over the run, within `sliding_window` where there is one.
    pub fn mask(&self, sliding_window: Option<usize>) -> Result<AttentionMask> {
        self.mask_with(&CausalMaskConfig {
            sliding_window,
            ..Default::default()
        })
    }

    pub fn mask_with(&self, config: &CausalMaskConfig) -> Result<AttentionMask> {
        let ids = Tensor::zeros((self.batch, self.tokens), DType::U32, self.device)?;
        let mask = CausalMasker.make_causal_mask(&ids, &NotACache, self.dtype, config)?;
        Ok(DeviceMappedMask::from_single(mask).get(self.device))
    }

    /// An empty cache of the run's length.
    pub fn cache(&self) -> KvCache {
        KvCache::new_normal(KV_TOKENS_DIM, self.tokens, self.tokens)
    }

    /// `(batch, tokens)` positions.
    pub fn positions(&self) -> Result<Tensor> {
        let tokens = u32::try_from(self.tokens).map_err(inference_tensor::Error::wrap)?;
        Tensor::arange(0, tokens, self.device)?
            .reshape((1, self.tokens))?
            .repeat((self.batch, 1))
    }
}

/// One layer (or a unit of them) over a [`WholeRun`]'s states.
pub type RunLayer = Box<dyn Fn(&Tensor, &mut WholeRun<'_>) -> Result<Tensor> + Send + Sync>;

/// What a model's own constructor builds a layer from, for the one device the layer goes to.
pub struct BuildOn<'a> {
    pub unit: Range<usize>,
    /// The layers' path in the checkpoint, on the device.
    pub vb_l: ShardedVarBuilder,
    pub mapper: &'a dyn DeviceMapper,
    pub device: &'a Device,
    pub attention: AttentionImplementation,
}

/// Where a model's constructor builds a layer: on a device of the model's, or the one a run streams it to.
pub struct LayerSite<'a> {
    pub vb: ShardedVarBuilder,
    pub mapper: &'a dyn DeviceMapper,
    pub layer_idx: usize,
    pub device: Device,
    pub loading_isq: bool,
    pub attention: AttentionImplementation,
}

impl BuildOn<'_> {
    pub fn site(&self, layer_idx: usize) -> LayerSite<'_> {
        LayerSite {
            vb: self.vb_l.pp(layer_idx),
            mapper: self.mapper,
            layer_idx,
            device: self.device.clone(),
            loading_isq: false,
            attention: self.attention,
        }
    }
}

type Build = Box<dyn Fn(&BuildOn<'_>) -> Result<RunLayer> + Send + Sync>;
type Map = Box<dyn Fn(Tensor) -> Result<Tensor> + Send + Sync>;

/// A linear outside the layers a run may build from other weights.
pub struct OuterWeights {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub quantization_config: Option<QuantizedConfig>,
    /// None where a run may not replace the embedding, the layers reading it too.
    pub embed_prefix: Option<String>,
    /// None where the head is the embedding.
    pub head_prefix: Option<String>,
}

/// A stack as [`LayerStream`] sees it: the model gives its constructor's layer loop as `build`, and what goes round the
/// layers.
pub struct StackStream {
    pub units: Vec<Range<usize>>,
    pub vb_l: ShardedVarBuilder,
    pub build: Build,
    pub weights: OuterWeights,
    pub device: Device,
    pub dtype: DType,
    pub embed_tokens: Arc<dyn QuantMethod>,
    /// The first layer's input from the looked-up embeddings.
    pub embedded: Map,
    pub norm: Map,
    pub lm_head: Arc<dyn QuantMethod>,
    pub finish: Map,
}

/// A map that leaves its input as it is.
pub fn unchanged() -> Map {
    Box::new(Ok)
}

/// Each of `layers` layers alone.
pub fn one_by_one(layers: usize) -> Vec<Range<usize>> {
    (0..layers).map(|layer| layer..layer + 1).collect()
}

struct RunUnit {
    run: RunLayer,
    modules: Vec<TrackedModule>,
}

impl StreamedLayer for RunUnit {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        WholeRun::over(xs, None, |run| (self.run)(xs, run))
    }

    fn forward_tokens(&self, xs: &Tensor, tokens: &[&[u32]]) -> Result<Tensor> {
        WholeRun::over(xs, Some(tokens), |run| (self.run)(xs, run))
    }

    fn modules(&self) -> &[TrackedModule] {
        &self.modules
    }
}

impl StackStream {
    // unit `unit` on `device` from the layers under `vb_l`, with the modules it added to the tracker taken back out
    fn unit(
        &self,
        unit: usize,
        device: &Device,
        vb_l: &ShardedVarBuilder,
    ) -> Result<Box<dyn StreamedLayer>> {
        let mapper = DummyDeviceMapper::new(device.clone());
        let vb_l = vb_l.clone().set_device(device.clone());
        let before = vb_l.tracker().get().len();
        let run = (self.build)(&BuildOn {
            unit: self.units[unit].clone(),
            vb_l: vb_l.clone(),
            mapper: &mapper,
            device,
            attention: AttentionImplementation::Eager,
        })?;
        let modules = vb_l.tracker().get().split_off(before);
        Ok(Box::new(RunUnit { run, modules }))
    }

    fn embed_with(&self, table: &dyn QuantMethod, ids: &Tensor) -> Result<Tensor> {
        (self.embedded)(table.embedding_forward(ids, self.dtype)?)
    }

    fn table(&self, weights: &ShardedVarBuilder) -> Result<Arc<dyn QuantMethod>> {
        let Some(prefix) = &self.weights.embed_prefix else {
            inference_tensor::bail!(
                "this model's layers read the embedding too; replace it with `--resident`"
            );
        };
        embedding(
            self.weights.vocab_size,
            self.weights.hidden_size,
            weights.pp(prefix),
            &self.weights.quantization_config,
        )
    }
}

impl LayerStream for StackStream {
    fn num_layers(&self) -> usize {
        self.units.len()
    }

    fn checkpoint_layers(&self, layer: usize) -> Vec<usize> {
        self.units[layer].clone().collect()
    }

    fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        self.embed_with(&*self.embed_tokens, ids)
    }

    fn build_layer(&self, layer: usize, device: &Device) -> Result<Box<dyn StreamedLayer>> {
        self.unit(layer, device, &self.vb_l)
    }

    fn build_layer_from(
        &self,
        layer: usize,
        device: &Device,
        weights: &ShardedVarBuilder,
    ) -> Result<Box<dyn StreamedLayer>> {
        self.unit(layer, device, &weights.pp(self.vb_l.prefix()))
    }

    fn embed_from(&self, ids: &[Tensor], weights: &ShardedVarBuilder) -> Result<Vec<Tensor>> {
        let table = self.table(weights)?;
        ids.iter()
            .map(|ids| self.embed_with(&*table, ids))
            .collect()
    }

    fn head_from(
        &self,
        device: &Device,
        weights: &ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let weights = weights.clone().set_device(device.clone());
        match &self.weights.head_prefix {
            Some(prefix) => ReplicatedLayer::new(
                self.weights.hidden_size,
                self.weights.vocab_size,
                &self.weights.quantization_config,
                false,
                weights.pp(prefix),
            ),
            None => self.table(&weights),
        }
    }

    fn final_norm(&self, xs: &Tensor) -> Result<Tensor> {
        (self.norm)(xs.to_device(&self.device)?)
    }

    fn head(&self) -> Arc<dyn QuantMethod> {
        self.lm_head.clone()
    }

    fn finish_logits(&self, logits: Tensor) -> Result<Tensor> {
        (self.finish)(logits)
    }
}
