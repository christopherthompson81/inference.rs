//! A text model another model reads through: rows of embeddings go in, and the hidden states of all of them come out.

use std::sync::PoisonError;

use inference_quant::QuantMethod;
use inference_tensor::{Device, Result, Tensor};

use super::{ModelForwardContext, NormalModel};
use crate::attention::FlashParams;
use crate::gdn::RecurrentBatchKind;
use crate::kv_cache::EitherCache;

// the one sequence a reader holds
const SEQUENCE: usize = 0;

/// What a speech model asks of the text model it is built on.
pub trait Backbone {
    /// The embeddings of `ids` `(1, tokens)`.
    fn embed(&self, ids: &Tensor) -> Result<Tensor>;
    /// The normed hidden states the head would read, of the rows `ctx` selects.
    fn hidden_rows(&self, rows: Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor>;
    fn head(&self) -> &dyn QuantMethod;
}

/// A backbone with the one sequence it reads, in the model's own cache.
pub struct BackboneReader {
    model: Box<dyn NormalModel + Send + Sync>,
    // a recurrent model's slot in its cache, with its index on the device
    slot: Option<(usize, Tensor)>,
}

impl BackboneReader {
    pub fn new(model: Box<dyn NormalModel + Send + Sync>) -> Result<Self> {
        if model.backbone().is_none() {
            inference_tensor::bail!("this text model cannot be a speech model's backbone");
        }
        let mut slot = None;
        if let EitherCache::Hybrid(cache) = model.cache() {
            let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(device) = cache.recurrent_devices().first() {
                let taken = cache.allocate_seq(SEQUENCE)?;
                let index = u32::try_from(taken).map_err(inference_tensor::Error::wrap)?;
                slot = Some((taken, Tensor::new(&[index], device)?));
            }
        }
        Ok(Self { model, slot })
    }

    fn backbone(&self) -> &dyn Backbone {
        self.model.backbone().expect("checked when it was made")
    }

    pub fn device(&self) -> &Device {
        self.model.device()
    }

    /// How many rows a sequence can have.
    pub fn positions(&self) -> usize {
        self.model.max_seq_len()
    }

    pub fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        self.backbone().embed(ids)
    }

    /// Forgets the rows it read.
    pub fn restart(&self) -> Result<()> {
        match self.model.cache() {
            EitherCache::Full(cache) => cache.lock().iter_mut().for_each(|layer| *layer = None),
            EitherCache::Normal(cache) => {
                let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
                cache.0.iter_mut().for_each(|layer| layer.reset());
            }
            EitherCache::Hybrid(cache) => {
                let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
                let slots = self.slot.iter().map(|(slot, _)| *slot);
                cache.reset_attention_and_slots(&slots.collect::<Vec<_>>())?;
                if let Some((slot, index)) = &self.slot {
                    let host = u32::try_from(*slot).map_err(inference_tensor::Error::wrap)?;
                    cache.set_state_indices_with_host(Some(index.clone()), Some(vec![host]))?;
                }
            }
        }
        Ok(())
    }

    /// The normed hidden states of `rows` `(1, steps, width)`, which come after the `read` rows before them.
    pub fn read(&self, rows: Tensor, read: usize) -> Result<Tensor> {
        let steps = rows.dim(1)?;
        let (offsets, selected, ends) = ([read], [(0, steps)], [read + steps]);
        let flash = FlashParams::empty(true);
        let kind = if read == 0 || steps > 1 {
            RecurrentBatchKind::Prefill
        } else {
            RecurrentBatchKind::Decode
        };
        let mut ctx = ModelForwardContext::new(&offsets, &selected, &ends, None, &flash);
        if self.slot.is_some() {
            ctx = ctx.with_recurrent_cache(self.model.cache(), kind);
        }
        self.backbone().hidden_rows(rows, &mut ctx)
    }

    /// The logits of hidden states [`Self::read`] gave.
    pub fn logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let rows = hidden.dim(1)?;
        let flash = FlashParams::empty(true);
        let (selected, ends) = ([(0, rows)], [rows]);
        let ctx = ModelForwardContext::new(&[0], &selected, &ends, None, &flash);
        ctx.lm_head(self.backbone().head(), hidden)
    }
}
