//! A drafter model of its own (DFlash, DSpark) behind the shared decoder. The drafters are built on this crate, so the
//! family crate that wants them hands the decoder the function that loads one.

use std::sync::{Arc, Mutex};

use inference_quant::QuantMethod;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    kv_cache::{PagedAuxiliaryPrefixData, PagedAuxiliaryPrefixState},
    paged_attention::ModelConfigLike,
    speculative::{
        MtpConfig, MtpRuntimeConfig, SpeculativeAttachInfo, SpeculativeBatchPlan,
        SpeculativeCommitRow, SpeculativeFollowCtx, SpeculativeGraphPlan, SpeculativeGraphState,
        SpeculativePrefillCtx, SpeculativePrefixReplay, SpeculativeProposalBatch,
        SpeculativeProposeBatchCtx, SpeculativeProposePreparation, SpeculativeProposePrepareCtx,
    },
};

/// What a target gives its external drafter.
pub trait DrafterTarget {
    /// The last forward's taps over the rows its logits came from, `[batch, rows, hidden]` each, in the drafter's
    /// `target_layer_ids` order.
    fn spec_taps(&self) -> Option<Vec<Tensor>>;
    /// The last prompt forward's taps over every row.
    fn prompt_taps(&self) -> Option<Vec<Tensor>>;
    /// Token ids `[batch, rows]` embedded as the target embeds them.
    fn embed_tokens(&self, ids: &Tensor) -> Result<Tensor>;
    fn token_embedding(&self) -> &Arc<dyn QuantMethod>;
    /// The lm_head drafts are scored with: the target's, or a cheaper copy of it.
    fn draft_lm_head(&self) -> Arc<dyn QuantMethod>;
    /// Whether its verify step takes a draft tree.
    fn verifies_trees(&self) -> bool {
        false
    }
    /// Called once the drafter's work is launched, so the target can launch what may run behind it.
    fn drafts_launched(&self) -> Result<()> {
        Ok(())
    }
}

/// The decoder a drafter is attached to.
pub struct DrafterSite<'a> {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub device: &'a Device,
    pub dtype: DType,
    pub serving_capacity: usize,
    pub cache_config: &'a dyn ModelConfigLike,
    pub runtime: MtpRuntimeConfig,
}

/// An attached drafter, as the decoder's speculative hooks call it.
pub trait AttachedDrafter: Send + Sync {
    /// The target layers whose outputs it reads.
    fn tap_layers(&self) -> &[usize];
    fn plan(&self, batch_size: usize) -> SpeculativeBatchPlan;
    fn graph_plans(&self) -> Vec<SpeculativeGraphPlan>;
    fn precapture(&self, target: &dyn DrafterTarget) -> Result<()>;
    fn evict_graphs(&self, max_entries: usize) -> usize;
    fn prefill(&self, target: &dyn DrafterTarget, ctx: SpeculativePrefillCtx<'_>) -> Result<()>;
    fn prepare(
        &self,
        target: &dyn DrafterTarget,
        ctx: SpeculativeProposePrepareCtx<'_>,
    ) -> Result<Option<Box<dyn SpeculativeProposePreparation>>>;
    fn propose(
        &self,
        target: &dyn DrafterTarget,
        ctx: SpeculativeProposeBatchCtx<'_>,
        device: &Device,
    ) -> Result<Option<SpeculativeProposalBatch>>;
    fn follow(&self, target: &dyn DrafterTarget, ctx: SpeculativeFollowCtx<'_>) -> Result<bool>;
    fn commit(&self, target: &dyn DrafterTarget, rows: &[SpeculativeCommitRow]) -> Result<()>;
    fn bypass(&self, seq_ids: &[usize]);
    fn release(&self, seq_ids: &[usize]);
    fn prefix_replay(&self) -> SpeculativePrefixReplay;
    fn supports_prefix_state(&self) -> bool;
    fn capture_prefix_state(
        &self,
        sequence_id: usize,
        cached_tokens: usize,
    ) -> Result<Option<Arc<dyn PagedAuxiliaryPrefixState>>>;
    fn restore_prefix_state(
        &self,
        sequence_id: usize,
        cached_tokens: usize,
        state: &dyn PagedAuxiliaryPrefixState,
    ) -> Result<()>;
    fn export_prefix_state(
        &self,
        state: &dyn PagedAuxiliaryPrefixState,
    ) -> Result<Option<PagedAuxiliaryPrefixData>>;
    fn import_prefix_state(
        &self,
        data: &PagedAuxiliaryPrefixData,
    ) -> Result<Option<Arc<dyn PagedAuxiliaryPrefixState>>>;
    fn prefix_signature(&self) -> Option<String>;
}

/// Loads the drafter a configuration names, for a site.
pub type AttachDrafter =
    fn(&MtpConfig, DrafterSite<'_>) -> Result<(Arc<dyn AttachedDrafter>, SpeculativeAttachInfo)>;

/// How a decoder takes external drafters.
pub(super) struct DrafterSlot {
    pub(super) attach: AttachDrafter,
    // the sequences the paged cache is planned for
    pub(super) serving_capacity: Option<usize>,
    pub(super) drafting: Option<Drafting>,
}

/// The attached drafter with what the last forward left it.
pub(super) struct Drafting {
    pub(super) drafter: Arc<dyn AttachedDrafter>,
    pub(super) lm_head: Option<Arc<dyn QuantMethod>>,
    spec_taps: Mutex<Option<Vec<Tensor>>>,
    prompt_taps: Mutex<Option<Vec<Tensor>>>,
}

impl Drafting {
    pub(super) fn new(
        drafter: Arc<dyn AttachedDrafter>,
        lm_head: Option<Arc<dyn QuantMethod>>,
        num_layers: usize,
    ) -> Result<Self> {
        let layers = drafter.tap_layers();
        let ascending = layers.windows(2).all(|pair| pair[0] < pair[1]);
        if !ascending || layers.last().is_none_or(|&last| last >= num_layers) {
            inference_tensor::bail!(
                "a drafter taps layer outputs in order below {num_layers}, got {layers:?}"
            );
        }
        Ok(Self {
            drafter,
            lm_head,
            spec_taps: Mutex::new(None),
            prompt_taps: Mutex::new(None),
        })
    }

    pub(super) fn taps(&self, layer: usize) -> bool {
        self.drafter.tap_layers().contains(&layer)
    }

    /// A forward's taps, every row, in layer order; `logits_rows` selects the rows drafting reads.
    pub(super) fn record(
        &self,
        taps: Vec<Tensor>,
        prompt: bool,
        logits_rows: &dyn Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<()> {
        let selected = taps.iter().map(logits_rows).collect::<Result<Vec<_>>>()?;
        *self.spec_taps.lock().expect("drafter taps poisoned") = Some(selected);
        *self.prompt_taps.lock().expect("drafter taps poisoned") = prompt.then_some(taps);
        Ok(())
    }

    pub(super) fn spec_taps(&self) -> Option<Vec<Tensor>> {
        self.spec_taps
            .lock()
            .expect("drafter taps poisoned")
            .clone()
    }

    pub(super) fn prompt_taps(&self) -> Option<Vec<Tensor>> {
        self.prompt_taps
            .lock()
            .expect("drafter taps poisoned")
            .clone()
    }

    pub(super) fn graph_state(&self) -> Option<Box<dyn SpeculativeGraphState>> {
        let taps = self.spec_taps()?;
        Some(Box::new(TapGraphState { taps }))
    }

    pub(super) fn install(&self, state: &dyn SpeculativeGraphState) -> Result<()> {
        let Some(state) = state.as_any().downcast_ref::<TapGraphState>() else {
            inference_tensor::bail!("foreign speculative graph state for an external drafter");
        };
        *self.spec_taps.lock().expect("drafter taps poisoned") = Some(state.taps.clone());
        Ok(())
    }
}

/// A verify step's taps over its logits rows, carried across a graph replay.
struct TapGraphState {
    taps: Vec<Tensor>,
}

impl SpeculativeGraphState for TapGraphState {
    fn tensors(&self) -> Vec<Tensor> {
        self.taps.clone()
    }

    fn with_tensors(&self, taps: Vec<Tensor>) -> Result<Box<dyn SpeculativeGraphState>> {
        if taps.len() != self.taps.len() {
            inference_tensor::bail!(
                "the drafter's graph state holds {} taps, got {}",
                self.taps.len(),
                taps.len()
            );
        }
        Ok(Box::new(Self { taps }))
    }

    fn for_real_batch(&self, real_batch: usize) -> Result<Box<dyn SpeculativeGraphState>> {
        let taps = self
            .taps
            .iter()
            .map(|tap| tap.narrow(0, 0, real_batch))
            .collect::<Result<Vec<_>>>()?;
        Ok(Box::new(Self { taps }))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
