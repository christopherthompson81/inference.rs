//! Muse Glimmer as the target of an external DFlash drafter: its taps are layer outputs, and with attention alone a
//! verify step's rejected rows need no rollback (their KV slots are written over by the next step).

use std::sync::{Arc, Mutex};

use inference_drafters::dflash::DFlashLoadTarget;
use inference_drafters::host::{DrafterAttach, DrafterTarget, ExternalDrafter};
use inference_quant::QuantMethod;
use inference_tensor::{Result, Tensor};

use crate::speculative::{
    MtpConfig, MtpRuntimeConfig, SpeculativeAttachInfo, SpeculativeBatchPlan, SpeculativeCommitRow,
    SpeculativeConfig, SpeculativeGraphPlan, SpeculativeGraphState, SpeculativeTargetMixin,
    SpeculativeTreeStep,
};

use super::MuseGlimmerModel;
use super::text::TextModel;

/// A verify step's taps over its logits rows, carried across a graph replay.
struct GlimmerSpecGraphState {
    taps: Vec<Tensor>,
    tree_step: Option<Arc<SpeculativeTreeStep>>,
}

impl SpeculativeGraphState for GlimmerSpecGraphState {
    fn tensors(&self) -> Vec<Tensor> {
        self.taps.clone()
    }

    fn with_tensors(&self, tensors: Vec<Tensor>) -> Result<Box<dyn SpeculativeGraphState>> {
        if tensors.len() != self.taps.len() {
            inference_tensor::bail!(
                "Muse Glimmer's speculative graph state holds {} tensors, got {}",
                self.taps.len(),
                tensors.len()
            );
        }
        Ok(Box::new(Self {
            taps: tensors,
            tree_step: self.tree_step.clone(),
        }))
    }

    fn for_real_batch(&self, real_batch: usize) -> Result<Box<dyn SpeculativeGraphState>> {
        let taps = self
            .taps
            .iter()
            .map(|t| {
                let captured = t.dim(0)?;
                if real_batch > captured {
                    inference_tensor::bail!("batch {real_batch} exceeds the captured {captured}");
                }
                t.narrow(0, 0, real_batch)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Box::new(Self {
            taps,
            tree_step: self.tree_step.clone(),
        }))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[derive(Default)]
pub(super) struct SpecState {
    drafter: Mutex<Option<Arc<ExternalDrafter>>>,
    draft_lm_head: Option<Arc<dyn QuantMethod>>,
    // the layers whose outputs the drafter reads, ascending
    layers: Vec<usize>,
    spec_taps: Mutex<Option<Vec<Tensor>>>,
    prompt_taps: Mutex<Option<Vec<Tensor>>>,
    last_tree_step: Mutex<Option<Arc<SpeculativeTreeStep>>>,
    deferred_tree_moves: Mutex<Option<(Arc<SpeculativeTreeStep>, Tensor)>>,
}

impl SpecState {
    pub(super) fn drafter(&self) -> Option<Arc<ExternalDrafter>> {
        self.drafter.lock().expect("drafter poisoned").clone()
    }

    pub(super) fn tap_layers(&self) -> &[usize] {
        &self.layers
    }

    pub(super) fn set_tree_step(&self, step: Option<Arc<SpeculativeTreeStep>>) {
        *self.last_tree_step.lock().expect("tree step poisoned") = step;
    }

    pub(super) fn take_tree_step(&self) -> Option<Arc<SpeculativeTreeStep>> {
        self.last_tree_step
            .lock()
            .expect("tree step poisoned")
            .take()
    }

    pub(super) fn tree_step(&self) -> Option<Arc<SpeculativeTreeStep>> {
        self.last_tree_step
            .lock()
            .expect("tree step poisoned")
            .clone()
    }

    pub(super) fn defer_tree_moves(&self, step: Arc<SpeculativeTreeStep>, flat: Tensor) {
        *self
            .deferred_tree_moves
            .lock()
            .expect("tree moves poisoned") = Some((step, flat));
    }

    pub(super) fn take_deferred_tree_moves(&self) -> Option<(Arc<SpeculativeTreeStep>, Tensor)> {
        self.deferred_tree_moves
            .lock()
            .expect("tree moves poisoned")
            .take()
    }

    pub(super) fn gather_spec_taps(&self, flat: &Tensor) -> Result<()> {
        let mut guard = self.spec_taps.lock().expect("spec taps poisoned");
        let Some(taps) = guard.as_mut() else {
            return Ok(());
        };
        for tap in taps.iter_mut() {
            let dims = tap.dims().to_vec();
            let flat = flat
                .narrow(0, 0, dims[0] * dims[1])?
                .to_device(tap.device())?;
            let merged = vec![dims[0] * dims[1], dims[2]];
            *tap = tap
                .contiguous()?
                .reshape(merged)?
                .index_select(&flat, 0)?
                .reshape(dims)?;
        }
        Ok(())
    }

    /// A forward's taps (every row); `logits` selects the rows a verify's drafting reads.
    pub(super) fn store(
        &self,
        taps: Vec<Tensor>,
        prompt: bool,
        logits: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<()> {
        if self.layers.is_empty() {
            return Ok(());
        }
        let selected = taps.iter().map(logits).collect::<Result<Vec<_>>>()?;
        *self.spec_taps.lock().expect("spec taps poisoned") = Some(selected);
        *self.prompt_taps.lock().expect("prompt taps poisoned") = prompt.then_some(taps);
        Ok(())
    }

    fn clear(&mut self) {
        *self.drafter.lock().expect("drafter poisoned") = None;
        self.draft_lm_head = None;
        self.layers.clear();
        *self.spec_taps.lock().expect("spec taps poisoned") = None;
        *self.prompt_taps.lock().expect("prompt taps poisoned") = None;
        *self.last_tree_step.lock().expect("tree step poisoned") = None;
        *self
            .deferred_tree_moves
            .lock()
            .expect("tree moves poisoned") = None;
    }
}

impl TextModel {
    fn attach_external_drafter(
        &mut self,
        config: &MtpConfig,
        runtime: MtpRuntimeConfig,
    ) -> Result<SpeculativeAttachInfo> {
        let Some(serving) = self.serving_capacity else {
            inference_tensor::bail!(
                "Muse Glimmer drafts only on a paged cache planned for its sequences"
            );
        };
        let (drafter, info) = ExternalDrafter::attach(
            config,
            DrafterAttach {
                load: DFlashLoadTarget {
                    num_layers: self.cfg.num_layers,
                    hidden_size: self.cfg.hidden_size,
                    // the drafter brings its own RoPE
                    yarn_rope_config: None,
                    device: &self.device,
                    dtype: self.dtype,
                    logit_vocab: None,
                },
                checkpoint_lanes: 1,
                // no recurrent pool: the windows follow the served sequences alone
                recurrent_capacity: 0,
                serving_capacity: serving,
                cache_config: &*self.model_config_like(),
                runtime,
                recurrent_pad_slots: crate::kv_cache::RECURRENT_GRAPH_PAD_SLOTS,
            },
        )?;
        let layers = drafter.target_layer_ids.clone();
        if layers.windows(2).any(|pair| pair[0] >= pair[1])
            || layers
                .last()
                .is_some_and(|&last| last >= self.cfg.num_layers)
        {
            inference_tensor::bail!(
                "Muse Glimmer taps layer outputs in order below {}, got {layers:?}",
                self.cfg.num_layers
            );
        }
        self.spec.layers = layers;
        self.spec.draft_lm_head = config
            .draft_lm_head_isq
            .map(|ty| {
                self.lm_head.clone().apply_isq(
                    Some(ty),
                    self.device.clone(),
                    &std::sync::atomic::AtomicUsize::new(0),
                    None,
                    inference_quant::QuantizeOntoGuard::new(),
                )
            })
            .transpose()?;
        *self.spec.drafter.lock().expect("drafter poisoned") = Some(Arc::new(drafter));
        Ok(info)
    }
}

impl DrafterTarget for MuseGlimmerModel {
    fn spec_taps(&self) -> Option<Vec<Tensor>> {
        self.text
            .spec
            .spec_taps
            .lock()
            .expect("spec taps poisoned")
            .clone()
    }

    fn prompt_taps(&self) -> Option<Vec<Tensor>> {
        self.text
            .spec
            .prompt_taps
            .lock()
            .expect("prompt taps poisoned")
            .clone()
    }

    // the raw table: the drafter was trained without the target's embedding RMS norm
    fn embed_tokens(&self, ids: &Tensor) -> Result<Tensor> {
        self.text
            .embed_tokens
            .embedding_forward(ids, self.text.dtype)
    }

    fn token_embedding(&self) -> &Arc<dyn QuantMethod> {
        &self.text.embed_tokens
    }

    fn draft_lm_head(&self) -> Arc<dyn QuantMethod> {
        self.text
            .spec
            .draft_lm_head
            .clone()
            .unwrap_or_else(|| self.text.lm_head.clone())
    }

    fn verifies_trees(&self) -> bool {
        SpeculativeTargetMixin::supports_tree_verify(self)
    }

    fn drafts_launched(&self) -> Result<()> {
        self.text.flush_tree_moves()
    }
}

impl SpeculativeTargetMixin for MuseGlimmerModel {
    fn attach_speculative(
        &mut self,
        config: SpeculativeConfig,
    ) -> Result<Option<SpeculativeAttachInfo>> {
        self.attach_speculative_with_runtime(config, Default::default())
    }

    fn attach_speculative_with_runtime(
        &mut self,
        config: SpeculativeConfig,
        runtime: MtpRuntimeConfig,
    ) -> Result<Option<SpeculativeAttachInfo>> {
        self.text.spec.clear();
        let SpeculativeConfig::Mtp(config) = config else {
            return Ok(None);
        };
        if config.is_builtin() {
            inference_tensor::bail!(
                "Muse Glimmer has no built-in MTP head; pass its DFlash drafter with `--mtp-model`"
            );
        }
        self.text
            .attach_external_drafter(&config, runtime)
            .map(Some)
    }

    fn has_speculative_proposer(&self) -> bool {
        self.text.spec.drafter().is_some()
    }

    fn supports_speculative_prompt_bootstrap(&self) -> bool {
        self.text.spec.drafter().is_some()
    }

    fn speculative_plan(&self, batch_size: usize) -> Option<SpeculativeBatchPlan> {
        let drafter = self.text.spec.drafter()?;
        Some(drafter.plan(drafter.n_predict(), batch_size))
    }

    fn speculative_graph_plans(&self) -> Vec<SpeculativeGraphPlan> {
        self.text
            .spec
            .drafter()
            .map_or_else(Vec::new, |drafter| drafter.graph_plans(drafter.n_predict()))
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn precapture_speculative_cuda_graphs(&self) -> Result<()> {
        match self.text.spec.drafter() {
            Some(drafter) => drafter.precapture(self, drafter.n_predict()),
            None => Ok(()),
        }
    }

    fn evict_speculative_cuda_graphs(&self, max_entries: usize) -> usize {
        self.text
            .spec
            .drafter()
            .map_or(0, |drafter| drafter.evict_cuda_graphs_lru(max_entries))
    }

    fn speculative_follow(
        &mut self,
        ctx: crate::speculative::SpeculativeFollowCtx<'_>,
    ) -> Result<bool> {
        match self.text.spec.drafter() {
            Some(drafter) => drafter.follow(self, ctx),
            None => Ok(false),
        }
    }

    fn speculative_bypass(&mut self, seq_ids: &[usize]) -> Result<()> {
        if let Some(drafter) = self.text.spec.drafter() {
            drafter.mark_seqs_dormant(seq_ids);
        }
        Ok(())
    }

    fn release_speculative_sequences(&mut self, seq_ids: &[usize]) -> Result<()> {
        if let Some(drafter) = self.text.spec.drafter() {
            drafter.release_seqs(seq_ids);
        }
        Ok(())
    }

    inference_drafters::external_drafter_prefix_hooks!(|this| this.text.spec.drafter());

    fn supports_speculative_packed_prefill(&self) -> bool {
        self.text.spec.drafter().is_some()
    }

    fn speculative_prefill(
        &mut self,
        ctx: crate::speculative::SpeculativePrefillCtx<'_>,
    ) -> Result<()> {
        match self.text.spec.drafter() {
            Some(drafter) => drafter.prefill(self, ctx),
            None => Ok(()),
        }
    }

    fn speculative_prepare_propose(
        &mut self,
        ctx: crate::speculative::SpeculativeProposePrepareCtx<'_>,
    ) -> Result<Option<Box<dyn crate::speculative::SpeculativeProposePreparation>>> {
        match self.text.spec.drafter() {
            Some(drafter) => drafter.prepare_propose(self, ctx),
            None => Ok(None),
        }
    }

    fn speculative_propose(
        &mut self,
        ctx: crate::speculative::SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<crate::speculative::SpeculativeProposalBatch>> {
        match self.text.spec.drafter() {
            Some(drafter) => drafter.propose(self, ctx, drafter.n_predict(), &self.text.device),
            None => Ok(None),
        }
    }

    fn supports_tree_verify(&self) -> bool {
        self.text.supports_tree_verify()
    }

    fn speculative_tree_commit(
        &mut self,
        paths: &[(usize, Vec<usize>)],
        defer: bool,
    ) -> Result<()> {
        self.text.commit_tree_paths(paths, defer)
    }

    fn speculative_tree_flush(&mut self) -> Result<()> {
        self.text.flush_tree_moves()
    }

    fn take_speculative_graph_state(&self) -> Option<Box<dyn SpeculativeGraphState>> {
        self.text.spec.drafter()?;
        let taps = self.spec_taps()?;
        let tree_step = self.text.spec.tree_step();
        Some(Box::new(GlimmerSpecGraphState { taps, tree_step }))
    }

    fn install_speculative_graph_state(&self, state: &dyn SpeculativeGraphState) -> Result<()> {
        if self.text.spec.drafter().is_none() {
            return Ok(());
        }
        let state = state
            .as_any()
            .downcast_ref::<GlimmerSpecGraphState>()
            .ok_or_else(|| {
                inference_tensor::Error::msg("foreign speculative graph state for Muse Glimmer")
            })?;
        *self.text.spec.spec_taps.lock().expect("spec taps poisoned") = Some(state.taps.clone());
        self.text.spec.set_tree_step(state.tree_step.clone());
        Ok(())
    }

    fn speculative_commit(&mut self, rows: &[SpeculativeCommitRow]) -> Result<()> {
        match self.text.spec.drafter() {
            Some(drafter) => drafter.commit_terminal(self, rows),
            None => Ok(()),
        }
    }
}
