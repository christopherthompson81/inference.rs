//! The recurrent layers of a hybrid stack: a forward over their pooled states, and the replay that takes back the rows a
//! verify step rejected.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use inference_tensor::{Result, Tensor};

use crate::gdn::{
    GatedDeltaProduct, GdnLayerCache, GdpReplayInputs, KdaReplayInputs, KimiDeltaAttention,
    RecurrentBatchKind,
};
use crate::kv_cache::{HybridCache, HybridLayerCache};
use crate::model::{ModelForwardContext, RecurrentMetadata};
use crate::speculative::SpeculativeCommitRow;

/// A recurrent layer whose step can run again over the rows it keeps.
pub(crate) trait ReplayMixer {
    type Inputs;

    fn forward(
        &self,
        xs: &Tensor,
        cache: &mut GdnLayerCache,
        batch_kind: RecurrentBatchKind,
    ) -> Result<Tensor>;
    fn forward_replayable(
        &self,
        xs: &Tensor,
        cache: &mut GdnLayerCache,
        batch_kind: RecurrentBatchKind,
    ) -> Result<(Tensor, Self::Inputs)>;
    fn replay(&self, inputs: &Self::Inputs, cache: &mut GdnLayerCache, keep: usize) -> Result<()>;
    fn select_rows(inputs: &Self::Inputs, rows: &Tensor) -> Result<Self::Inputs>;
}

macro_rules! replay_mixer {
    ($mixer:ty, $inputs:ty) => {
        impl ReplayMixer for $mixer {
            type Inputs = $inputs;

            fn forward(
                &self,
                xs: &Tensor,
                cache: &mut GdnLayerCache,
                batch_kind: RecurrentBatchKind,
            ) -> Result<Tensor> {
                self.forward(xs, cache, batch_kind)
            }
            fn forward_replayable(
                &self,
                xs: &Tensor,
                cache: &mut GdnLayerCache,
                batch_kind: RecurrentBatchKind,
            ) -> Result<(Tensor, $inputs)> {
                self.forward_replayable(xs, cache, batch_kind)
            }
            fn replay(
                &self,
                inputs: &$inputs,
                cache: &mut GdnLayerCache,
                keep: usize,
            ) -> Result<()> {
                self.replay(inputs, cache, keep)
            }
            fn select_rows(inputs: &$inputs, rows: &Tensor) -> Result<$inputs> {
                inputs.select_rows(rows)
            }
        }
    };
}

replay_mixer!(KimiDeltaAttention, KdaReplayInputs);
replay_mixer!(GatedDeltaProduct, GdpReplayInputs);

/// A recurrent layer's state before a verify step, and what the step's rows did to it.
struct Replay<I> {
    layer_idx: usize,
    indices: Tensor,
    host_indices: Option<Vec<u32>>,
    conv_state: Tensor,
    recurrent_state: Tensor,
    inputs: I,
}

/// One forward's recurrent layers. A verify step keeps what undoes the rows it may reject.
pub(crate) struct RecurrentPass<M: ReplayMixer> {
    label: &'static str,
    metadata: RecurrentMetadata,
    verifying: bool,
    replays: Vec<Replay<M::Inputs>>,
}

impl<M: ReplayMixer> RecurrentPass<M> {
    pub(crate) fn new(
        ctx: &ModelForwardContext<'_>,
        label: &'static str,
        drafting: bool,
    ) -> Result<Self> {
        let Some(metadata) = ctx.recurrent_metadata().cloned() else {
            inference_tensor::bail!("{label} needs the hybrid cache's recurrent metadata");
        };
        let verifying =
            drafting && matches!(metadata.batch_kind(), RecurrentBatchKind::SpeculativeDecode);
        Ok(Self {
            label,
            metadata,
            verifying,
            replays: Vec::new(),
        })
    }

    pub(crate) fn forward(
        &mut self,
        mixer: &M,
        layer_idx: usize,
        xs: &Tensor,
        cache: &mut HybridCache,
    ) -> Result<Tensor> {
        let label = self.label;
        let host_indices = self.metadata.state_indices_host();
        let batch_kind = self.metadata.batch_kind();
        let Some(indices) = cache.state_indices_for_layer(layer_idx)? else {
            inference_tensor::bail!("{label} layer {layer_idx} has no recurrent state indices");
        };
        let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(layer_idx) else {
            inference_tensor::bail!("{label} layer {layer_idx} has no recurrent state");
        };
        let mut state = GdnLayerCache::checkout(pool, &indices, host_indices)?;
        let out = if self.verifying {
            let (conv_state, recurrent_state) = if state.slots.is_some() {
                (
                    pool.gather_conv_state(&indices)?,
                    pool.gather_recurrent_state(&indices)?,
                )
            } else {
                (
                    state.conv_state.force_contiguous()?,
                    state.recurrent_state.force_contiguous()?,
                )
            };
            let (out, inputs) = mixer.forward_replayable(xs, &mut state, batch_kind)?;
            self.replays.push(Replay {
                layer_idx,
                indices: indices.clone(),
                host_indices: host_indices.map(<[u32]>::to_vec),
                conv_state,
                recurrent_state,
                inputs,
            });
            out
        } else {
            mixer.forward(xs, &mut state, batch_kind)?
        };
        state.commit(pool, &indices, host_indices)?;
        Ok(out)
    }
}

/// The last verify step's [`RecurrentPass`], until its commit.
pub(crate) struct RecurrentReplays<M: ReplayMixer>(Mutex<Vec<Replay<M::Inputs>>>);

impl<M: ReplayMixer> Default for RecurrentReplays<M> {
    fn default() -> Self {
        Self(Mutex::new(Vec::new()))
    }
}

impl<M: ReplayMixer> RecurrentReplays<M> {
    pub(crate) fn keep(&self, pass: RecurrentPass<M>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = pass.replays;
    }

    /// Leaves each sequence's recurrent states as the rows it keeps made them; `mixer` gives a layer's module.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn rewind<'a>(
        &self,
        cache: &mut HybridCache,
        mixer: impl Fn(usize) -> Option<&'a M>,
        rows: &[SpeculativeCommitRow],
    ) -> Result<()>
    where
        M: 'a,
    {
        let replays = std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner));
        let mut groups: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for row in rows.iter().filter(|row| !row.accepted_all) {
            groups
                .entry(row.keep_rows)
                .or_default()
                .push(row.batch_idx as u32);
        }
        if replays.is_empty() || groups.is_empty() {
            return Ok(());
        }
        let batch = replays[0].indices.dim(0)?;
        let device = replays[0].indices.device().clone();
        let group_rows = groups
            .values()
            .map(|rows| {
                let whole =
                    rows.len() == batch && rows.iter().enumerate().all(|(i, &r)| r == i as u32);
                (!whole)
                    .then(|| Tensor::new(rows.as_slice(), &device))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        for replay in &replays {
            let Some(mixer) = mixer(replay.layer_idx) else {
                inference_tensor::bail!(
                    "replay of layer {}, which is not recurrent",
                    replay.layer_idx
                );
            };
            let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(replay.layer_idx) else {
                inference_tensor::bail!("Hybrid cache layer {} is not recurrent", replay.layer_idx);
            };
            for ((&keep, batch_rows), rows_on_device) in groups.iter().zip(&group_rows) {
                let pick = |t: &Tensor| -> Result<Tensor> {
                    match rows_on_device {
                        Some(rows) => t.contiguous()?.index_select(rows, 0),
                        None => Ok(t.clone()),
                    }
                };
                let conv_state = pick(&replay.conv_state)?;
                let recurrent_state = pick(&replay.recurrent_state)?;
                let slots = pick(&replay.indices)?;
                let host_slots: Option<Vec<u32>> = replay
                    .host_indices
                    .as_ref()
                    .map(|host| batch_rows.iter().map(|&row| host[row as usize]).collect());
                let host_slots = host_slots.as_deref();
                pool.scatter_conv_state_with_host_indices(&slots, host_slots, &conv_state)?;
                pool.scatter_recurrent_state_with_host_indices(
                    &slots,
                    host_slots,
                    &recurrent_state,
                )?;
                let mut state = GdnLayerCache::checkout(pool, &slots, host_slots)?;
                let sub_inputs;
                let inputs = match rows_on_device {
                    Some(rows) => {
                        sub_inputs = M::select_rows(&replay.inputs, rows)?;
                        &sub_inputs
                    }
                    None => &replay.inputs,
                };
                mixer.replay(inputs, &mut state, keep)?;
                state.commit(pool, &slots, host_slots)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use inference_tensor::{DType, Device};

    use super::*;
    use crate::kv_cache::{
        HybridCacheConfig, HybridLayerType, RecurrentLayerConfig, RecurrentStateSpec,
    };

    const HEADS: usize = 2;
    const DIM: usize = 4;
    const CONV: usize = 3;

    /// Adds each row's token values to both states: the conv state in a new tensor, the recurrent one where it lies.
    struct Adder;

    impl Adder {
        fn advance(xs: &Tensor, cache: &mut GdnLayerCache) -> Result<()> {
            let sums = xs.sum(1)?;
            cache.conv_state = cache.conv_state.broadcast_add(&sums.unsqueeze(2)?)?;
            let sums = sums.unsqueeze(2)?.unsqueeze(3)?;
            let next = cache.recurrent_state.broadcast_add(&sums)?;
            cache.recurrent_state.slice_set(&next, 0, 0)
        }
    }

    impl ReplayMixer for Adder {
        type Inputs = Tensor;

        fn forward(
            &self,
            xs: &Tensor,
            cache: &mut GdnLayerCache,
            _: RecurrentBatchKind,
        ) -> Result<Tensor> {
            Self::advance(xs, cache)?;
            Ok(xs.clone())
        }
        fn forward_replayable(
            &self,
            xs: &Tensor,
            cache: &mut GdnLayerCache,
            kind: RecurrentBatchKind,
        ) -> Result<(Tensor, Tensor)> {
            Ok((self.forward(xs, cache, kind)?, xs.clone()))
        }
        fn replay(&self, inputs: &Tensor, cache: &mut GdnLayerCache, keep: usize) -> Result<()> {
            Self::advance(&inputs.narrow(1, 0, keep)?, cache)
        }
        fn select_rows(inputs: &Tensor, rows: &Tensor) -> Result<Tensor> {
            inputs.index_select(rows, 0)
        }
    }

    // A verify step of three rows that keeps one leaves the states one row on
    #[test]
    fn rewinding_starts_from_the_states_before_the_step() -> Result<()> {
        let mut devices = vec![Device::Cpu];
        if cfg!(feature = "metal") {
            devices.push(Device::new_metal(0)?);
        }
        for device in devices {
            for slots in [vec![1u32], vec![2, 0]] {
                let config = HybridCacheConfig {
                    initial_capacity: Some(3),
                    layer_types: vec![HybridLayerType::Recurrent],
                    max_seq_len: 8,
                    recurrent: RecurrentLayerConfig {
                        conv_dim: 1,
                        conv_width: CONV,
                        state: RecurrentStateSpec::Gdn {
                            heads: HEADS,
                            key_dim: DIM,
                            value_dim: DIM,
                        },
                        recurrent_dtype: Some(DType::F32),
                    },
                    auxiliary: Vec::new(),
                };
                let mut cache =
                    HybridCache::new(config, DType::F32, std::slice::from_ref(&device))?;
                let indices = Tensor::new(slots.as_slice(), &device)?;
                cache.set_state_indices_with_host(Some(indices.clone()), Some(slots.clone()))?;
                let mut pass = RecurrentPass::<Adder> {
                    label: "adder",
                    metadata: RecurrentMetadata::new(
                        RecurrentBatchKind::SpeculativeDecode,
                        indices,
                        Some(slots.clone()),
                    ),
                    verifying: true,
                    replays: Vec::new(),
                };
                let xs = Tensor::new(&[[[1f32], [10.], [100.]]], &device)?.repeat((
                    slots.len(),
                    1,
                    1,
                ))?;
                pass.forward(&Adder, 0, &xs, &mut cache)?;
                let replays = RecurrentReplays::default();
                replays.keep(pass);
                let rows = (0..slots.len())
                    .map(|batch_idx| SpeculativeCommitRow {
                        seq_id: batch_idx,
                        batch_idx,
                        keep_rows: 1,
                        accepted_all: false,
                        terminal: false,
                    })
                    .collect::<Vec<_>>();
                replays.rewind(&mut cache, |_| Some(&Adder), &rows)?;

                let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(0) else {
                    unreachable!("the layer is recurrent");
                };
                for (name, state) in [
                    ("conv", &pool.conv_state),
                    ("recurrent", &pool.recurrent_state),
                ] {
                    let state = state.flatten_from(1)?.to_vec2::<f32>()?;
                    for (slot, values) in (0u32..).zip(&state) {
                        let want = f32::from(u8::from(slots.contains(&slot)));
                        assert!(
                            values.iter().all(|&x| x == want),
                            "{name} state of slot {slot}, slots {slots:?} on {device:?}: {values:?}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
