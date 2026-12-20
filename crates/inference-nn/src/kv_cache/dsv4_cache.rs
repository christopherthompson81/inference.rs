//! Per-sequence compressor state pool for DeepSeek-V4 (HCA and CSA layers).

use inference_tensor::{Result, Tensor};

/// Compression regime of a single DeepSeek-V4 attention layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dsv4LayerKind {
    Sliding,
    Hca { compress_rate: usize },
    Csa { compress_rate: usize },
}

/// Rolling buffer and emitted compressed KV stream for one HCA layer on one sequence slot.
#[derive(Clone, Debug, Default)]
pub struct Dsv4HcaStream {
    pub buffer_kv: Option<Tensor>,
    pub buffer_gate: Option<Tensor>,
    pub compressed_kv: Option<Tensor>,
    pub entry_count: usize,
}

impl Dsv4HcaStream {
    pub fn reset(&mut self) {
        self.buffer_kv = None;
        self.buffer_gate = None;
        self.compressed_kv = None;
        self.entry_count = 0;
    }

    /// Concatenate incoming `[seq_len, width]` `(kv, gate)` with buffered tail, keep the
    /// remainder `< compress_rate` in the buffer, and return `(full_windows, first_window_pos)`.
    pub fn store_compression_weights(
        &mut self,
        kv: &Tensor,
        gate: &Tensor,
        compress_rate: usize,
    ) -> Result<(Option<(Tensor, Tensor)>, usize)> {
        let first_window_pos = self.entry_count * compress_rate;
        let (all_kv, all_gate) = match (self.buffer_kv.take(), self.buffer_gate.take()) {
            (Some(bkv), Some(bg)) if bkv.dim(0)? > 0 => {
                (Tensor::cat(&[&bkv, kv], 0)?, Tensor::cat(&[&bg, gate], 0)?)
            }
            _ => (kv.clone(), gate.clone()),
        };
        let total = all_kv.dim(0)?;
        let usable = (total / compress_rate) * compress_rate;
        let rem = total - usable;
        if rem > 0 {
            self.buffer_kv = Some(all_kv.narrow(0, usable, rem)?.contiguous()?);
            self.buffer_gate = Some(all_gate.narrow(0, usable, rem)?.contiguous()?);
        }
        let chunk = if usable > 0 {
            Some((
                all_kv.narrow(0, 0, usable)?.contiguous()?,
                all_gate.narrow(0, 0, usable)?.contiguous()?,
            ))
        } else {
            None
        };
        Ok((chunk, first_window_pos))
    }

    /// Append newly emitted compressed entries `[n_windows, dim]` and return the full stream.
    pub fn append_compressed(&mut self, compressed: Option<Tensor>) -> Result<Option<Tensor>> {
        if let Some(comp) = compressed {
            let n_new = comp.dim(0)?;
            if n_new > 0 {
                self.compressed_kv = Some(match self.compressed_kv.take() {
                    Some(prev) => Tensor::cat(&[&prev, &comp], 0)?,
                    None => comp.contiguous()?,
                });
                self.entry_count += n_new;
            }
        }
        Ok(self.compressed_kv.clone())
    }
}

/// Rolling buffer, prior-window Ca overlap, and emitted compressed KV stream for one CSA stream.
#[derive(Clone, Debug, Default)]
pub struct Dsv4CsaStream {
    pub base: Dsv4HcaStream,
    pub overlap_kv: Option<Tensor>,
    pub overlap_gate: Option<Tensor>,
}

impl Dsv4CsaStream {
    pub fn reset(&mut self) {
        self.base.reset();
        self.overlap_kv = None;
        self.overlap_gate = None;
    }

    pub fn store_compression_weights(
        &mut self,
        kv: &Tensor,
        gate: &Tensor,
        compress_rate: usize,
    ) -> Result<(Option<(Tensor, Tensor)>, usize)> {
        self.base.store_compression_weights(kv, gate, compress_rate)
    }

    /// Swap in the current call's last-window Ca slice `[compress_rate, head_dim]` and return the prior one.
    pub fn exchange_overlap(
        &mut self,
        last_kv_ca: Tensor,
        last_gate_ca: Tensor,
    ) -> (Option<Tensor>, Option<Tensor>) {
        let prior_kv = self.overlap_kv.replace(last_kv_ca);
        let prior_gate = self.overlap_gate.replace(last_gate_ca);
        (prior_kv, prior_gate)
    }

    pub fn append_compressed(&mut self, compressed: Option<Tensor>) -> Result<Option<Tensor>> {
        self.base.append_compressed(compressed)
    }
}

/// Per-layer compressor state for one sequence slot.
#[derive(Clone, Debug)]
pub enum Dsv4LayerState {
    Sliding,
    Hca(Dsv4HcaStream),
    Csa {
        main: Dsv4CsaStream,
        indexer: Dsv4CsaStream,
    },
}

impl Dsv4LayerState {
    fn new(kind: Dsv4LayerKind) -> Self {
        match kind {
            Dsv4LayerKind::Sliding => Self::Sliding,
            Dsv4LayerKind::Hca { .. } => Self::Hca(Dsv4HcaStream::default()),
            Dsv4LayerKind::Csa { .. } => Self::Csa {
                main: Dsv4CsaStream::default(),
                indexer: Dsv4CsaStream::default(),
            },
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Sliding => {}
            Self::Hca(s) => s.reset(),
            Self::Csa { main, indexer } => {
                main.reset();
                indexer.reset();
            }
        }
    }
}

/// Pool of DeepSeek-V4 compressor states indexed by [`super::HybridCache`] logical slot.
#[derive(Clone, Debug)]
pub struct Dsv4CompressorPool {
    layer_kinds: Vec<Dsv4LayerKind>,
    slots: Vec<Vec<Dsv4LayerState>>,
}

impl Dsv4CompressorPool {
    pub fn new(layer_kinds: Vec<Dsv4LayerKind>, capacity: usize) -> Self {
        let slots = (0..capacity)
            .map(|_| {
                layer_kinds
                    .iter()
                    .copied()
                    .map(Dsv4LayerState::new)
                    .collect()
            })
            .collect();
        Self { layer_kinds, slots }
    }

    pub fn resize(&mut self, new_capacity: usize) {
        let kinds = &self.layer_kinds;
        if new_capacity > self.slots.len() {
            for _ in self.slots.len()..new_capacity {
                self.slots
                    .push(kinds.iter().copied().map(Dsv4LayerState::new).collect());
            }
        } else {
            self.slots.truncate(new_capacity);
        }
    }

    pub fn ensure_slot(&mut self, slot: usize) {
        if slot >= self.slots.len() {
            self.resize(slot + 1);
        }
    }

    pub fn reset_slot(&mut self, slot: usize) {
        if let Some(layers) = self.slots.get_mut(slot) {
            for state in layers {
                state.reset();
            }
        }
    }

    pub fn copy_slot(&mut self, from: usize, to: usize) {
        if from == to {
            return;
        }
        if let Some(src) = self.slots.get(from).cloned() {
            self.ensure_slot(to);
            self.slots[to] = src;
        }
    }

    pub fn reset_all(&mut self) {
        for layers in &mut self.slots {
            for state in layers {
                state.reset();
            }
        }
    }

    pub fn layer_state_mut(&mut self, slot: usize, layer: usize) -> Result<&mut Dsv4LayerState> {
        self.ensure_slot(slot);
        self.slots[slot].get_mut(layer).ok_or_else(|| {
            inference_tensor::Error::msg(format!(
                "Dsv4CompressorPool layer {layer} out of bounds (len {})",
                self.layer_kinds.len()
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use inference_tensor::{DType, Device, Tensor};

    use super::*;

    #[test]
    fn hca_stream_buffers_across_chunk_boundaries() -> Result<()> {
        let dev = Device::Cpu;
        let mut s = Dsv4HcaStream::default();
        // 3 tokens into compress_rate=4 -> buffered, no windows yet
        let kv1 = Tensor::ones((3, 2), DType::F32, &dev)?;
        let g1 = Tensor::ones((3, 2), DType::F32, &dev)?;
        let (chunk1, pos1) = s.store_compression_weights(&kv1, &g1, 4)?;
        assert!(chunk1.is_none());
        assert_eq!(pos1, 0);

        // 3 more tokens -> 6 total -> 1 full window (4), 2 remain
        let kv2 = Tensor::ones((3, 2), DType::F32, &dev)?;
        let g2 = Tensor::ones((3, 2), DType::F32, &dev)?;
        let (chunk2, pos2) = s.store_compression_weights(&kv2, &g2, 4)?;
        let (ckv, _cg) = chunk2.expect("expected 1 full window");
        assert_eq!(ckv.dims(), &[4, 2]);
        assert_eq!(pos2, 0);

        let emitted = Tensor::ones((1, 2), DType::F32, &dev)?;
        let all = s.append_compressed(Some(emitted))?.expect("compressed_kv");
        assert_eq!(all.dims(), &[1, 2]);
        assert_eq!(s.entry_count, 1);

        // 2 more tokens -> 4 total -> 1 full window at pos 4, 0 remain
        let kv3 = Tensor::ones((2, 2), DType::F32, &dev)?;
        let g3 = Tensor::ones((2, 2), DType::F32, &dev)?;
        let (chunk3, pos3) = s.store_compression_weights(&kv3, &g3, 4)?;
        let (ckv3, _) = chunk3.expect("expected 2nd full window");
        assert_eq!(ckv3.dims(), &[4, 2]);
        assert_eq!(pos3, 4);
        assert!(s.buffer_kv.is_none());
        Ok(())
    }

    #[test]
    fn pool_copy_and_reset_isolates_slots() -> Result<()> {
        let dev = Device::Cpu;
        let mut pool = Dsv4CompressorPool::new(vec![Dsv4LayerKind::Hca { compress_rate: 4 }], 2);
        let Dsv4LayerState::Hca(s0) = pool.layer_state_mut(0, 0)? else {
            unreachable!()
        };
        s0.append_compressed(Some(Tensor::ones((2, 4), DType::F32, &dev)?))?;
        pool.copy_slot(0, 1);
        pool.reset_slot(0);
        let Dsv4LayerState::Hca(s0) = pool.layer_state_mut(0, 0)? else {
            unreachable!()
        };
        assert_eq!(s0.entry_count, 0);
        let Dsv4LayerState::Hca(s1) = pool.layer_state_mut(1, 0)? else {
            unreachable!()
        };
        assert_eq!(s1.entry_count, 2);
        Ok(())
    }
}
