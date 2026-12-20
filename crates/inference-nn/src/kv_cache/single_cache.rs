use inference_tensor::{Result, Tensor};

use super::NormalCache;

#[derive(Debug, Clone)]
pub struct SingleCacheSnapshot {
    pub current_seq_len: usize,
}

#[derive(Debug, Clone)]
pub struct SingleCache {
    // all_data is an option on a Tensor, this makes it possible to only create the actual tensor
    // on the first call where the batch size is easily known.
    // Also this makes it safe to clone a KvCache that has been reset (as in it will not share
    // its internal state with the cloned instance).
    pub all_data: Option<Tensor>,
    pub dim: usize,
    pub current_seq_len: usize,
    pub capacity_seq_len: usize,
    pub max_seq_len: usize,
}

impl SingleCache {
    pub fn new(dim: usize, max_seq_len: usize, capacity_seq_len: usize) -> Self {
        Self {
            all_data: None,
            dim,
            current_seq_len: 0,
            max_seq_len,
            capacity_seq_len,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn current_seq_len(&self) -> usize {
        self.current_seq_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn all_data(&self) -> Option<&Tensor> {
        self.all_data.as_ref()
    }

    pub fn current_data(&self) -> Result<Option<Tensor>> {
        let data = match self.all_data.as_ref() {
            None => None,
            Some(d) => Some(d.narrow(self.dim, 0, self.current_seq_len)?),
        };
        Ok(data)
    }

    pub fn snapshot(&self) -> SingleCacheSnapshot {
        SingleCacheSnapshot {
            current_seq_len: self.current_seq_len,
        }
    }

    pub fn can_append_from_snapshot(
        &self,
        snapshot: &SingleCacheSnapshot,
        append_len: usize,
    ) -> bool {
        snapshot.current_seq_len == self.current_seq_len
            && snapshot
                .current_seq_len
                .checked_add(append_len)
                .is_some_and(|len| len <= self.max_seq_len)
    }

    pub fn rollback_to(&mut self, keep_len: usize) -> inference_tensor::Result<()> {
        self.set_len(keep_len)
    }

    pub fn reset(&mut self) {
        self.current_seq_len = 0;
        self.all_data = None;
    }

    pub fn try_set_len(&self, len: usize) -> inference_tensor::Result<()> {
        if len > self.capacity_seq_len {
            inference_tensor::bail!(
                "kv-cache: requested length ({}) exceeds current capacity ({})",
                len,
                self.capacity_seq_len
            );
        }
        Ok(())
    }

    pub fn set_len(&mut self, len: usize) -> inference_tensor::Result<()> {
        self.try_set_len(len)?;
        self.current_seq_len = len;
        Ok(())
    }

    pub fn append(&mut self, src: &Tensor) -> Result<()> {
        let seq_len = src.dim(self.dim)?;
        // This doesn't seem very idiomatic but because the creation can fail, it's tricky to use
        // self.all_data.get_or_insert_with.
        // an empty buffer preallocated in the model dtype takes the first write's, as a CPU layer beside the GPU's F32
        let stale = self.current_seq_len == 0
            && self
                .all_data
                .as_ref()
                .is_some_and(|ad| ad.dtype() != src.dtype());
        if self.all_data.is_none() || stale {
            let mut shape = src.dims().to_vec();
            shape[self.dim] = self.capacity_seq_len;
            let ad = Tensor::zeros(shape, src.dtype(), src.device())?;
            self.all_data = Some(ad);
        };

        // Expand kv cache
        let needed = self.current_seq_len + seq_len;
        if needed > self.max_seq_len {
            inference_tensor::bail!(
                "kv-cache: requested length ({needed}) above max seq len ({})",
                self.max_seq_len
            )
        }
        if needed > self.capacity_seq_len {
            let diff = needed - self.capacity_seq_len;
            let n_blocks_needed = diff.div_ceil(NormalCache::CACHE_GROW_SIZE);
            self.capacity_seq_len = (self.capacity_seq_len
                + n_blocks_needed * NormalCache::CACHE_GROW_SIZE)
                .min(self.max_seq_len);
            let mut shape = src.dims().to_vec();
            shape[self.dim] = self.capacity_seq_len;
            let ad = Tensor::zeros(shape, src.dtype(), src.device())?;
            ad.slice_set(self.all_data.as_ref().unwrap(), self.dim, 0)?;
            self.all_data = Some(ad);
        }

        let ad = self.all_data.as_mut().unwrap();

        ad.slice_set(src, self.dim, self.current_seq_len)?;
        self.current_seq_len += seq_len;
        Ok(())
    }
}
