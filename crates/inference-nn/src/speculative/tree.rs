//! Tree verification: a step's verify rows form one draft tree per sequence instead of a chain. Row 0 is the anchor,
//! every other row's parent comes before it, a row's RoPE position is its sequence's base plus its depth, and it
//! attends to the cached prefix, its ancestors and itself.

use std::collections::HashMap;
use std::sync::Mutex;

use inference_tensor::{DType, Device, DeviceLocation, Result, Tensor};

/// A parent index past the root.
pub const TREE_ROOT_PARENT: i32 = -1;
/// The most nodes a draft tree verifies: its rows (with the anchor's) fill the fused GDN verify's.
pub const MAX_TREE_NODES: usize = 15;

/// One sequence's draft tree: each node's token and parent, nodes in parent-before-child order, the anchor excluded
/// (a node with parent [`TREE_ROOT_PARENT`] hangs off it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculativeTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
}

/// A chain's parents as a tree's: each node hangs off the one before it.
pub fn chain_parents(len: usize) -> Vec<i32> {
    (0..len)
        .map(|node| i32::try_from(node).expect("a tree is short") - 1)
        .collect()
}

impl SpeculativeTree {
    pub fn chain(tokens: Vec<u32>) -> Self {
        let parents = chain_parents(tokens.len());
        Self { tokens, parents }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The parents of the verify rows: the anchor's row first, then each node one row later than in the tree.
    pub fn row_parents(&self) -> Vec<i32> {
        std::iter::once(TREE_ROOT_PARENT)
            .chain(self.parents.iter().map(|&parent| parent + 1))
            .collect()
    }

    /// The node holding `token` among `node`'s children (`None`: the anchor's), if any.
    pub fn child(&self, node: Option<usize>, token: u32) -> Option<usize> {
        let parent = node.map_or(TREE_ROOT_PARENT, |node| {
            i32::try_from(node).expect("a tree is short")
        });
        (0..self.len()).find(|&child| self.parents[child] == parent && self.tokens[child] == token)
    }
}

/// A full-attention layer's verify rows as the step wrote them: `(b, heads, rows, head_dim)` K/V, its paged caches
/// and the rows' slots `[b * rows]`, so a commit can move the accepted path's rows into place.
#[derive(Clone)]
pub struct TreeKvRows {
    pub key: Tensor,
    pub value: Tensor,
    pub key_cache: Tensor,
    pub value_cache: Tensor,
    pub slots: Tensor,
}

/// One device's tree inputs: `[batch, rows]` i32 parents, and per sequence its row 0's cell and the cells once its
/// rows are written, `[batch]` u32 each (plus the sliding table's cell offsets when a sliding window slices it).
#[derive(Clone)]
pub struct TreeDeviceInputs {
    pub parents: Tensor,
    pub base: Tensor,
    pub seq_lens: Tensor,
    pub sliding_base: Option<Tensor>,
    pub sliding_seq_lens: Option<Tensor>,
}

/// The trees as the host built them: per sequence each verify row's parent (-1 at row 0), row 0's position, and
/// optionally the `(window, block_size)` slicing the sliding block table.
#[derive(Clone, Debug)]
pub struct TreeHost {
    pub parents: Vec<Vec<i32>>,
    pub base_positions: Vec<usize>,
    pub sliding_window: Option<(usize, usize)>,
}

impl TreeHost {
    fn rows(&self) -> usize {
        self.parents.first().map_or(0, Vec::len)
    }

    pub fn flat_parents(&self) -> Vec<i32> {
        self.parents.iter().flatten().copied().collect()
    }

    pub fn bases(&self) -> Result<Vec<u32>> {
        self.base_positions
            .iter()
            .map(|&base| u32::try_from(base))
            .collect::<std::result::Result<_, _>>()
            .map_err(inference_tensor::Error::wrap)
    }

    pub fn seq_lens(&self) -> Result<Vec<u32>> {
        let rows = self.rows();
        self.base_positions
            .iter()
            .map(|&base| u32::try_from(base + rows))
            .collect::<std::result::Result<_, _>>()
            .map_err(inference_tensor::Error::wrap)
    }

    fn sliding_base_at(base: usize, window: usize, block_size: usize) -> usize {
        let block_start = (base + 1).saturating_sub(window) / block_size;
        base - block_start * block_size
    }

    /// Each sequence's row 0 cell inside its sliced sliding block table, when the step has one.
    pub fn sliding_bases(&self) -> Result<Option<Vec<u32>>> {
        let Some((window, block_size)) = self.sliding_window else {
            return Ok(None);
        };
        self.base_positions
            .iter()
            .map(|&base| u32::try_from(Self::sliding_base_at(base, window, block_size)))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map(Some)
            .map_err(inference_tensor::Error::wrap)
    }

    /// Each sequence's cells inside its sliced sliding block table once the tree rows are written.
    pub fn sliding_seq_lens(&self) -> Result<Option<Vec<u32>>> {
        let Some((window, block_size)) = self.sliding_window else {
            return Ok(None);
        };
        let rows = self.rows();
        self.base_positions
            .iter()
            .map(|&base| u32::try_from(Self::sliding_base_at(base, window, block_size) + rows))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map(Some)
            .map_err(inference_tensor::Error::wrap)
    }

    /// Each sequence's rows' depths below row 0.
    pub fn depths(&self) -> Vec<Vec<usize>> {
        self.parents
            .iter()
            .map(|tree| {
                let mut depths = vec![0usize; tree.len()];
                for row in 1..tree.len() {
                    depths[row] = depths[tree[row] as usize] + 1;
                }
                depths
            })
            .collect()
    }

    /// The rows' RoPE positions, row 0's plus the depth, `[batch * rows]`.
    pub fn positions(&self) -> Result<Vec<u32>> {
        self.depths()
            .iter()
            .zip(&self.base_positions)
            .flat_map(|(depths, &base)| depths.iter().map(move |&depth| base + depth))
            .map(u32::try_from)
            .collect::<std::result::Result<_, _>>()
            .map_err(inference_tensor::Error::wrap)
    }

    /// The same trees over `batch` rows, the first one repeated into the padding.
    pub fn padded(&self, batch: usize) -> Self {
        let mut padded = self.clone();
        padded.parents.resize(batch, self.parents[0].clone());
        padded.base_positions.resize(batch, self.base_positions[0]);
        padded
    }

    fn inputs(&self, device: &Device) -> Result<TreeDeviceInputs> {
        let (batch, rows) = (self.parents.len(), self.rows());
        let sliding_base = self
            .sliding_bases()?
            .map(|bases| Tensor::from_vec(bases, (batch,), device))
            .transpose()?;
        let sliding_seq_lens = self
            .sliding_seq_lens()?
            .map(|lens| Tensor::from_vec(lens, (batch,), device))
            .transpose()?;
        Ok(TreeDeviceInputs {
            parents: Tensor::from_vec(self.flat_parents(), (batch, rows), device)?,
            base: Tensor::from_vec(self.bases()?, (batch,), device)?,
            seq_lens: Tensor::from_vec(self.seq_lens()?, (batch,), device)?,
            sliding_base,
            sliding_seq_lens,
        })
    }

    /// The `[batch, rows, n_kv]` mask [`speculative_tree_attention_mask`] builds, on the host.
    fn attention_mask(
        &self,
        n_kv: usize,
        window: Option<usize>,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let (batch, rows) = (self.parents.len(), self.rows());
        let depths = self.depths();
        let mut mask = vec![f32::NEG_INFINITY; batch * rows * n_kv];
        for (seq, ((tree, &base), seq_depths)) in self
            .parents
            .iter()
            .zip(&self.base_positions)
            .zip(&depths)
            .enumerate()
        {
            let base = match (window, self.sliding_window) {
                (Some(_), Some((table_window, block_size))) => {
                    Self::sliding_base_at(base, table_window, block_size)
                }
                _ => base,
            };
            for row in 0..rows {
                let out = &mut mask[(seq * rows + row) * n_kv..(seq * rows + row + 1) * n_kv];
                let q_pos = base + seq_depths[row];
                let prefix_start = window.map_or(0, |w| q_pos.saturating_add(1).saturating_sub(w));
                let prefix_end = base.min(n_kv);
                if prefix_start < prefix_end {
                    out[prefix_start..prefix_end].fill(0.0);
                }
                let mut current = Some(row);
                let mut dist = 0usize;
                while let Some(node) = current {
                    if base + node < n_kv && window.is_none_or(|w| dist < w) {
                        out[base + node] = 0.0;
                    }
                    current = usize::try_from(tree[node]).ok();
                    dist += 1;
                }
            }
        }
        Tensor::from_vec(mask, (batch, rows, n_kv), device)?.to_dtype(dtype)
    }
}

// one sequence-per-row block table, each sequence's cells and the mask
type TreeAttentionInputs = (Tensor, Tensor, Tensor);
type AttentionCacheKey = (DeviceLocation, usize, Option<usize>);

/// A tree verify step: its trees on the host (none in a captured graph's step, whose buffers each replay refreshes)
/// and on each device, the inputs its attention layers share, and the K/V rows they wrote for the commit.
pub struct SpeculativeTreeStep {
    host: Option<TreeHost>,
    batch: usize,
    rows: usize,
    device: HashMap<DeviceLocation, TreeDeviceInputs>,
    // per (device, cells, window): each sequence's block table row, its cells and the mask, built once for every layer
    attention: Mutex<HashMap<AttentionCacheKey, TreeAttentionInputs>>,
    kv_rows: Mutex<Vec<TreeKvRows>>,
}

impl std::fmt::Debug for SpeculativeTreeStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeculativeTreeStep")
            .field("host", &self.host)
            .field("batch", &self.batch)
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
}

impl SpeculativeTreeStep {
    pub fn new(
        parents: Vec<Vec<i32>>,
        base_positions: Vec<usize>,
        devices: &[Device],
    ) -> Result<Self> {
        Self::new_with_sliding(parents, base_positions, None, devices)
    }

    /// Like [`Self::new`], with `(window, block_size)` for models whose sliding layers read a window-sliced block table.
    pub fn new_with_sliding(
        parents: Vec<Vec<i32>>,
        base_positions: Vec<usize>,
        sliding_window: Option<(usize, usize)>,
        devices: &[Device],
    ) -> Result<Self> {
        let rows = parents.first().map_or(0, Vec::len);
        if parents.len() != base_positions.len() || parents.iter().any(|tree| tree.len() != rows) {
            inference_tensor::bail!("a tree verify step needs one equally wide tree per sequence");
        }
        for tree in &parents {
            let ordered = tree.iter().enumerate().all(|(row, &parent)| {
                if row == 0 {
                    parent == TREE_ROOT_PARENT
                } else {
                    usize::try_from(parent).is_ok_and(|parent| parent < row)
                }
            });
            if !ordered {
                inference_tensor::bail!(
                    "a verify tree's rows must follow their parents from row 0"
                );
            }
        }
        Self::from_host(
            TreeHost {
                parents,
                base_positions,
                sliding_window,
            },
            devices,
        )
    }

    fn from_host(host: TreeHost, devices: &[Device]) -> Result<Self> {
        let device = devices
            .iter()
            .map(|device| Ok((device.location(), host.inputs(device)?)))
            .collect::<Result<_>>()?;
        Ok(Self {
            batch: host.parents.len(),
            rows: host.rows(),
            host: Some(host),
            device,
            attention: Mutex::new(HashMap::new()),
            kv_rows: Mutex::new(Vec::new()),
        })
    }

    /// A captured graph's step over inputs held in buffers each replay refreshes.
    pub fn from_device(inputs: HashMap<DeviceLocation, TreeDeviceInputs>) -> Result<Self> {
        let (batch, rows) = inputs
            .values()
            .next()
            .ok_or_else(|| inference_tensor::Error::msg("a tree step needs a device"))?
            .parents
            .dims2()?;
        Ok(Self {
            host: None,
            batch,
            rows,
            device: inputs,
            attention: Mutex::new(HashMap::new()),
            kv_rows: Mutex::new(Vec::new()),
        })
    }

    /// The same step over `batch` sequences, the first one's tree repeated into the padding.
    pub fn padded(&self, batch: usize, devices: &[Device]) -> Result<Self> {
        let host = self
            .host
            .as_ref()
            .ok_or_else(|| inference_tensor::Error::msg("only a host-built tree step pads"))?;
        Self::from_host(host.padded(batch), devices)
    }

    pub fn host(&self) -> Option<&TreeHost> {
        self.host.as_ref()
    }

    pub fn device_inputs(&self) -> &HashMap<DeviceLocation, TreeDeviceInputs> {
        &self.device
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Keeps a full-attention layer's written rows for the commit.
    pub fn record_kv(&self, rows: TreeKvRows) {
        self.kv_rows
            .lock()
            .expect("tree kv rows poisoned")
            .push(rows);
    }

    /// Forgets recorded rows, so a forward that runs again (a graph's warm-up before its capture) keeps its own.
    pub fn clear_kv(&self) {
        self.kv_rows.lock().expect("tree kv rows poisoned").clear();
    }

    /// The rows the step's full-attention layers wrote, in layer order.
    pub fn kv(&self) -> Vec<TreeKvRows> {
        self.kv_rows.lock().expect("tree kv rows poisoned").clone()
    }

    fn inputs_on(&self, device: &Device) -> Result<&TreeDeviceInputs> {
        self.device
            .get(&device.location())
            .ok_or_else(|| inference_tensor::Error::msg("no tree inputs on this device"))
    }

    /// The rows' RoPE positions, `[batch * rows]` u32 (a host-built step's).
    pub fn positions(&self, device: &Device) -> Result<Tensor> {
        let host = self.host.as_ref().ok_or_else(|| {
            inference_tensor::Error::msg("a captured tree step has no host positions")
        })?;
        let positions = host.positions()?;
        let len = positions.len();
        Tensor::from_vec(positions, (len,), device)
    }

    /// `[batch, rows]` i32 parents on `device`.
    pub fn parents_on(&self, device: &Device) -> Result<&Tensor> {
        Ok(&self.inputs_on(device)?.parents)
    }

    /// What the step's attention layers share on `device`: each sequence's row of `row_tables` (a decode step's
    /// block tables, one row per query row), each sequence's cells `[batch]` u32 and the F16 mask over `n_kv`.
    pub fn attention_inputs(
        &self,
        row_tables: &Tensor,
        n_kv: usize,
        window: Option<usize>,
        device: &Device,
    ) -> Result<TreeAttentionInputs> {
        let key = (device.location(), n_kv, window);
        let mut cached = self
            .attention
            .lock()
            .expect("tree attention inputs poisoned");
        if let Some(inputs) = cached.get(&key) {
            return Ok(inputs.clone());
        }
        let (table_rows, width) = row_tables.dims2()?;
        let table = row_tables
            .reshape((self.batch, table_rows / self.batch, width))?
            .narrow(1, 0, 1)?
            .squeeze(1)?
            .contiguous()?;
        let inputs = self.inputs_on(device)?;
        let (base, seq_lens) = match (window, &inputs.sliding_base, &inputs.sliding_seq_lens) {
            (Some(_), Some(base), Some(seq_lens)) => (base, seq_lens),
            _ => (&inputs.base, &inputs.seq_lens),
        };
        let mask = self.attention_mask(&inputs.parents, base, n_kv, window, device)?;
        let shared = (table, seq_lens.clone(), mask);
        cached.insert(key, shared.clone());
        Ok(shared)
    }

    #[cfg(feature = "cuda")]
    fn attention_mask(
        &self,
        parents: &Tensor,
        base: &Tensor,
        n_kv: usize,
        window: Option<usize>,
        device: &Device,
    ) -> Result<Tensor> {
        if device.is_cuda() {
            return crate::cuda::speculative_tree::tree_attention_mask(parents, base, n_kv, window);
        }
        self.host_attention_mask(n_kv, window, device)
    }

    #[cfg(not(all(feature = "cuda")))]
    fn attention_mask(
        &self,
        _parents: &Tensor,
        _base: &Tensor,
        n_kv: usize,
        window: Option<usize>,
        device: &Device,
    ) -> Result<Tensor> {
        self.host_attention_mask(n_kv, window, device)
    }

    fn host_attention_mask(
        &self,
        n_kv: usize,
        window: Option<usize>,
        device: &Device,
    ) -> Result<Tensor> {
        self.host
            .as_ref()
            .ok_or_else(|| inference_tensor::Error::msg("a captured tree step masks on CUDA only"))?
            .attention_mask(n_kv, window, DType::F16, device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tree_masks_all_but_the_prefix_and_its_ancestors() -> Result<()> {
        let device = Device::Cpu;
        let step = SpeculativeTreeStep::new(
            vec![vec![-1, 0, 0, 1]],
            vec![2],
            std::slice::from_ref(&device),
        )?;
        let host = step.host().expect("a host-built step");
        assert_eq!(host.depths(), vec![vec![0, 1, 1, 2]]);
        assert_eq!(step.positions(&device)?.to_vec1::<u32>()?, [2, 3, 3, 4]);
        let mask = host
            .attention_mask(8, None, DType::F32, &device)?
            .to_vec3::<f32>()?;
        let open = |row: usize| {
            mask[0][row]
                .iter()
                .map(|v| v.is_finite())
                .collect::<Vec<_>>()
        };
        let (o, x) = (true, false);
        assert_eq!(open(0), [o, o, o, x, x, x, x, x]);
        assert_eq!(open(1), [o, o, o, o, x, x, x, x]);
        assert_eq!(open(2), [o, o, o, x, o, x, x, x]);
        assert_eq!(open(3), [o, o, o, o, x, o, x, x]);

        // window 3 keeps each row's last 3 positions (including itself)
        let win = host
            .attention_mask(8, Some(3), DType::F32, &device)?
            .to_vec3::<f32>()?;
        let open_w = |row: usize| {
            win[0][row]
                .iter()
                .map(|v| v.is_finite())
                .collect::<Vec<_>>()
        };
        assert_eq!(open_w(0), [o, o, o, x, x, x, x, x]);
        assert_eq!(open_w(1), [x, o, o, o, x, x, x, x]);
        assert_eq!(open_w(2), [x, o, o, x, o, x, x, x]);
        assert_eq!(open_w(3), [x, x, o, o, x, o, x, x]);
        Ok(())
    }

    #[test]
    fn a_child_is_found_by_its_parent_and_token() {
        let tree = SpeculativeTree {
            tokens: vec![5, 6, 7, 6],
            parents: vec![-1, -1, 0, 0],
        };
        assert_eq!(tree.child(None, 6), Some(1));
        assert_eq!(tree.child(Some(0), 6), Some(3));
        assert_eq!(tree.child(Some(0), 8), None);
        assert_eq!(tree.row_parents(), [-1, 0, 0, 1, 1]);
    }

    // the device mask a captured step builds is the host's
    #[cfg(feature = "cuda")]
    #[test]
    fn the_cuda_tree_mask_matches_the_host_mask() -> Result<()> {
        skip_without_cuda!();
        let device = Device::new_cuda(0)?;
        let step = SpeculativeTreeStep::new(
            vec![vec![-1, 0, 0, 1, 2, 4], vec![-1, 0, 1, 1, 0, 3]],
            vec![5, 40],
            std::slice::from_ref(&device),
        )?;
        let inputs = &step.device_inputs()[&device.location()];
        let n_kv = 64;
        for window in [None, Some(4), Some(16)] {
            let cuda = crate::cuda::speculative_tree::tree_attention_mask(
                &inputs.parents,
                &inputs.base,
                n_kv,
                window,
            )?;
            let host = step.host().expect("a host-built step").attention_mask(
                n_kv,
                window,
                DType::F16,
                &device,
            )?;
            assert_eq!(
                cuda.to_dtype(DType::F32)?.to_vec3::<f32>()?,
                host.to_dtype(DType::F32)?.to_vec3::<f32>()?,
                "window={window:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn sliding_tree_offsets_follow_the_sliced_block_table() -> Result<()> {
        let device = Device::Cpu;
        // block_size=16, window=16: base=40 drops block 0 (cells 0..16), keeping local base=24
        let step = SpeculativeTreeStep::new_with_sliding(
            vec![vec![-1, 0, 0, 1, 2]],
            vec![40],
            Some((16, 16)),
            std::slice::from_ref(&device),
        )?;
        let host = step.host().expect("a host-built step");
        assert_eq!(host.sliding_bases()?, Some(vec![24]));
        assert_eq!(host.sliding_seq_lens()?, Some(vec![29]));
        let mask = host
            .attention_mask(32, Some(16), DType::F32, &device)?
            .to_vec3::<f32>()?;
        let open = |row: usize| {
            mask[0][row]
                .iter()
                .enumerate()
                .filter_map(|(i, v)| v.is_finite().then_some(i))
                .collect::<Vec<_>>()
        };
        // row 0 (q_pos=40) attends logical 25..=40 -> local 9..=24
        assert_eq!(open(0), (9..=24).collect::<Vec<_>>());
        // row 3 (parent=1, depth=2, q_pos=42) attends logical 27..40 plus ancestors 0, 1, 3
        let mut expected = (11..24).collect::<Vec<_>>();
        expected.extend([24, 25, 27]);
        assert_eq!(open(3), expected);
        Ok(())
    }

    #[test]
    fn rows_out_of_order_are_rejected() {
        assert!(SpeculativeTreeStep::new(vec![vec![-1, 2, 0]], vec![0], &[Device::Cpu]).is_err());
    }
}
