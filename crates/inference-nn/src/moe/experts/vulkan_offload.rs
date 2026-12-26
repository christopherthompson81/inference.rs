//! MoE experts kept in host memory beside a Vulkan device: a per-layer cache of recently routed experts in device memory
//! serves the routes it holds, and the device reads the rest from host memory over the bus. A forward never waits on
//! the host.
//!
//! Two tables on the device route each expert to its cached slot or, where it has none, to itself in the host stack;
//! every route runs over both stacks, skipped ([`SKIP_ROUTE`], zeros) in the one that does not serve it, and the two
//! are added. Each forward copies its routes to host memory, which a later forward reads once they have landed: the
//! experts a prompt missed are copied into the least recently used slots on the device and the tables rewritten after
//! the copies, both ordered on the stream. A decode step reads both stacks in one pass instead and admits its misses on
//! the device: the matvec reading a missed expert over the bus copies it into a victim slot the host offered, and the
//! step rewrites the tables (the host learns of it from a copy of the admissions). A long prompt reads the uncached
//! experts from a device copy the layer before staged on the transfer queue while it computed.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Weak};

use inference_tensor::vulkan::{
    BlockKind, BlockWeight, GluAct, HostCopy, OffloadTables, SKIP_ROUTE, offload_route, write_u32,
};
use inference_tensor::{DType, Device, DeviceLocation, Result, Tensor};

use super::expert_cache::{CacheState, admission_order};
use super::forward::{MoEForward, MoEForwardConfig};
use super::{VulkanExperts, VulkanGateUp};

// Missed experts a forward copies into the cache: each copy is ~0.1 ms of the bus per expert
const MAX_FILLS_PER_FORWARD: usize = 4;
// Slots the host offers a decode step to admit its misses into, refilled as the admissions land
const DEVICE_VICTIMS: usize = 4;
// A prompt of at least this many routes reads its uncached experts from a staged device copy, not over the bus: a
// tiled pass reads an expert once per tile of its routes, a copy once
const STAGE_MIN_ROUTES: usize = 4096;
// Route copies a layer keeps waiting to land before dropping the oldest unread
const MAX_PENDING_ROUTE_LOGS: usize = 64;
// Captured steps' route tensors a layer keeps, newest last (a replay state keeps fewer captures)
const MAX_CAPTURED_ROUTES: usize = 32;

/// One projection's `(experts, rows, cols)` stack of `kind` blocks as the file stores them.
pub(super) struct HostStack<'a> {
    pub kind: BlockKind,
    pub dims: (usize, usize, usize),
    pub bytes: &'a [u8],
}

/// A layer's gated experts: `[gate, up, down]` stacks cached on the device and whole in host memory.
pub(super) struct VulkanOffloadedExperts(Arc<Layer>);

impl std::ops::Deref for VulkanOffloadedExperts {
    type Target = Layer;

    fn deref(&self) -> &Layer {
        &self.0
    }
}

pub(super) struct Layer {
    cache: VulkanExperts,
    host: VulkanExperts,
    // expert -> cached slot or SKIP_ROUTE, and expert -> itself or SKIP_ROUTE once cached (a prompt's two passes)
    cache_table: Tensor,
    host_table: Tensor,
    // expert -> cached slot, or `slots + expert` in the host stack (a decode's one pass)
    table: Tensor,
    // expert -> its place among the staged uncached experts, or SKIP_ROUTE (a long prompt's second pass)
    stage_table: Tensor,
    // slot -> its expert or SKIP_ROUTE, the slots a decode step may admit into, and its admissions (slot, expert)
    owners: Tensor,
    victims: Tensor,
    admitted: Tensor,
    slots: usize,
    topk: usize,
    state: Mutex<Lru>,
    // the layer the same load built after this one on the device, whose experts a prompt stages while this one computes
    next: Mutex<Weak<Layer>>,
    // this layer's uncached experts, staged by the layer before it
    prefetched: Mutex<Option<Staged>>,
}

// a layer's uncached experts copied to device memory (the stack's experts in `uncached`'s order)
struct Staged {
    experts: VulkanExperts,
    uncached: Vec<usize>,
}

struct Lru {
    cache: CacheState,
    // the clock each slot's expert was last routed at
    stamps: Vec<u32>,
    clock: u32,
    // routes copied to host memory, not yet read, and whether the host admits their misses (else the device did)
    logs: VecDeque<(HostCopy, bool)>,
    // decode steps' admissions copied to host memory, never dropped: the host's view of the slots follows them
    admissions: VecDeque<HostCopy>,
    // the slot each victim entry offers the device, until its admission lands
    offered: Vec<Option<usize>>,
    // each captured step's routes (by capture serial) and whether it admitted on the device
    captured: VecDeque<(u64, Tensor, bool)>,
}

// a model load's id and one of its devices
type LoadDevice = (u64, DeviceLocation);

// The last offloaded layer each load built on a device, its next to be linked
static LAST_LAYERS: Mutex<Vec<(LoadDevice, Weak<Layer>)>> = Mutex::new(Vec::new());
// The stream a prompt's staging copies record on where the device has no transfer queue: any key no model takes
const STAGING_STREAM_KEY: usize = usize::MAX - 1;

// an expert or slot index as the u32 ids the kernels take
fn expert_id(index: usize) -> u32 {
    u32::try_from(index).expect("expert ids fit u32")
}

fn stacks(experts: &VulkanExperts) -> [&BlockWeight; 3] {
    let VulkanGateUp::Separate([gate, up]) = &experts.gate_up else {
        unreachable!("an offloaded layer keeps gate and up apart")
    };
    [gate, up, &experts.down]
}

impl VulkanOffloadedExperts {
    /// `host` holds the layer's `[gate, up, down]` stacks; `slots` experts of each stay cached on `device`. The layers
    /// of one `load_id` stage each other's experts.
    pub(super) fn new(
        load_id: u64,
        host: [HostStack<'_>; 3],
        slots: usize,
        topk: usize,
        device: &Device,
        act: GluAct,
        scales: [Option<Tensor>; 3],
    ) -> Result<Self> {
        let experts = host[0].dims.0;
        let slots = slots.min(experts);
        let dims = |p: usize, n: usize| (n, host[p].dims.1, host[p].dims.2);
        let three = |make: &dyn Fn(usize) -> Result<BlockWeight>| -> Result<[BlockWeight; 3]> {
            Ok([make(0)?, make(1)?, make(2)?])
        };
        let host_stacks = three(&|p| {
            BlockWeight::new_in_host(device, host[p].kind, dims(p, experts), host[p].bytes)
        })?;
        let cache_stacks = three(&|p| BlockWeight::zeros(device, host[p].kind, dims(p, slots)))?;
        let into_experts = |[gate, up, down]: [BlockWeight; 3]| VulkanExperts {
            gate_up: VulkanGateUp::Separate([gate, up]),
            down,
            act,
            skips: true,
            scales: scales.clone(),
        };
        let layer = Layer {
            host: into_experts(host_stacks),
            cache: into_experts(cache_stacks),
            cache_table: Tensor::from_vec(vec![SKIP_ROUTE; experts], experts, device)?,
            host_table: Tensor::from_vec(
                (0..experts).map(expert_id).collect::<Vec<_>>(),
                experts,
                device,
            )?,
            table: Tensor::from_vec(
                (0..experts)
                    .map(|e| expert_id(slots + e))
                    .collect::<Vec<_>>(),
                experts,
                device,
            )?,
            stage_table: Tensor::from_vec(vec![SKIP_ROUTE; experts], experts, device)?,
            owners: Tensor::from_vec(vec![SKIP_ROUTE; slots], slots, device)?,
            victims: Tensor::from_vec(vec![SKIP_ROUTE; DEVICE_VICTIMS], DEVICE_VICTIMS, device)?,
            admitted: Tensor::from_vec(
                vec![SKIP_ROUTE; 2 * DEVICE_VICTIMS],
                2 * DEVICE_VICTIMS,
                device,
            )?,
            slots,
            topk,
            state: Mutex::new(Lru {
                cache: CacheState::new(experts, slots),
                stamps: vec![0; slots],
                clock: 0,
                logs: VecDeque::new(),
                admissions: VecDeque::new(),
                offered: vec![None; DEVICE_VICTIMS],
                captured: VecDeque::new(),
            }),
            next: Mutex::new(Weak::new()),
            prefetched: Mutex::new(None),
        };
        // the slots start with the layer's first experts, which decode soon trades for the hot ones
        let mut lru = layer.state.lock().expect("expert cache poisoned");
        for slot in 0..slots {
            layer.fill(&mut lru, slot, slot)?;
        }
        layer.offer_victims(&mut lru)?;
        drop(lru);
        let layer = Arc::new(layer);
        let mut last = LAST_LAYERS.lock().expect("offloaded layers poisoned");
        last.retain(|(_, previous)| previous.strong_count() > 0);
        let load = (load_id, device.location());
        match last.iter_mut().find(|(l, _)| *l == load) {
            Some((_, last)) => {
                if let Some(previous) = last.upgrade() {
                    *previous.next.lock().expect("offloaded layers poisoned") =
                        Arc::downgrade(&layer);
                }
                *last = Arc::downgrade(&layer);
            }
            None => last.push((load, Arc::downgrade(&layer))),
        }
        Ok(Self(layer))
    }
}

impl Layer {
    // expert `expert` copied into `slot` and the tables pointed at it, all ordered after the work recorded so far
    fn fill(&self, lru: &mut Lru, slot: usize, expert: usize) -> Result<()> {
        for (cache, host) in stacks(&self.cache).into_iter().zip(stacks(&self.host)) {
            cache.copy_expert_from(slot, host, expert)?;
        }
        if let Some(old) = lru.cache.expert_in[slot].replace(expert) {
            lru.cache.slot_of[old] = None;
            write_u32(&self.cache_table, old, &[SKIP_ROUTE])?;
            write_u32(&self.host_table, old, &[expert_id(old)])?;
            write_u32(&self.table, old, &[expert_id(self.slots + old)])?;
        }
        lru.cache.slot_of[expert] = Some(slot);
        lru.stamps[slot] = lru.clock;
        write_u32(&self.owners, slot, &[expert_id(expert)])?;
        write_u32(&self.cache_table, expert, &[expert_id(slot)])?;
        write_u32(&self.table, expert, &[expert_id(slot)])?;
        write_u32(&self.host_table, expert, &[SKIP_ROUTE])
    }

    fn uncached(&self) -> Vec<usize> {
        let lru = self.state.lock().expect("expert cache poisoned");
        (0..lru.cache.slot_of.len())
            .filter(|&e| lru.cache.slot_of[e].is_none())
            .collect()
    }

    // the experts `uncached` copied from host memory into fresh device memory, on the stream recording
    fn stage(&self, device: &Device, uncached: &[usize]) -> Result<VulkanExperts> {
        let pairs: Vec<(usize, usize)> = uncached.iter().copied().enumerate().collect();
        let copy = |src: &BlockWeight| -> Result<BlockWeight> {
            let (_, rows, cols) = src.dims();
            let dst = BlockWeight::uninit(device, src.kind(), (uncached.len(), rows, cols))?;
            dst.copy_experts_from(src, &pairs)?;
            Ok(dst)
        };
        let [gate, up, down] = stacks(&self.host);
        Ok(VulkanExperts {
            gate_up: VulkanGateUp::Separate([copy(gate)?, copy(up)?]),
            down: copy(down)?,
            act: self.host.act,
            skips: true,
            scales: self.host.scales.clone(),
        })
    }

    // while the layer before computes: this layer's misses admitted, then its uncached experts staged on the transfer
    // queue, submitted at once so the copies run beside the compute
    fn prefetch(&self, device: &Device) -> Result<()> {
        self.admit(&mut self.state.lock().expect("expert cache poisoned"), true)?;
        let uncached = self.uncached();
        if uncached.is_empty() {
            return Ok(());
        }
        let experts = {
            let _scope = inference_tensor::vulkan::transfer_scope(device, STAGING_STREAM_KEY);
            let experts = self.stage(device, &uncached)?;
            inference_tensor::vulkan::flush(device)?;
            experts
        };
        *self.prefetched.lock().expect("offloaded layers poisoned") =
            Some(Staged { experts, uncached });
        Ok(())
    }

    // the landed route logs stamp the experts they hit and a prompt's misses fill slots, after the device's landed
    // admissions; all of them, waited for, when the host fills slots or `exact` needs its view of the slots whole
    fn admit(&self, lru: &mut Lru, exact: bool) -> Result<()> {
        let mut missed = Vec::new();
        while let Some(routes) = lru.logs.front().and_then(|(log, _)| log.try_read()) {
            let (_, host_admits) = lru.logs.pop_front().expect("a landed log");
            lru.clock = lru.clock.wrapping_add(1);
            let clock = lru.clock;
            for expert in routes.into_iter().map(|id| id as usize) {
                match lru.cache.slot_of.get(expert).copied() {
                    Some(Some(slot)) => lru.stamps[slot] = clock,
                    Some(None) if host_admits => missed.push(expert),
                    _ => {}
                }
            }
        }
        let wait = exact || !missed.is_empty();
        while let Some(log) = lru.admissions.front() {
            let pairs = match log.try_read() {
                Some(pairs) => pairs,
                None if wait => log.read()?,
                None => break,
            };
            lru.admissions.pop_front();
            for &[slot, expert] in pairs
                .as_chunks::<2>()
                .0
                .iter()
                .take_while(|p| p[0] != SKIP_ROUTE)
            {
                let (slot, expert) = (slot as usize, expert as usize);
                if let Some(old) = lru.cache.expert_in[slot].replace(expert)
                    && lru.cache.slot_of[old] == Some(slot)
                {
                    lru.cache.slot_of[old] = None;
                }
                lru.cache.slot_of[expert] = Some(slot);
                lru.stamps[slot] = lru.clock;
                for offer in lru.offered.iter_mut().filter(|o| **o == Some(slot)) {
                    *offer = None;
                }
            }
        }
        // slots on offer to the device stay out: it may have admitted into them already
        let mut in_use = vec![false; lru.cache.expert_in.len()];
        for &slot in lru.offered.iter().flatten() {
            in_use[slot] = true;
        }
        for expert in admission_order(missed)
            .into_iter()
            .take(MAX_FILLS_PER_FORWARD)
        {
            if lru.cache.slot_of[expert].is_some() {
                continue;
            }
            let Some(slot) = lru.cache.victim(&in_use, &lru.stamps) else {
                break;
            };
            self.fill(lru, slot, expert)?;
        }
        self.offer_victims(lru)
    }

    // each victim entry the device used, once its admission landed, offered the least recently used slot again
    fn offer_victims(&self, lru: &mut Lru) -> Result<()> {
        let mut in_use = vec![false; lru.cache.expert_in.len()];
        for &slot in lru.offered.iter().flatten() {
            in_use[slot] = true;
        }
        for entry in 0..lru.offered.len() {
            if lru.offered[entry].is_some() {
                continue;
            }
            let Some(slot) = lru.cache.victim(&in_use, &lru.stamps) else {
                break;
            };
            in_use[slot] = true;
            lru.offered[entry] = Some(slot);
            write_u32(&self.victims, entry, &[expert_id(slot)])?;
        }
        Ok(())
    }

    pub(super) fn forward(&self, forward: &MoEForward, config: MoEForwardConfig) -> Result<Tensor> {
        if forward.lora.is_some() {
            inference_tensor::bail!("offloaded MoE experts do not take LoRA adapters");
        }
        if config.num_experts_per_tok != self.topk {
            inference_tensor::bail!(
                "offloaded MoE experts were built for top-{} routing",
                self.topk
            );
        }
        // a captured step admits nothing itself: its replays would copy the same experts again every step, and the host
        // would never see their routes; the pipeline admits before each replay ([`Self::before_replay`]) instead
        let device = forward.xs.device();
        let capturing = inference_tensor::vulkan::is_capturing(device);
        // what the layer before staged, which admitted this one's misses then; a decode step lets it go
        let prefetched = self
            .prefetched
            .lock()
            .expect("offloaded layers poisoned")
            .take();
        let routes = forward.shape.num_tokens * self.topk;
        if !capturing && prefetched.is_none() {
            let exact = routes >= STAGE_MIN_ROUTES;
            self.admit(
                &mut self.state.lock().expect("expert cache poisoned"),
                exact,
            )?;
        }
        let tokens = forward.shape.num_tokens;
        let ids = forward
            .topk_ids
            .to_dtype(DType::U32)?
            .flatten_all()?
            .contiguous()?;
        // a stack's route outputs, its skipped routes' rows zeros or kept from `into` (the other stack's): one buffer
        // holds every route's row before one weighted sum, so a token's sum is the same whichever stack served each
        let pass = |experts: &VulkanExperts, table: &Tensor, into: Option<&Tensor>| {
            let routed = table.index_select(&ids, 0)?.reshape((tokens, self.topk))?;
            experts.route_outputs(
                None,
                &MoEForward {
                    xs: forward.xs,
                    xs_flat: forward.xs_flat,
                    topk_weights: forward.topk_weights,
                    topk_ids: &routed,
                    original_dtype: forward.original_dtype,
                    shape: forward.shape,
                    lora: None,
                    down_rotation: forward.down_rotation,
                },
                config,
                Some(&ids),
                into,
            )
        };
        // a decode's few routes read both stacks in one pass and admit its misses; a prompt's tiles take a stack a pass
        let split = routes <= inference_tensor::vulkan::SPLIT_MAX_ROUTES;
        let ys = if split {
            let (routed, dst) = offload_route(
                &ids,
                &OffloadTables {
                    table: &self.table,
                    cache_table: &self.cache_table,
                    host_table: &self.host_table,
                    owners: &self.owners,
                    victims: &self.victims,
                    admitted: &self.admitted,
                    host_base: self.slots,
                },
            )?;
            self.cache.forward_with(
                Some((&self.host, self.slots, Some(&dst))),
                &MoEForward {
                    xs: forward.xs,
                    xs_flat: forward.xs_flat,
                    topk_weights: forward.topk_weights,
                    topk_ids: &routed.reshape((tokens, self.topk))?,
                    original_dtype: forward.original_dtype,
                    shape: forward.shape,
                    lora: None,
                    down_rotation: forward.down_rotation,
                },
                config,
                Some(&ids),
            )?
        } else if routes >= STAGE_MIN_ROUTES {
            let cached = pass(&self.cache, &self.cache_table, None)?;
            let uncached = self.uncached();
            let staged = match prefetched {
                Some(staged) if staged.uncached == uncached => Some(staged.experts),
                _ if uncached.is_empty() => None,
                _ => Some(self.stage(device, &uncached)?),
            };
            let routes = match staged {
                Some(staged) => {
                    let mut table = vec![SKIP_ROUTE; self.table.elem_count()];
                    for (i, &expert) in uncached.iter().enumerate() {
                        table[expert] = expert_id(i);
                    }
                    write_u32(&self.stage_table, 0, &table)?;
                    pass(&staged, &self.stage_table, Some(&cached))?
                }
                None => cached,
            };
            let ys = self.cache.combine(&routes, forward, config, Some(&ids))?;
            let next = self
                .next
                .lock()
                .expect("offloaded layers poisoned")
                .upgrade();
            if let Some(next) = next {
                next.prefetch(device)?;
            }
            ys
        } else {
            let cached = pass(&self.cache, &self.cache_table, None)?;
            let routes = pass(&self.host, &self.host_table, Some(&cached))?;
            self.cache.combine(&routes, forward, config, Some(&ids))?
        };
        let mut lru = self.state.lock().expect("expert cache poisoned");
        if capturing {
            if lru.captured.len() >= MAX_CAPTURED_ROUTES {
                lru.captured.pop_front();
            }
            lru.captured
                .push_back((inference_tensor::vulkan::capture_serial(), ids, split));
        } else {
            lru.push_log(HostCopy::new(&ids)?, !split);
            if split {
                lru.admissions.push_back(HostCopy::new(&self.admitted)?);
            }
        }
        Ok(ys)
    }

    /// Before a captured decode step replays: the routes landed so far admitted, their misses copied into the cache and
    /// the tables rewritten, ordered before the replay that reads them.
    pub(super) fn before_replay(&self) -> Result<()> {
        self.prefetched
            .lock()
            .expect("offloaded layers poisoned")
            .take();
        self.admit(
            &mut self.state.lock().expect("expert cache poisoned"),
            false,
        )
    }

    /// After capture `capture` replays: its routes copied to host memory, ordered before a later replay rewrites them.
    pub(super) fn after_replay(&self, capture: u64) -> Result<()> {
        let mut lru = self.state.lock().expect("expert cache poisoned");
        let Some((ids, split)) = lru
            .captured
            .iter()
            .find(|(serial, _, _)| *serial == capture)
            .map(|(_, ids, split)| (ids.clone(), *split))
        else {
            return Ok(());
        };
        lru.push_log(HostCopy::new(&ids)?, !split);
        if split {
            lru.admissions.push_back(HostCopy::new(&self.admitted)?);
        }
        Ok(())
    }
}

impl Lru {
    // a route copy waiting to land, the oldest unread dropped past MAX_PENDING_ROUTE_LOGS
    fn push_log(&mut self, log: HostCopy, host_admits: bool) {
        if self.logs.len() >= MAX_PENDING_ROUTE_LOGS {
            self.logs.pop_front();
        }
        self.logs.push_back((log, host_admits));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::Activation;
    use crate::moe::experts::forward::MoEForwardShape;
    use inference_tensor::quantized::{GgmlDType, QTensor};

    const EXPERTS: usize = 12;
    const HIDDEN: usize = 256;
    const INTERMEDIATE: usize = 64;
    const TOPK: usize = 4;
    const SLOTS: usize = 5;
    // a prompt's routes, past what the matvec takes (the tiled kernels)
    const PROMPT_TOKENS: usize = 30;
    // a prompt long enough to stage the uncached experts
    const STAGED_TOKENS: usize = STAGE_MIN_ROUTES / TOPK;

    fn stack(rows: usize, cols: usize) -> Result<Vec<u8>> {
        let w = Tensor::randn(0f32, 1., (EXPERTS, rows, cols), &Device::Cpu)?;
        Ok(QTensor::quantize(&w, GgmlDType::Q8_0)?.data()?.to_vec())
    }

    fn run(
        experts: &dyn Fn(&MoEForward, MoEForwardConfig) -> Result<Tensor>,
        xs: &Tensor,
        ids: &Tensor,
    ) -> Result<Tensor> {
        let tokens = xs.dim(0)?;
        let weights = Tensor::ones((tokens, TOPK), DType::F32, xs.device())?;
        let forward = MoEForward {
            xs,
            xs_flat: xs,
            topk_weights: &weights,
            topk_ids: ids,
            original_dtype: DType::F32,
            shape: MoEForwardShape::new(1, tokens, HIDDEN),
            lora: None,
            down_rotation: None,
        };
        let config = MoEForwardConfig {
            num_experts: EXPERTS,
            num_experts_per_tok: TOPK,
            act: Activation::Silu,
        };
        experts(&forward, config)
    }

    // bit for bit: which stack serves a route (the cache's contents, which follow when route logs land) must not
    // change any output, or greedy text drifts with timing
    fn assert_same(got: &Tensor, want: &Tensor, what: &str) -> Result<()> {
        let diff = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff == 0.0, "{what}: off by {diff}");
        Ok(())
    }

    // decode steps whose misses fill the cache between them, then a prompt: every output as resident experts give it
    // the same experts resident on the device and offloaded with SLOTS cached
    fn layers(vk: &Device, load_id: u64) -> Result<(VulkanExperts, VulkanOffloadedExperts)> {
        // a scale per expert and projection (checkpoint NVFP4's second level), unlike across both, so a route that
        // takes a slot's or a staged place's scale instead of its expert's shows
        let scale = |p: usize| -> Result<Option<Tensor>> {
            let step = |e: usize| f32::from(u8::try_from((e * 3 + p) % 11).expect("under 11"));
            let values = (0..EXPERTS).map(|e| 0.5 + 0.125 * step(e));
            Ok(Some(Tensor::from_iter(values, vk)?))
        };
        let scales = [scale(0)?, scale(1)?, scale(2)?];
        let shapes = [
            (INTERMEDIATE, HIDDEN),
            (INTERMEDIATE, HIDDEN),
            (HIDDEN, INTERMEDIATE),
        ];
        let bytes = shapes
            .iter()
            .map(|&(rows, cols)| stack(rows, cols))
            .collect::<Result<Vec<_>>>()?;
        let resident_stack = |p: usize| {
            let (rows, cols) = shapes[p];
            BlockWeight::new(vk, BlockKind::Q8_0, (EXPERTS, rows, cols), &bytes[p])
        };
        let resident = VulkanExperts {
            gate_up: VulkanGateUp::Separate([resident_stack(0)?, resident_stack(1)?]),
            down: resident_stack(2)?,
            act: GluAct::Silu,
            skips: false,
            scales: scales.clone(),
        };
        let host = |p: usize| HostStack {
            kind: BlockKind::Q8_0,
            dims: (EXPERTS, shapes[p].0, shapes[p].1),
            bytes: &bytes[p],
        };
        let offloaded = VulkanOffloadedExperts::new(
            load_id,
            [host(0), host(1), host(2)],
            SLOTS,
            TOPK,
            vk,
            GluAct::Silu,
            scales,
        )?;
        Ok((resident, offloaded))
    }

    #[test]
    fn offloaded_experts_match_resident_ones() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let (resident, offloaded) = layers(&vk, 0)?;
        let resident = |f: &MoEForward, c| resident.forward(f, c);
        let offload = |f: &MoEForward, c| offloaded.forward(f, c);

        for step in 0..8 {
            let ids: Vec<u32> = (0..TOPK)
                .map(|k| expert_id((step * 3 + k * 5) % EXPERTS))
                .collect();
            let ids = Tensor::from_vec(ids, (1, TOPK), &vk)?;
            let xs = Tensor::randn(0f32, 1., (1, HIDDEN), &vk)?;
            assert_same(
                &run(&offload, &xs, &ids)?,
                &run(&resident, &xs, &ids)?,
                "decode",
            )?;
            // the step's routes land, so the next forward admits its misses
            vk.synchronize()?;
        }
        let cached = offloaded
            .state
            .lock()
            .expect("expert cache poisoned")
            .cache
            .slot_of
            .clone();
        assert!(
            cached[SLOTS..].iter().any(Option::is_some),
            "no missed expert was admitted: {cached:?}"
        );

        let ids: Vec<u32> = (0..PROMPT_TOKENS * TOPK)
            .map(|i| expert_id((i * 7 + i / 3) % EXPERTS))
            .collect();
        let ids = Tensor::from_vec(ids, (PROMPT_TOKENS, TOPK), &vk)?;
        let xs = Tensor::randn(0f32, 1., (PROMPT_TOKENS, HIDDEN), &vk)?;
        assert_same(
            &run(&offload, &xs, &ids)?,
            &run(&resident, &xs, &ids)?,
            "prompt",
        )
    }

    // decode steps admit their misses on the device and a staged prompt follows at once, before their admissions are
    // known to have landed: the prompt's uncached set must count every one (a stale one computes an expert twice or
    // not at all)
    #[test]
    fn staged_prompt_follows_device_admissions() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let (resident, offloaded) = layers(&vk, 0)?;
        let resident = |f: &MoEForward, c| resident.forward(f, c);
        let offload = |f: &MoEForward, c| offloaded.forward(f, c);
        // every input uploaded first and nothing read back until the prompt has run: either would wait for the
        // admissions' copies too
        let inputs = (0..6)
            .map(|step| -> Result<(Tensor, Tensor)> {
                let ids: Vec<u32> = (0..TOPK)
                    .map(|k| expert_id(SLOTS + (step + k * 2) % (EXPERTS - SLOTS)))
                    .collect();
                Ok((
                    Tensor::randn(0f32, 1., (1, HIDDEN), &vk)?,
                    Tensor::from_vec(ids, (1, TOPK), &vk)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let ids: Vec<u32> = (0..STAGED_TOKENS * TOPK)
            .map(|i| expert_id((i * 7 + i / 3) % EXPERTS))
            .collect();
        let ids = Tensor::from_vec(ids, (STAGED_TOKENS, TOPK), &vk)?;
        let xs = Tensor::randn(0f32, 1., (STAGED_TOKENS, HIDDEN), &vk)?;
        vk.synchronize()?;
        let steps = inputs
            .iter()
            .map(|(xs, ids)| run(&offload, xs, ids))
            .collect::<Result<Vec<_>>>()?;
        let prompt = run(&offload, &xs, &ids)?;
        for (got, (xs, ids)) in steps.iter().zip(&inputs) {
            assert_same(got, &run(&resident, xs, ids)?, "decode")?;
        }
        assert_same(&prompt, &run(&resident, &xs, &ids)?, "staged prompt")?;
        let lru = offloaded.state.lock().expect("expert cache poisoned");
        assert!(
            lru.cache.slot_of[SLOTS..].iter().any(Option::is_some),
            "no decode miss was admitted on the device: {:?}",
            lru.cache.slot_of
        );
        Ok(())
    }

    // two models built layer by layer in turn, each reading staged prompts on a stream of its own at the same time
    #[test]
    fn models_loaded_together_stage_only_their_own_experts() -> Result<()> {
        const PROMPTS: usize = 4;
        const MODELS: [u64; 2] = [1, 2];
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let firsts = MODELS.map(|model| layers(&vk, model));
        let seconds = MODELS.map(|model| layers(&vk, model));
        let mut models = Vec::new();
        for (first, second) in firsts.into_iter().zip(seconds) {
            models.push([first?, second?]);
        }
        for [(_, first), (_, second)] in &models {
            let next = |layer: &Layer| {
                let next = layer.next.lock().expect("offloaded layers poisoned");
                next.upgrade()
            };
            assert!(next(first).is_some_and(|next| Arc::ptr_eq(&next, &second.0)));
            assert!(next(second).is_none(), "linked to the other model");
        }
        vk.synchronize()?;

        let start = std::sync::Barrier::new(models.len());
        let read = |stream: usize, model: &[(VulkanExperts, VulkanOffloadedExperts); 2]| {
            let _stream = inference_tensor::vulkan::stream_scope(&vk, stream);
            start.wait();
            for prompt in 0..PROMPTS {
                let ids: Vec<u32> = (0..STAGED_TOKENS * TOPK)
                    .map(|i| expert_id((i * 7 + i / 3 + prompt) % EXPERTS))
                    .collect();
                let ids = Tensor::from_vec(ids, (STAGED_TOKENS, TOPK), &vk)?;
                let xs = Tensor::randn(0f32, 1., (STAGED_TOKENS, HIDDEN), &vk)?;
                let run_all = |offloaded: bool| {
                    model
                        .iter()
                        .map(|(resident, offload)| match offloaded {
                            true => run(&|f: &MoEForward, c| offload.forward(f, c), &xs, &ids),
                            false => run(&|f: &MoEForward, c| resident.forward(f, c), &xs, &ids),
                        })
                        .collect::<Result<Vec<_>>>()
                };
                for (got, want) in run_all(true)?.iter().zip(&run_all(false)?) {
                    assert_same(got, want, "a prompt beside the other model's")?;
                }
            }
            Ok(())
        };
        std::thread::scope(|scope| {
            let readers = models
                .iter()
                .enumerate()
                .map(|(stream, model)| scope.spawn(move || read(stream, model)))
                .collect::<Vec<_>>();
            readers
                .into_iter()
                .try_for_each(|reader| reader.join().expect("a prompt panicked"))
        })
    }

    // a captured decode step replayed with new routes: each replay matches the resident experts, and an expert every
    // replay routes to, uncached at first, is admitted by the hooks around the replays
    #[cfg(feature = "vulkan")]
    #[test]
    fn replayed_steps_admit_their_routes() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        const HOT: usize = EXPERTS - 1;
        let (resident, offloaded) = layers(&vk, 0)?;
        let resident = |f: &MoEForward, c| resident.forward(f, c);
        let offload = |f: &MoEForward, c| offloaded.forward(f, c);
        let ids_at = |step: usize| -> Vec<u32> {
            (0..TOPK)
                .map(|k| {
                    expert_id(if k == 0 {
                        HOT
                    } else {
                        (step * 3 + k * 5) % HOT
                    })
                })
                .collect()
        };
        let ids = Tensor::from_vec(ids_at(0), (1, TOPK), &vk)?;
        let xs = Tensor::randn(0f32, 1., (1, HIDDEN), &vk)?;
        let capturing = inference_tensor::vulkan::begin_capture(&vk)?;
        let out = run(&offload, &xs, &ids);
        let capture = capturing.finish()?;
        let out = out?;
        let serial = inference_tensor::vulkan::capture_serial();
        for step in 1..8 {
            let step_ids = Tensor::from_vec(ids_at(step), (1, TOPK), &Device::Cpu)?;
            let step_xs = Tensor::randn(0f32, 1., (1, HIDDEN), &Device::Cpu)?;
            inference_tensor::vulkan::write_from_host(&[(&ids, &step_ids), (&xs, &step_xs)])?;
            offloaded.before_replay()?;
            inference_tensor::vulkan::replay(&capture)?;
            offloaded.after_replay(serial)?;
            let want = run(
                &resident,
                &step_xs.to_device(&vk)?,
                &step_ids.to_device(&vk)?,
            )?;
            assert_same(&out, &want, "replayed decode")?;
        }
        let cached = offloaded
            .state
            .lock()
            .expect("expert cache poisoned")
            .cache
            .slot_of[HOT];
        assert!(
            cached.is_some(),
            "the expert every replay routed to was never admitted"
        );
        Ok(())
    }

    // two layers built in turn: a long prompt through the first stages its uncached experts and prefetches the
    // second's, which the second's prompt reads; a decode step after lets the prefetch go
    #[test]
    fn staged_prompts_match_resident_experts() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let (resident_a, offloaded_a) = layers(&vk, 0)?;
        let (resident_b, offloaded_b) = layers(&vk, 0)?;
        let ids: Vec<u32> = (0..STAGED_TOKENS * TOPK)
            .map(|i| expert_id((i * 7 + i / 3) % EXPERTS))
            .collect();
        let ids = Tensor::from_vec(ids, (STAGED_TOKENS, TOPK), &vk)?;
        let xs = Tensor::randn(0f32, 1., (STAGED_TOKENS, HIDDEN), &vk)?;
        for (resident, offloaded, what) in [
            (&resident_a, &offloaded_a, "staged prompt"),
            (&resident_b, &offloaded_b, "prefetched prompt"),
        ] {
            if what == "prefetched prompt" {
                let prefetched = offloaded
                    .prefetched
                    .lock()
                    .expect("offloaded layers poisoned");
                assert!(
                    prefetched.is_some(),
                    "the first layer's prompt prefetched nothing"
                );
            }
            assert_same(
                &run(&|f, c| offloaded.forward(f, c), &xs, &ids)?,
                &run(&|f, c| resident.forward(f, c), &xs, &ids)?,
                what,
            )?;
        }
        assert!(
            offloaded_b
                .prefetched
                .lock()
                .expect("offloaded layers poisoned")
                .is_none(),
            "the last layer prefetched its own experts"
        );
        // the first layer's prompt prefetched the second's again; a decode step there drops it
        let step = Tensor::from_vec(vec![0u32, 3, 6, 9], (1, TOPK), &vk)?;
        let x = Tensor::randn(0f32, 1., (1, HIDDEN), &vk)?;
        run(&|f, c| offloaded_a.forward(f, c), &xs, &ids)?;
        assert_same(
            &run(&|f, c| offloaded_b.forward(f, c), &x, &step)?,
            &run(&|f, c| resident_b.forward(f, c), &x, &step)?,
            "decode after a prefetch",
        )?;
        assert!(
            offloaded_b
                .prefetched
                .lock()
                .expect("offloaded layers poisoned")
                .is_none(),
            "a decode step kept the prefetch"
        );
        Ok(())
    }
}
