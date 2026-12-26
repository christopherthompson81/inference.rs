//! MoE experts kept in host memory: a per-layer VRAM cache of recently routed experts serves decode while the CPU
//! runs the misses, and prefill stages the experts each batch routes to on the GPU.
//!
//! A decode step never waits on the host, so it can be captured in a CUDA graph: the GPU looks each pick's slot up in a
//! table in mapped host memory (0, the zeroed slot, for a miss), writes the picks to mapped buffers and rings the
//! layer's doorbell, runs the cached experts, and spins until a host thread polling the doorbells has run the misses on
//! the CPU; the two outputs are added. A host function in their place costs a step ~2.5% on Qwen3.8-Flash-Next: its
//! dispatch waits behind the fills' landing callbacks on the driver's one callback thread (qwen4exp investigation Run
//! 55). Cache fills run on a worker thread and a copy stream, and the table opens a slot once its copy has landed.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use inference_quant::cpu_experts::{CpuExpertProjection, CpuExpertRoute, CpuExperts};
use inference_quant::{
    BounceRing, DeviceExpertStack, HadamardRotation, HostExpertStack, KernelWeight, MoeGlu,
};
use inference_tensor::cuda::cudarc::driver::{CudaEvent, CudaSlice, CudaStream, DevicePtr, result};

use crate::cuda::mapped::{mapped_buffer, mapped_host, tensor_ptr};
use inference_tensor::{CudaDevice, DType, Device, Result, Tensor};

use super::OFFLOAD_STAGING_EXPERTS;
use super::backends::{grouped_routes_with, indexed_mmvq_scaled};
use super::expert_cache::{CacheState, MISS_SLOT, admission_order};
use super::forward::{MoEForward, MoEForwardConfig, MoEForwardShape};
use super::ungated::{grouped_ungated_with, indexed_mmvq_ungated_with};

// Largest batch the cache and CPU split serves (the indexed matvec's limit); a larger one stages the experts it routes
// to on the GPU, since copying an expert costs about what the CPU takes for one token through it, reading its routes
// on the host, which no CUDA graph can capture
pub const SPLIT_MAX_TOKENS: usize = 8;
// Copies a layer has in flight before its misses stop being admitted: a speculative verify misses far more experts than
// the copy stream lands before they are evicted again, so a deeper queue only delays every fill
const MAX_PENDING_FILLS: usize = 4;
// The doorbell thread spins this long after the last ring or step start, then parks, polling this often while parked
const DOORBELL_IDLE: Duration = Duration::from_millis(50);
const DOORBELL_PARKED_POLL: Duration = Duration::from_millis(1);

/// Which projection of a layer, in `[gate, up, down]` order; an ungated layer has the last two.
const PROJECTIONS: usize = 3;

type Layout = (inference_quant::GgufType, usize, usize);

/// How a layer's experts activate: a gate projection under a GLU, or none (`down(relu(up(x))^2)`, Nemotron-H's, `up`
/// softly capped first where there is a cap).
#[derive(Clone, Copy)]
pub(super) enum OffloadGate {
    Glu(MoeGlu),
    SquaredRelu { cap: Option<f32> },
}

impl OffloadGate {
    fn projections(self) -> usize {
        match self {
            Self::Glu(_) => PROJECTIONS,
            Self::SquaredRelu { .. } => PROJECTIONS - 1,
        }
    }
}

/// Prefill staging every offloaded layer shares on a device: two buffers, each room for a group of the largest layer's
/// experts, and the pinned chunks uploads from pageable experts go through. Layer `id` stages into buffer `id % 2`,
/// while a copy stream fills the other with the next layer's host experts.
struct Staging {
    // per buffer; a projection no offloaded layer has (the gate, when all are ungated) gets none
    stacks: [[Option<DeviceExpertStack>; PROJECTIONS]; 2],
    ring: Mutex<BounceRing>,
    copy_stream: Arc<CudaStream>,
    buffers: Mutex<[StagingBuffer; 2]>,
    // held while a layer queues its fills and passes: the engines of a process share the buffers
    passes: Mutex<()>,
    // how many of `LAYOUTS` and how many experts the stacks have room for
    layouts: usize,
    experts: usize,
}

impl Drop for Staging {
    // another engine's stream may still read the stacks, and a prefetch copy into them
    fn drop(&mut self) {
        let _ = self.copy_stream.synchronize();
        if let Ok(buffers) = self.buffers.get_mut() {
            for released in buffers.iter().filter_map(|b| b.released.as_ref()) {
                let _ = released.synchronize();
            }
        }
    }
}

#[derive(Default)]
struct StagingBuffer {
    // the layer and the experts (ascending, from slot 0) a prefetch copied in, and when the copy lands
    prefetched: Option<(u64, Vec<usize>, CudaEvent)>,
    // when the last pass reading the buffer is done, which a prefetch into it waits for
    released: Option<CudaEvent>,
}

static STAGING: Mutex<Vec<(usize, Arc<Staging>)>> = Mutex::new(Vec::new());

fn staging(
    device: &CudaDevice,
    layouts: &[[Option<Layout>; PROJECTIONS]],
    experts: usize,
) -> Result<Arc<Staging>> {
    let mut all = STAGING.lock().expect("expert staging poisoned");
    let ordinal = device.cuda_stream().context().ordinal();
    let mut experts = experts;
    if let Some(at) = all.iter().position(|(o, _)| *o == ordinal) {
        let held = &all[at].1;
        if held.layouts >= layouts.len() && held.experts >= experts {
            return Ok(held.clone());
        }
        // a model loaded since may have larger experts
        experts = experts.max(held.experts);
        all.swap_remove(at);
    }
    let stack = |p: usize| {
        let layouts = layouts.iter().filter_map(|l| l[p]).collect::<Vec<_>>();
        (!layouts.is_empty())
            .then(|| DeviceExpertStack::zeros(&layouts, experts, device))
            .transpose()
    };
    let staging = Arc::new(Staging {
        stacks: [
            [stack(0)?, stack(1)?, stack(2)?],
            [stack(0)?, stack(1)?, stack(2)?],
        ],
        ring: Mutex::new(BounceRing::new(&device.cuda_stream())?),
        copy_stream: device
            .cuda_stream()
            .context()
            .new_stream()
            .map_err(inference_tensor::Error::wrap)?,
        buffers: Mutex::new(Default::default()),
        passes: Mutex::new(()),
        layouts: layouts.len(),
        experts,
    });
    // the stacks are allocated and zeroed on this engine's stream, which another's does not wait for
    device
        .cuda_stream()
        .synchronize()
        .map_err(inference_tensor::Error::wrap)?;
    all.push((ordinal, staging.clone()));
    Ok(staging)
}

// Every offloaded layer's projection layouts, so the shared staging fits the largest
static LAYOUTS: Mutex<Vec<[Option<Layout>; PROJECTIONS]>> = Mutex::new(Vec::new());

/// Pinned buffers a decode step's routes and results pass through, sized for the largest split batch.
struct Exchange {
    ids: CudaSlice<u32>,
    weights: CudaSlice<f32>,
    slots: CudaSlice<u32>,
    xs: CudaSlice<f32>,
    ys: CudaSlice<f32>,
}

/// The second-level scales of `[gate, up, down]`'s stacks (NVFP4's), one an expert or one an output row of each expert.
pub(super) type ExpertScaleSet = [Option<Vec<f32>>; PROJECTIONS];

/// One projection's scales where the kernels read them.
struct ProjectionScales {
    host: Vec<f32>,
    // scales an expert: 1, or its rows
    each: usize,
    // mapped: each cache slot's scales (0 while empty), which the decode hit kernels read by slot
    slots: Tensor,
}

impl ProjectionScales {
    fn of(&self, expert: usize) -> &[f32] {
        &self.host[expert * self.each..][..self.each]
    }

    // the shape the kernels tell the two forms by
    fn shape(&self, positions: usize) -> Vec<usize> {
        match self.each {
            1 => vec![positions],
            rows => vec![positions, rows],
        }
    }
}

fn expert_scales<T: std::borrow::Borrow<Tensor>>(
    scales: &Option<[T; PROJECTIONS]>,
) -> inference_quant::ExpertScales<'_> {
    let [gate, up, down] = match scales {
        Some(scales) => scales.each_ref().map(|t| Some(t.borrow())),
        None => [None; PROJECTIONS],
    };
    inference_quant::ExpertScales {
        gate,
        up,
        down,
        down_rotation: None,
    }
}

/// What a layer's host functions and fill worker share.
struct Shared {
    // the layer's projections, `[gate, up, down]` or `[up, down]`
    host: Vec<HostExpertStack>,
    cache: Vec<DeviceExpertStack>,
    state: Mutex<CacheState>,
    exchange: Exchange,
    // expert -> slot in mapped host memory, which the GPU reads and only `state`'s holder writes
    table: Tensor,
    copy_stream: Arc<CudaStream>,
    // mapped: the sequence the GPU last rang and that ring's token count; the sequence the host thread last answered;
    // set when the GPU gave up waiting for an answer
    bell: CudaSlice<u32>,
    done: CudaSlice<u32>,
    timed_out: CudaSlice<u32>,
    // on the device: the sequence the next ring takes, which the wait compares the answer with
    counter: CudaSlice<u32>,
    // on the device: whether this step's picks missed (only then does it ring), and the layer's step count
    missed: CudaSlice<u32>,
    step: CudaSlice<u32>,
    // mapped: the step each slot was last read in, stamped by the GPU since a step without misses never rings
    stamps: CudaSlice<u32>,
    scales: Option<[ProjectionScales; PROJECTIONS]>,
    // what a folded down's hidden rows take on the host; a forward carries the device's
    down_rotation: Option<Arc<HadamardRotation>>,
    gate: OffloadGate,
    topk: usize,
    // creation order on the device: the layer after it is the next id there
    id: u64,
    ordinal: usize,
}

// Every offloaded layer in creation order, which is the model's layer order
static LAYERS: Mutex<Vec<(u64, usize, std::sync::Weak<Shared>)>> = Mutex::new(Vec::new());
static NEXT_LAYER_ID: AtomicU64 = AtomicU64::new(0);

// The offloaded layer after `layer` on its device, while it lives
fn next_layer(layer: &Shared) -> Option<Arc<Shared>> {
    let mut layers = LAYERS.lock().expect("offloaded layers poisoned");
    layers.retain(|(_, _, weak)| weak.strong_count() > 0);
    layers
        .iter()
        .filter(|(id, ordinal, _)| *ordinal == layer.ordinal && *id > layer.id)
        .min_by_key(|(id, ..)| *id)
        .and_then(|(_, _, weak)| weak.upgrade())
}

impl Shared {
    fn cpu_experts(&self) -> CpuExperts<'_> {
        fn projection<'a>(
            h: &'a HostExpertStack,
            scales: Option<&'a [f32]>,
        ) -> CpuExpertProjection<'a> {
            let [_, rows, cols] = h.dims();
            CpuExpertProjection {
                ty: h.ty(),
                bytes: h.bytes(),
                rows,
                cols,
                scales,
            }
        }
        let [gate_scales, up_scales, down_scales] = match &self.scales {
            Some(scales) => scales.each_ref().map(|s| Some(&s.host[..])),
            None => [None; PROJECTIONS],
        };
        let [.., up, down] = &self.host[..] else {
            unreachable!("a layer has up and down projections")
        };
        CpuExperts {
            gate: match self.gate {
                OffloadGate::Glu(act) => inference_quant::cpu_experts::CpuExpertGate::Glu {
                    gate: projection(&self.host[0], gate_scales),
                    act,
                },
                OffloadGate::SquaredRelu { cap } => {
                    inference_quant::cpu_experts::CpuExpertGate::SquaredRelu { cap }
                }
            },
            up: projection(up, up_scales),
            down: projection(down, down_scales),
            down_rotation: self.down_rotation.as_deref(),
        }
    }

    fn hidden(&self) -> usize {
        self.host[0].dims()[2]
    }

    fn weights<'a, W: KernelWeight>(&self, stacks: &'a [W]) -> Vec<&'a dyn KernelWeight> {
        stacks.iter().map(|w| w as &dyn KernelWeight).collect()
    }

    #[allow(clippy::mut_from_ref)]
    fn table(&self) -> &mut [u32] {
        mapped_slots::<u32>(&self.table)
    }

    // A slot's scales for `expert`, written before the table opens the slot to it (`state`'s holder only)
    fn set_slot_scales(&self, slot: usize, expert: usize) {
        if let Some(scales) = &self.scales {
            for s in scales {
                mapped_slots::<f32>(&s.slots)[slot * s.each..][..s.each]
                    .copy_from_slice(s.of(expert));
            }
            std::sync::atomic::fence(Ordering::Release);
        }
    }

    // On the side stream's host thread: the picks the GPU found no slot for run on the CPU, and their experts are queued
    // for the slots least recently used
    fn split(self: &Arc<Self>, tokens: usize) -> Result<()> {
        let (picks, hidden) = (tokens * self.topk, self.hidden());
        let ex = &self.exchange;
        let (ids, weights, slots) = (
            mapped_host(&ex.ids, picks),
            mapped_host(&ex.weights, picks),
            mapped_host(&ex.slots, picks),
        );
        let ys = mapped_host(&ex.ys, tokens * hidden);
        let mut state = self.state.lock().expect("expert cache poisoned");
        let slots_len = state.expert_in.len();
        let stamps = mapped_host(&self.stamps, slots_len);
        // a filled slot counts as read now, the latest step any slot was stamped with
        let clock = stamps.iter().copied().max().unwrap_or(0);
        let mut in_use = vec![false; slots_len];
        let mut misses = Vec::new();
        for i in 0..picks {
            if slots[i] == MISS_SLOT {
                misses.push(CpuExpertRoute {
                    token: i / self.topk,
                    expert: ids[i] as usize,
                    weight: weights[i],
                });
            } else {
                in_use[slots[i] as usize] = true;
            }
        }
        ys.fill(0.0);
        if !misses.is_empty() {
            let xs = mapped_host(&ex.xs, tokens * hidden);
            self.cpu_experts().forward(xs, &misses, ys)?;
        }

        let mut pending = state.pending.iter().filter(|&&p| p).count();
        for expert in admission_order(misses.iter().map(|m| m.expert).collect()) {
            if pending >= MAX_PENDING_FILLS {
                break;
            }
            if state.expert_in.contains(&Some(expert)) {
                continue;
            }
            let Some(slot) = state.victim(&in_use, stamps) else {
                break;
            };
            pending += 1;
            if let Some(old) = state.expert_in[slot].take() {
                state.slot_of[old] = None;
                self.table()[old] = MISS_SLOT;
            }
            state.expert_in[slot] = Some(expert);
            stamps[slot] = clock;
            state.pending[slot] = true;
            in_use[slot] = true;
            fills()
                .send(FillJob::Fill(Fill {
                    shared: self.clone(),
                    slot,
                    expert,
                }))
                .ok();
        }
        Ok(())
    }

    // On the fill worker: the copy, then a host function that opens the slot once the copy has landed
    fn fill(self: Arc<Self>, slot: usize, expert: usize) -> Result<()> {
        self.copy_stream
            .context()
            .bind_to_thread()
            .map_err(inference_tensor::Error::wrap)?;
        for (host, cache) in self.host.iter().zip(&self.cache) {
            let size = host.expert_bytes();
            let src = &host.bytes()[expert * size..][..size];
            // SAFETY: host experts live as long as the layer, and the slot is unread until the copy has landed
            unsafe { cache.fill_async(slot, src, &self.copy_stream) }
                .map_err(|err| err.context("expert cache copy"))?;
        }
        let stream = self.copy_stream.cu_stream();
        let landed = Box::into_raw(Box::new(Fill {
            shared: self,
            slot,
            expert,
        }));
        // SAFETY: `landed` is reclaimed once by `fill_landed`
        unsafe { result::stream::launch_host_function(stream, fill_landed, landed.cast()) }.map_err(
            |err| inference_tensor::Error::wrap(err).context("expert cache landing callback"),
        )
    }
}

struct Fill {
    shared: Arc<Shared>,
    slot: usize,
    expert: usize,
}

enum FillJob {
    Fill(Fill),
    // a landed fill's layer, dropped on the fill thread: the last reference frees the layer's stream, a CUDA call a
    // host function may not make (the driver deadlocks), and a fill can land after its engine is gone
    Release(Arc<Shared>),
}

unsafe extern "C" fn fill_landed(data: *mut std::ffi::c_void) {
    // SAFETY: `data` is the box `Shared::fill` leaked for this call
    let Fill {
        shared,
        slot,
        expert,
    } = *unsafe { Box::from_raw(data.cast::<Fill>()) };
    {
        let mut state = shared.state.lock().expect("expert cache poisoned");
        state.pending[slot] = false;
        if state.expert_in[slot] == Some(expert) {
            state.slot_of[expert] = Some(slot);
            shared.set_slot_scales(slot, expert);
            shared.table()[expert] = u32::try_from(slot).expect("slot ids fit u32");
        }
    }
    if let Err(std::sync::mpsc::SendError(FillJob::Release(shared))) =
        fills().send(FillJob::Release(shared))
    {
        // the fill thread is gone, so the process is exiting: leak the layer rather than free it here
        std::mem::forget(shared);
    }
}

impl Shared {
    // At load, the cache's slots take the layer's first experts: an empty cache would make the first prompt stage
    // nearly every expert over the bus, and decode's LRU soon trades the cold ones for the hot
    fn fill_every_slot(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let slots = self.cache[0].kernel_shape().dims()[0];
        let experts = self.host[0].dims()[0];
        let filled = (MISS_SLOT as usize + 1..slots)
            .zip(0..experts)
            .collect::<Vec<_>>();
        for &(slot, expert) in &filled {
            for (host, cache) in self.host.iter().zip(&self.cache) {
                let size = host.expert_bytes();
                // SAFETY: host experts live as long as the layer, and no step reads the cache before the sync below
                unsafe { cache.fill_async(slot, &host.bytes()[expert * size..][..size], stream) }
                    .map_err(|err| err.context("expert cache initial fill"))?;
            }
        }
        stream
            .synchronize()
            .map_err(inference_tensor::Error::wrap)?;
        let mut state = self.state.lock().expect("expert cache poisoned");
        let table = self.table();
        for (slot, expert) in filled {
            state.expert_in[slot] = Some(expert);
            state.slot_of[expert] = Some(slot);
            self.set_slot_scales(slot, expert);
            table[expert] = u32::try_from(slot).expect("slot ids fit u32");
        }
        Ok(())
    }

    // a fill that never queued: its slot goes back to the free pool instead of staying pending
    fn release(&self, slot: usize, expert: usize) {
        let mut state = self.state.lock().expect("expert cache poisoned");
        state.pending[slot] = false;
        if state.expert_in[slot] == Some(expert) {
            state.expert_in[slot] = None;
        }
    }
}

// One thread issues every layer's cache fills: host functions may not call CUDA themselves
fn fills() -> &'static Sender<FillJob> {
    static FILLS: OnceLock<Sender<FillJob>> = OnceLock::new();
    FILLS.get_or_init(|| {
        let (send, receive): (Sender<FillJob>, Receiver<FillJob>) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("moe-expert-fills".into())
            .spawn(move || {
                for job in receive {
                    let FillJob::Fill(Fill {
                        shared,
                        slot,
                        expert,
                    }) = job
                    else {
                        continue;
                    };
                    if let Err(err) = shared.clone().fill(slot, expert) {
                        tracing::error!("MoE expert cache fill failed: {err}");
                        shared.release(slot, expert);
                    }
                }
            })
            .expect("spawn the MoE expert fill thread");
        send
    })
}

impl Shared {
    fn word(buffer: &CudaSlice<u32>, index: usize) -> &AtomicU32 {
        let word = &mut mapped_host(buffer, index + 1)[index];
        // SAFETY: an aligned u32 of mapped memory the layer owns; the GPU and the host thread only touch it atomically
        unsafe { AtomicU32::from_ptr(word) }
    }

    // On the doorbell thread: the ring's misses on the CPU, then the answer the GPU waits for
    fn answer(self: &Arc<Self>, seq: u32) {
        let tokens = Self::word(&self.bell, 1).load(Ordering::Acquire) as usize;
        if let Err(err) = self.split(tokens) {
            // the misses then add nothing rather than stale values
            tracing::error!("offloaded MoE experts failed on the host: {err}");
            mapped_host(&self.exchange.ys, tokens * self.hidden()).fill(0.0);
        }
        Self::word(&self.done, 0).store(seq, Ordering::Release);
    }
}

/// The host thread every offloaded layer's decode rings, and the layers it polls.
struct Doorbell {
    layers: Mutex<Vec<Arc<Shared>>>,
    generation: AtomicUsize,
    // the generation whose layers the thread holds: it has let go of every layer unregistered before it
    held: AtomicUsize,
    // nanoseconds past `epoch` of the latest step start
    activity: AtomicU64,
    epoch: Instant,
    thread: OnceLock<std::thread::Thread>,
}

fn doorbell() -> &'static Doorbell {
    static DOORBELL: OnceLock<Doorbell> = OnceLock::new();
    DOORBELL.get_or_init(|| Doorbell {
        layers: Mutex::new(Vec::new()),
        generation: AtomicUsize::new(0),
        held: AtomicUsize::new(0),
        activity: AtomicU64::new(0),
        epoch: Instant::now(),
        thread: OnceLock::new(),
    })
}

impl Doorbell {
    fn now(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    fn register(&'static self, layer: Arc<Shared>) {
        self.layers
            .lock()
            .expect("doorbell layers poisoned")
            .push(layer);
        self.generation.fetch_add(1, Ordering::Release);
        self.thread.get_or_init(|| {
            std::thread::Builder::new()
                .name("moe-doorbell".into())
                .spawn(move || self.run())
                .expect("spawn the MoE doorbell thread")
                .thread()
                .clone()
        });
        offload_activity();
    }

    // Returns once the thread holds the layer no more, so its last reference drops with the caller's, while CUDA is
    // up: dropped on the thread instead, it can outlive a failed load's exit and free (or read) after the driver is gone
    fn unregister(&self, layer: &Arc<Shared>) {
        self.layers
            .lock()
            .expect("doorbell layers poisoned")
            .retain(|l| !Arc::ptr_eq(l, layer));
        let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        let Some(thread) = self.thread.get() else {
            return;
        };
        while self.held.load(Ordering::Acquire) < generation {
            thread.unpark();
            std::thread::yield_now();
        }
    }

    fn run(&self) {
        let (mut layers, mut answered, mut seen) = (Vec::new(), Vec::new(), usize::MAX);
        let mut last_ring = self.now();
        loop {
            let generation = self.generation.load(Ordering::Acquire);
            if generation != seen {
                layers = self
                    .layers
                    .lock()
                    .expect("doorbell layers poisoned")
                    .clone();
                answered = layers
                    .iter()
                    .map(|l: &Arc<Shared>| Shared::word(&l.done, 0).load(Ordering::Acquire))
                    .collect();
                seen = generation;
                self.held.store(generation, Ordering::Release);
            }
            let mut rang = false;
            for (layer, answered) in layers.iter().zip(answered.iter_mut()) {
                let seq = Shared::word(&layer.bell, 0).load(Ordering::Acquire);
                if seq != *answered {
                    layer.answer(seq);
                    *answered = seq;
                    rang = true;
                }
            }
            let now = self.now();
            if rang {
                last_ring = now;
                continue;
            }
            let idle = now.saturating_sub(last_ring.max(self.activity.load(Ordering::Acquire)));
            if idle > u64::try_from(DOORBELL_IDLE.as_nanos()).unwrap_or(u64::MAX) {
                for layer in &layers {
                    if Shared::word(&layer.timed_out, 0).swap(0, Ordering::AcqRel) != 0 {
                        tracing::error!(
                            "an offloaded MoE layer's decode gave up waiting for the CPU's experts"
                        );
                    }
                }
                std::thread::park_timeout(DOORBELL_PARKED_POLL);
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

/// Keeps the doorbell thread spinning: called as a step starts, so its first ring is answered at once.
pub fn offload_activity() {
    // EXL3 experts in host memory open and start their device cache's copies between steps
    if let Err(e) = inference_quant::exl3::cache_step() {
        tracing::warn!("EXL3 expert cache: {e}");
    }
    let bell = doorbell();
    bell.activity.store(bell.now(), Ordering::Release);
    if let Some(thread) = bell.thread.get() {
        thread.unpark();
    }
}

pub(super) struct OffloadedExperts {
    shared: Arc<Shared>,
    device: CudaDevice,
    // experts a prompt pass stages at once
    staging_experts: usize,
}

impl OffloadedExperts {
    /// `host` holds `[gate, up, down]`, or `[up, down]` for an ungated `gate`; `slots` experts of each stay cached on
    /// `device`, `topk` routed per token.
    pub(super) fn new(
        host: Vec<HostExpertStack>,
        slots: usize,
        topk: usize,
        device: &CudaDevice,
        gate: OffloadGate,
    ) -> Result<Self> {
        Self::new_scaled(host, slots, topk, device, gate, [None, None, None], None)
    }

    /// [`Self::new`] for gated experts, scaled in the projections that have `scales`; a down stored folded has its
    /// `down_rotation`.
    pub(super) fn new_scaled(
        host: Vec<HostExpertStack>,
        slots: usize,
        topk: usize,
        device: &CudaDevice,
        gate: OffloadGate,
        scales: ExpertScaleSet,
        down_rotation: Option<Arc<HadamardRotation>>,
    ) -> Result<Self> {
        if host.len() != gate.projections() {
            inference_tensor::bail!(
                "an offloaded layer takes {} projections",
                gate.projections()
            );
        }
        let experts = host[0].dims()[0];
        let hidden = host[0].dims()[2];
        let layout = |h: &HostExpertStack| {
            let [_, rows, cols] = h.dims();
            (h.ty(), rows, cols)
        };
        // an ungated layer's up and down take the gated layers' up and down staging
        let mut layouts = [None; PROJECTIONS];
        for (p, h) in host.iter().enumerate() {
            layouts[PROJECTIONS - host.len() + p] = Some(layout(h));
        }
        LAYOUTS
            .lock()
            .expect("expert layouts poisoned")
            .push(layouts);
        let slots = slots.min(experts) + 1;
        let cache = host
            .iter()
            .map(|h| DeviceExpertStack::zeros(&[layout(h)], slots, device))
            .collect::<Result<Vec<_>>>()?;
        let stream = device.cuda_stream();
        let picks = SPLIT_MAX_TOKENS * topk;
        let exchange = Exchange {
            ids: mapped_buffer(&stream, picks)?,
            weights: mapped_buffer(&stream, picks)?,
            slots: mapped_buffer(&stream, picks)?,
            xs: mapped_buffer(&stream, SPLIT_MAX_TOKENS * hidden)?,
            ys: mapped_buffer(&stream, SPLIT_MAX_TOKENS * hidden)?,
        };
        let table = Tensor::zeros(experts, DType::U32, &Device::Cuda(device.clone()))?
            .to_mapped_host()?
            .ok_or_else(|| inference_tensor::Error::msg("the slot table needs a CUDA device"))?;
        let scales = if scales.iter().all(Option::is_none) {
            None
        } else if matches!(gate, OffloadGate::Glu(_)) {
            Some(Self::projection_scales(&host, scales, slots, device)?)
        } else {
            inference_tensor::bail!("expert scales take gated experts")
        };
        let shared = Arc::new(Shared {
            cache,
            host,
            state: Mutex::new(CacheState::with_miss_slot(experts, slots)),
            exchange,
            table,
            copy_stream: stream
                .context()
                .new_stream()
                .map_err(inference_tensor::Error::wrap)?,
            bell: zeroed_mapped(&stream, 2)?,
            done: zeroed_mapped(&stream, 1)?,
            timed_out: zeroed_mapped(&stream, 1)?,
            counter: stream
                .alloc_zeros(1)
                .map_err(inference_tensor::Error::wrap)?,
            missed: stream
                .alloc_zeros(1)
                .map_err(inference_tensor::Error::wrap)?,
            step: stream
                .alloc_zeros(1)
                .map_err(inference_tensor::Error::wrap)?,
            stamps: zeroed_mapped(&stream, slots)?,
            scales,
            down_rotation,
            gate,
            topk,
            id: NEXT_LAYER_ID.fetch_add(1, Ordering::Relaxed),
            ordinal: stream.context().ordinal(),
        });
        shared.fill_every_slot(&stream)?;
        LAYERS.lock().expect("offloaded layers poisoned").push((
            shared.id,
            shared.ordinal,
            Arc::downgrade(&shared),
        ));
        doorbell().register(shared.clone());
        Ok(Self {
            shared,
            device: device.clone(),
            staging_experts: OFFLOAD_STAGING_EXPERTS,
        })
    }

    // a projection without scales beside ones with them gets 1s, and gate and up take one form, as the kernels read them
    fn projection_scales(
        host: &[HostExpertStack],
        scales: ExpertScaleSet,
        slots: usize,
        device: &CudaDevice,
    ) -> Result<[ProjectionScales; PROJECTIONS]> {
        let experts = host[0].dims()[0];
        let mut sets = scales.map(|s| s.unwrap_or_else(|| vec![1.0; experts]));
        for (set, h) in sets.iter().zip(host) {
            if set.len() != experts && set.len() != experts * h.dims()[1] {
                inference_tensor::bail!("{} expert scales for {experts} experts", set.len());
            }
        }
        let [gate, up, _] = &mut sets;
        let longest = gate.len().max(up.len());
        for set in [gate, up].into_iter().filter(|s| s.len() < longest) {
            *set = set
                .iter()
                .flat_map(|&s| std::iter::repeat_n(s, longest / experts))
                .collect();
        }
        let cuda = Device::Cuda(device.clone());
        let [gate, up, down] = sets.map(|host| -> Result<ProjectionScales> {
            let each = host.len() / experts;
            let slots = Tensor::zeros(slots * each, DType::F32, &cuda)?
                .to_mapped_host()?
                .ok_or_else(|| inference_tensor::Error::msg("slot scales need a CUDA device"))?;
            let mut scales = ProjectionScales { host, each, slots };
            scales.slots = scales
                .slots
                .reshape(scales.shape(scales.slots.elem_count() / each))?;
            Ok(scales)
        });
        Ok([gate?, up?, down?])
    }

    fn experts(&self) -> usize {
        self.shared.host[0].dims()[0]
    }

    /// The layer's output, and `overlap`'s: on a decode step it runs on the stream while the CPU computes the misses.
    pub(super) fn forward(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
        overlap: Option<&mut dyn FnMut() -> Result<Tensor>>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        if forward.lora.is_some() {
            inference_tensor::bail!("offloaded MoE experts do not take LoRA adapters");
        }
        if config.num_experts_per_tok != self.shared.topk {
            inference_tensor::bail!(
                "offloaded MoE experts were built for top-{} routing",
                self.shared.topk
            );
        }
        if forward.shape.num_tokens <= SPLIT_MAX_TOKENS {
            return self.forward_split(forward, config, overlap);
        }
        // a type the grouped kernels lack (IQ1_M) has the CPU take a prompt's misses, a split batch at a time
        let staged = self
            .shared
            .host
            .iter()
            .all(|h| inference_quant::supports_mmq(h.ty()));
        let ys = if staged {
            self.forward_staged(forward, config)?
        } else {
            self.forward_in_splits(forward, config)?
        };
        Ok((ys, overlap.map(|f| f()).transpose()?))
    }

    fn forward_in_splits(&self, forward: &MoEForward, config: MoEForwardConfig) -> Result<Tensor> {
        let (tokens, hidden) = forward.shape.flat();
        let mut outs = Vec::with_capacity(tokens.div_ceil(SPLIT_MAX_TOKENS));
        for start in (0..tokens).step_by(SPLIT_MAX_TOKENS) {
            let len = SPLIT_MAX_TOKENS.min(tokens - start);
            let xs = forward.xs_flat.narrow(0, start, len)?;
            let topk_weights = forward.topk_weights.narrow(0, start, len)?;
            let topk_ids = forward.topk_ids.narrow(0, start, len)?;
            let split = MoEForward {
                xs: &xs,
                xs_flat: &xs,
                topk_weights: &topk_weights,
                topk_ids: &topk_ids,
                original_dtype: forward.original_dtype,
                shape: MoEForwardShape::new(1, len, hidden),
                lora: None,
                down_rotation: forward.down_rotation,
            };
            outs.push(self.forward_split(&split, config, None)?.0);
        }
        Tensor::cat(&outs, 0)
    }

    // the cached experts on the stream, the misses through a host function on the side stream, joined at the end
    fn forward_split(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
        overlap: Option<&mut dyn FnMut() -> Result<Tensor>>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (tokens, hidden) = forward.shape.flat();
        let picks = tokens * self.shared.topk;
        let device = forward.xs.device();
        let main = self.device.cuda_stream();
        offload_activity();
        let ex = &self.shared.exchange;
        let ids = forward.topk_ids.to_dtype(DType::U32)?.contiguous()?;
        let weights = forward.topk_weights.to_dtype(DType::F32)?.contiguous()?;
        let xs = match forward.xs_flat.dtype() {
            DType::BF16 | DType::F32 => forward.xs_flat.contiguous()?,
            _ => forward.xs_flat.to_dtype(DType::F32)?.contiguous()?,
        };
        // SAFETY: the preparation below writes every slot id before the cached experts' kernel reads one
        let slot_ids = unsafe { Tensor::empty((tokens, self.shared.topk), DType::U32, device)? };
        let int = |n: usize| i32::try_from(n).expect("a split batch fits i32");
        let mapped = |buffer: &CudaSlice<u32>| buffer.device_ptr(&main).0 as *mut std::ffi::c_void;
        let mapped_f32 =
            |buffer: &CudaSlice<f32>| buffer.device_ptr(&main).0 as *mut std::ffi::c_void;
        let xs_ptr = if xs.dtype() == DType::BF16 {
            tensor_ptr::<half::bf16>(&xs, &main)?
        } else {
            tensor_ptr::<f32>(&xs, &main)?
        };
        let table = {
            let (storage, _) = self.shared.table.storage_and_layout();
            let inference_tensor::Storage::Cuda(cuda) = &*storage else {
                unreachable!("the slot table is built on CUDA")
            };
            cuda.as_cuda_slice::<u32>()?.device_ptr(&main).0
        };
        // SAFETY: the pinned buffers hold the largest split batch; the preparation writes them before the event the
        // side stream waits on, the host function reads them after it, and the stream waits for the side stream's copy
        // of the CPU result before it moves on, so the next step cannot overwrite a buffer still in use
        unsafe {
            let status = crate::cuda::ffi::moe_split_prepare(
                tensor_ptr::<u32>(&ids, &main)? as *const std::ffi::c_void,
                tensor_ptr::<f32>(&weights, &main)? as *const std::ffi::c_void,
                xs_ptr as *const std::ffi::c_void,
                i32::from(xs.dtype() == DType::BF16),
                table as *const std::ffi::c_void,
                tensor_ptr::<u32>(&slot_ids, &main)? as *mut std::ffi::c_void,
                mapped(&ex.ids),
                mapped_f32(&ex.weights),
                mapped(&ex.slots),
                mapped_f32(&ex.xs),
                int(picks),
                int(tokens * hidden),
                mapped(&self.shared.missed),
                mapped(&self.shared.step) as *const std::ffi::c_void,
                mapped(&self.shared.stamps),
                mapped(&self.shared.counter),
                mapped(&self.shared.bell),
                int(tokens),
                main.cu_stream() as i64,
            );
            if status != 0 {
                inference_tensor::bail!(
                    "preparing the offloaded experts' split failed with CUDA error {status}"
                );
            }
        }

        let hits = MoEForward {
            xs: forward.xs,
            xs_flat: forward.xs_flat,
            topk_weights: forward.topk_weights,
            topk_ids: &slot_ids,
            original_dtype: forward.original_dtype,
            shape: forward.shape,
            lora: None,
            down_rotation: forward.down_rotation,
        };
        let cache = self.shared.weights(&self.shared.cache);
        let hit_config = MoEForwardConfig {
            num_experts: cache[0].kernel_shape().dims()[0],
            ..config
        };
        let slot_scales = self
            .shared
            .scales
            .as_ref()
            .map(|scales| scales.each_ref().map(|s| &s.slots));
        let slot_scales = expert_scales(&slot_scales);
        let gpu = match (self.shared.gate, &cache[..]) {
            (OffloadGate::Glu(_), &[gate, up, down]) => {
                indexed_mmvq_scaled([gate, up, down], &hits, hit_config, slot_scales)?
            }
            (OffloadGate::SquaredRelu { .. }, &[up, down]) => {
                indexed_mmvq_ungated_with([up, down], &hits, hit_config)?
            }
            _ => unreachable!("a layer's projections match its gate"),
        }
        .ok_or_else(|| {
            inference_tensor::Error::msg("cached experts cannot run the indexed matvec")
        })?;
        let side = overlap.map(|f| f()).transpose()?;
        // the CPU's rows add into the cached experts' output in place, in bf16 or f32
        let out = match gpu.dtype() {
            DType::BF16 | DType::F32 => gpu.contiguous()?,
            _ => gpu.to_dtype(DType::F32)?,
        };
        let out_bf16 = out.dtype() == DType::BF16;
        let out_ptr = if out_bf16 {
            tensor_ptr::<half::bf16>(&out, &main)?
        } else {
            tensor_ptr::<f32>(&out, &main)?
        };
        // SAFETY: the add reads the answer only once the host thread has written it, and the next ring of this layer
        // comes after the stream has seen this one answered, so the host thread is done with the buffers by then; `out`
        // is this forward's own fresh tensor
        let status = unsafe {
            crate::cuda::ffi::moe_doorbell_add(
                mapped(&self.shared.counter),
                mapped(&self.shared.done),
                mapped_f32(&ex.ys),
                out_ptr as *mut std::ffi::c_void,
                i32::from(out_bf16),
                int(tokens * hidden),
                mapped(&self.shared.timed_out),
                mapped(&self.shared.missed) as *const std::ffi::c_void,
                mapped(&self.shared.step),
                main.cu_stream() as i64,
            )
        };
        if status != 0 {
            inference_tensor::bail!("adding the CPU's experts failed with CUDA error {status}");
        }
        Ok((out.to_dtype(forward.original_dtype)?, side))
    }

    // the cached experts this batch routes to from their slots, then the rest over the bus a staging group at a time;
    // each pass parks the routes it does not run, and the passes' outputs add up
    fn forward_staged(&self, forward: &MoEForward, config: MoEForwardConfig) -> Result<Tensor> {
        let experts = self.experts();
        let staging = {
            let layouts = LAYOUTS.lock().expect("expert layouts poisoned").clone();
            staging(&self.device, &layouts, experts.min(self.staging_experts))?
        };
        // reading the routes waits for all earlier work, so no host function can still evict a slot read below
        let ids = forward
            .topk_ids
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1::<u32>()?;
        let weights = forward
            .topk_weights
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut used = ids.iter().map(|&e| e as usize).collect::<Vec<_>>();
        used.sort_unstable();
        used.dedup();
        let main = self.device.cuda_stream();
        // a landed slot changes only through a host function, and none is queued (see above)
        let slot_of = self
            .shared
            .state
            .lock()
            .expect("expert cache poisoned")
            .slot_of
            .clone();
        let (cached, uncached): (Vec<usize>, Vec<usize>) =
            used.iter().partition(|&&e| slot_of[e].is_some());

        // it guards no data, and a request that panicked must not end offloading for the process
        let _passes = (staging.passes.lock()).unwrap_or_else(std::sync::PoisonError::into_inner);
        let buffer = (self.shared.id % 2) as usize;
        let capacity = experts.min(self.staging_experts);
        // the buffer's last readers may be on another engine's stream
        if let Some(released) =
            &staging.buffers.lock().expect("staging buffers poisoned")[buffer].released
        {
            main.wait(released).map_err(inference_tensor::Error::wrap)?;
        }
        // the next layer's host experts copy into the other buffer while this one computes
        self.prefetch_next(&staging, capacity)?;
        let prefetched = {
            let mut buffers = staging.buffers.lock().expect("staging buffers poisoned");
            match buffers[buffer].prefetched.take() {
                Some((id, group, ready)) => {
                    // nothing below may write the buffer before a copy into it lands
                    main.wait(&ready).map_err(inference_tensor::Error::wrap)?;
                    (id == self.shared.id
                        && uncached.iter().all(|e| group.binary_search(e).is_ok()))
                    .then_some(group)
                }
                None => None,
            }
        };

        let mut out = None;
        let mut add = |partial: Tensor| -> Result<()> {
            out = Some(match out.take() {
                Some(sum) => (sum + partial)?,
                None => partial,
            });
            Ok(())
        };
        if !cached.is_empty() {
            let slots = self.shared.cache[0].kernel_shape().dims()[0];
            let mut in_slot = vec![None; slots];
            for (e, slot) in slot_of.iter().enumerate() {
                if let Some(slot) = slot {
                    in_slot[*slot] = Some(e);
                }
            }
            let pass = self.staged_pass(forward, config, &ids, &weights, slots, |e| slot_of[e])?;
            let scales = self.pass_scales(
                slots,
                |p| in_slot.get(p).copied().flatten(),
                forward.xs.device(),
            )?;
            let weights = self.shared.weights(&self.shared.cache);
            add(self.run_pass(&weights, forward, &pass, config, slots, &scales)?)?;
        }
        let stacks = || {
            staging.stacks[buffer][PROJECTIONS - self.shared.host.len()..]
                .iter()
                .map(|stack| stack.as_ref().expect("a staging stack per projection"))
        };
        if let Some(group) = prefetched {
            let views = self
                .shared
                .host
                .iter()
                .zip(stacks())
                .map(|(host, stack)| {
                    let [_, rows, cols] = host.dims();
                    stack.view(host.ty(), group.len(), rows, cols)
                })
                .collect::<Result<Vec<_>>>()?;
            // an expert whose cache fill landed after the prefetch is in the group too, and ran from its slot above
            let pass = self.staged_pass(forward, config, &ids, &weights, group.len(), |e| {
                uncached
                    .binary_search(&e)
                    .and_then(|_| group.binary_search(&e))
                    .ok()
            })?;
            let scales =
                self.pass_scales(group.len(), |p| group.get(p).copied(), forward.xs.device())?;
            let weights = views
                .iter()
                .map(|v| v as &dyn KernelWeight)
                .collect::<Vec<_>>();
            add(self.run_pass(&weights, forward, &pass, config, group.len(), &scales)?)?;
        } else {
            for group in uncached.chunks(self.staging_experts) {
                let mut views = Vec::with_capacity(PROJECTIONS);
                for (host, stack) in self.shared.host.iter().zip(stacks()) {
                    let [_, rows, cols] = host.dims();
                    let view = stack.view(host.ty(), group.len(), rows, cols)?;
                    // SAFETY: host experts live as long as the layer; the stream orders these copies after the previous
                    // pass's reads of the staging and before this one's
                    unsafe {
                        fill_experts(
                            &view,
                            host,
                            group,
                            &main,
                            (host.is_pageable()).then_some(&staging.ring),
                        )?
                    };
                    views.push(view);
                }
                let pass = self.staged_pass(forward, config, &ids, &weights, group.len(), |e| {
                    group.binary_search(&e).ok()
                })?;
                let scales =
                    self.pass_scales(group.len(), |p| group.get(p).copied(), forward.xs.device())?;
                let weights = views
                    .iter()
                    .map(|v| v as &dyn KernelWeight)
                    .collect::<Vec<_>>();
                add(self.run_pass(&weights, forward, &pass, config, group.len(), &scales)?)?;
            }
        }
        // these passes are the buffer's last readers until a prefetch into it
        staging.buffers.lock().expect("staging buffers poisoned")[buffer].released = Some(
            main.record_event(None)
                .map_err(inference_tensor::Error::wrap)?,
        );
        out.ok_or_else(|| inference_tensor::Error::msg("a staged batch routes to no expert"))
    }

    // Queues the next layer's host experts (all it does not hold in VRAM, which a prompt chunk mostly routes to) into its
    // staging buffer on the copy stream, once the buffer's last pass is done; pinned or registered experts only, whose
    // copies run without the host
    fn prefetch_next(&self, staging: &Staging, capacity: usize) -> Result<()> {
        let Some(next) = next_layer(&self.shared) else {
            return Ok(());
        };
        if next.host.iter().any(HostExpertStack::is_pageable) {
            return Ok(());
        }
        let group = {
            let state = next.state.lock().expect("expert cache poisoned");
            (0..state.slot_of.len())
                .filter(|&e| state.slot_of[e].is_none())
                .collect::<Vec<_>>()
        };
        if group.is_empty() || group.len() > capacity {
            return Ok(());
        }
        let buffer = (next.id % 2) as usize;
        let mut buffers = staging.buffers.lock().expect("staging buffers poisoned");
        let slot = &mut buffers[buffer];
        if slot
            .prefetched
            .as_ref()
            .is_some_and(|(id, ..)| *id == next.id)
        {
            return Ok(());
        }
        let copy = &staging.copy_stream;
        if let Some(released) = &slot.released {
            copy.wait(released).map_err(inference_tensor::Error::wrap)?;
        }
        let stacks = staging.stacks[buffer][PROJECTIONS - next.host.len()..]
            .iter()
            .map(|stack| stack.as_ref().expect("a staging stack per projection"));
        for (host, stack) in next.host.iter().zip(stacks) {
            let [_, rows, cols] = host.dims();
            let view = stack.view(host.ty(), group.len(), rows, cols)?;
            // SAFETY: host experts live as long as their layer, which the prefetch's layer keeps alive by being next;
            // the buffer's readers are done (the wait above) and its next reader waits for `ready`
            unsafe { fill_experts(&view, host, &group, copy, None)? };
        }
        let ready = copy
            .record_event(None)
            .map_err(inference_tensor::Error::wrap)?;
        slot.prefetched = Some((next.id, group, ready));
        Ok(())
    }

    // the routes as one pass sees them: its experts' positions in its stack, the rest parked at `experts` with weight 0
    fn staged_pass(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
        ids: &[u32],
        weights: &[f32],
        experts: usize,
        position: impl Fn(usize) -> Option<usize>,
    ) -> Result<(Tensor, Tensor)> {
        let shape = (forward.shape.num_tokens, config.num_experts_per_tok);
        let device = forward.xs.device();
        let parked = u32::try_from(experts).expect("expert counts fit u32");
        let (pass_ids, pass_weights): (Vec<u32>, Vec<f32>) = ids
            .iter()
            .zip(weights)
            .map(|(&e, &w)| match position(e as usize) {
                Some(p) => (u32::try_from(p).expect("fits u32"), w),
                None => (parked, 0.0),
            })
            .unzip();
        Ok((
            Tensor::from_vec(pass_ids, shape, device)?,
            Tensor::from_vec(pass_weights, shape, device)?
                .to_dtype(forward.topk_weights.dtype())?,
        ))
    }

    // a pass's scales by position, 0s for the parked position past them; `None` for unscaled experts
    fn pass_scales(
        &self,
        positions: usize,
        expert_at: impl Fn(usize) -> Option<usize>,
        device: &Device,
    ) -> Result<Option<[Tensor; PROJECTIONS]>> {
        let Some(scales) = &self.shared.scales else {
            return Ok(None);
        };
        let [gate, up, down] = scales.each_ref().map(|s| {
            let mut values = vec![0f32; (positions + 1) * s.each];
            for (p, values) in values.chunks_exact_mut(s.each).enumerate() {
                if let Some(expert) = expert_at(p) {
                    values.copy_from_slice(s.of(expert));
                }
            }
            Tensor::from_vec(values, s.shape(positions + 1), device)
        });
        Ok(Some([gate?, up?, down?]))
    }

    fn run_pass(
        &self,
        weights: &[&dyn KernelWeight],
        forward: &MoEForward,
        (ids, routing): &(Tensor, Tensor),
        config: MoEForwardConfig,
        experts: usize,
        scales: &Option<[Tensor; PROJECTIONS]>,
    ) -> Result<Tensor> {
        let pass = MoEForward {
            xs: forward.xs,
            xs_flat: forward.xs_flat,
            topk_weights: routing,
            topk_ids: ids,
            original_dtype: forward.original_dtype,
            shape: forward.shape,
            lora: None,
            down_rotation: forward.down_rotation,
        };
        let pass_config = MoEForwardConfig {
            num_experts: experts,
            ..config
        };
        match (self.shared.gate, weights) {
            (OffloadGate::Glu(_), &[gate, up, down]) => grouped_routes_with(
                [gate, up, down],
                &pass,
                pass_config,
                true,
                expert_scales(scales),
            )?,
            (OffloadGate::SquaredRelu { .. }, &[up, down]) => {
                grouped_ungated_with([up, down], &pass, pass_config, true)?
            }
            _ => unreachable!("a layer's projections match its gate"),
        }
        .ok_or_else(|| {
            inference_tensor::Error::msg("staged experts cannot run the grouped kernels")
        })
    }
}

// A mapped host tensor's values, which the GPU reads in place
#[allow(clippy::mut_from_ref)]
fn mapped_slots<T: inference_tensor::cuda_backend::CudaDType>(tensor: &Tensor) -> &mut [T] {
    let (storage, _) = tensor.storage_and_layout();
    let inference_tensor::Storage::Cuda(cuda) = &*storage else {
        unreachable!("a mapped table is built on CUDA")
    };
    let slice = cuda
        .as_cuda_slice::<T>()
        .expect("a mapped table of its type");
    let ptr = slice
        .mapped_host_ptr()
        .expect("a mapped table lives in mapped host memory");
    // SAFETY: the tensor outlives the layer that owns it, and its writers hold the layer's `state`
    unsafe { std::slice::from_raw_parts_mut(ptr, slice.len()) }
}

impl Drop for OffloadedExperts {
    fn drop(&mut self) {
        doorbell().unregister(&self.shared);
    }
}

// Copies `group`'s experts (ascending) of `host` into `view`'s first slots on `stream`, consecutive ids as one copy,
// through `ring` for pageable experts, then zeroes the padding.
// # Safety
// `host` must outlive the copies and nothing may read the written slots before they land on `stream`.
unsafe fn fill_experts(
    view: &DeviceExpertStack,
    host: &HostExpertStack,
    group: &[usize],
    stream: &Arc<CudaStream>,
    ring: Option<&Mutex<BounceRing>>,
) -> Result<()> {
    let size = host.expert_bytes();
    let mut p = 0;
    while p < group.len() {
        let mut end = p + 1;
        while end < group.len() && group[end] == group[end - 1] + 1 {
            end += 1;
        }
        let src = &host.bytes()[group[p] * size..group[end - 1] * size + size];
        match ring {
            Some(ring) => {
                let mut ring = ring.lock().expect("bounce ring poisoned");
                unsafe { view.fill_bounced_async(p, src, &mut ring, stream)? };
            }
            None => unsafe { view.fill_async(p, src, stream)? },
        }
        p = end;
    }
    unsafe { view.zero_padding_async(group.len(), stream) }
}

fn zeroed_mapped(stream: &Arc<CudaStream>, len: usize) -> Result<CudaSlice<u32>> {
    let buffer = mapped_buffer(stream, len)?;
    mapped_host(&buffer, len).fill(0);
    Ok(buffer)
}

/// The CUDA device a layer runs on, when it has one.
pub(super) fn cuda_device(device: &Device) -> Option<&CudaDevice> {
    match device {
        Device::Cuda(device) => Some(device),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use inference_quant::GluActivationType;
    use inference_tensor::quantized::{GgmlDType, QTensor};

    use super::super::backends::{grouped_with, indexed_mmvq_with};
    use super::*;
    use crate::layers::Activation;
    use crate::moe::experts::forward::MoEForwardShape;

    const EXPERTS: usize = 8;
    const HIDDEN: usize = 256;
    const INTER: usize = 256;
    const TOPK: usize = 2;
    const SLOTS: usize = 3;
    const PROMPT: usize = 40;
    // low enough that the test's activations bend under it
    const SOFT_CAP: f64 = 0.5;
    // a UE4M3 byte of exponent 1, mantissa 0
    const NVFP4_TEST_SCALE: u8 = 0x08;

    fn patterned(dims: &[usize], salt: usize, scale: f32) -> Result<Tensor> {
        let len = dims.iter().product::<usize>();
        let values = (0..len)
            .map(|i| {
                let step = u16::try_from((i * 37 + salt * 17) % 257).expect("below 257");
                (f32::from(step) / 128.0 - 1.0) * scale
            })
            .collect::<Vec<_>>();
        Tensor::from_vec(values, dims, &Device::Cpu)
    }

    fn q4k_bytes(rows: usize, cols: usize, salt: usize) -> Result<Vec<u8>> {
        let weights = patterned(&[EXPERTS, rows, cols], salt, 0.1)?;
        Ok(QTensor::quantize(&weights, GgmlDType::Q4K)?
            .data()?
            .into_owned())
    }

    fn relative_error(actual: &Tensor, expected: &Tensor) -> Result<f32> {
        let err = (actual - expected)?
            .sqr()?
            .sum_all()?
            .sqrt()?
            .to_scalar::<f32>()?;
        let norm = expected.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        Ok(err / norm)
    }

    struct Run<'a> {
        xs: Tensor,
        xs_flat: Tensor,
        ids: Tensor,
        weights: Tensor,
        shape: MoEForwardShape,
        _device: &'a Device,
    }

    impl Run<'_> {
        fn forward(&self) -> MoEForward<'_> {
            MoEForward {
                xs: &self.xs,
                xs_flat: &self.xs_flat,
                topk_weights: &self.weights,
                topk_ids: &self.ids,
                original_dtype: DType::F32,
                shape: self.shape,
                lora: None,
                down_rotation: None,
            }
        }
    }

    fn run(device: &Device, tokens: usize, step: usize) -> Result<Run<'_>> {
        let xs = patterned(&[1, tokens, HIDDEN], step + 5, 1.0)?.to_device(device)?;
        let ids = (0..tokens * TOPK)
            .map(|i| u32::try_from((i * 3 + step * 5) % EXPERTS).expect("few experts"))
            .collect::<Vec<_>>();
        let weights = (0..tokens * TOPK)
            .map(|i| if i % 2 == 0 { 0.7 } else { 0.3 })
            .collect::<Vec<f32>>();
        Ok(Run {
            xs_flat: xs.reshape((tokens, HIDDEN))?,
            xs,
            ids: Tensor::from_vec(ids, (tokens, TOPK), device)?,
            weights: Tensor::from_vec(weights, (tokens, TOPK), device)?,
            shape: MoEForwardShape::new(1, tokens, HIDDEN),
            _device: device,
        })
    }

    // random blocks with a small leading f16 scale per block (or the row's f32 one), as GGUF lays them out
    fn random_blocks(
        ty: inference_quant::GgufType,
        rows: usize,
        cols: usize,
        salt: u32,
    ) -> Vec<u8> {
        let row_bytes = ty.row_bytes(cols).expect("whole blocks");
        let mut state = salt.wrapping_mul(2_654_435_761).wrapping_add(7);
        let mut bytes = (0..EXPERTS * rows * row_bytes)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state.to_le_bytes()[0]
            })
            .collect::<Vec<_>>();
        let meta = ty.row_scale_bytes();
        for row in bytes.chunks_exact_mut(row_bytes) {
            match meta {
                0 => {}
                2 => {
                    row[..2].copy_from_slice(&half::f16::from_f32(0.002 / 16.0).to_le_bytes());
                    continue;
                }
                _ => {
                    row[..meta].copy_from_slice(&(0.002f32 / 64.0).to_le_bytes());
                    continue;
                }
            }
            let scale = half::f16::from_f32(0.002);
            for block in row.chunks_exact_mut(ty.type_size()) {
                if ty == inference_quant::GgufType::Iq1M {
                    // IQ1_M spreads its f16 scale over the top nibbles of its last four words
                    let tail = block.len() - 8;
                    for k in 0..4 {
                        let at = tail + 2 * k;
                        let nibble = (scale.to_bits() >> (4 * k)) & 0xf;
                        let word = u16::from_le_bytes([block[at], block[at + 1]]) & 0x0fff;
                        block[at..at + 2].copy_from_slice(&(word | (nibble << 12)).to_le_bytes());
                    }
                } else {
                    let at = if ty.scale_ends_block() {
                        block.len() - 2
                    } else {
                        0
                    };
                    block[at..at + 2].copy_from_slice(&scale.to_le_bytes());
                }
            }
        }
        bytes
    }

    // Unsloth's Flash-Next mix: IQ3_S gate/up and IQ4_NL down over a width no Q8_K super-block fills; the staged
    // prompt path and the cached decode path against the CPU expert path, which tests check against dense math
    #[test]
    fn offloaded_32_wide_experts_match_the_cpu_path() -> Result<()> {
        use inference_quant::GgufType;
        check_offloaded_against_cpu(
            [GgufType::Iq3S, GgufType::Iq3S, GgufType::Iq4Nl],
            640,
            Activation::Silu,
            MoeGlu::Act(GluActivationType::Silu),
        )
    }

    // Maple's: ternary experts under a clamped SwiGLU, its limit low enough here to reach many values; the second type's
    // experts are the larger, as a second model's may be
    #[test]
    fn offloaded_ternary_experts_match_the_cpu_path() -> Result<()> {
        use inference_quant::GgufType;
        const LIMIT: f32 = 0.02;
        for ty in [GgufType::Tq1_0, GgufType::Tq2_0, GgufType::Ptq1_0] {
            check_offloaded_against_cpu(
                [ty; 3],
                2 * HIDDEN,
                Activation::silu_of_clamped(f64::from(LIMIT)),
                MoeGlu::ClampedSilu {
                    gate_cap: LIMIT,
                    up_cap: LIMIT,
                },
            )?;
        }
        Ok(())
    }

    // a low-bit mix of a Ling 3.0 file: the gate and the up projection of two types, the clamp in some layers
    #[test]
    fn offloaded_experts_of_mixed_types_match_the_cpu_path() -> Result<()> {
        use inference_quant::GgufType;
        const LIMIT: f32 = 0.1;
        for (act, glu) in [
            (Activation::Silu, MoeGlu::Act(GluActivationType::Silu)),
            (
                Activation::silu_of_clamped(f64::from(LIMIT)),
                MoeGlu::ClampedSilu {
                    gate_cap: LIMIT,
                    up_cap: LIMIT,
                },
            ),
        ] {
            check_offloaded_against_cpu(
                [GgufType::Iq2Xxs, GgufType::Iq3Xxs, GgufType::Iq2S],
                2 * HIDDEN,
                act,
                glu,
            )?;
        }
        Ok(())
    }

    fn check_offloaded_against_cpu(
        types: [inference_quant::GgufType; PROJECTIONS],
        inter: usize,
        act: Activation,
        glu: MoeGlu,
    ) -> Result<()> {
        crate::skip_without_cuda!();
        let device = Device::new_cuda(0)?;
        let cuda = device.as_cuda_device()?;
        let dims = [
            [EXPERTS, inter, HIDDEN],
            [EXPERTS, inter, HIDDEN],
            [EXPERTS, HIDDEN, inter],
        ];
        let bytes = [0, 1, 2].map(|p| {
            random_blocks(
                types[p],
                dims[p][1],
                dims[p][2],
                u32::try_from(p).expect("three") + 1,
            )
        });
        let host = |p: usize| HostExpertStack::new(types[p], dims[p], &bytes[p], cuda);
        let offloaded = OffloadedExperts::new(
            vec![host(0)?, host(1)?, host(2)?],
            SLOTS,
            TOPK,
            cuda,
            OffloadGate::Glu(glu),
        )?;
        let config = MoEForwardConfig {
            num_experts: EXPERTS,
            num_experts_per_tok: TOPK,
            act,
        };
        let projection = |p: usize| inference_quant::cpu_experts::CpuExpertProjection {
            ty: types[p],
            bytes: &bytes[p],
            rows: dims[p][1],
            cols: dims[p][2],
            scales: None,
        };
        let cpu = inference_quant::cpu_experts::CpuExperts {
            gate: inference_quant::cpu_experts::CpuExpertGate::Glu {
                gate: projection(0),
                act: glu,
            },
            up: projection(1),
            down: projection(2),
            down_rotation: None,
        };
        // what another layer left in the shared staging past the experts a prompt stages: 0xFF reads as NaN scales
        let layouts = LAYOUTS.lock().expect("expert layouts poisoned").clone();
        // both buffers
        for (i, stack) in staging(cuda, &layouts, EXPERTS)?
            .stacks
            .iter()
            .flatten()
            .enumerate()
        {
            let p = i % PROJECTIONS;
            let [_, rows, cols] = dims[p];
            let stack = stack
                .as_ref()
                .expect("this gated layer stages every projection");
            let view = stack.view(types[p], EXPERTS, rows, cols)?;
            let poison =
                vec![0xFF_u8; EXPERTS * rows * types[p].row_bytes(cols).expect("whole blocks")];
            // SAFETY: `poison` outlives the synchronize below, and nothing reads the staging before it
            unsafe { view.fill_async(0, &poison, &cuda.cuda_stream())? };
        }
        cuda.cuda_stream()
            .synchronize()
            .map_err(inference_tensor::Error::wrap)?;
        for tokens in [1, 2, PROMPT] {
            let mut run = run(&device, tokens, tokens)?;
            if tokens == PROMPT {
                // two of the experts, so the staged stack ends short of the poisoned bytes
                let ids = (0..tokens * TOPK)
                    .map(|i| u32::try_from(i % TOPK).expect("few experts"))
                    .collect::<Vec<_>>();
                run.ids = Tensor::from_vec(ids, (tokens, TOPK), &device)?;
            }
            let (actual, _) = offloaded.forward(&run.forward(), config, None)?;
            let xs = run
                .xs_flat
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let ids = run
                .ids
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<u32>()?;
            let weights = run
                .weights
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let routes = ids
                .iter()
                .zip(&weights)
                .enumerate()
                .map(
                    |(i, (&expert, &weight))| inference_quant::cpu_experts::CpuExpertRoute {
                        token: i / TOPK,
                        expert: expert as usize,
                        weight,
                    },
                )
                .collect::<Vec<_>>();
            let mut expected = vec![0f32; xs.len()];
            cpu.forward(&xs, &routes, &mut expected)?;
            let expected = Tensor::from_vec(expected, (tokens, HIDDEN), &Device::Cpu)?;
            let actual = actual.to_device(&Device::Cpu)?.reshape((tokens, HIDDEN))?;
            let values = actual.flatten_all()?.to_vec1::<f32>()?;
            assert!(
                values.iter().all(|v| v.is_finite()),
                "{tokens} tokens: non-finite output"
            );
            let err = relative_error(&actual, &expected)?;
            // the CPU quantizes activations to Q8_K or Q8 blocks of 32, the GPU kernels to Q8_1
            assert!(err < 0.03, "{tokens} tokens: relative error {err}");
        }
        Ok(())
    }

    // the cache, its misses on the CPU and the staged prompt path against every expert resident on the device
    #[test]
    fn offloaded_experts_match_resident_ones() -> Result<()> {
        crate::skip_without_cuda!();
        let device = Device::new_cuda(0)?;
        let cuda = device.as_cuda_device()?;
        let bytes = [
            q4k_bytes(INTER, HIDDEN, 1)?,
            q4k_bytes(INTER, HIDDEN, 2)?,
            q4k_bytes(HIDDEN, INTER, 3)?,
        ];
        let dims = [
            [EXPERTS, INTER, HIDDEN],
            [EXPERTS, INTER, HIDDEN],
            [EXPERTS, HIDDEN, INTER],
        ];
        let host = |p: usize| {
            HostExpertStack::new(inference_quant::GgufType::Q4K, dims[p], &bytes[p], cuda)
        };
        let mut offloaded = OffloadedExperts::new(
            vec![host(0)?, host(1)?, host(2)?],
            SLOTS,
            TOPK,
            cuda,
            OffloadGate::Glu(MoeGlu::Act(GluActivationType::Silu)),
        )?;
        // a prompt's uncached experts (at least EXPERTS - SLOTS) stage in more than one group
        offloaded.staging_experts = 3;
        let resident = (0..PROJECTIONS)
            .map(|p| {
                let [_, rows, cols] = dims[p];
                let stack = DeviceExpertStack::zeros(
                    &[(inference_quant::GgufType::Q4K, rows, cols)],
                    EXPERTS,
                    cuda,
                )?;
                // SAFETY: `bytes` outlives the test, and the synchronize below lands the copy before any read
                unsafe { stack.fill_async(0, &bytes[p], &cuda.cuda_stream())? };
                Ok(stack)
            })
            .collect::<Result<Vec<_>>>()?;
        cuda.cuda_stream()
            .synchronize()
            .map_err(inference_tensor::Error::wrap)?;
        let resident = [
            &resident[0] as &dyn KernelWeight,
            &resident[1],
            &resident[2],
        ];
        let config = MoEForwardConfig {
            num_experts: EXPERTS,
            num_experts_per_tok: TOPK,
            act: Activation::Silu,
        };

        // later steps hit what earlier ones copied in, and evict as the routes move on
        for step in 0..12 {
            let run = run(&device, 2, step)?;
            // work overlapped with the CPU's misses comes back beside the layer's output
            let marker = f32::from(u8::try_from(step).expect("few steps"));
            let mut side = || Tensor::full(marker, 3, &device);
            let (actual, side) = offloaded.forward(&run.forward(), config, Some(&mut side))?;
            assert_eq!(
                side.expect("the overlap ran").to_vec1::<f32>()?,
                vec![marker; 3]
            );
            let expected = indexed_mmvq_with(resident, &run.forward(), config)?
                .expect("Q4_K runs the indexed matvec");
            let err = relative_error(&actual, &expected)?;
            // the CPU quantizes activations to Q8_K, the GPU kernels to Q8_1
            assert!(err < 0.03, "step {step}: relative error {err}");
            cuda.cuda_stream()
                .synchronize()
                .map_err(inference_tensor::Error::wrap)?;
        }

        let run = run(&device, PROMPT, 0)?;
        let (actual, _) = offloaded.forward(&run.forward(), config, None)?;
        let expected =
            grouped_with(resident, &run.forward(), config)?.expect("Q4_K runs the grouped mmq");
        // the passes' sums add in another order than one reduce
        assert!(
            relative_error(&actual, &expected)? < 1e-5,
            "the staged prompt path runs the same kernels"
        );
        Ok(())
    }

    // NVFP4 experts under second-level scales, one an expert (a checkpoint's) or one a row (NVFP4_KS): decode (hits on
    // the GPU, misses on the CPU, evictions) and a staged prompt score as resident experts under the same scales do
    #[test]
    fn offloaded_nvfp4_experts_keep_their_scales() -> Result<()> {
        crate::skip_without_cuda!();
        for by_row in [false, true] {
            check_offloaded_scales(by_row)?;
        }
        Ok(())
    }

    fn check_offloaded_scales(by_row: bool) -> Result<()> {
        let device = Device::new_cuda(0)?;
        let cuda = device.as_cuda_device()?;
        let ty = inference_quant::GgufType::Nvfp4;
        let dims = [
            [EXPERTS, INTER, HIDDEN],
            [EXPERTS, INTER, HIDDEN],
            [EXPERTS, HIDDEN, INTER],
        ];
        let bytes = dims.map(|[_, rows, cols]| {
            let mut bytes =
                random_blocks(ty, rows, cols, u32::try_from(rows + cols).expect("small"));
            // UE4M3 scales of exponent 1 to 6, so no expert's weights are degenerate
            for (b, block) in bytes.chunks_exact_mut(ty.type_size()).enumerate() {
                block[..4].fill(NVFP4_TEST_SCALE + u8::try_from(b % 6).expect("under 6") * 8);
            }
            bytes
        });
        let step = |i: usize, p: usize| f32::from(u8::try_from((i * 3 + p) % 7).expect("under 7"));
        let each = |p: usize| if by_row { dims[p][1] } else { 1 };
        let scales: [Vec<f32>; 3] = std::array::from_fn(|p| {
            let scales = 0..EXPERTS * each(p);
            scales.map(|i| 0.5 + 0.25 * step(i, p)).collect()
        });
        let host = |p: usize| HostExpertStack::new(ty, dims[p], &bytes[p], cuda);
        let mut offloaded = OffloadedExperts::new_scaled(
            vec![host(0)?, host(1)?, host(2)?],
            SLOTS,
            TOPK,
            cuda,
            OffloadGate::Glu(MoeGlu::Act(GluActivationType::Silu)),
            scales.clone().map(Some),
            None,
        )?;
        offloaded.staging_experts = 3;
        let resident = (0..PROJECTIONS)
            .map(|p| {
                let [_, rows, cols] = dims[p];
                let stack = DeviceExpertStack::zeros(&[(ty, rows, cols)], EXPERTS, cuda)?;
                // SAFETY: `bytes` outlives the test, and the synchronize below lands the copy before any read
                unsafe { stack.fill_async(0, &bytes[p], &cuda.cuda_stream())? };
                Ok(stack)
            })
            .collect::<Result<Vec<_>>>()?;
        cuda.cuda_stream()
            .synchronize()
            .map_err(inference_tensor::Error::wrap)?;
        let resident = [
            &resident[0] as &dyn KernelWeight,
            &resident[1],
            &resident[2],
        ];
        let scale_tensors = scales
            .iter()
            .enumerate()
            .map(|(p, s)| match by_row {
                true => Tensor::from_slice(s, (EXPERTS, dims[p][1]), &device),
                false => Tensor::new(s.as_slice(), &device),
            })
            .collect::<Result<Vec<_>>>()?;
        let config = MoEForwardConfig {
            num_experts: EXPERTS,
            num_experts_per_tok: TOPK,
            act: Activation::Silu,
        };
        let resident_scales = inference_quant::ExpertScales {
            gate: Some(&scale_tensors[0]),
            up: Some(&scale_tensors[1]),
            down: Some(&scale_tensors[2]),
            down_rotation: None,
        };
        for step in 0..12 {
            let run = run(&device, 2, step)?;
            let (actual, _) = offloaded.forward(&run.forward(), config, None)?;
            let expected = indexed_mmvq_scaled(resident, &run.forward(), config, resident_scales)?
                .expect("NVFP4 runs the indexed matvec");
            let err = relative_error(&actual, &expected)?;
            // the CPU quantizes activations to Q8_0 blocks, the GPU kernels to Q8_1
            assert!(err < 0.03, "step {step}: relative error {err}");
            cuda.cuda_stream()
                .synchronize()
                .map_err(inference_tensor::Error::wrap)?;
        }

        let run = run(&device, PROMPT, 0)?;
        let (actual, _) = offloaded.forward(&run.forward(), config, None)?;
        let expected =
            grouped_routes_with(resident, &run.forward(), config, false, resident_scales)?
                .expect("NVFP4 runs the grouped mmq");
        let err = relative_error(&actual, &expected)?;
        assert!(err < 1e-5, "the staged prompt: relative error {err}");
        // the prompt path's own kernels under the scales, against the matvec's
        let decoded = indexed_mmvq_scaled(resident, &run.forward(), config, resident_scales)?;
        if let Some(decoded) = decoded {
            let err = relative_error(&expected, &decoded)?;
            assert!(
                err < 0.05,
                "the prompt beside the matvec: relative error {err}"
            );
        }
        Ok(())
    }

    // A prompt through one offloaded layer queues the next layer's host experts on the copy stream; the next layer's
    // prompt then reads that copy, and a later prompt (nothing prefetched) copies its own: both as if resident
    #[test]
    fn a_prefetched_next_layer_stages_as_resident_ones() -> Result<()> {
        crate::skip_without_cuda!();
        let device = Device::new_cuda(0)?;
        let cuda = device.as_cuda_device()?;
        let dims = [
            [EXPERTS, INTER, HIDDEN],
            [EXPERTS, INTER, HIDDEN],
            [EXPERTS, HIDDEN, INTER],
        ];
        let layer =
            |seed: usize| -> Result<(OffloadedExperts, Vec<DeviceExpertStack>, Vec<Vec<u8>>)> {
                let bytes = vec![
                    q4k_bytes(INTER, HIDDEN, seed)?,
                    q4k_bytes(INTER, HIDDEN, seed + 1)?,
                    q4k_bytes(HIDDEN, INTER, seed + 2)?,
                ];
                let host = |p: usize| {
                    HostExpertStack::new(inference_quant::GgufType::Q4K, dims[p], &bytes[p], cuda)
                };
                let offloaded = OffloadedExperts::new(
                    vec![host(0)?, host(1)?, host(2)?],
                    SLOTS,
                    TOPK,
                    cuda,
                    OffloadGate::Glu(MoeGlu::Act(GluActivationType::Silu)),
                )?;
                let resident = (0..PROJECTIONS)
                    .map(|p| {
                        let [_, rows, cols] = dims[p];
                        let stack = DeviceExpertStack::zeros(
                            &[(inference_quant::GgufType::Q4K, rows, cols)],
                            EXPERTS,
                            cuda,
                        )?;
                        // SAFETY: `bytes` is returned beside the stack, and the synchronize below lands the copy
                        unsafe { stack.fill_async(0, &bytes[p], &cuda.cuda_stream())? };
                        Ok(stack)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok((offloaded, resident, bytes))
            };
        let (first, _, _first_bytes) = layer(21)?;
        let (second, resident, _second_bytes) = layer(31)?;
        cuda.cuda_stream()
            .synchronize()
            .map_err(inference_tensor::Error::wrap)?;
        let resident = [
            &resident[0] as &dyn KernelWeight,
            &resident[1],
            &resident[2],
        ];
        let config = MoEForwardConfig {
            num_experts: EXPERTS,
            num_experts_per_tok: TOPK,
            act: Activation::Silu,
        };
        let run = run(&device, PROMPT, 0)?;
        first.forward(&run.forward(), config, None)?;
        let layouts = LAYOUTS.lock().expect("expert layouts poisoned").clone();
        let staging = staging(cuda, &layouts, EXPERTS)?;
        let queued = staging.buffers.lock().expect("staging buffers poisoned")
            [(second.shared.id % 2) as usize]
            .prefetched
            .as_ref()
            .map(|(id, group, _)| (*id, group.len()));
        assert_eq!(queued, Some((second.shared.id, EXPERTS - SLOTS)));
        let expected =
            grouped_with(resident, &run.forward(), config)?.expect("Q4_K runs the grouped mmq");
        for pass in ["prefetched", "copied"] {
            let (actual, _) = second.forward(&run.forward(), config, None)?;
            assert!(
                relative_error(&actual, &expected)? < 1e-5,
                "the {pass} staging runs the same kernels"
            );
        }

        // a slot given up before the prefetch, its new expert landing after it
        let (slot, expert) = (MISS_SLOT as usize + 1, EXPERTS - 1);
        {
            let mut state = second.shared.state.lock().expect("expert cache poisoned");
            let old = state.expert_in[slot].replace(expert).expect("a full cache");
            state.slot_of[old] = None;
        }
        first.forward(&run.forward(), config, None)?;
        second.shared.clone().fill(slot, expert)?;
        second
            .shared
            .copy_stream
            .synchronize()
            .map_err(inference_tensor::Error::wrap)?;
        let (actual, _) = second.forward(&run.forward(), config, None)?;
        assert!(
            relative_error(&actual, &expected)? < 1e-5,
            "an expert in a slot and in the prefetched group runs once"
        );
        Ok(())
    }

    // Nemotron-H's experts (IQ2_XXS, and the other low-bit grid types) up and down with no gate, squared ReLU between; the cache with its CPU misses and the
    // staged prompt path against every expert resident on the device
    #[test]
    fn offloaded_ungated_experts_match_resident_ones() -> Result<()> {
        crate::skip_without_cuda!();
        use super::super::ungated::{grouped_ungated_with, indexed_mmvq_ungated_with};
        let device = Device::new_cuda(0)?;
        let cuda = device.as_cuda_device()?;
        use inference_quant::GgufType;
        // the low-bit types run their own CPU kernels; the GPU side is the same mmvq / mmq. Largest rows first: the
        // process-wide staging is sized by the layers that exist at the first staged prompt
        let mut types = [
            GgufType::Iq2Xxs,
            GgufType::Iq1S,
            GgufType::Iq1M,
            GgufType::Iq2Xs,
            GgufType::Iq2S,
            GgufType::Iq3Xxs,
            GgufType::Iq2K,
            GgufType::Iq2Ks,
            GgufType::Iq2Kl,
            GgufType::Iq3K,
            GgufType::Iq3Ks,
            GgufType::Iq1Kt,
            GgufType::Iq2Kt,
            GgufType::Iq3Kt,
        ];
        types.sort_by_key(|ty| std::cmp::Reverse(ty.row_bytes(HIDDEN)));
        // one type also under a soft cap
        let acts = |ty| match ty {
            GgufType::Iq2Xxs => &[Activation::Relu2, Activation::SoftcapRelu2(SOFT_CAP)][..],
            _ => &[Activation::Relu2],
        };
        for (ty, act) in types
            .into_iter()
            .flat_map(|ty| acts(ty).iter().map(move |&act| (ty, act)))
        {
            let dims = [[EXPERTS, INTER, HIDDEN], [EXPERTS, HIDDEN, INTER]];
            let bytes = [
                random_blocks(ty, INTER, HIDDEN, 11),
                random_blocks(ty, HIDDEN, INTER, 12),
            ];
            let host = |p: usize| HostExpertStack::new(ty, dims[p], &bytes[p], cuda);
            let mut offloaded = OffloadedExperts::new(
                vec![host(0)?, host(1)?],
                SLOTS,
                TOPK,
                cuda,
                OffloadGate::SquaredRelu {
                    cap: act.squared_relu_cap().expect("a squared ReLU"),
                },
            )?;
            offloaded.staging_experts = 3;
            let resident = (0..2)
                .map(|p| {
                    let [_, rows, cols] = dims[p];
                    let stack = DeviceExpertStack::zeros(&[(ty, rows, cols)], EXPERTS, cuda)?;
                    // SAFETY: `bytes` outlives the test, and the synchronize below lands the copy before any read
                    unsafe { stack.fill_async(0, &bytes[p], &cuda.cuda_stream())? };
                    Ok(stack)
                })
                .collect::<Result<Vec<_>>>()?;
            cuda.cuda_stream()
                .synchronize()
                .map_err(inference_tensor::Error::wrap)?;
            let resident = [&resident[0] as &dyn KernelWeight, &resident[1]];
            let config = MoEForwardConfig {
                num_experts: EXPERTS,
                num_experts_per_tok: TOPK,
                act,
            };
            for step in 0..12 {
                let run = run(&device, 2, step)?;
                let (actual, _) = offloaded.forward(&run.forward(), config, None)?;
                let expected = indexed_mmvq_ungated_with(resident, &run.forward(), config)?
                    .expect("the type runs the indexed matvec");
                let err = relative_error(&actual, &expected)?;
                // the CPU quantizes activations to Q8_K, the GPU kernels to Q8_1
                assert!(err < 0.03, "{ty:?} step {step}: relative error {err}");
                cuda.cuda_stream()
                    .synchronize()
                    .map_err(inference_tensor::Error::wrap)?;
            }
            let run = run(&device, PROMPT, 0)?;
            let (actual, _) = offloaded.forward(&run.forward(), config, None)?;
            if inference_quant::supports_mmq(ty) {
                let expected = grouped_ungated_with(resident, &run.forward(), config, false)?
                    .expect("the type runs the grouped mmq");
                // the staged passes see fewer experts, so wider tiles, which some types requantize past
                let bound = if inference_quant::mmq_requantizes_past_a_width(ty) {
                    1e-2
                } else {
                    1e-5
                };
                let err = relative_error(&actual, &expected)?;
                assert!(
                    err < bound,
                    "{ty:?}: the staged prompt path runs the same kernels, relative error {err}"
                );
            } else {
                // without grouped kernels the prompt goes through the split path, a split batch at a time
                let expected = (0..PROMPT)
                    .step_by(SPLIT_MAX_TOKENS)
                    .map(|start| {
                        let len = SPLIT_MAX_TOKENS.min(PROMPT - start);
                        let xs = run.xs_flat.narrow(0, start, len)?;
                        let split = MoEForward {
                            xs: &xs,
                            xs_flat: &xs,
                            topk_weights: &run.weights.narrow(0, start, len)?,
                            topk_ids: &run.ids.narrow(0, start, len)?,
                            original_dtype: DType::F32,
                            shape: MoEForwardShape::new(1, len, HIDDEN),
                            lora: None,
                            down_rotation: None,
                        };
                        Ok(indexed_mmvq_ungated_with(resident, &split, config)?
                            .expect("the type runs the indexed matvec"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let err = relative_error(&actual, &Tensor::cat(&expected, 0)?)?;
                assert!(err < 0.03, "{ty:?} prompt: relative error {err}");
            }
        }
        Ok(())
    }

    // a dropped layer leaves nothing on the doorbell thread: its last reference goes with the drop, while CUDA is up,
    // not up to a poll later on the thread, which can outlive a failed load's exit
    #[test]
    fn a_dropped_layer_is_released_by_the_drop() -> Result<()> {
        crate::skip_without_cuda!();
        let device = Device::new_cuda(0)?;
        let cuda = device.as_cuda_device()?;
        let ty = inference_quant::GgufType::Q4K;
        let dims = [[EXPERTS, INTER, HIDDEN], [EXPERTS, HIDDEN, INTER]];
        let bytes = [q4k_bytes(INTER, HIDDEN, 1)?, q4k_bytes(HIDDEN, INTER, 2)?];
        let host = |p: usize| HostExpertStack::new(ty, dims[p], &bytes[p], cuda);
        let offloaded = OffloadedExperts::new(
            vec![host(0)?, host(1)?],
            SLOTS,
            TOPK,
            cuda,
            OffloadGate::SquaredRelu { cap: None },
        )?;
        let shared = Arc::downgrade(&offloaded.shared);
        // the thread picks the layer up first, as it does with any layer that served
        let bell = doorbell();
        while bell.held.load(Ordering::Acquire) < bell.generation.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        drop(offloaded);
        assert!(
            shared.upgrade().is_none(),
            "the doorbell thread still holds the layer"
        );
        Ok(())
    }

    // The fixed cost of a decode step's host round trip: an offloaded layer whose experts are all cached (so the
    // CPU computes nothing) against the same cached-expert kernel resident, eager and replayed from a graph
    #[test]
    #[ignore = "benchmark"]
    fn split_round_trip_costs_a_fixed_latency() -> Result<()> {
        use crate::cuda::graph_capture::CudaGraphHandle;
        const BENCH_EXPERTS: usize = 64;
        const BENCH_HIDDEN: usize = 2560;
        const BENCH_INTER: usize = 256;
        const BENCH_TOPK: usize = 10;
        const STEPS: u32 = 500;
        crate::skip_without_cuda!();
        let device = Device::new_cuda(0)?;
        let cuda = device.as_cuda_device()?;
        let q4k = |rows: usize, cols: usize, salt: usize| -> Result<Vec<u8>> {
            let weights = patterned(&[BENCH_EXPERTS, rows, cols], salt, 0.1)?;
            Ok(QTensor::quantize(&weights, GgmlDType::Q4K)?
                .data()?
                .into_owned())
        };
        let bytes = [
            q4k(BENCH_INTER, BENCH_HIDDEN, 1)?,
            q4k(BENCH_INTER, BENCH_HIDDEN, 2)?,
            q4k(BENCH_HIDDEN, BENCH_INTER, 3)?,
        ];
        let dims = [
            [BENCH_EXPERTS, BENCH_INTER, BENCH_HIDDEN],
            [BENCH_EXPERTS, BENCH_INTER, BENCH_HIDDEN],
            [BENCH_EXPERTS, BENCH_HIDDEN, BENCH_INTER],
        ];
        let host = |p: usize| {
            HostExpertStack::new(inference_quant::GgufType::Q4K, dims[p], &bytes[p], cuda)
        };
        let offloaded = OffloadedExperts::new(
            vec![host(0)?, host(1)?, host(2)?],
            BENCH_EXPERTS,
            BENCH_TOPK,
            cuda,
            OffloadGate::Glu(MoeGlu::Act(GluActivationType::Silu)),
        )?;
        let resident = (0..PROJECTIONS)
            .map(|p| {
                let [_, rows, cols] = dims[p];
                let stack = DeviceExpertStack::zeros(
                    &[(inference_quant::GgufType::Q4K, rows, cols)],
                    BENCH_EXPERTS,
                    cuda,
                )?;
                // SAFETY: `bytes` outlives the test, and the synchronize below lands the copy before any read
                unsafe { stack.fill_async(0, &bytes[p], &cuda.cuda_stream())? };
                Ok(stack)
            })
            .collect::<Result<Vec<_>>>()?;
        let resident = [
            &resident[0] as &dyn KernelWeight,
            &resident[1],
            &resident[2],
        ];
        let config = MoEForwardConfig {
            num_experts: BENCH_EXPERTS,
            num_experts_per_tok: BENCH_TOPK,
            act: Activation::Silu,
        };
        let xs = patterned(&[1, 1, BENCH_HIDDEN], 5, 1.0)?.to_device(&device)?;
        let xs_flat = xs.reshape((1, BENCH_HIDDEN))?;
        let ids = Tensor::from_vec(
            (0..u32::try_from(BENCH_TOPK).expect("fits u32")).collect::<Vec<_>>(),
            (1, BENCH_TOPK),
            &device,
        )?;
        let weights = Tensor::full(0.1f32, (1, BENCH_TOPK), &device)?;
        let forward = MoEForward {
            xs: &xs,
            xs_flat: &xs_flat,
            topk_weights: &weights,
            topk_ids: &ids,
            original_dtype: DType::F32,
            shape: MoEForwardShape::new(1, 1, BENCH_HIDDEN),
            lora: None,
            down_rotation: None,
        };
        let stream = cuda.cuda_stream();
        let sync = || stream.synchronize().map_err(inference_tensor::Error::wrap);
        // the routed experts' fills land before the timing
        for _ in 0..20 {
            offloaded.forward(&forward, config, None)?;
            sync()?;
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let time = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
            f()?;
            sync()?;
            let t = std::time::Instant::now();
            for _ in 0..STEPS {
                f()?;
            }
            sync()?;
            Ok(t.elapsed().as_secs_f64() * 1e6 / f64::from(STEPS))
        };
        let graph = |f: &dyn Fn() -> Result<()>| -> Result<CudaGraphHandle> {
            sync()?;
            // as the engine captures: no pool reuse across the graph's allocations, uploads cached
            let _pool = crate::cuda::graph_capture::prepare_cuda_graph_memory_pool(&stream)?;
            let _htod = cuda.enable_cuda_graph_htod_cache();
            // the warm-up fills the upload cache the capture reads
            f()?;
            sync()?;
            let capture = crate::cuda::graph_capture::CudaCapture::begin(&stream)?;
            f()?;
            capture.finish()
        };
        let offloaded_step =
            || -> Result<()> { offloaded.forward(&forward, config, None).map(|_| ()) };
        let resident_step = || -> Result<()> {
            indexed_mmvq_with(resident, &forward, config)?.expect("Q4_K runs the indexed matvec");
            Ok(())
        };
        let eager_offloaded = time(&offloaded_step)?;
        let eager_resident = time(&resident_step)?;
        let offloaded_graph = graph(&offloaded_step)?;
        let resident_graph = graph(&resident_step)?;
        let graph_offloaded = time(&|| offloaded_graph.launch())?;
        let graph_resident = time(&|| resident_graph.launch())?;
        eprintln!(
            "eager: offloaded {eager_offloaded:.1} us, resident {eager_resident:.1} us; graph: offloaded \
             {graph_offloaded:.1} us, resident {graph_resident:.1} us"
        );
        Ok(())
    }
}
