//! MoE experts kept in host memory beside a Vulkan device: a per-layer cache of recently routed experts in device memory
//! serves the routes it holds, and the device reads the rest from host memory over the bus. A forward never waits on
//! the host.
//!
//! Two tables on the device route each expert to its cached slot or, where it has none, to itself in the host stack;
//! every route runs over both stacks, skipped ([`SKIP_ROUTE`], zeros) in the one that does not serve it, and the two
//! are added. Each forward copies its routes to host memory, which a later forward reads once they have landed: the
//! experts they missed are copied into the least recently used slots on the device and the tables rewritten after the
//! copies, both ordered on the stream.

use std::collections::VecDeque;
use std::sync::Mutex;

use inference_tensor::vulkan::{BlockKind, BlockWeight, GluAct, HostCopy, SKIP_ROUTE, write_u32};
use inference_tensor::{DType, Device, Result, Tensor};

use super::expert_cache::{CacheState, admission_order};
use super::forward::{MoEForward, MoEForwardConfig};
use super::{VulkanExperts, VulkanGateUp};

// Missed experts a forward copies into the cache: each copy is ~0.1 ms of the bus per expert
const MAX_FILLS_PER_FORWARD: usize = 4;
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
pub(super) struct VulkanOffloadedExperts {
    cache: VulkanExperts,
    host: VulkanExperts,
    // expert -> cached slot or SKIP_ROUTE, and expert -> itself or SKIP_ROUTE once cached (a prompt's two passes)
    cache_table: Tensor,
    host_table: Tensor,
    // expert -> cached slot, or `slots + expert` in the host stack (a decode's one pass)
    table: Tensor,
    slots: usize,
    topk: usize,
    state: Mutex<Lru>,
}

struct Lru {
    cache: CacheState,
    // the clock each slot's expert was last routed at
    stamps: Vec<u32>,
    clock: u32,
    // routes copied to host memory, not yet read
    logs: VecDeque<HostCopy>,
    // each captured step's routes (by capture serial), which its replays write and the host then copies out
    captured: VecDeque<(u64, Tensor)>,
}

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
    /// `host` holds the layer's `[gate, up, down]` stacks; `slots` experts of each stay cached on `device`.
    pub(super) fn new(
        host: [HostStack<'_>; 3],
        slots: usize,
        topk: usize,
        device: &Device,
        act: GluAct,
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
        };
        let layer = Self {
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
            slots,
            topk,
            state: Mutex::new(Lru {
                cache: CacheState::new(experts, slots),
                stamps: vec![0; slots],
                clock: 0,
                logs: VecDeque::new(),
                captured: VecDeque::new(),
            }),
        };
        // the slots start with the layer's first experts, which decode soon trades for the hot ones
        let mut lru = layer.state.lock().expect("expert cache poisoned");
        for slot in 0..slots {
            layer.fill(&mut lru, slot, slot)?;
        }
        drop(lru);
        Ok(layer)
    }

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
        write_u32(&self.cache_table, expert, &[expert_id(slot)])?;
        write_u32(&self.table, expert, &[expert_id(slot)])?;
        write_u32(&self.host_table, expert, &[SKIP_ROUTE])
    }

    // the landed route logs: stamps for the cached experts they hit, the missed ones admitted into the cache
    fn admit(&self, lru: &mut Lru) -> Result<()> {
        let mut missed = Vec::new();
        while let Some(routes) = lru.logs.front().and_then(HostCopy::try_read) {
            lru.logs.pop_front();
            lru.clock = lru.clock.wrapping_add(1);
            let clock = lru.clock;
            for expert in routes.into_iter().map(|id| id as usize) {
                match lru.cache.slot_of.get(expert).copied() {
                    Some(Some(slot)) => lru.stamps[slot] = clock,
                    Some(None) => missed.push(expert),
                    None => {}
                }
            }
        }
        // any slot may go: the routes recorded after the copies read the new expert there, those before the old one
        let in_use = vec![false; lru.cache.expert_in.len()];
        for expert in admission_order(missed)
            .into_iter()
            .take(MAX_FILLS_PER_FORWARD)
        {
            let Some(slot) = lru.cache.victim(&in_use, &lru.stamps) else {
                break;
            };
            self.fill(lru, slot, expert)?;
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
        let capturing = inference_tensor::vulkan::is_capturing(forward.xs.device());
        if !capturing {
            self.admit(&mut self.state.lock().expect("expert cache poisoned"))?;
        }
        let tokens = forward.shape.num_tokens;
        let ids = forward
            .topk_ids
            .to_dtype(DType::U32)?
            .flatten_all()?
            .contiguous()?;
        let pass =
            |experts: &VulkanExperts, host: Option<(&VulkanExperts, usize)>, table: &Tensor| {
                let routed = table.index_select(&ids, 0)?.reshape((tokens, self.topk))?;
                experts.forward_with(
                    host,
                    &MoEForward {
                        xs: forward.xs,
                        xs_flat: forward.xs_flat,
                        topk_weights: forward.topk_weights,
                        topk_ids: &routed,
                        original_dtype: forward.original_dtype,
                        shape: forward.shape,
                        lora: None,
                    },
                    config,
                )
            };
        // a decode's few routes read both stacks in one pass; a prompt's tiles take one stack a pass
        let ys = if tokens * self.topk <= inference_tensor::vulkan::SPLIT_MAX_ROUTES {
            pass(&self.cache, Some((&self.host, self.slots)), &self.table)?
        } else {
            (pass(&self.cache, None, &self.cache_table)?
                + pass(&self.host, None, &self.host_table)?)?
        };
        let mut lru = self.state.lock().expect("expert cache poisoned");
        if capturing {
            if lru.captured.len() >= MAX_CAPTURED_ROUTES {
                lru.captured.pop_front();
            }
            lru.captured
                .push_back((inference_tensor::vulkan::capture_serial(), ids));
        } else {
            let log = HostCopy::new(&ids)?;
            lru.push_log(log);
        }
        Ok(ys)
    }

    /// Before a captured decode step replays: the routes landed so far admitted, their misses copied into the cache and
    /// the tables rewritten, ordered before the replay that reads them.
    pub(super) fn before_replay(&self) -> Result<()> {
        self.admit(&mut self.state.lock().expect("expert cache poisoned"))
    }

    /// After capture `capture` replays: its routes copied to host memory, ordered before a later replay rewrites them.
    pub(super) fn after_replay(&self, capture: u64) -> Result<()> {
        let mut lru = self.state.lock().expect("expert cache poisoned");
        let Some(ids) = lru
            .captured
            .iter()
            .find(|(serial, _)| *serial == capture)
            .map(|(_, ids)| ids.clone())
        else {
            return Ok(());
        };
        let log = HostCopy::new(&ids)?;
        lru.push_log(log);
        Ok(())
    }
}

impl Lru {
    // a route copy waiting to land, the oldest unread dropped past MAX_PENDING_ROUTE_LOGS
    fn push_log(&mut self, log: HostCopy) {
        if self.logs.len() >= MAX_PENDING_ROUTE_LOGS {
            self.logs.pop_front();
        }
        self.logs.push_back(log);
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
    // the same kernels over the same int8 activations, a route's sum in either stack
    const TOLERANCE: f32 = 1e-5;
    // a prompt's routes, past what the matvec takes (the tiled kernels)
    const PROMPT_TOKENS: usize = 30;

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
        };
        let config = MoEForwardConfig {
            num_experts: EXPERTS,
            num_experts_per_tok: TOPK,
            act: Activation::Silu,
        };
        experts(&forward, config)
    }

    fn assert_close(got: &Tensor, want: &Tensor, what: &str) -> Result<()> {
        let diff = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let scale = want.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff <= TOLERANCE * scale, "{what}: {diff} of {scale}");
        Ok(())
    }

    // decode steps whose misses fill the cache between them, then a prompt: every output as resident experts give it
    // the same experts resident on the device and offloaded with SLOTS cached
    fn layers(vk: &Device) -> Result<(VulkanExperts, VulkanOffloadedExperts)> {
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
        };
        let host = |p: usize| HostStack {
            kind: BlockKind::Q8_0,
            dims: (EXPERTS, shapes[p].0, shapes[p].1),
            bytes: &bytes[p],
        };
        let offloaded = VulkanOffloadedExperts::new(
            [host(0), host(1), host(2)],
            SLOTS,
            TOPK,
            vk,
            GluAct::Silu,
        )?;
        Ok((resident, offloaded))
    }

    #[test]
    fn offloaded_experts_match_resident_ones() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let (resident, offloaded) = layers(&vk)?;
        let resident = |f: &MoEForward, c| resident.forward(f, c);
        let offload = |f: &MoEForward, c| offloaded.forward(f, c);

        for step in 0..8 {
            let ids: Vec<u32> = (0..TOPK)
                .map(|k| expert_id((step * 3 + k * 5) % EXPERTS))
                .collect();
            let ids = Tensor::from_vec(ids, (1, TOPK), &vk)?;
            let xs = Tensor::randn(0f32, 1., (1, HIDDEN), &vk)?;
            assert_close(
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
        assert_close(
            &run(&offload, &xs, &ids)?,
            &run(&resident, &xs, &ids)?,
            "prompt",
        )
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
        let (resident, offloaded) = layers(&vk)?;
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
        inference_tensor::vulkan::begin_capture(&vk)?;
        let out = run(&offload, &xs, &ids);
        let capture = inference_tensor::vulkan::end_capture(&vk)?;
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
            assert_close(&out, &want, "replayed decode")?;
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
}
