//! Useful functions for checking features.
use std::any::Any;
use std::cell::UnsafeCell;
use std::hint::spin_loop;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::thread::Thread;

const DEFAULT_BARRIER_POOL_SPIN_LIMIT: u32 = 25_000;

/// Per-worker control on its own 64-byte cache line to prevent false sharing.
#[repr(C, align(64))]
struct Slot {
    /// `Release`-stored by parent to signal work. `Acquire-loaded by worker.
    go: AtomicUsize,
    /// `Release`-stored by worker (and its subtree) when done. `Acquire`-loaded by parent.
    done: AtomicUsize,
}

/// Closure pointer written by main before the `Release` on each root slot's `go`.
struct WorkDesc {
    trampoline: unsafe fn(*const (), usize),
    data: *const (),
}

struct BarrierPoolInner {
    slots: Box<[Slot]>,
    /// Thread handles for unpark.
    handles: OnceLock<Box<[Thread]>>,
    work: UnsafeCell<WorkDesc>,
    stop: AtomicBool,
    // the workers park rather than spin until the next job: set ahead of long work elsewhere
    rest: AtomicBool,
    panic_payload: Mutex<Option<Box<dyn Any + Send>>>,
}

unsafe impl Sync for BarrierPoolInner {}
unsafe impl Send for BarrierPoolInner {}

/// Two-level tree barrier pool.
///
/// Main signals one leader per CPU cluster (O(n_clusters) stores, not O(n_workers)).
/// Leaders fan work out to intra-cluster followers while main executes its own
/// slice. On-completion reduction mirrors the fan-out: followers -> leader -> main.
/// Main drains only n_cluster slots instead of n_worker slots on completion.
pub struct BarrierPool {
    inner: Box<BarrierPoolInner>,
    threads: Vec<std::thread::JoinHandle<()>>,
    /// Workers that main signals directly
    root_workers: Vec<usize>,
    /// Every worker is a root, so an op can run on any prefix of them (a clustered tree runs them all)
    flat: bool,
    /// Serializes concurrent callers. Stores the current generation.
    call_lock: Mutex<usize>,
}

unsafe impl Sync for BarrierPool {}
unsafe impl Send for BarrierPool {}

thread_local! {
    static IN_BARRIER_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

unsafe fn call_trampoline<F: Fn(usize)>(data: *const (), tid: usize) {
    unsafe {
        (*(data as *const F))(tid);
    }
}

/// Build the two-level fan-out tree. First worker in each cluster is leader.
fn compute_tree(n_workers: usize, cluster_size: usize) -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut children = vec![vec![]; n_workers];
    if n_workers == 0 || cluster_size <= 1 || cluster_size == usize::MAX {
        // Flat: every worker is a root.
        return (children, (0..n_workers).collect());
    }

    let mut roots = Vec::new();

    // First cluster: main + (cluster_size - 1) workers.
    let c0 = (cluster_size - 1).min(n_workers);
    roots.push(0);
    for f in 1..c0 {
        children[0].push(f);
    }

    // Remaining clusters: cluster_size workers each.
    let mut next = c0;
    while next < n_workers {
        let leader = next;
        roots.push(leader);
        let end = n_workers.min(next + cluster_size);
        for f in (leader + 1)..end {
            children[leader].push(f);
        }
        next = end;
    }

    (children, roots)
}

fn get_cluster_size() -> usize {
    // Later we should use `sysctlbyname("hw.perflevel0.cpusperl2")` and similar for other systems to get precise cluster size.
    // For now we use these hardcoded numbers.
    // Using `usize::MAX` simply means that the tree is flat. Every core is it's own leader.
    #[cfg(target_os = "macos")]
    return 6;
    #[cfg(not(target_os = "macos"))]
    usize::MAX
}

fn barrier_pool_spin_limit() -> u32 {
    std::env::var("CANDLE_BARRIER_POOL_SPIN_LIMIT")
        .ok()
        .and_then(|s| u32::from_str(&s).ok())
        .unwrap_or(DEFAULT_BARRIER_POOL_SPIN_LIMIT)
}

impl BarrierPool {
    fn new(n_workers: usize) -> Self {
        let inner = Box::new(BarrierPoolInner {
            slots: (0..n_workers)
                .map(|_| Slot {
                    go: AtomicUsize::new(0),
                    done: AtomicUsize::new(0),
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            handles: OnceLock::new(),
            work: UnsafeCell::new(WorkDesc {
                trampoline: |_, _| {},
                data: std::ptr::null(),
            }),
            stop: AtomicBool::new(false),
            rest: AtomicBool::new(false),
            panic_payload: Mutex::new(None),
        });

        let inner_ptr = &*inner as *const BarrierPoolInner as usize;
        let cluster_size = get_cluster_size();
        let (children, root_workers) = compute_tree(n_workers, cluster_size);
        let spin_limit = barrier_pool_spin_limit();

        let threads: Vec<_> = (0..n_workers)
            .map(|tid| {
                let children = children[tid].clone();
                std::thread::Builder::new()
                    .name(format!("candle-bp-{tid}"))
                    .spawn(move || {
                        IN_BARRIER_POOL.with(|f| f.set(true));
                        set_thread_affinity();
                        let inner = unsafe { &*(inner_ptr as *const BarrierPoolInner) };
                        let slot = &inner.slots[tid];
                        let mut generation = 0usize;

                        loop {
                            // Spin briefly then park, waiting for next work item.
                            let mut spins = 0u32;
                            loop {
                                let g = slot.go.load(Ordering::Acquire);
                                if g != generation {
                                    generation = g;
                                    break;
                                }
                                if inner.stop.load(Ordering::Relaxed) {
                                    return;
                                }
                                spins += 1;
                                if spins < spin_limit && !inner.rest.load(Ordering::Relaxed) {
                                    spin_loop();
                                } else {
                                    // Park deposits a token; unpark() before park() returns immediately - no race.
                                    std::thread::park();
                                    spins = 0;
                                }
                            }
                            if inner.stop.load(Ordering::Relaxed) {
                                break;
                            }

                            // Fan work out to children.
                            let handles = inner.handles.get().unwrap();
                            for &child in &children {
                                inner.slots[child].go.store(generation, Ordering::Release);
                                handles[child].unpark();
                            }

                            // Execute own work, catching panics so done is always signalled.
                            if let Err(payload) =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    let work = unsafe { &*inner.work.get() };
                                    unsafe { (work.trampoline)(work.data, tid) };
                                }))
                            {
                                let mut p = inner.panic_payload.lock().unwrap();
                                if p.is_none() {
                                    *p = Some(payload);
                                }
                            }

                            // Reduce: wait for all children before signalling parent.
                            for &child in &children {
                                while inner.slots[child].done.load(Ordering::Acquire) != generation
                                {
                                    spin_loop();
                                }
                            }

                            // Signal done unconditionally so main/parent never deadlocks.
                            slot.done.store(generation, Ordering::Release);
                        }
                    })
                    .expect("failed to spawn candle barrier pool worker")
            })
            .collect();

        inner
            .handles
            .set(
                threads
                    .iter()
                    .map(|jh| jh.thread().clone())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
            .ok();
        BarrierPool {
            inner,
            threads,
            flat: root_workers.len() == n_workers,
            root_workers,
            call_lock: Mutex::new(0),
        }
    }

    #[inline]
    pub fn n_workers(&self) -> usize {
        self.threads.len()
    }
}

/// RAII guard that blocks until all root workers have finished.
struct BarrierGuard<'a> {
    inner: &'a BarrierPoolInner,
    roots: &'a [usize],
    generation: usize,
}

impl Drop for BarrierGuard<'_> {
    fn drop(&mut self) {
        for &root in self.roots {
            while self.inner.slots[root].done.load(Ordering::Acquire) != self.generation {
                spin_loop();
            }
        }
        // Always clear any stored panic. Propagate unless main is not already unwinding.
        let payload = self.inner.panic_payload.lock().unwrap().take();
        if !std::thread::panicking()
            && let Some(p) = payload
        {
            std::panic::resume_unwind(p);
        }
    }
}

impl BarrierPool {
    // the workers the next op runs beside the caller: those the machine-wide lease grants
    fn active_workers(&self) -> usize {
        match self.flat {
            true => crate::cpu_lease::extra_workers(self.threads.len()),
            false => self.threads.len(),
        }
    }

    /// Runs `f` on the caller and up to every worker, as many as the machine-wide lease grants; the caller's id is the
    /// count of workers that ran beside it, the workers' `0..` that count.
    pub fn execute<F: Fn(usize) + Sync>(&self, f: F) {
        self.execute_on(self.active_workers(), f);
    }

    fn execute_on<F: Fn(usize) + Sync>(&self, n: usize, f: F) {
        if n == 0 {
            f(0);
            return;
        }

        // an op that panicked waited for its workers before it let go of the lock, so the next one may take it
        let mut guard = (self.call_lock.lock()).unwrap_or_else(PoisonError::into_inner);
        let new_gen = guard.wrapping_add(1);
        *guard = new_gen;
        self.inner.rest.store(false, Ordering::Relaxed);

        unsafe {
            let work = &mut *self.inner.work.get();
            work.trampoline = call_trampoline::<F>;
            work.data = &f as *const F as *const ();
        }

        // a flat tree's first `n` workers are its first `n` roots; a clustered one runs them all
        let roots = match self.flat {
            true => &self.root_workers[..n],
            false => &self.root_workers[..],
        };
        let handles = self.inner.handles.get().unwrap();
        for &root in roots {
            self.inner.slots[root].go.store(new_gen, Ordering::Release);
            handles[root].unpark();
        }

        // Guard waits for workers and propagates panics on drop.
        let _guard = BarrierGuard {
            inner: &self.inner,
            roots,
            generation: new_gen,
        };

        // Main thread participates as worker n (workers are 0..n-1).
        f(n);
        // _guard drops here, waiting for root workers.
    }

    // Uniform, short work units take one slice per pool thread, so the cursor is touched once a thread.
    pub(crate) fn execute_static<F: Fn(std::ops::Range<usize>) + Sync>(
        &self,
        n_items: usize,
        f: F,
    ) {
        if n_items == 0 {
            return;
        }
        if IN_BARRIER_POOL.with(|f| f.get()) {
            f(0..n_items);
            return;
        }
        // the slices follow the pool's width, not the lease, so a kernel's result never depends on its workers
        let chunk = n_items.div_ceil(self.threads.len() + 1);
        let cursor = AtomicUsize::new(0);
        self.execute_on(self.active_workers(), |_| {
            loop {
                let start = cursor.fetch_add(chunk, Ordering::Relaxed);
                if start >= n_items {
                    break;
                }
                f(start..n_items.min(start + chunk));
            }
        });
    }

    // Static per-tid slices make every op wait for the slowest thread; a shared cursor
    // lets fast threads absorb a straggler's work instead of spinning at the barrier.
    /// Parks the idle workers now rather than after their spin, until the next job: for a caller about to run long
    /// work on other threads (a large matmul on rayon's), whose cores the spinning hyperthreads would share.
    pub fn rest(&self) {
        self.inner.rest.store(true, Ordering::Relaxed);
    }

    pub fn execute_chunked<F: Fn(std::ops::Range<usize>) + Sync>(&self, n_items: usize, f: F) {
        if n_items == 0 {
            return;
        }
        // nested use from a worker would deadlock on the call lock; run inline instead
        if IN_BARRIER_POOL.with(|f| f.get()) {
            f(0..n_items);
            return;
        }
        self.chunked_on(self.active_workers(), n_items, f);
    }

    fn chunked_on<F: Fn(std::ops::Range<usize>) + Sync>(
        &self,
        active: usize,
        n_items: usize,
        f: F,
    ) {
        // ~8 grabs per thread amortizes cursor contention while keeping tail imbalance small; sized by the pool's width,
        // not the lease, so the ranges (and any per-range reduction) are the same however many workers run
        let chunk = n_items.div_ceil((self.threads.len() + 1) * 8).max(1);
        let cursor = AtomicUsize::new(0);
        self.execute_on(active, |_| {
            loop {
                let start = cursor.fetch_add(chunk, Ordering::Relaxed);
                if start >= n_items {
                    break;
                }
                f(start..n_items.min(start + chunk));
            }
        });
    }
}

impl Drop for BarrierPool {
    fn drop(&mut self) {
        if self.threads.is_empty() {
            return;
        }
        self.inner.stop.store(true, Ordering::Relaxed);
        let new_gen = (self.call_lock.lock())
            .unwrap_or_else(PoisonError::into_inner)
            .wrapping_add(1);
        let handles = self.inner.handles.get();
        // Signal ALL slots and unpark them so parked workers wake immediately.
        for (i, slot) in self.inner.slots.iter().enumerate() {
            slot.go.store(new_gen, Ordering::Release);
            if let Some(hs) = handles {
                hs[i].unpark();
            }
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

// set once the process exits: model work stops at its next check and none starts, so no GPU call races the
// driver's own exit handlers
static EXITING: AtomicBool = AtomicBool::new(false);
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static EXIT_HANDLER: std::sync::Once = std::sync::Once::new();
// how long the exit handler waits for work in flight to stop before letting the exit go on
const EXIT_WAIT: std::time::Duration = std::time::Duration::from_secs(5);
const EXIT_POLL: std::time::Duration = std::time::Duration::from_millis(5);

/// Whether the process is exiting: a long loop of model work (windows, chunks) stops at its next step.
pub fn exiting() -> bool {
    EXITING.load(Ordering::Acquire)
}

/// One model forward in flight, counted until dropped, for the exit handler to wait on.
pub struct InFlight(#[allow(dead_code)] crate::cpu_fallback::ForwardScope);

impl InFlight {
    /// Counts a forward about to run. Once the process is exiting it starts none: the thread parks until the exit
    /// ends it.
    pub fn enter() -> Self {
        IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
        if exiting() {
            IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
            loop {
                std::thread::park();
            }
        }
        InFlight(crate::cpu_fallback::ForwardScope::enter())
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
    }
}

extern "C" fn stop_work_for_exit() {
    EXITING.store(true, Ordering::Release);
    let deadline = std::time::Instant::now() + EXIT_WAIT;
    while IN_FLIGHT.load(Ordering::Acquire) > 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(EXIT_POLL);
    }
}

/// Registers the exit handler that stops model work before the process exits. Call it once a device is open: exit
/// handlers run last-registered first, so it then runs ahead of the GPU driver's.
pub fn stop_work_at_exit() {
    EXIT_HANDLER.call_once(|| {
        // SAFETY: the handler only touches atomics and sleeps; registration failing leaves the exit as it was
        let _ = unsafe { libc::atexit(stop_work_for_exit) };
    });
}

static BARRIER_POOL: OnceLock<BarrierPool> = OnceLock::new();
static SMT_GEMM_POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
// what frees the allocator's idle memory on the calling thread, registered by the binary that chose the allocator
static IDLE_RELEASE: OnceLock<fn()> = OnceLock::new();

/// Registers what frees the global allocator's idle memory on the calling thread (mimalloc's `mi_collect`): the binary
/// that chose the allocator registers it, and [`release_idle_memory`] runs it on every CPU worker thread.
pub fn set_idle_release(release: fn()) {
    let _ = IDLE_RELEASE.set(release);
}

/// Runs the registered release (see [`set_idle_release`]) on this thread and every worker of the CPU pools that exist,
/// for an idle engine: an allocator keeps the pages each thread freed for that thread (a speech request's ~1 GB).
pub fn release_idle_memory() {
    let Some(&release) = IDLE_RELEASE.get() else {
        return;
    };
    release();
    rayon::broadcast(|_| release());
    for pool in [POOL.get(), SMT_GEMM_POOL.get().and_then(Option::as_ref)]
        .into_iter()
        .flatten()
    {
        pool.broadcast(|_| release());
    }
    if let Some(pool) = BARRIER_POOL.get() {
        pool.execute(|_| release());
    }
}

/// Persistent barrier pool
pub fn barrier_pool() -> &'static BarrierPool {
    BARRIER_POOL.get_or_init(|| BarrierPool::new(candle_num_threads().saturating_sub(1)))
}

/// Set to `0` to keep large f32 products on the physical cores' threads on a CPU with SMT.
pub const GEMM_SMT_ENV: &str = "INFERENCE_CPU_GEMM_SMT";

/// A pool of one thread per logical CPU for large f32 products, on a CPU with more logical CPUs than physical cores
/// and no `RAYON_NUM_THREADS`: gemm's microkernel leaves FMA slots a sibling thread fills (an i7-10700K's 7564 x 4096
/// x 1024 ran 356 -> 468 GFLOPS at 16 threads). Everything else keeps the physical cores.
pub fn smt_gemm_pool() -> Option<&'static rayon::ThreadPool> {
    SMT_GEMM_POOL
        .get_or_init(|| {
            let off = std::env::var(GEMM_SMT_ENV).is_ok_and(|v| v == "0")
                || std::env::var_os("RAYON_NUM_THREADS").is_some();
            let logical = std::thread::available_parallelism().map_or(1, usize::from);
            if off || logical <= get_num_threads() {
                return None;
            }
            rayon::ThreadPoolBuilder::new()
                .num_threads(logical)
                .thread_name(|i| format!("gemm-smt-{i}"))
                .build()
                .ok()
        })
        .as_ref()
}

pub fn with_threadpool<F: FnOnce() -> R + Send, R: Send>(f: F) -> R {
    candle_pool().install(f)
}

pub fn init_global_threadpool() {
    set_thread_affinity();
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(get_num_threads())
        .start_handler(|_| set_thread_affinity())
        .build_global();
}

// counting physical cores reads /proc and /sys, too slow for the per-op calls that ask
fn default_num_threads() -> usize {
    static DEFAULT: OnceLock<usize> = OnceLock::new();
    *DEFAULT.get_or_init(detect_num_threads)
}

fn detect_num_threads() -> usize {
    let physical = {
        #[cfg(target_os = "macos")]
        {
            perf_core_count().unwrap_or_else(num_cpus::get_physical)
        }
        #[cfg(target_os = "linux")]
        {
            linux_env_cpu_mask()
                .or_else(linux_preferred_cpus)
                .map(<[_]>::len)
                .unwrap_or_else(num_cpus::get_physical)
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            num_cpus::get_physical()
        }
    };
    physical.max(1) // safeguard against bad number
}

fn rayon_num_threads() -> usize {
    std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| usize::from_str(&s).ok())
        .filter(|nt| nt > &0)
        .unwrap_or_else(default_num_threads)
}

fn candle_num_threads() -> usize {
    std::env::var("CANDLE_NUM_THREADS")
        .ok()
        .and_then(|s| usize::from_str(&s).ok())
        .filter(|nt| nt > &0)
        .unwrap_or_else(rayon_num_threads)
}

pub fn get_num_threads() -> usize {
    // Respond to the same environment variable as rayon.
    rayon_num_threads()
}

/// On Apple Silicon: P-core count via `hw.perflevel0.logicalcpu`.
/// Returns None on Intel Macs (key absent) or on error.
#[cfg(target_os = "macos")]
fn perf_core_count() -> Option<usize> {
    use std::os::raw::c_void;
    let mut count: u32 = 0;
    let mut size = std::mem::size_of::<u32>();
    let ret = unsafe {
        libc::sysctlbyname(
            c"hw.perflevel0.logicalcpu".as_ptr().cast(),
            &mut count as *mut u32 as *mut c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (ret == 0 && count > 0).then_some(count as usize)
}

#[cfg(target_os = "linux")]
fn linux_preferred_cpus() -> Option<&'static [usize]> {
    static CPUS: OnceLock<Option<Vec<usize>>> = OnceLock::new();
    CPUS.get_or_init(linux_detect_preferred_cpus).as_deref()
}

#[cfg(target_os = "linux")]
fn linux_env_cpu_mask() -> Option<&'static [usize]> {
    static CPUS: OnceLock<Option<Vec<usize>>> = OnceLock::new();
    CPUS.get_or_init(|| {
        std::env::var("CANDLE_CPU_MASK")
            .ok()
            .and_then(|mask| linux_parse_cpu_list(&mask))
    })
    .as_deref()
}

#[cfg(target_os = "linux")]
fn linux_affinity_enabled() -> bool {
    std::env::var("CANDLE_CPU_AFFINITY")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(false)
}

#[cfg(target_os = "linux")]
fn linux_affinity_cpus() -> Option<&'static [usize]> {
    linux_env_cpu_mask().or_else(|| {
        linux_affinity_enabled()
            .then(linux_preferred_cpus)
            .flatten()
    })
}

#[cfg(target_os = "linux")]
fn linux_parse_cpu_list(mask: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in mask
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
    {
        let (start, end) = if let Some((start, end)) = part.split_once('-') {
            let start = start.trim().parse::<usize>().ok()?;
            let end = end.trim().parse::<usize>().ok()?;
            (start, end)
        } else {
            let cpu = part.parse::<usize>().ok()?;
            (cpu, cpu)
        };
        if start > end {
            return None;
        }
        cpus.extend(start..=end);
    }
    cpus.sort_unstable();
    cpus.dedup();
    (!cpus.is_empty()).then_some(cpus)
}

#[cfg(target_os = "linux")]
fn linux_detect_preferred_cpus() -> Option<Vec<usize>> {
    struct Cpu {
        idx: usize,
        capacity: usize,
    }

    let mut cpus = Vec::new();
    for entry in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        let cpu_name = entry.file_name();
        let cpu_name = cpu_name.to_str()?;
        let Some(idx) = cpu_name
            .strip_prefix("cpu")
            .and_then(|idx| idx.parse::<usize>().ok())
        else {
            continue;
        };
        let path = entry.path();
        let capacity = std::fs::read_to_string(path.join("cpu_capacity"))
            .ok()?
            .trim()
            .parse::<usize>()
            .ok()?;
        cpus.push(Cpu { idx, capacity });
    }
    if cpus.len() < 2 {
        return None;
    }
    let min = cpus.iter().map(|cpu| cpu.capacity).min()?;
    let max = cpus.iter().map(|cpu| cpu.capacity).max()?;
    if max == 0 || min * 10 >= max * 9 {
        return None;
    }
    let total_cpus = cpus.len();
    let mut preferred = cpus
        .iter()
        .filter(|cpu| cpu.capacity * 10 >= max * 9)
        .map(|cpu| cpu.idx)
        .collect::<Vec<_>>();
    preferred.sort_unstable();
    (preferred.len() < total_cpus).then_some(preferred)
}

static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();

pub(crate) fn candle_pool() -> &'static rayon::ThreadPool {
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(get_num_threads())
            .start_handler(|_| set_thread_affinity())
            .build()
            .expect("failed to build candle rayon threadpool")
    })
}

#[cfg(target_os = "macos")]
/// Elevate the thread QoS so macOS prefers running on Performance (P) cores.
pub fn set_thread_affinity() {
    use libc::{pthread_set_qos_class_self_np, qos_class_t::QOS_CLASS_USER_INTERACTIVE};
    unsafe {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

#[cfg(not(target_os = "macos"))]
#[inline(always)]
pub fn set_thread_affinity() {
    #[cfg(target_os = "linux")]
    if let Some(cpus) = linux_affinity_cpus() {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            for &cpu in cpus {
                libc::CPU_SET(cpu, &mut set);
            }
            let _ = libc::pthread_setaffinity_np(
                libc::pthread_self(),
                std::mem::size_of::<libc::cpu_set_t>(),
                &set,
            );
        }
    }
}

pub fn cuda_is_available() -> bool {
    cfg!(feature = "cuda")
}

pub fn with_avx() -> bool {
    crate::cpu::features::get().avx2
}

pub fn with_neon() -> bool {
    crate::cpu::features::get().neon
}

pub fn with_f16c() -> bool {
    crate::cpu::features::get().f16c
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::linux_parse_cpu_list;

    #[test]
    fn parses_cpu_list() {
        assert_eq!(
            linux_parse_cpu_list("5-9,15,17-19"),
            Some(vec![5, 6, 7, 8, 9, 15, 17, 18, 19])
        );
        assert_eq!(linux_parse_cpu_list(" 3 , 1-2,2 "), Some(vec![1, 2, 3]));
    }

    #[test]
    fn rejects_invalid_cpu_list() {
        assert_eq!(linux_parse_cpu_list(""), None);
        assert_eq!(linux_parse_cpu_list("9-5"), None);
        assert_eq!(linux_parse_cpu_list("5,a"), None);
    }
}

#[cfg(test)]
mod barrier_pool_tests {
    use super::*;

    #[test]
    fn an_op_that_panics_leaves_the_pool_to_the_next() {
        let pool = BarrierPool::new(2);
        let op = std::panic::AssertUnwindSafe(|| pool.execute_on(2, |id| assert_ne!(id, 0)));
        assert!(std::panic::catch_unwind(op).is_err());
        let ran = AtomicUsize::new(0);
        pool.execute_on(2, |_| {
            ran.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ran.into_inner(), 3);
    }

    // a kernel that reduces per range must see the same ranges whatever the lease grants
    #[test]
    fn the_chunked_ranges_do_not_follow_the_workers() {
        let pool = BarrierPool::new(3);
        let ranges = |active| {
            let seen = Mutex::new(Vec::new());
            pool.chunked_on(active, 100, |range| seen.lock().unwrap().push(range));
            let mut seen = seen.into_inner().unwrap();
            seen.sort_by_key(|range| range.start);
            seen
        };
        let all = ranges(3);
        assert_eq!(all.first().map(|r| r.start), Some(0));
        assert_eq!(all.last().map(|r| r.end), Some(100));
        for active in 0..3 {
            assert_eq!(ranges(active), all);
        }
    }
}

#[cfg(test)]
mod idle_release_tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static RELEASES: AtomicUsize = AtomicUsize::new(0);

    fn count() {
        RELEASES.fetch_add(1, Ordering::Relaxed);
    }

    // the registered release runs on the caller and on the workers of the pools that exist (rayon's at least one)
    #[test]
    fn an_idle_release_reaches_the_worker_threads() {
        super::set_idle_release(count);
        super::release_idle_memory();
        assert!(RELEASES.load(Ordering::Relaxed) >= 2);
    }
}
