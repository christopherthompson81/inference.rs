use std::sync::Arc;

use ash::vk;

use crate::{
    Buffer, Device, Error, Pipeline, PipelineCache, PipelineSpec, Recorder, Result, Timer,
};

mod shaders {
    include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
}

const WORKGROUP: u32 = 256;
// grid-stride workgroups for the bandwidth kernels: enough to fill any device, few enough to keep loops long
const STREAM_GROUPS: u32 = 8192;
const COPY_BYTES: usize = 128 << 20;
const READ_BYTES: usize = 256 << 20;
const FMA_GROUPS: u32 = 4096;
const FMA_ITERATIONS: u32 = 1024;
// independent vec4 chains per thread in fma.comp, two operations a multiply-add
const FMA_FLOPS_PER_ITERATION: f64 = (16 * 4 * 2) as f64;
const ROOFLINE_WARMUP: usize = 2;
const ROOFLINE_REPS: usize = 10;
const FLOOR_WARMUP: usize = 16;
// FMA dispatches (~4 ms each on a 3090) a warm-up step submits
const SPIN_DISPATCHES: usize = 4;
// the longest a warm-up waits for the clocks (a 3090 out of idle took 0.5-2.2 s), and how long it runs without telemetry
const WARM_UP_LIMIT: std::time::Duration = std::time::Duration::from_secs(5);
const WARM_UP_BLIND: std::time::Duration = std::time::Duration::from_millis(500);
// a sum the inputs never make, so the read and FMA kernels keep their work without writing
const NEVER: u32 = 0xdead_beef;

/// The device's measured peaks, against which a kernel's achieved rate is read.
#[derive(Clone, Copy, Debug)]
pub struct Roofline {
    /// Bytes read plus written per second by a plain copy, in GB/s.
    pub copy_gbps: f64,
    /// Bytes read per second, in GB/s.
    pub read_gbps: f64,
    /// f32 multiply-adds, as two operations each, in TFLOP/s.
    pub fma_tflops: f64,
}

/// One timing: GPU nanoseconds, barriers and commands a repetition.
#[derive(Clone, Debug)]
pub struct Sample {
    pub ns: f64,
    pub barriers: f64,
    /// Of `barriers`, those within one repetition (its own steps' dependencies); the rest order a repetition after the
    /// one before.
    pub barriers_within: f64,
    pub commands: f64,
    /// The pipelines the repetitions dispatched, with their statistics (empty unless [`crate::STATISTICS_ENV`] is set).
    pub pipelines: Vec<crate::PipelineStatistics>,
}

/// Measuring on one device: GPU time per repetition of recorded work, the per-dispatch floor beneath it, and the
/// device's roofline, from built-in kernels.
// Bench::check_matrix_shape's kernel and its buffers (A, B, C)
const SHAPE_SOURCE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/shaders/checks/matrix_shape.comp"
);
const SHAPE_BINDINGS: usize = 3;

/// The operand types [`Bench::check_matrix_shape`] multiplies: int8 into int32, or f16 into f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixOperands {
    Int8,
    F16,
}

impl MatrixOperands {
    // the operands' and the accumulator's component types
    fn types(self) -> (vk::ComponentTypeKHR, vk::ComponentTypeKHR) {
        match self {
            Self::Int8 => (vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32),
            Self::F16 => (vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32),
        }
    }
}

/// What [`Bench::check_matrix_shape`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShapeCheck {
    /// The driver lists the shape, and it multiplies correctly.
    Listed,
    /// The driver does not list it, yet it builds and multiplies correctly.
    Unlisted,
    /// It does not build or multiplies wrongly: why.
    Fails(String),
}

// an integer of magnitude below 2048 as f16 bits (exact)
fn small_int_f16(v: i32) -> u16 {
    if v == 0 {
        return 0;
    }
    let sign = if v < 0 { 0x8000 } else { 0 };
    let a = v.unsigned_abs();
    let e = 31 - a.leading_zeros();
    let mantissa = (a - (1 << e)) << (10 - e);
    (sign | ((e + 15) << 10) | mantissa) as u16
}

pub struct Bench {
    device: Arc<Device>,
    timer: Timer,
    empty: Pipeline,
    copy: Pipeline,
    read: Pipeline,
    fma: Pipeline,
    // variants built by `pipeline`, destroyed with the bench
    variants: std::sync::Mutex<Vec<Arc<Pipeline>>>,
    // measured once, on first use
    roofline: std::sync::OnceLock<Roofline>,
    // what the warm-up's FMA kernel binds (written only on a sum it never makes)
    spin_out: Arc<Buffer>,
}

/// Where [`compile`] finds `glslc`: this variable, else `glslc` on the path.
pub const GLSLC_ENV: &str = "GLSLC";

/// The Vulkan version a GLSL kernel compiles for: 1.2 (SPIR-V 1.5) by default, 1.3 (SPIR-V 1.6) for the extensions
/// only it carries (NV_cooperative_matrix2 among them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Target {
    #[default]
    Vulkan12,
    Vulkan13,
}

impl Target {
    fn glslc_arg(self) -> &'static str {
        match self {
            Self::Vulkan12 => "--target-env=vulkan1.2",
            Self::Vulkan13 => "--target-env=vulkan1.3",
        }
    }
}

/// Where [`compile`] finds `slangc` for a `.slang` source: this variable, else `slangc` on the path.
pub const SLANGC_ENV: &str = "SLANGC";
// SPIR-V 1.5, as Vulkan 1.2 takes it
const SLANG_PROFILE: &str = "spirv_1_5";

/// `source` compiled to SPIR-V now, by `slangc` for a `.slang` file and `glslc` otherwise, with `defines`
/// (`NAME=VALUE`, or `NAME` where the value is empty) and the source's directory on the include path: a kernel variant
/// for [`Bench::pipeline`] without rebuilding.
pub fn compile(source: &std::path::Path, defines: &[(&str, &str)]) -> Result<Vec<u8>> {
    compile_for(source, defines, Target::default())
}

/// [`compile`] for `target` (a `.slang` source keeps its own profile).
pub fn compile_for(
    source: &std::path::Path,
    defines: &[(&str, &str)],
    target: Target,
) -> Result<Vec<u8>> {
    let slang = source.extension().is_some_and(|ext| ext == "slang");
    let (env, default) = if slang {
        (SLANGC_ENV, "slangc")
    } else {
        (GLSLC_ENV, "glslc")
    };
    let compiler = std::env::var(env).unwrap_or_else(|_| default.into());
    let mut command = std::process::Command::new(&compiler);
    // slangc writes no SPIR-V to stdout, so a file it is
    let spv = std::env::temp_dir().join(format!(
        "vulkan-kit-{}-{}.spv",
        std::process::id(),
        NEXT_COMPILE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    if slang {
        command.args([
            "-target",
            "spirv",
            "-profile",
            SLANG_PROFILE,
            "-entry",
            "main",
            "-stage",
            "compute",
            "-O3",
        ]);
    } else {
        command.args([target.glslc_arg(), "-O", "-Werror"]);
    }
    if let Some(dir) = source.parent() {
        command.arg("-I").arg(dir);
    }
    for (name, value) in defines {
        command.arg(if value.is_empty() {
            format!("-D{name}")
        } else {
            format!("-D{name}={value}")
        });
    }
    let out = command
        .arg(source)
        .arg("-o")
        .arg(&spv)
        .output()
        .map_err(|err| Error::Invalid(format!("{compiler}: {err}")))?;
    let read = std::fs::read(&spv);
    let _ = std::fs::remove_file(&spv);
    if !out.status.success() {
        return Err(Error::Invalid(format!(
            "{compiler} on {} with {defines:?}: {}",
            source.display(),
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    read.map_err(|err| Error::Invalid(format!("{compiler} wrote no SPIR-V: {err}")))
}

static NEXT_COMPILE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Bench {
    pub fn new(device: &Arc<Device>) -> Result<Self> {
        let cache = PipelineCache::open(device)?;
        let built = cache.build_all(
            device,
            &[
                PipelineSpec::new(shaders::EMPTY, 1, 0, "bench_empty"),
                PipelineSpec::new(shaders::COPY, 2, 4, "bench_copy"),
                PipelineSpec::new(shaders::READ, 2, 8, "bench_read"),
                PipelineSpec::new(shaders::FMA, 1, 8, "bench_fma"),
            ],
        );
        cache.finish(device);
        let [empty, copy, read, fma]: [Pipeline; 4] = built?
            .try_into()
            .unwrap_or_else(|_| unreachable!("a pipeline a spec"));
        Ok(Self {
            device: device.clone(),
            timer: Timer::new(device, 2)?,
            empty,
            copy,
            read,
            fma,
            variants: std::sync::Mutex::default(),
            roofline: std::sync::OnceLock::new(),
            spin_out: Arc::new(Buffer::new(
                device,
                FMA_GROUPS as usize * WORKGROUP as usize * 4,
            )?),
        })
    }

    /// A pipeline from `spirv` (as [`compile`] gives it) over `bindings` storage buffers and `push_bytes` of push
    /// constants, destroyed with the bench. Its SPIR-V and name live as long as the process: variants are few.
    pub fn pipeline(
        &self,
        spirv: Vec<u8>,
        bindings: usize,
        push_bytes: u32,
        name: impl Into<String>,
    ) -> Result<Arc<Pipeline>> {
        let spirv: &'static [u8] = Box::leak(spirv.into_boxed_slice());
        let name: &'static str = Box::leak(name.into().into_boxed_str());
        let cache = PipelineCache::open(&self.device)?;
        let built = cache.build_all(
            &self.device,
            &[PipelineSpec::new(spirv, bindings, push_bytes, name)],
        );
        cache.finish(&self.device);
        let pipeline = Arc::new(built?.pop().expect("a pipeline a spec"));
        self.variants
            .lock()
            .expect("variant list lock")
            .push(pipeline.clone());
        Ok(pipeline)
    }

    /// Whether one subgroup multiplies `m x k` by `k x n` matrices of `operands` correctly, and whether the driver lists
    /// that shape: a driver's compiler may take shapes it does not list (outside the spec, so worth checking again after
    /// a driver update). A shape the driver cannot build may also crash it; run unlisted shapes in a process of their
    /// own.
    pub fn check_matrix_shape(
        &self,
        operands: MatrixOperands,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<ShapeCheck> {
        let features = self.device.features();
        if !features.cooperative_matrix {
            return Ok(ShapeCheck::Fails("no cooperative matrices".into()));
        }
        if operands == MatrixOperands::Int8 && !features.shader_int8 {
            return Ok(ShapeCheck::Fails("no int8 shader arithmetic".into()));
        }
        let (operand, accumulator) = operands.types();
        let listed = self.device.cooperative_matrix_shapes().iter().any(|p| {
            (p.m, p.n, p.k) == (m, n, k)
                && (p.a, p.b) == (operand, operand)
                && (p.c, p.result) == (accumulator, accumulator)
                && p.scope == vk::ScopeKHR::SUBGROUP
        });
        let source = std::path::Path::new(SHAPE_SOURCE);
        let (m_s, n_s, k_s) = (m.to_string(), n.to_string(), k.to_string());
        let subgroup = self.device.subgroup_size().to_string();
        let mut defines = vec![
            ("M", m_s.as_str()),
            ("N", n_s.as_str()),
            ("K", k_s.as_str()),
        ];
        defines.push(("SUBGROUP", subgroup.as_str()));
        if operands == MatrixOperands::Int8 {
            defines.push(("INT8", ""));
        }
        let spirv = match compile(source, &defines) {
            Ok(spirv) => spirv,
            Err(err) => return Ok(ShapeCheck::Fails(format!("compile: {err}"))),
        };
        let name = format!("{operands:?} {m}x{n}x{k}");
        let pipeline = match self.pipeline(spirv, SHAPE_BINDINGS, 0, name) {
            Ok(pipeline) => pipeline,
            Err(err) => return Ok(ShapeCheck::Fails(format!("pipeline: {err}"))),
        };
        let (m, n, k) = (m as usize, n as usize, k as usize);
        // small integers, exact as int8 and f16 and in their sums
        let a: Vec<i32> = (0..m * k).map(|i| (i * 7 + 3) as i32 % 15 - 7).collect();
        let b: Vec<i32> = (0..k * n).map(|i| (i * 5 + 1) as i32 % 13 - 6).collect();
        let pack = |values: &[i32]| -> Vec<u8> {
            match operands {
                MatrixOperands::Int8 => values.iter().map(|&v| v as i8 as u8).collect(),
                MatrixOperands::F16 => values
                    .iter()
                    .flat_map(|&v| small_int_f16(v).to_le_bytes())
                    .collect(),
            }
        };
        let (a_buf, b_buf) = (
            Buffer::with_bytes(&self.device, &pack(&a))?,
            Buffer::with_bytes(&self.device, &pack(&b))?,
        );
        let c_buf = Buffer::new(&self.device, m * n * 4)?;
        self.device.submit(|r| {
            pipeline.dispatch(
                r,
                &[a_buf.buffer, b_buf.buffer, c_buf.buffer],
                &[],
                [1, 1, 1],
            );
            Ok(())
        })?;
        let mut out = vec![0u8; m * n * 4];
        c_buf.read_into(&mut out)?;
        let got: Vec<i64> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&word| match operands {
                MatrixOperands::Int8 => i64::from(i32::from_le_bytes(word)),
                MatrixOperands::F16 => f32::from_le_bytes(word) as i64,
            })
            .collect();
        let want = |r: usize, c: usize| -> i64 {
            (0..k).map(|j| i64::from(a[r * k + j] * b[j * n + c])).sum()
        };
        let wrong: Vec<(usize, usize)> = (0..m * n)
            .map(|i| (i / n, i % n))
            .filter(|&(r, c)| got[r * n + c] != want(r, c))
            .collect();
        if let Some(&(r, c)) = wrong.first() {
            return Ok(ShapeCheck::Fails(format!(
                "wrong: {} of {} products, first ({r}, {c}): {} for {}",
                wrong.len(),
                m * n,
                got[r * n + c],
                want(r, c)
            )));
        }
        Ok(if listed {
            ShapeCheck::Listed
        } else {
            ShapeCheck::Unlisted
        })
    }

    /// Runs work until the GPU's clocks leave their idle state (by `telemetry`, up to a few seconds), or for half a
    /// second where it cannot tell; true where the clocks were seen to rise.
    pub fn warm_up(&self, telemetry: &crate::Telemetry) -> Result<bool> {
        let start = std::time::Instant::now();
        loop {
            self.device.submit(|r| {
                for _ in 0..SPIN_DISPATCHES {
                    let push = [FMA_ITERATIONS, NEVER];
                    self.fma.dispatch(
                        r,
                        &[self.spin_out.buffer],
                        &push_bytes(&push),
                        [FMA_GROUPS, 1, 1],
                    );
                }
                r.retain(self.spin_out.clone());
                Ok(())
            })?;
            match telemetry.sample() {
                Some(state) if state.problem().is_none() => return Ok(true),
                Some(_) if start.elapsed() < WARM_UP_LIMIT => {}
                Some(_) => return Ok(false),
                None if start.elapsed() < WARM_UP_BLIND => {}
                None => return Ok(false),
            }
        }
    }

    /// The device it measures.
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// GPU nanoseconds per repetition of what `rep` records (called with the repetition's index, to rotate inputs
    /// past the caches), over `reps` repetitions after `warmup` more, all in one command buffer on this thread's
    /// stream. The dispatches' own hazards decide the barriers between repetitions, as in real work.
    pub fn time(
        &self,
        warmup: usize,
        reps: usize,
        mut rep: impl FnMut(&Recorder<'_>, usize) -> Result<()>,
    ) -> Result<f64> {
        Ok(self.sample(warmup, reps, &mut rep)?.ns)
    }

    /// [`Self::time`], with the barriers and commands a repetition records.
    pub fn sample(
        &self,
        warmup: usize,
        reps: usize,
        rep: &mut dyn FnMut(&Recorder<'_>, usize) -> Result<()>,
    ) -> Result<Sample> {
        let counts = self.device.record(|r| {
            r.reset_timer(&self.timer);
            for i in 0..warmup {
                rep(r, i)?;
            }
            // one more, untimed, after everything before it settled: its barriers are the ones within a repetition
            r.full_barrier();
            let settled = r.barriers();
            rep(r, warmup + reps)?;
            let within = r.barriers() - settled;
            r.mark(&self.timer, 0);
            let start = (r.barriers(), r.commands());
            for i in 0..reps {
                rep(r, warmup + i)?;
            }
            let end = (r.barriers(), r.commands());
            r.mark(&self.timer, 1);
            // the warmups dispatch what the reps do, so every pipeline noted is the reps'
            let pipelines = r.pipelines();
            Ok((end.0 - start.0, end.1 - start.1, pipelines, within))
        })?;
        self.device.synchronize()?;
        let per = reps.max(1) as f64;
        Ok(Sample {
            ns: self.timer.read()?[1] / per,
            barriers: counts.0 as f64 / per,
            barriers_within: counts.3 as f64,
            commands: counts.1 as f64 / per,
            pipelines: counts.2,
        })
    }

    /// GPU nanoseconds a dispatch costs where it does nothing and each waits for the last on a barrier: what a
    /// dependent chain of dispatches pays beside its kernels' work.
    pub fn floor(&self, reps: usize) -> Result<f64> {
        let out = Arc::new(Buffer::new(&self.device, 4)?);
        let ns = self.time(FLOOR_WARMUP, reps, |r, _| {
            self.empty.dispatch(r, &[out.buffer], &[], [1, 1, 1]);
            Ok(())
        })?;
        Ok(ns)
    }

    /// The device's copy and read bandwidth and FMA rate, measured on buffers far past its caches.
    pub fn roofline(&self) -> Result<Roofline> {
        if let Some(roofline) = self.roofline.get() {
            return Ok(*roofline);
        }
        self.warm_up(&crate::Telemetry::new(&self.device))?;
        let measured = self.measure_roofline()?;
        Ok(*self.roofline.get_or_init(|| measured))
    }

    fn measure_roofline(&self) -> Result<Roofline> {
        let src = Arc::new(Buffer::new(&self.device, READ_BYTES)?);
        let dst = Arc::new(Buffer::new(&self.device, COPY_BYTES)?);
        let words = |bytes: usize| (bytes / 16) as u32;
        let copy_ns = self.time(ROOFLINE_WARMUP, ROOFLINE_REPS, |r, _| {
            let count = words(COPY_BYTES);
            self.copy.dispatch(
                r,
                &[src.buffer, dst.buffer],
                &count.to_ne_bytes(),
                [STREAM_GROUPS, 1, 1],
            );
            Ok(())
        })?;
        let read_ns = self.time(ROOFLINE_WARMUP, ROOFLINE_REPS, |r, _| {
            let push = [words(READ_BYTES), NEVER];
            self.read.dispatch(
                r,
                &[src.buffer, dst.buffer],
                &push_bytes(&push),
                [STREAM_GROUPS, 1, 1],
            );
            Ok(())
        })?;
        let fma_ns = self.time(ROOFLINE_WARMUP, ROOFLINE_REPS, |r, _| {
            let push = [FMA_ITERATIONS, f32::from_bits(NEVER).to_bits()];
            self.fma
                .dispatch(r, &[dst.buffer], &push_bytes(&push), [FMA_GROUPS, 1, 1]);
            Ok(())
        })?;
        drop((src, dst));
        let threads = f64::from(FMA_GROUPS * WORKGROUP);
        Ok(Roofline {
            copy_gbps: 2.0 * COPY_BYTES as f64 / copy_ns,
            read_gbps: READ_BYTES as f64 / read_ns,
            fma_tflops: threads * f64::from(FMA_ITERATIONS) * FMA_FLOPS_PER_ITERATION
                / fma_ns
                / 1e3,
        })
    }
}

fn push_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_ne_bytes()).collect()
}

impl Drop for Bench {
    fn drop(&mut self) {
        if self.device.is_shut() {
            return;
        }
        // the pipelines' last dispatches finish first
        let _ = self.device.synchronize_all();
        // SAFETY: the device is idle, and nothing dispatches these again
        unsafe {
            for pipeline in [&self.empty, &self.copy, &self.read, &self.fma] {
                pipeline.destroy(self.device.raw());
            }
            for pipeline in self.variants.get_mut().expect("variant list lock").iter() {
                pipeline.destroy(self.device.raw());
            }
        }
    }
}

#[cfg(all(test, feature = "device-tests"))]
mod tests {
    use super::*;
    use crate::{Compare, Executable, Variant};

    // an extension only Vulkan 1.3's SPIR-V carries compiles for that target and fails the default
    #[test]
    fn a_kernel_compiles_for_the_target_its_extensions_need() {
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("shaders/tests/needs_vulkan13.comp");
        assert!(compile(&source, &[]).is_err());
        let spirv = compile_for(&source, &[], Target::Vulkan13).expect("compiles for Vulkan 1.3");
        assert_eq!(spirv[..4], [0x03, 0x02, 0x23, 0x07]);
    }

    // the matrix shapes a kernel may be written for differ by vendor and driver; prints them for the device at hand
    #[test]
    fn cooperative_matrix_shapes_are_listed() -> Result<()> {
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let shapes = device.cooperative_matrix_shapes();
        eprintln!(
            "{}: {} cooperative-matrix shapes",
            device.device_name(),
            shapes.len()
        );
        for p in &shapes {
            eprintln!(
                "  {}x{}x{} {:?} x {:?} + {:?} -> {:?} {:?}",
                p.m, p.n, p.k, p.a, p.b, p.c, p.result, p.scope
            );
        }
        if device.features().cooperative_matrix {
            assert!(!shapes.is_empty());
        }
        Ok(())
    }

    // every shape the driver lists multiplies correctly through the check (its ground truth), then candidates it does
    // not list are tried: Ampere's int8 MMA takes k = 16, which NVIDIA's Vulkan driver lists only at k = 32
    #[test]
    fn listed_matrix_shapes_check_out_and_unlisted_ones_are_tried() -> Result<()> {
        const UNLISTED: [(MatrixOperands, u32, u32, u32); 3] = [
            (MatrixOperands::Int8, 16, 8, 16),
            (MatrixOperands::Int8, 16, 16, 16),
            (MatrixOperands::F16, 16, 8, 32),
        ];
        let options = crate::Options {
            cooperative_matrix: Some(32),
            cooperative_matrix2: true,
            ..Default::default()
        };
        let device = match Device::open(0, &options) {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        if !device.features().cooperative_matrix {
            eprintln!("skipping: no cooperative matrices");
            return Ok(());
        }
        let bench = Bench::new(&device)?;
        let mut tried = vec![];
        for p in device.cooperative_matrix_shapes() {
            let operands = match (p.a, p.b, p.c, p.result, p.scope) {
                (
                    vk::ComponentTypeKHR::SINT8,
                    vk::ComponentTypeKHR::SINT8,
                    c,
                    r,
                    vk::ScopeKHR::SUBGROUP,
                ) if c == vk::ComponentTypeKHR::SINT32
                    && r == c
                    && device.features().shader_int8 =>
                {
                    MatrixOperands::Int8
                }
                (
                    vk::ComponentTypeKHR::FLOAT16,
                    vk::ComponentTypeKHR::FLOAT16,
                    c,
                    r,
                    vk::ScopeKHR::SUBGROUP,
                ) if c == vk::ComponentTypeKHR::FLOAT32 && r == c => MatrixOperands::F16,
                _ => continue,
            };
            let check = bench.check_matrix_shape(operands, p.m, p.n, p.k)?;
            assert_eq!(
                check,
                ShapeCheck::Listed,
                "{operands:?} {}x{}x{}",
                p.m,
                p.n,
                p.k
            );
            tried.push((operands, p.m, p.n, p.k));
        }
        eprintln!(
            "{}: {} listed shapes check out",
            device.device_name(),
            tried.len()
        );
        for (operands, m, n, k) in UNLISTED.into_iter().filter(|s| !tried.contains(s)) {
            let check = bench.check_matrix_shape(operands, m, n, k)?;
            eprintln!("  {operands:?} {m}x{n}x{k}: {check:?}");
        }
        for f in device.cooperative_matrix_flexible_shapes() {
            eprintln!(
                "  flexible {}x{}x{} granules {:?} x {:?} + {:?} -> {:?} {:?} ({} invocations{})",
                f.m_granularity,
                f.n_granularity,
                f.k_granularity,
                f.a,
                f.b,
                f.c,
                f.result,
                f.scope,
                f.workgroup_invocations,
                if f.saturating { ", saturating" } else { "" }
            );
        }
        Ok(())
    }

    // under PROFILE_ENV the host's reads and writes of device memory are counted, and a copy is a row of its own rather
    // than time charged to the next dispatch
    #[test]
    fn a_profile_counts_host_transfers_and_times_copies_apart() -> Result<()> {
        const BYTES: usize = 1 << 20;
        // SAFETY: nextest runs each test in a process of its own, and nothing else reads the environment here
        unsafe { std::env::set_var(crate::PROFILE_ENV, "1") };
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let mut buffer = Buffer::new(&device, BYTES)?;
        buffer.write(0, &vec![7u8; BYTES])?;
        let back = buffer.read()?;
        assert!(back.iter().all(|&b| b == 7));
        let [(read, reads, largest_read), (uploaded, uploads, _)] = crate::stream::take_transfers();
        assert!(
            read >= BYTES as u64 && largest_read >= BYTES as u64,
            "{read} bytes in {reads}"
        );
        assert!(
            uploaded >= BYTES as u64 && uploads >= 1,
            "{uploaded} bytes in {uploads}"
        );
        if !buffer.is_mapped() {
            let rows = device.take_profile()?;
            assert!(
                rows.iter()
                    .any(|&(name, count, _)| name == "copy" && count >= 2),
                "{rows:?}"
            );
        }
        Ok(())
    }

    // under STATISTICS_ENV a timing names the pipelines it dispatched, with the driver's statistics where it gives them
    #[test]
    fn statistics_follow_the_pipelines_a_timing_dispatched() -> Result<()> {
        // SAFETY: nextest runs each test in a process of its own, and nothing else reads the environment here
        unsafe { std::env::set_var(crate::STATISTICS_ENV, "1") };
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        if !device.features().statistics {
            eprintln!("skipping: the driver reports no pipeline statistics");
            return Ok(());
        }
        let bench = Bench::new(&device)?;
        let out = Arc::new(Buffer::new(&device, 4)?);
        let sample = bench.sample(1, 4, &mut |r, _| {
            bench.empty.dispatch(r, &[out.buffer], &[], [1, 1, 1]);
            r.retain(out.clone());
            Ok(())
        })?;
        let names: Vec<&str> = sample.pipelines.iter().map(|(name, _)| *name).collect();
        assert_eq!(names, ["bench_empty"]);
        let summary = sample.pipelines[0].1.first().map(Executable::summary);
        eprintln!("bench_empty: {summary:?}");
        assert!(summary.is_some_and(|s| !s.is_empty()));
        Ok(())
    }

    // Run 70 of the Qwen4 speed log through the kit: host-to-device copies (as staging uncached experts does) running
    // beside a memory-bound and a compute-bound kernel, on another compute queue and on the transfer queue, against
    // the kernels alone; alternated rounds
    #[test]
    #[ignore = "benchmark"]
    fn replay_copies_beside_kernels() -> Result<()> {
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const STAGED_BYTES: usize = 64 << 20;
        const ROUNDS: usize = 3;
        const REPS: usize = 40;
        if device.streams() < 2 {
            eprintln!("skipping: one compute queue");
            return Ok(());
        }
        let bench = Bench::new(&device)?;
        let host = Arc::new(Buffer::host(&device, STAGED_BYTES)?);
        let staged = Arc::new(Buffer::new(&device, STAGED_BYTES)?);
        let src = Arc::new(Buffer::new(&device, READ_BYTES)?);
        let sink = Arc::new(Buffer::new(&device, COPY_BYTES)?);
        let read = |r: &Recorder<'_>, _| {
            bench.read.dispatch(
                r,
                &[src.buffer, sink.buffer],
                &push_bytes(&[(READ_BYTES / 16) as u32, NEVER]),
                [STREAM_GROUPS, 1, 1],
            );
            r.retain(src.clone());
            r.retain(sink.clone());
            Ok(())
        };
        let fma = |r: &Recorder<'_>, _| {
            bench.fma.dispatch(
                r,
                &[sink.buffer],
                &push_bytes(&[FMA_ITERATIONS, NEVER]),
                [FMA_GROUPS, 1, 1],
            );
            r.retain(sink.clone());
            Ok(())
        };
        // copies on `transfer` (else another compute queue) until `stop`, the copies' GB/s returned
        let copying = |transfer: bool, stop: &std::sync::atomic::AtomicBool| -> Result<f64> {
            let _scope = if transfer {
                device.transfer_scope(1)
            } else {
                device.stream_scope(1)
            };
            let (start, mut bytes) = (std::time::Instant::now(), 0usize);
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                device.submit(|r| {
                    r.copy(host.buffer, 0, staged.buffer, 0, STAGED_BYTES as u64);
                    r.retain(host.clone());
                    r.retain(staged.clone());
                    Ok(())
                })?;
                bytes += STAGED_BYTES;
            }
            Ok(bytes as f64 / start.elapsed().as_secs_f64() / 1e9)
        };
        type Kernel<'k> = &'k dyn Fn(&Recorder<'_>, usize) -> Result<()>;
        let kernels: [(&str, Kernel<'_>); 2] = [("read 256 MB", &read), ("fma", &fma)];
        for (name, kernel) in kernels {
            let mut times = [const { Vec::new() }; 3];
            let mut copy_gbps = [0.0; 3];
            for round in 0..ROUNDS {
                for mode in 0..3 {
                    let mode = if round % 2 == 0 { mode } else { 2 - mode };
                    let stop = std::sync::atomic::AtomicBool::new(false);
                    let (ns, gbps) = std::thread::scope(|scope| -> Result<(f64, f64)> {
                        let background =
                            (mode > 0).then(|| scope.spawn(|| copying(mode == 2, &stop)));
                        let ns = bench.time(2, REPS, |r, i| kernel(r, i));
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                        let gbps = background
                            .map(|b| b.join().expect("copy thread"))
                            .transpose()?
                            .unwrap_or(0.0);
                        Ok((ns?, gbps))
                    })?;
                    times[mode].push(ns);
                    copy_gbps[mode] = gbps;
                }
            }
            let median = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let alone = median(&mut times[0]);
            for (mode, label) in [
                "alone",
                "copies on a compute queue",
                "copies on the transfer queue",
            ]
            .iter()
            .enumerate()
            {
                let ns = median(&mut times[mode]);
                eprintln!(
                    "{name}, {label}: {:.1} us (x{:.2}), copies {:.1} GB/s",
                    ns / 1e3,
                    ns / alone,
                    copy_gbps[mode]
                );
            }
        }
        Ok(())
    }

    // the device's peaks are positive and in the range of any GPU, and a dispatch's floor is microseconds at most
    #[test]
    fn roofline_and_floor_measure_the_device() -> Result<()> {
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let bench = Bench::new(&device)?;
        let roofline = bench.roofline()?;
        let floor = bench.floor(256)?;
        eprintln!(
            "{}: copy {:.0} GB/s, read {:.0} GB/s, fma {:.1} TFLOP/s, floor {:.2} us a dispatch",
            device.device_name(),
            roofline.copy_gbps,
            roofline.read_gbps,
            roofline.fma_tflops,
            floor / 1e3
        );
        assert!(roofline.copy_gbps > 1.0 && roofline.copy_gbps < 100_000.0);
        assert!(roofline.read_gbps > 1.0 && roofline.read_gbps < 100_000.0);
        assert!(roofline.fma_tflops > 0.01 && roofline.fma_tflops < 10_000.0);
        assert!(floor > 0.0 && floor < 1e5, "{floor} ns");
        Ok(())
    }

    // a copy compared with itself checks clean; a copy one word short is caught by the check; a copy into rotating
    // outputs, which needs no barrier between repetitions, is flagged; two chained copies, a barrier within each
    // repetition but the same between, are not
    #[test]
    fn a_comparison_checks_probes_and_barriers() -> Result<()> {
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const BYTES: usize = 1 << 20;
        let bench = Bench::new(&device)?;
        let pattern: Vec<u8> = (0..BYTES).map(|i| (i * 7 % 251) as u8).collect();
        let src = Arc::new(Buffer::with_bytes(&device, &pattern)?);
        let outs = (0..4)
            .map(|_| Buffer::new(&device, BYTES).map(Arc::new))
            .collect::<Result<Vec<_>>>()?;
        let words = (BYTES / 16) as u32;
        let copy_from = |r: &Recorder<'_>, from: &Arc<Buffer>, dst: &Arc<Buffer>, count: u32| {
            bench.copy.dispatch(
                r,
                &[from.buffer, dst.buffer],
                &count.to_ne_bytes(),
                [STREAM_GROUPS, 1, 1],
            );
            r.retain(from.clone());
            r.retain(dst.clone());
        };
        let copy = |r: &Recorder<'_>, dst: &Arc<Buffer>, count: u32| copy_from(r, &src, dst, count);
        let error = |dst: &Arc<Buffer>| -> Result<f64> {
            let got = dst.read()?;
            Ok(got.iter().zip(&pattern).filter(|(a, b)| a != b).count() as f64)
        };
        let clear = |dst: &Arc<Buffer>| {
            device.submit(|r| {
                r.fill(dst.buffer, BYTES as u64, 0);
                Ok(())
            })
        };
        let mut variants = vec![
            Variant::new("copy", |r, _| {
                copy(r, &outs[0], words);
                Ok(())
            })
            .checked(|| error(&outs[0])),
            Variant::new("copy, one word short", |r, _| {
                copy(r, &outs[1], words - 1);
                Ok(())
            })
            .checked(|| error(&outs[1]))
            .mutant(),
            Variant::new("copy, rotating outputs", |r, i| {
                copy(r, &outs[i % 2], words);
                Ok(())
            }),
            Variant::new("copy, then copy that", |r, _| {
                copy(r, &outs[2], words);
                copy_from(r, &outs[2], &outs[3], words);
                Ok(())
            })
            .checked(|| error(&outs[3])),
        ];
        clear(&outs[1])?;
        let opts = Compare {
            rounds: 2,
            warmup: 2,
            reps: 8,
            tolerance: 0.0,
            serial: false,
        };
        let comparison = bench.compare(&mut variants, &opts)?;
        eprint!("{comparison}");
        let probes = |text: &str| {
            comparison
                .problems
                .iter()
                .filter(|p| p.contains(text))
                .count()
        };
        assert_eq!(comparison.outcomes[0].error, Some(0.0));
        assert!(comparison.outcomes[1].error.is_some_and(|e| e > 0.0));
        assert_eq!(probes("misses break probe"), 0, "{:?}", comparison.problems);
        assert_eq!(probes("fails its check"), 0, "{:?}", comparison.problems);
        assert_eq!(
            probes("between repetitions"),
            1,
            "{:?}",
            comparison.problems
        );
        assert!(
            comparison
                .problems
                .iter()
                .all(|p| !(p.contains("then copy") && p.contains("between repetitions"))),
            "{:?}",
            comparison.problems
        );
        assert_eq!(comparison.outcomes[3].barriers_within, 1.0);
        assert_eq!(comparison.outcomes[0].barriers_within, 0.0);
        assert_eq!(
            comparison.outcomes[1].samples.len(),
            0,
            "a probe is not timed"
        );
        assert_eq!(comparison.outcomes[0].samples.len(), 2);
        Ok(())
    }
}
