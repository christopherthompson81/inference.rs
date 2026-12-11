# An open Vulkan compute path on NVIDIA's stock kernel module: idea and first look

Status: idea, 2026-12-11. Not scheduled. Written down after the Q6_K verify work (Runs 82 and 83 of
`docs/investigations/vulkan_backend_investigation.md`) showed where NVIDIA's Vulkan driver stops us, so that the option
and what is known about it are not lost. The claims marked "to verify" have not been checked against source.

## Why

On the RTX 3090 the Vulkan backend reads weights as fast as CUDA in one-row decode (the 248320 x 5120 Q6_K output
layer: 1194 us on both). A verify step's 8 rows are another matter: the same layer takes 2040 us on Vulkan against
1372 us for CUDA's `mmvq_tc_k_kernel` (`crates/inference-quant/kernels/cuda/mmvq_gguf/mmvq_tc_k.cuh`). Part of that
gap is our kernel's weight loads, which are ours to fix. The rest is what NVIDIA's Vulkan driver exposes:

| CUDA's kernel uses | What NVIDIA's Vulkan driver (620.70.10) offers |
|---|---|
| int8 `mma.m16n8k16`, one MMA per 16-value Q6_K sub-block | int8 cooperative matrices at K = 32 only (16x8x32, 16x16x32); Q6_K's scale changes every 16 values |
| The accumulator's register layout, so each sub-block's scale is one FMA per register | Opaque fragments (`VK_KHR_cooperative_matrix`): a per-row scale goes through shared memory, or cm2's per-element callback |
| Nsight Compute counters | No `VK_KHR_performance_query`; the kit's probes infer limiters from timings |

Both rows of the table are choices of NVIDIA's closed driver and compiler, not of the hardware. An open driver would
let us choose differently.

## The idea

NVIDIA's user-space libraries (`libcuda`, the closed Vulkan driver) talk to `nvidia.ko` through ioctls on
`/dev/nvidiactl` and `/dev/nvidiaN`: the resource manager (RM) interface. Through it a client creates a device,
allocates and maps memory, opens a channel, and submits push buffers that launch compute work. Since NVIDIA opened its
kernel modules, the RM ioctl structures and object classes are public in
[open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules), and
[open-gpu-doc](https://github.com/NVIDIA/open-gpu-doc) documents the classes' methods.

So an open Vulkan driver (or a smaller compute-only one) could run on the stock kernel module, beside CUDA:

- **Same kernel driver:** the stock `nvidia.ko` keeps owning the GPU. No nouveau, no driver switch, no reboot.
- **CUDA keeps working, at the same time:** both are clients of one kernel driver, which schedules their contexts.
- **Our compiler choices:** which shapes are exposed, register access to matrix fragments, int8 at K = 16.

## Prior art

| Project | What it shows |
|---|---|
| [tinygrad's NV backend](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/ops_nv.py) | Launching kernels through RM ioctls on stock `nvidia.ko`, with no `libcuda` runtime. Its [autogen](https://github.com/tinygrad/tinygrad/tree/master/tinygrad/runtime/autogen) keeps one set of ioctl definitions per driver release (`nv_570.py` ... `nv_615.py`). It appears to keep NVIDIA's compilers (`nvrtc.py`, `nvjitlink.py`) for code generation (to verify) |
| Mesa NVK and its NAK compiler | An open Vulkan driver for NVIDIA: the Vulkan front end, command-buffer building, and a SPIR-V to SASS compiler. It runs on nouveau's kernel interface, reportedly behind an internal kernel-abstraction layer (to verify) |
| [nvdriver](https://github.com/nvdriver/nvdriver) | A Rust replacement for `nvidia.ko` that runs NVIDIA's unmodified user space. It opens the kernel side only; early (its own matrix tops out at "partial"; the 3090 is a community report) |
| nova (nova-core, nova-drm) | The Rust successor to nouveau for GSP GPUs, with NVK as its user space. Not CUDA-compatible |

## Paths, smallest first

1. **Our own SASS through RM ioctls, no Vulkan:** a minimal launcher (memory, channel, push buffer, compute launch)
   for a handful of kernels the closed Vulkan driver serves badly. What tinygrad does, with our kernels. It would need
   to share buffers and synchronization with the Vulkan backend (exported memory, semaphores), which is unexplored.
2. **NVK's front end and NAK over RM:** a second kernel back end for NVK, speaking RM instead of nouveau's interface.
   The full Vulkan API, the open compiler, the stock kernel module.
3. **A compute-only subset of 2:** only what `vulkan-kernel-kit` uses (compute pipelines, buffers, timeline semaphores,
   timestamp queries), no graphics or window-system code.

## Costs and risks

- **No stable ABI:** the RM ioctl layouts change between driver releases, and user space must match the kernel
  module's version exactly. Each driver update means regenerating the definitions (tinygrad's per-release files).
- **Compiler maturity:** NAK is far behind NVIDIA's compiler. Kernels the closed driver already runs well would likely
  run slower; the open path would serve selected kernels, not replace the backend.
- **Size:** paths 2 and 3 are driver-sized projects. Path 1 is smaller but adds a second toolchain.
- **One implementation per kernel:** a kernel built for this path beside its Vulkan and CUDA versions is a third copy.

## Cheaper options to exhaust first

- **Unlisted shapes:** tried (kit Run 19, `Bench::check_matrix_shape`). On driver 620.70.10 int8 16x8x16 and
  16x16x16 build but compute zeros, and cooperative matrix 2's flexible sizes keep int8 at K = 32. No K = 16 int8 on
  the closed driver; an open compiler is the way to it.
- **`VK_NV_cuda_kernel_launch`:** exposed by this driver (provisional). It launches a PTX kernel inside a Vulkan command
  buffer, so CUDA's own tensor-core kernel could run in the Vulkan backend's streams.
- **Our loads:** the Q6_K verify kernel spends 46% of its time on weight-read latency (Run 83), from 16-bit loads and
  re-reads that CUDA's kernel avoids. That is a kernel fix on the current driver.

## A first look, if taken up

A short read with no code, ending in an effort estimate:

- How NVK separates its kernel interface, and what an RM back end would have to provide.
- What tinygrad's NV backend covers (memory, channels, launch, synchronization) and where its code generation comes
  from.
- Whether memory and semaphores can be shared between the closed Vulkan driver and an RM client in one process.
