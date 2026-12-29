# Vulkan first-run deadlock

`vulkan_multimodal_matrix_matches_its_gap_list` hung on an RTX 5080 that had never run the Vulkan suite, and passed on
an RTX 3090 beside it.

## Run 1 - 2026-12-28 20:18

**Question:** where does it hang?

**Command:** the test binary under `gdb -batch`, interrupted after 45 s, `thread apply all bt`.

**Raw finding:** no CPU or GPU use. The test's thread waits in `Device::lock_stream`, from `measure_residency`'s
`submit`, from `Device::unit_limits`. `Pipeline::workgroups_a_unit` asked for the limits inside `Device::record`, which
holds that stream's lock. All its callers in inference-vulkan (f32 split products, cooperative-matrix products and
matvecs) are recorder methods.

**Implies:** the probe can never succeed from a kernel. It is skipped only where `residency-<device>-<driver>.txt` exists
in the user's cache, which so far only the kit's own tests and tools wrote.

## Run 2 - 2026-12-28 20:22

**Question:** is it the missing file, on any card?

**Command:** the test on the 3090 with two copies of the cache directory (`XDG_CACHE_HOME`), one without the file.

**Raw finding:** with the file it passes within 10 s; without it, it stops at 1.4 s of CPU time and hangs. (A first try
copied the file but not the compiled pipelines: both runs spent 50 s compiling, which showed nothing.)

**Implies:** any device's first run hangs, and the first after a driver update, since the name holds the driver version.

## Run 3 - 2026-12-28 20:31

**Question:** what does probing as the context opens cost, and does it hold?

**Change:** `Context::open` asks for the limits before it builds a kernel, and `workgroups_a_unit` reads only limits
already known, so a recording cannot probe.

**Raw finding:** the probe takes 91 ms on the 3090 and 145 ms on the 5080, once per device and driver. The new kit test
(a cache directory of its own, asked while recording) hung before the change and passes on both cards. Run 2's case
without the file finishes and writes it.

## Run 4 - 2026-12-28 20:36

**Question:** does the change disturb the rest of the Vulkan suite?

**Command:** `scripts/local_ci.sh --lint --vulkan` on the 3090.

**Raw finding:** 271 of 273 passed. The multimodal gap list was out of date and has since been corrected on master.
`vulkan_extras_matrix_matches_its_gap_list` fails the same way on master without this change: `gguf_llama_nvfp4` is
listed as off at f32 and f16 and now passes there.
