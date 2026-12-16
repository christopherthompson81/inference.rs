# Vulkan heap corruption at exit (#1218)

On the RTX 3090 (NVIDIA 620.70.10) a Vulkan process sometimes aborts at exit with glibc's `corrupted double-linked list`
(or `malloc(): unsorted double linked list corrupted`, once a segfault), after its work finished. Earlier cores (Qwen4
speed investigation Runs 104-108 and 116) caught the driver's background compiler thread in `malloc` while our main
thread was destroying pipelines or the device in the kit's teardown (`Kernels::destroy`, `vkDestroyDevice`), which the
backend runs from an `atexit` handler. Without that teardown the process crashed the same way during the libraries' own
exit handlers (the reason #827 added it), so skipping it is out; Vulkan has no call that waits for the driver's
background compiles. The fix tried here is #1218's option 1: before destroying anything, wait until the driver's
analysis threads stop using CPU.

## Run 1 - 2026-12-15 22:20

Question: does the abort still turn up in full suites, how often, and can the teardown wait for the driver's thread?

Commands: `scripts/local_ci.sh --lint --tests --vulkan` on the gpt-oss sinks branch; then 4 full `--vulkan` runs of
master (`scratchpad/exitab/runs.sh base 12`, stopped early); then three tiny Vulkan tests under `--no-capture` with a
probe at teardown printing `/proc/self/task/*/comm`, and the wait's duration.

Raw findings:

- The `--lint --tests --vulkan` run aborted one test after its body passed:
  `inference-paged-attn cpu::tests::vulkan_matrix_core_paged_prefill_matches_each_row_scored_alone`, 23.7 s in the suite
  (13 s alone), stderr `corrupted double-linked list`, `test aborted with signal 6: SIGABRT`. Six isolated reruns
  passed. The suite's new failure list named it on the first run.
- Master baseline: 0 aborts in 4 full `--vulkan` runs (191 tests each, 90-100 s). At this rate a baseline cannot tell
  a fix from luck in any affordable number of runs, so none is attempted; the fix is judged by whether the abort comes
  back.
- The driver threads at teardown, every Vulkan test process: `[vkcf] Analysis`, `[vkrt] Analysis`, `[vkps] Update`.
  The names have a space, not the underscore the earlier notes recorded (gdb's rendering); a first version of the
  wait, matching `[vkrt]_Analysis`, found no thread in any process.
- With the match fixed (`[vk` ... `] Analysis`): in 5 tiny tests the threads were already still at teardown, and the
  wait took its minimum, 5 polls of 10 ms (50.9-52.6 ms). The busiest process had spent 7 ticks (70 ms) of CPU in
  them in total; the others 0. The aborts happen under the full suite's contention (processes 2-10x slower than
  alone), when the cores showed the thread compiling during teardown: that is the case the wait covers.
- One full `--vulkan` run with the wait: 191 passed, 96.7 s (the suite's time unchanged).

Change: `Device::destroy` (`crates/vulkan-kernel-kit/src/device.rs`) waits after `device_wait_idle` until the driver's
analysis threads' CPU time (utime + stime from `/proc/self/task/*/stat`) holds still for 5 polls of 10 ms, capped at
3 s; nothing on other platforms or where no such thread exists.

Next: if the abort shows up again (the failure list names it), the wait did not cover it; keep the log and a core.
