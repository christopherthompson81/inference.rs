# Vulkan two-stream test hang investigation (#1159)

`inference-vulkan`'s `memory::tests::two_streams_record_at_once` hangs now and then inside a full `scripts/local_ci.sh
--vulkan` run (12+ min on 2026-12-07, 44 min on 2026-12-09) and passes alone. Hardware: RTX 3090, NVIDIA 620.70.10.

The test: two threads, each in its own `stream_scope` (streams 1 and 2), each 200 rounds of a 4 MiB copy from a shared
buffer (filled on stream 0 first) into a fresh pooled scratch buffer and a fill of its own buffer, reading both back
every 50 rounds.

## Run 1 - 2026-12-09 14:30

Question: does the hang reproduce outside the suite, and where is each thread when it does?

Command: `one.sh` (scratch `hang/`): the test binary under `gdb -batch` (run, then `thread apply all bt`), a watchdog
sending SIGINT to the inferior past 30 s; six copies at once, 150 runs each (the suite runs other GPU tests beside it).

Raw findings, ~35 runs a copy before stopping it:
- 4 hangs. In each, one worker thread waits in `wait_for_fences` (`Stream::reap` under `Context::synchronize`, from
  `Buffer::read` at the round-49 check); the other worker has finished and the main thread is joining. Past round 1 no
  batch waits on another stream (stream 0's fill has finished, and `submit_lane` drops finished waits), so the stuck
  batch is a plain copy and fill on its own queue whose fence never signals.
- 5 failures with `Vk(ERROR_DEVICE_LOST)`, each with kernel `NVRM: Xid 32` (invalid or corrupted push buffer stream)
  for that PID, and two Xid 69 (graphics engine class error). No hung process has an Xid.
- Reading the code: each lane has its own queue (`get_device_queue(family, index)`), its own command pool, and every
  submit, reset and fence reuse happens under the lane's lock; another thread flushes a lane only through `try_lock`.
  The pool hands another stream's allocation out only once idle (`Held::takeable`).

Next: tell our multi-stream logic from the driver under several processes' load: (A) one copy alone, 300 runs;
(B) six copies of a single-stream test (`a_pending_fill_keeps_its_buffer_from_an_upload`).

## Run 2 - 2026-12-09 15:00

Commands (scratch `hang/`): `one.sh` again, (A) one copy alone 300 runs, (B) six copies of the single-stream test
`a_pending_fill_keeps_its_buffer_from_an_upload`, 60 runs each; then `diag.sh`, the test binary alone in a loop (no gdb)
with a temporary diagnostic: `reap`'s fence wait timed out at 10 s and `synchronize` printed each lane's submitted,
completed and timeline values.
```
(A) stream test alone, under gdb      4 hangs in 300, no Xid
(B) single-stream test, six-wide      0 failures in 360
stream test alone, no gdb             15 failures in 400, then 5 in 150 (4 timeouts, 1 device lost)
```
The hang is the two streams' own, not other processes': alone it fails ~3% of runs. The device-lost run printed
`lane 0: submitted 1 completed 1; lane 1: submitted 3 completed 0; lane 2: submitted 4 completed 0`, with Xid 32 for
its PID: the first batches of streams 1 and 2 (reading the buffer stream 0 filled) never ran. The timeouts printed no
DIAG line, so their stuck wait is not the reap's.

What those first batches share: they wait on stream 0's timeline, and `flush_lane` submitted the waiting batch first,
then saw stream 0's batch submitted (`see_submitted` after `submit_lane`): a wait-before-signal, which Vulkan allows
and the NVIDIA driver (620.70.10) evidently does not always survive.

Change (branch `fix/vulkan-two-streams-hang`): `flush_lane` sees the batches it waits on submitted first, then submits
its own (`lane_needs`, then `see_submitted` for each, then `submit_lane`), so no batch reaches the driver before the
value it waits on. A holder now spins on another stream's lock while holding its own, which only deadlocks if two
streams each read what the other wrote, the case the context's documentation already rules out (it was a GPU deadlock
before). Teardown's `submit_lane` (every lock held) is unchanged.
```
                                       before                       after
stream test alone, no gdb              20 in 550 (~3.6%)            0 in 300
six copies at once                     ~9 in ~210 (~4%), 4 hangs    1 in 600 (device lost, Xid 32), no hang
```
One device loss remains under six processes at once, at ~0.2%; the single-stream test six-wide had none in 360, too
few to say whether it is the streams'. A nextest slow-timeout on `inference-vulkan` (terminate after 2 min) now fails
a stuck test instead of stalling the suite.

Suite runs on the change (`scripts/local_ci.sh --lint --vulkan`, then `--vulkan` twice): 101 of 102, then 102 and 102.
The one failure was `inference-tensor`'s `a_vulkan_weight_holds_its_blocks_once` (a single-stream test; its message
went uncaptured), which passed alone three times and in both later suite runs.
The kernel log has its cause: `NVRM: Xid 31 ... name=quantized::vulk ... MMU Fault: ENGINE CE0 HUBCLIENT_CE0 faulted
@ 0xde_fdf80000. Fault is of type FAULT_PTE ACCESS_TYPE_VIRT_WRITE`: a copy wrote to memory no longer mapped, so a
copy's destination was freed before the copy ran. A separate bug (one stream, the copy engine, a write after free),
for its own investigation; it may also be the six-wide run's remaining device loss.
