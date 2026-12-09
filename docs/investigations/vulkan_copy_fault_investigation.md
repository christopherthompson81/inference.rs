# Vulkan copy-engine write fault investigation (#1191)

A GPU copy on Vulkan wrote into freed memory: `inference-tensor`'s
`quantized::vulkan_storage_tests::a_vulkan_weight_holds_its_blocks_once` failed once inside a full `--vulkan` suite
run (found while testing #1159's fix) with `ERROR_DEVICE_LOST`, and the kernel logged
`NVRM: Xid 31 ... MMU Fault: ENGINE CE0 HUBCLIENT_CE0 faulted @ 0xde_fdf80000. Fault is of type FAULT_PTE
ACCESS_TYPE_VIRT_WRITE`. Hardware: RTX 3090, NVIDIA 620.70.10.

## Run 1 - 2026-12-09 15:30

Question: does it reproduce, and which buffer is freed under the copy?

Command: `loop.sh` (scratch `uaf/`): the test binary alone in a loop, 60 s timeout a run, failures kept.

Raw finding: 8 failures in the first ~200 runs alone (~4%), each `ERROR_DEVICE_LOST` with the same Xid 31 at the same
address (`0xde_fdf80000`, the copy engine writing an unmapped page). One stream, so not #1159's wait-before-signal.

Reading the code: a pooled buffer's allocation lives in an `Arc<Held>` that each batch using it retains
(`Buffer::retain_in`), so it is freed (or reused) only once the buffer and those batches have let go. An unpooled
buffer (`Buffer::exact` and `exact_host`: weights, a host K/V, offloaded experts, allocated to size) had no `Held`:
`retain_in` only noted its usage, and `Drop` released its memory at once. `Drop`'s comment said a recorded command
retains "an unpooled buffer itself", but nothing did (`retain_in` takes `&self`). So an unpooled buffer dropped while a
recorded copy into it had not run (here a weight's blocks uploaded by `weight_copy`, whose storage the test drops)
was freed under the copy.

Change (branch `fix/vulkan-unpooled-free`): every allocation gets a `Held`; a `pooled` flag decides whether `Drop`
gives it back to the pool or only drops the buffer's reference, so an unpooled allocation is freed when the last
batch using it releases it. `retain_in` always retains it; the per-buffer `usage` and `memory` fields go. Test
`an_unpooled_buffer_outlives_the_write_into_it`: an unpooled buffer with an inline write recorded (not yet submitted)
is dropped, its allocation must still be held, and only the stream's synchronize lets it go. With `retain_in` probed
back to noting only, the test fails (the allocation's count is 1 right after the drop).
```
                                         before              after
blocks test alone                        8 in ~200 (~4%)     0 in 300
six copies at once                       -                   0 in 600
Xid lines over the run                   one per failure     none
```
