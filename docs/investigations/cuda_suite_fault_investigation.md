# An intermittent failure in the CUDA suite

In a full suite run on 2026-12-29 at about 18:05, `chunks_tiny::a_prompt_is_read_in_chunks_as_whole_on_cuda_0` found four
faults in one process: `baichuan long alone` ("The model failed to process the request."), and `inkling2` beside others,
`long` and `media` ("Internal server error.") and `other` ("The model failed ..."). It passes alone. The sweeps discarded
the engine's log, so nothing says why.

## Run 1 - 2026-12-29 18:53: the sweeps print their engines' log

`scripts/local_ci.sh --tests --cuda --filter='package(inference) & test(/^chunks_tiny::a_prompt_is_read_in_chunks_as_whole_on_cuda_0/)'`

Question: is the cause of a failed request logged at all, and by whom?

- Every failure a client sees passes `InferenceRs::maybe_log_error`, on the request's own task, so a span around a
  model's sweep names the model beside the cause. The engine's own lines carry only its thread's id.
- Passes in 7.0 s alone, warm. Passing runs log 15 to 18 failed graph captures a process, all of models that
  refuse a capture (a host copy, a gathered K/V read) and then decode without graphs. Those are not faults.
- Every load warned of the missing chat template, about 300 lines a process, so those two modules log errors only.

## Run 2 - 2026-12-29 19:10: the opening group under a CPU and disk load

Six sweeps at once (both chunk shards, `batches`, two `image_sizes`, `device_split`), beside 12 busy loops and direct
reads of large files. Question: does it fail when the machine is loaded?

17 rounds of 42 to 45 s, 102 processes, none failed. The failing shard ran 17 times. Its models took 127 s in sum against
482 s in the failing run, so this load is too light.

## Dead end - 2026-12-29 19:14: an error one engine keeps for another

`CudaContext::error_state` keeps the error of a drop for the context's next call, from any thread, and releasing a graph
that never launched keeps one on purpose until `check_err` clears it. If two engines shared that state, one could fail
the other's next call. They do not: `Device::new_cuda` makes a new `CudaContext` object each time, and only the driver's
context is shared. What is left is a race between threads of one engine, which was not seen.

## Reading the failing log again - 2026-12-29 19:19

Question: do the long durations of the two models point at a stall they shared?

- The failing process was slower throughout: its 109 models took 482 s in sum, against 127 to 153 s in Run 2.
- `baichuan` normally takes 6.4 s, the longest of all. Its 23.2 s is 3.6 times that, as for the others: no stall.
- `inkling2` took 23.8 s for a usual 2.8 (8.6 times) and `flash_next_vl`, which passed, 13.5 s for 1.1 (11.8 times).
  Both are 10 s or more past the run's own ratio. The engine's one 10 s wait is `ENGINE_DROP_JOIN_TIMEOUT`, for a
  dropped engine's thread. It warns when it expires, which the sweeps now print.
- With every model's duration and the order they finished in, four at a time, a consistent timeline puts the end of
  `inkling2` at 55.6 s and `baichuan` from 47.1 to 70.3 s. The first failed in its last stage, the second in its second
  load of three, so both can have failed at one moment, about 54 s in. It is one solution, not a measurement.
- `local_ci.sh` runs the CUDA suite beside the CPU suite (8 tests at a time) and prints it afterwards, so at that moment
  the machine ran both. The CUDA side ran only the first tests by priority: the chunk, batch, split and image sweeps.

A device out of memory is not excluded by the message. Only a failed step (`ModelError`) is searched for the driver's
out-of-memory text. An `InternalError` says "Internal server error." whatever its cause.

## Run 3 - 2026-12-29 19:31: fourteen sweeps at once

All of the priority group that uses the GPU, each chunk shard twice, with the load of Run 2.

5 rounds of 93 s, 70 processes, none failed (10 of the failing shard). This load is the suite's: 335 s in sum, `baichuan`
19 to 31 s without a fault. `inkling2` took 4.8 to 5.4 s and `flash_next_vl` 2.5 to 4.9 s, so their durations in the
failing run stay unusual. No engine outlived its 10 s, and no line was an error.

## Run 4 - 2026-12-29 19:47: the failing shard six times beside ten others

6 rounds of 101 to 105 s, 96 processes, none failed (36 of the failing shard).

The same step gave a request a token outside the vocabulary to prove the log. That is refused before the engine, so it
proved nothing about it.

## Run 5 - 2026-12-29 20:01: the suite's opening beside the CPU build's tests; the log proven

Two deliberate breaks in the engine, on `baichuan`:

- `maintain_device` returning an error: the client reads "Internal server error.". The log has
  `ERROR model{name=baichuan}: error response: CUDA prompt memory preflight could not verify allocator capacity`, and
  before it, from the engine, `CUDA memory maintenance failed on cuda[0]:` with the error.
- `forward_step` returning an error: "The model failed to process the request.", and
  `step - Model failed with error:` with the error, then the named request's line.

These are the two messages of the failing run. An error from the CUDA context while one engine reads the allocator and
another runs a step would give both. That is a possible reading, not a finding.

Then the eight processes that opened the failing suite, with the failing shard two more times, beside the CPU build's
tests, eight at a time in random order (822 run): 6 rounds of 92 to 96 s, 60 processes, none failed (18 of the shard).

## Closed - 2026-12-29: unexplained, not reproduced

328 processes in 34 rounds, the failing shard 81 times and its twin 33 times, and not one fault. The cause is not known,
and nothing was changed in the engine. Whether master has it is not known either: the branch it failed on touches
neither model. A rare fault is better met with a log than with more runs, so the logging is what stays.

It covers every sweep over the tiny models: chunks, batches, measure, kept prefix, device split, ISQ, GGUF, UQFF and
image sizes. When one fails again, its output has:

- `ERROR ... model{name=<model>}: ... error response: <cause>` for each request that failed. This is the line to read
  first: it has the CUDA error or the refusal that the client's message leaves out.
- The engine's own lines, with a thread id and a time but no model: `step - Model failed with error:`,
  `CUDA memory maintenance failed on`, `the engine ended in a panic:`, and a CUDA error that a drop could not return.
  Two engines failing at one moment show it by their times.
- `Engine thread did not stop within 10s`, if the unusual durations of `inkling2` and `flash_next_vl` were that wait.
