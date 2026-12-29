# Per-head q/k norms rounding more than once

`Norm::PerHead` (Chameleon with a bias; StableLM and Command R+ without) normed, scaled and shifted as three ops, each
rounding to the model's dtype.

## Run 1 - 2026-12-28 21:31

**Question:** how far is it from one rounding of the same norm in F64? 8 heads of 128, 40 tokens, random inputs.

**Raw finding:** with a bias in F16 the worst element is 25 to 70 times one rounding's error, on the CPU and Vulkan
(where weight and bias nearly cancel). The test stops at the first failing case, so the others were not measured.

**Implies:** keep F32 until the bias is added, as `GroupedRms` does.

## Run 2 - 2026-12-28 21:36

**Question:** does it round once now, and what does it cost? Old and new code, BF16, best of 6 rounds, microseconds a
norm. A layer runs two.

**Raw finding:** every case is within 1.05 roundings (plus 2e-6) on the CPU and, on both cards, CUDA and Vulkan. The
old code fails on CUDA too (34 to 46 times).

```
                          CUDA 3090     CUDA 5080     Vulkan 3090    Vulkan 5080
32 heads  tokens          old   new     old   new     old   new      old   new
bias      1               14.2  21.9    14.9  22.5    14.6  15.0     11.7  17.0
no bias   1                8.9  16.2     9.7  18.0     6.5  11.4     12.9  12.4
bias      2048             551   758     303   463     937  1054      594   684
no bias   2048             300   527     171   310     783   897      502   591
```

**Implies:** on CUDA about 7 to 8 us more a norm for one token, and 0.14 to 0.23 ms for 2048 tokens: over 40 layers, about 0.6
ms a token issued eagerly and 11 to 18 ms a 2048-token prompt chunk. A fused kernel would remove it; three older models use this.
The effect on a whole model's speed or output was not measured.

## Run 3 - 2026-12-28 21:52

**Question:** does anything else move? `scripts/local_ci.sh --lint --tests --cuda --vulkan --gaps`.

**Raw finding:** all pass: CPU 4548, CUDA 4347, Vulkan 281 tests, and the CUDA and Vulkan gap lists on both cards. No fixture
changed.

**Implies:** done on the CPU and NVIDIA. Metal and AMD have not run it.
