# Kimi K3 against its published code

A tiny checkpoint with the published names, dtypes and config, answered by Moonshot's own modeling, encoder and image
processor (`scripts/small_vlm_tiny_reference.py --only kimi_k3 --remote <its code>`). KDA's kernels need a GPU package, so
`published_tiny_reference.py` stands in for them.

## Run 1 - 2026-12-24 16:07

**Command**: `cargo nextest run -p inference --features cuda --test integration -E 'test(/^small_vlm_tiny::kimi_k3/)'`,
the `kimik3` projector registered.

**Question**: does the GGUF pair answer as the published code, and as the safetensors do?

**Finding**: GGUF and safetensors agree to 2e-06, and both are off by 13 from the reference, on text alone too. Layer by
layer the first KDA layer already differs, at the first token. Moonshot's code hands the kernel `b_proj`'s output with
`use_beta_sigmoid_in_kernel=True`, where Ling's applies the sigmoid itself; the stand-in ignored the flag.

**Implication**: the reference was wrong, not the engine. With the flag honored the CPU is within 2.7e-05.

## Run 2 - 2026-12-24 16:10

**Command**: the same, on CUDA.

**Question**: the same on the GPU.

**Finding**: two failures.

- The fixture's KDA heads were 16 wide; the CUDA kernel takes 64 and 128 (published: 128). They are 64 now.
- From GGUF without paged attention: "shape mismatch in matmul, lhs: [350, 40], rhs: [32, 16]". MLA over split `k_b` and
  `v_b` attends with keys 40 wide and values 32, a width fattn's 40-to-64 padding did not expect: it returned 40 columns.
  No published model has such keys (512 + 64), so only tiny ones were affected.

**Implication**: the padding cuts its output to the values' width.

## Run 3 - 2026-12-24 16:13

**Command**: the same, then with the fix undone in turn.

**Question**: final numbers, and does the test notice?

**Finding**, largest difference of a log-probability over four chats, alone and at once:

| | safetensors | GGUF pair |
|---|---|---|
| CPU | 6.3e-05 | 5.4e-05 |
| CUDA | 2.2e-02 | 3.8e-02 |
| CUDA, paged | 1.6e-02 | 1.4e-02 |

The UQFF of an ISQ load reloads alike. Reading the mmproj's Q and K as the safetensors lay them out fails every chat with
an image; without the projector registered the pair does not load.
