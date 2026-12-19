# Native HF checkpoint to GGUF conversion

Goal (#1434): convert a Hugging Face checkpoint to GGUF without llama.cpp's `convert_hf_to_gguf.py`, with byte
parity against it: the same metadata in the same order and types, and the same tensors in the same order at the same
types with the same bytes. The model-card `general.*` keys (name, license, tags, base models) are out of scope: they
come from llama.cpp's README heuristics and no loader reads them. First architecture: Nemotron-H (Cascade-3, a
`nemotron_h` 30B-A3B MoE).

Design: `inference_gguf::hf_convert::HfGgufSource`, a `RequantizeSource` that builds each GGUF tensor from the
checkpoint as the requantizer reads it. `quantize gguf --checkpoint <dir>` with no `--tensor-type` writes a float GGUF
(`--outtype`, default as llama.cpp's `auto`); with rules it quantizes straight from the checkpoint.

Reference: llama.cpp master e24105dc9 (`conversion/` package), transformers 5.19.0 (llama.cpp loads hparams through
`AutoConfig`, so the config class's defaults count as present).

## Run 1 - 2026-12-18 21:23

Question: do the tiny checkpoints convert byte-exactly against llama.cpp's converter?

Setup: `scripts/hf_gguf_tiny.py <cascade-3 dir> <out>` writes four tiny random BF16 Nemotron-H checkpoints with
Cascade-3's tokenizer (a tokenizer llama.cpp's pre-tokenizer table knows: `tekken`), two shards each split mid-stack:
`moe` (`MEM*EM`), `dense` (`M-M*-M`, no MoE fields), `latent` (`moe_latent_size`) and `mtp` (one MTP head). Each
converted with `convert_hf_to_gguf.py` (default `--outtype auto`) and with
`inference quantize gguf --checkpoint <dir> -o <out> --cpu`, compared by `scripts/hf_gguf_compare.py`.

What llama.cpp's behavior turned out to be, found while porting (each replicated):
- hparams through transformers' `NemotronHConfig`: its defaults (`num_experts_per_tok` 2 and the other MoE fields)
  make every Nemotron-H take the MoE path, so a dense checkpoint becomes `nemotron_h_moe` with zero
  `feed_forward_length` entries for its MLP blocks. The non-MoE path could not map `mixer.dt_bias` at all.
- BF16 tensors are widened to F32 before any transform: `ssm_a = -exp(A_log)` is computed in F32 (Rust's `f32::exp`
  matched torch's bit for bit on all four checkpoints).
- `GraniteHybridModel` sends attention blocks through `LlamaModel.modify_tensors`, whose rotary permute applies to
  Q and K though Nemotron-H attention has no position encoding (harmless: both permuted alike).
- `GraniteModel` drops `head_dim` before `LlamaModel` writes `rope.dimension_count`, so it is `hidden / heads` (84 on
  Cascade-3, not 128).
- The F32 type rule matches roles (`ffn_gate_inp`, `ssm_conv1d`) against the source name's block number, so the MTP
  head's router (`mtp.layers.1.*`, block 1, written as block N) stays BF16 while the trunk's are F32.
- A key written twice keeps its first position (a Python dict): `feed_forward_length` sits where `TextModel` wrote
  the scalar, holding NemotronH's per-layer array.
- Each shard's tensors are read sorted by name (gguf-py's `SafetensorsLocal`, following the safetensors library), not
  in header order: the first try read header order and put each MoE block's F32 router bias first.
- The pre-tokenizer: llama.cpp's probe text encoded with special tokens, `sha256(str(ids))` looked up in its table,
  whose `if`s (not `elif`s) let the last match win.

Result (after the shard-order fix):

```
moe     46 metadata keys, 49 tensors compared: 0 differences
dense   46 metadata keys, 41 tensors compared: 0 differences
latent  47 metadata keys, 53 tensors compared: 0 differences
mtp     47 metadata keys, 65 tensors compared: 0 differences
```

`cmp` of the files then differed first at byte 5: our GGUF writer (`gguf_file::write_header`, from candle) stamps
version 2, llama.cpp 3 (the same little-endian layout). Now 3; the files differ first at byte 17, the metadata count
(the card keys).

Next: the real checkpoint (Cascade-3, 13 shards, 59 GB) against llama.cpp's BF16 conversion.

## Run 2 - 2026-12-18 21:40

Question: does the real checkpoint (Cascade-3, 13 shards, 401 GGUF tensors, 63.2 GB BF16) convert byte-exactly?

```
inference quantize gguf --checkpoint nemotron-labs-cascade-3-30b-a3b -o Cascade-3-BF16-native.gguf --cpu
scripts/hf_gguf_compare.py Cascade-3-BF16.gguf Cascade-3-BF16-native.gguf
```

Conversion: 64 s wall, 4.9 GB peak RSS (llama.cpp's took ~3 min). First comparison: metadata equal, 381 of 401 tensors
equal, the other 20 all `ssm_a`: 68 of the 1472 `-exp(A_log)` values one ulp apart (the tiny checkpoints' 16 values
each had happened to agree).

Cause: torch's CPU `exp` is not one function. A SLEEF `expf_u10` port (FMA, as the AVX2 build) disagreed with
`torch.exp` on 41889 of 400000 values, more than correctly rounded results do (16104); this torch (2.11.0+cu130, MKL on)
routes float `exp` through ATen's `vml`, i.e. MKL's `vsExp`, closed source and dispatched by CPU. llama.cpp's `ssm_a`
bytes therefore depend on the torch build and machine that ran its converter; no reimplementation matches them in
general. The native converter now rounds correctly (`f64::exp`, then to f32), the same on every platform, and
`hf_gguf_compare.py` accepts one ulp on `ssm_a` and counts those values.

Second comparison: `68 of 1280 exp-derived values one ulp apart` (1280 = the 20 differing tensors' values), 401 tensors,
0 differences. The SHA-256 comparison took over 5 min on one core; comparing chunks directly over 16 threads took 72 s,
bound by the drive (1.8 GB/s from a 970 EVO Plus, each thread ~7% of a core).

Implication: Nemotron-H converts at parity apart from the model-card keys and torch's exp rounding. Next: the engine
test (tiny checkpoints converted to F32 GGUFs score as their safetensors) and the full CI.
