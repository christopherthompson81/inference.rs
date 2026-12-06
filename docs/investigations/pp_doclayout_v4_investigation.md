# PP-DocLayoutV4 and PaddleOCR-VL-1.8

Goal: support PaddleOCR-VL-1.8 (`PaddlePaddle/PaddleOCR-VL-1.8`) and its new layout model PP-DocLayoutV4
(`PaddlePaddle/PP-DocLayoutV4_safetensors`) beside PP-DocLayoutV3 in `inference-layout`.

References:
- Weights: `/mnt/data/models/PaddleOCR-VL-1.8`, `/mnt/data/models/PP-DocLayoutV4_safetensors` (138 MB, f32)
- PyTorch reference: transformers 5.25.0 `models/pp_doclayout_v4` (venv `/mnt/data/ppdl4-venv`, system torch); the
  modular file defines V4 as changes on V3's classes
- Test image: PaddleX public demo page `layout_demo.jpg` (1654x2339, two-column academic page), as for V3
- Reference dump: `ppdl4_ref_dump.py` (scratchpad) -> `/mnt/data/models/doclayout-v4-ref/demo_ref.{safetensors,json}`

## Run 1 - 2026-12-06 17:00

Question: what changed from 1.6/V3, and is the transformers reference trustworthy?

PaddleOCR-VL-1.8: the card says the 0.9B recognizer keeps the 1.5/1.6 architecture, weights only. config.json,
preprocessor_config.json, chat_template.jinja and generation_config.json against 1.6's: identical but key order and
the transformers version stamp. The change is the layout stage.

PP-DocLayoutV4 against V3 (modular file):
- Backbone HGNetV2-L emits stages 2-4 only (no stride-4 feature: no mask branch); plain RT-DETR hybrid encoder.
- Boxes are quads, 10 values `[cx, cy, dx1, dy1, ..., dx4, dy4]` in sigmoid space, offsets shifted +0.5 (TL, TR, BR,
  BL). Anchors are quads too (a square of side 0.05 * 2^level around each cell). Deformable attention samples on the
  quad's enclosing rect (`quad_to_rect`: predicted centre, extent of the offsets); the query position head reads the
  full quad (10 -> 512 -> 256).
- Decoder: untied bbox head per layer (3-layer MLP 256 -> 10), class head per layer but only the last is used; no
  decoder norm; reference points refined `sigmoid(bbox_embed[i](h) + inverse_sigmoid(ref))`.
- Initial queries: class-agnostic top-300 of `enc_score_head` maxima; reference points from `enc_bbox_head` + anchors
  (no mask-to-box path).
- Reading order (D2RO): a successor head and a relative-order head, each `proj[-1]` (256 -> 256) then a global pointer
  (q/k 256 -> 64, scaled dot product); relative is antisymmetrized, successor's diagonal gets -1e4. S2R fusion adds
  `a * antisym(closure)` to the relative logits, closure = soft transitive closure of the row-normalized successor
  sigmoid (3 steps, damping 0.5); checkpoint `s2r_fusion.a`.
- Deformation head (`deform_pred: true` in this checkpoint): on encoder level 1 (stride 16) plus two coordinate
  channels, convs 258 -> 128 (3x3), 128 (3x3 dil 2), 128 (3x3 dil 4), 1x1 to 1 + 4 + 2 + 2*41 channels; softmax-pooled
  over space; roll = 90 * argmax(quadrant) + 45 * r0 wrapped to [-180, 180), shear = 45 * r1, kx/ky expectations over
  41 bins in [-1.5, 1.5]. Output only: the PaddleOCR pipeline applies it when asked (`use_layout_deform`, off by
  default).
- Post-processing: top-k over query x class, threshold, corners = centre + offsets; reading order decoded from the
  successor graph (cycles removed by the weakest edge of the first DFS cycle, PaddleX's way), connected components
  each sorted topologically with Borda tie-breaks on sigmoid(relative), components by mean vote.
- Checkpoint names are PaddlePaddle's for the new heads: `decoder_global_pointer` + `decoder_order_head.N`
  (relative), `decoder_roor_global_pointer` + `decoder_roor_order_head.N` (successor), `s2r_fusion.a`,
  `deform_head.body.{0,2,4,6}`; the rest as V3.

Reference on the demo page (`ppdl4_ref_dump.py`, threshold 0.5): 13 detections in the card's order (text, paragraph
title, text x2, ... footnote, number, footer), boxes within a few px of the card's example, warp params
[-0.053 roll, 1.0 confidence, 0.072 shear, 0.0024, 0.0047] (a flat scan).

Implication: port V4 as a new module reusing V3's backbone, encoder pieces, deformable attention and decoder layers;
new: quad anchors/heads, the order heads + S2R, the deformation head, the graph decode. Check stage by stage against
the dump as V3 was.

## Run 2 - 2026-12-06 19:00

Question: does the first port match the transformers dump stage by stage?

Port: `inference-layout/src/pp_doclayout_v4` on V3's backbone, hybrid encoder (its mask branch now optional: built
only when `mask_feature_channels` is set), decoder layers and deformable-attention sampler (fed `quad_to_rect`); V3's
config struct reads V4's shared fields (`hidden_size` as `d_model`), V4's own in `PPDocLayoutV4Extra`. New: quad
anchors, untied per-layer quad heads, the two global pointers with S2R, the deformation head (host-side decode of the
pooled 88 values), the reading-order graph decode (`order.rs`, PaddleX's tie rules). Labels: V4's `id2label` in id
order is V3's Paddle order, so V3's label rule holds.

Command: `cargo run -p inference-layout [--features cuda] --example pp_doclayout_v4_parity -- [--cpu] --model
.../PP-DocLayoutV4_safetensors --reference demo_ref.safetensors --reference-json demo_ref.json --image layout_demo.jpg`
(model fed the reference's own pixel_values).
```
                         CPU (dev build)                 CUDA (3090)
backbone / pan / enc     max_abs <= 3.8e-4, cos 1.0      <= 1.1e-4, cos 1.0
init_reference_points    cos 0.99875: 298 rows in place, 300/300 in place
                         300/300 found (2 swapped)
decoder.hidden.5         max_abs 1.79 (follows the swap) 1.5e-4
logits / quads           1.98 / 0.26 (the swap)          1.7e-4 / 1.9e-5
order logits             succ 10.3, rel 29 (the swap)    9.8e-4 / 1.5e-3 on ~36 / ~7.6
warp_params              1.1e-6                          1.0e-6
detections (thr 0.5)     13 = 13, order and labels same, 13 = 13, same, 0.000 px
                         boxes 0.000 px, corners 0.001 px
forward                  ~0.95 s                         27 ms
```
The CPU run's differences are two queries swapping places at the 300th top-k slot (scores ~-3.960, 2e-4 apart), as
V3's log noted for its top-k; every kept detection is identical. Preprocessing as V3 (pixel max_abs 0.086, the JPEG
decode and resize difference V3's Runs 2-4 traced).

## Run 3 - 2026-12-06 20:30

Questions: does PaddleOCR-VL-1.8 run unchanged; do GGUFs of V4 keep the detections; does batching hold?

- PaddleOCR-VL-1.8 recognizer, `inference serve -m .../PaddleOCR-VL-1.8` (CUDA), `OCR:` on two crops of the demo
  page (its V4 paragraph title and first text block), greedy, against transformers 5.25.0 (`vl18_ref.py`, bf16 as the
  card runs it): identical text, character for character, both crops. No code change.
- GGUF (`pp_doclayout_v3_gguf` example, now writing either model by `model_type`; V4's checkpoint carries BatchNorm
  `num_batches_tracked` scalars, which the writer now skips), CUDA parity against the same reference:
  ```
  f16    69 MB   13 = 13, same order and labels, worst box 0.050 px, corner 0.075 px, geometry 4e-4
  q8_0   38 MB   13 = 13, same order and labels, worst box 2.1 px, corner 4.8 px, geometry 0.05
  ```
  As V3's layout_gguf log found: f16 keeps the detections, q8_0 moves boxes a few pixels.
- Random-weight test (two pages batched against the second alone, CPU and CUDA, queries aligned by source position):
  first run failed on CPU, "input has to be contiguous": the deformation head's attention channel is a narrowed,
  non-contiguous view once the batch has two pages (the one-page parity runs could not show it). Fixed; logits,
  quads, both order matrices and geometry within 1e-4; the relative order antisymmetric, the successor diagonal masked.
