---
title: Layout
description: "PP-DocLayoutV3, PP-DocLayoutV4 and DocLayout-YOLO document layout detection, in process and over HTTP."
sidebar:
  order: 9
---
## `LayoutDetectRequest`

A page to find the layout regions of.

| Field | Type | Default |
| --- | --- | --- |
| `image` | `str` | required |
| `model` | `str` | required |
| `threshold` | `float \| None` | optional |


## `LayoutDetectResponse`

| Field | Type |
| --- | --- |
| `height` | `int` |
| `regions` | `list[LayoutRegion]` |
| `width` | `int` |


## `LayoutDetection`

One region, in reading order; `box` is x1, y1, x2, y2 and `polygon` its outline's (x, y) vertices, in
source-image pixels (the box's corners when the mask gives no outline).

| Field | Type |
| --- | --- |
| `class_id` | `int` |
| `label` | `str` |
| `score` | `float` |
| `box` | `tuple` |
| `polygon` | `tuple` |


## `LayoutImage`

An 8-bit image, copied during detection; a stride of 0 means tightly packed rows.

| Field | Type | Default |
| --- | --- | --- |
| `pixels` | `bytes` | required |
| `width` | `int` | required |
| `height` | `int` | required |
| `format` | `PixelFormat` | required |
| `stride` | `int` | `0` |

### `LayoutImage.__post_init__`

```text
__post_init__()
```


## `LayoutModel`

A document layout detector: PP-DocLayoutV3 or V4 from an HF directory or a GGUF of it, or DocLayout-YOLO from its `.pt`.

Close it, or use `with`.

### `LayoutModel.__init__`

```text
__init__(
    path,
    backend: str | None = None,
    device: int = 0,
    threads: int = 0,
)
```

### `LayoutModel.labels`

```text
labels() -> list[str]
```

### `LayoutModel.detect`

```text
detect(
    image: LayoutImage,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[LayoutDetection]
```

### `LayoutModel.detect_batch`

```text
detect_batch(
    images: Sequence[LayoutImage],
    threshold: float = DEFAULT_THRESHOLD,
)
```

Detects on every image in one batched forward.

### `LayoutModel._read`

```text
_read(result) -> list[LayoutDetection]
```

### `LayoutModel.close`

```text
close()
```

### `LayoutModel.__enter__`

```text
__enter__()
```

### `LayoutModel.__exit__`

```text
__exit__()
```


## `LayoutRegion`

One region of a page, in reading order (predicted by PP-DocLayoutV3 or V4, from the boxes' layout for DocLayout-YOLO).

| Field | Type |
| --- | --- |
| `bbox` | `list[float]` |
| `label` | `str` |
| `polygon` | `list[list[float]]` |
| `score` | `float` |


## `PixelFormat`

---

<small>Generated from [`bindings/python/inference_rs`](https://github.com/christopherthompson81/inference.rs/blob/master/bindings/python/inference_rs).</small>
