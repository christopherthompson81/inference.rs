---
title: Layout
description: "PP-DocLayoutV3, PP-DocLayoutV4 and DocLayout-YOLO document layout detection, in process and over HTTP."
sidebar:
  order: 9
---
## `LayoutCorrection`

One of: `Union[LayoutCorrection0, LayoutCorrection1]`.


## `LayoutCorrection0`

Turned this many quarter turns counter-clockwise, exactly.

| Field | Type |
| --- | --- |
| `quarter_turns` | `int` |


## `LayoutCorrection1`

Resampled through this 3x3 page homography (row-major, page pixels to corrected pixels).

| Field | Type |
| --- | --- |
| `homography` | `list[list[float]]` |


## `LayoutDetectRequest`

A page to find the layout regions of.

| Field | Type | Default |
| --- | --- | --- |
| `crops` | `bool \| None` | optional |
| `image` | `str` | required |
| `model` | `str` | required |
| `straighten` | `bool \| None` | optional |
| `threshold` | `float \| None` | optional |


## `LayoutDetectResponse`

| Field | Type | Default |
| --- | --- | --- |
| `correction` | `LayoutCorrection \| None` | optional |
| `geometry` | `LayoutGeometry \| None` | optional |
| `height` | `int` | required |
| `regions` | `list[LayoutRegion]` | required |
| `width` | `int` | required |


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


## `LayoutGeometry`

A page's geometry as PP-DocLayoutV4's deformation head estimates it.

| Field | Type |
| --- | --- |
| `kx` | `float` |
| `ky` | `float` |
| `roll` | `float` |
| `roll_confidence` | `float` |
| `shear` | `float` |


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

### `LayoutModel.detect_page`

```text
detect_page(
    image: LayoutImage,
    threshold: float = DEFAULT_THRESHOLD,
    crops: bool = False,
    straighten: bool = False,
) -> LayoutPage
```

One page's regions and geometry; with `crops`, each region cut out of the page (white outside its outline) as
PNG bytes, and with `straighten` those crops straightened by the page's geometry as PaddleOCR-VL's pipeline does
(turned back, or resampled straight when tilted or keystoned; implies `crops`).

### `LayoutModel.detect_batch`

```text
detect_batch(
    images: Sequence[LayoutImage],
    threshold: float = DEFAULT_THRESHOLD,
)
```

Detects on every image in one batched forward.

### `LayoutModel._detect`

```text
_detect(images, threshold, crops, straighten, read)
```

### `LayoutModel._read_page`

```text
_read_page(result, image, crops, straighten) -> LayoutPage
```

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


## `LayoutPage`

A page's regions in reading order, its geometry (PP-DocLayoutV4 only), and each region's crop as PNG bytes when
`detect_page` was asked for them.

| Field | Type |
| --- | --- |
| `detections` | `list` |
| `geometry` | `PageGeometry \| None` |
| `crops` | `list \| None` |


## `LayoutRegion`

One region of a page, in reading order (predicted by PP-DocLayoutV3 or V4, from the boxes' layout for DocLayout-YOLO).

| Field | Type | Default |
| --- | --- | --- |
| `bbox` | `list[float]` | required |
| `crop` | `str \| None` | optional |
| `label` | `str` | required |
| `polygon` | `list[list[float]]` | required |
| `score` | `float` | required |


## `PageGeometry`

A page's geometry as PP-DocLayoutV4's deformation head estimates it: `roll` the degrees in [-180, 180) that would
turn the page upright, `roll_confidence` that quadrant's probability, `shear` in degrees, `kx` and `ky` keystone.

| Field | Type |
| --- | --- |
| `roll` | `float` |
| `roll_confidence` | `float` |
| `shear` | `float` |
| `kx` | `float` |
| `ky` | `float` |


## `PixelFormat`

---

<small>Generated from [`bindings/python/inference_rs`](https://github.com/christopherthompson81/inference.rs/blob/master/bindings/python/inference_rs).</small>
