import ctypes
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

from . import _native
from ._errors import check
from ._handle import Handle, Lease, bytes_arg, c_string_arg
from ._native import borrowed, lib
from ._owned import take_blob

# Pass as a threshold to use the model's default (0.5).
DEFAULT_THRESHOLD = -1.0
BOX_FLOATS = 4
GEOMETRY_FLOATS = 5


class PixelFormat(IntEnum):
    RGB8 = 0
    BGR8 = 1
    RGBA8 = 2
    BGRA8 = 3
    GRAY8 = 4


BYTES_PER_PIXEL = {
    PixelFormat.RGB8: 3,
    PixelFormat.BGR8: 3,
    PixelFormat.RGBA8: 4,
    PixelFormat.BGRA8: 4,
    PixelFormat.GRAY8: 1,
}


@dataclass(frozen=True)
class LayoutImage:
    """An 8-bit image, copied during detection; a stride of 0 means tightly packed rows."""

    pixels: bytes
    width: int
    height: int
    format: PixelFormat
    stride: int = 0

    def __post_init__(self):
        # The library cannot see the buffer's length, so a short one would be read past its end.
        row = self.width * BYTES_PER_PIXEL[PixelFormat(self.format)]
        stride = self.stride or row
        if stride < row:
            raise ValueError(f"stride {self.stride} is shorter than a row of {row} bytes")
        needed = stride * (self.height - 1) + row if self.height else 0
        if len(self.pixels) < needed:
            raise ValueError(f"{len(self.pixels)} pixel bytes; a {self.width}x{self.height} image needs {needed}")


@dataclass(frozen=True)
class LayoutDetection:
    """One region, in reading order; `box` is x1, y1, x2, y2 and `polygon` its outline's (x, y) vertices, in
    source-image pixels (the box's corners when the mask gives no outline)."""

    class_id: int
    label: str
    score: float
    box: tuple
    polygon: tuple


@dataclass(frozen=True)
class PageGeometry:
    """A page's geometry as PP-DocLayoutV4's deformation head estimates it: `roll` the degrees in [-180, 180) that would
    turn the page upright, `roll_confidence` that quadrant's probability, `shear` in degrees, `kx` and `ky` keystone."""

    roll: float
    roll_confidence: float
    shear: float
    kx: float
    ky: float


@dataclass(frozen=True)
class LayoutPage:
    """A page's regions in reading order, its geometry (PP-DocLayoutV4 only), and each region's crop as PNG bytes when
    `detect_page` was asked for them."""

    detections: list
    geometry: PageGeometry | None
    crops: list | None


class LayoutModel:
    """A document layout detector: PP-DocLayoutV3 or V4 from an HF directory or a GGUF of it, or DocLayout-YOLO from its `.pt`.

    Close it, or use `with`.
    """

    def __init__(self, path, backend: str | None = None, device: int = 0, threads: int = 0):
        config = _native.BackendConfig(c_string_arg(backend, "backend"), device, threads)
        model = ctypes.c_void_p()
        check(
            lib.inference_layout_model_load(
                c_string_arg(path, "path"),
                ctypes.byref(config),
                ctypes.byref(model),
            ),
            "inference_layout_model_load",
        )
        self._model = Handle(model.value, lib.inference_layout_model_free)
        self._finalizer = weakref.finalize(self, self._model.close)

    @property
    def labels(self) -> list[str]:
        labels = []
        with Lease(self._model) as model:
            for index in range(lib.inference_layout_model_label_count(model)):
                label = ctypes.c_void_p()
                check(
                    lib.inference_layout_model_label(model, index, ctypes.byref(label)),
                    "inference_layout_model_label",
                )
                labels.append(borrowed(label))
        return labels

    def detect(self, image: LayoutImage, threshold: float = DEFAULT_THRESHOLD) -> list[LayoutDetection]:
        return self.detect_batch([image], threshold)[0]

    def detect_page(
        self,
        image: LayoutImage,
        threshold: float = DEFAULT_THRESHOLD,
        crops: bool = False,
        straighten: bool = False,
    ) -> LayoutPage:
        """One page's regions and geometry; with `crops`, each region cut out of the page (white outside its outline) as
        PNG bytes, and with `straighten` those crops straightened by the page's geometry as PaddleOCR-VL's pipeline does
        (turned back, or resampled straight when tilted or keystoned; implies `crops`)."""
        return self._detect([image], threshold, crops or straighten, straighten, LayoutModel._read_page)[0]

    def detect_batch(self, images: Sequence[LayoutImage], threshold: float = DEFAULT_THRESHOLD):
        """Detects on every image in one batched forward."""
        return self._detect(images, threshold, False, False, lambda result, *_: LayoutModel._read(result))

    def _detect(self, images, threshold, crops, straighten, read):
        if not images:
            return []
        # The bytes objects stay alive here, so their buffers are passed without a copy.
        pixels = [bytes_arg(image.pixels) for image in images]
        native = (_native.Image * len(images))(
            *[
                _native.Image(
                    ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p),
                    image.width,
                    image.height,
                    image.stride,
                    image.format,
                )
                for image, data in zip(images, pixels)
            ]
        )
        results = (ctypes.c_void_p * len(images))()
        with Lease(self._model) as model:
            check(
                lib.inference_layout_detect_batch(
                    model,
                    native,
                    len(images),
                    threshold,
                    ctypes.cast(results, _native.out),
                ),
                "inference_layout_detect_batch",
            )
        try:
            return [
                read(result, ctypes.byref(native, i * ctypes.sizeof(_native.Image)), crops, straighten)
                for i, result in enumerate(results)
            ]
        finally:
            for result in results:
                lib.inference_layout_result_free(result)

    @staticmethod
    def _read_page(result, image, crops, straighten) -> LayoutPage:
        detections = LayoutModel._read(result)
        has = ctypes.c_int32()
        values = (ctypes.c_float * GEOMETRY_FLOATS)()
        check(
            lib.inference_layout_result_geometry(result, ctypes.byref(has), values),
            "inference_layout_result_geometry",
        )
        geometry = PageGeometry(*values) if has.value else None
        pngs = None
        if crops:
            pngs = []
            for index in range(len(detections)):
                blob = ctypes.c_void_p()
                check(
                    lib.inference_layout_crop(image, result, index, int(straighten), ctypes.byref(blob)),
                    "inference_layout_crop",
                )
                pngs.append(take_blob(blob).data)
        return LayoutPage(detections, geometry, pngs)

    @staticmethod
    def _read(result) -> list[LayoutDetection]:
        detections = []
        for index in range(lib.inference_layout_result_count(result)):
            class_id = ctypes.c_int32()
            label = ctypes.c_void_p()
            score = ctypes.c_float()
            box = (ctypes.c_float * BOX_FLOATS)()
            check(
                lib.inference_layout_result_detection(
                    result,
                    index,
                    ctypes.byref(class_id),
                    ctypes.byref(label),
                    ctypes.byref(score),
                    box,
                ),
                "inference_layout_result_detection",
            )
            points = ctypes.c_void_p()
            count = ctypes.c_size_t()
            check(
                lib.inference_layout_result_polygon(result, index, ctypes.byref(points), ctypes.byref(count)),
                "inference_layout_result_polygon",
            )
            flat = ctypes.cast(points, ctypes.POINTER(ctypes.c_float))[: 2 * count.value]
            polygon = tuple((flat[i], flat[i + 1]) for i in range(0, len(flat), 2))
            detections.append(LayoutDetection(class_id.value, borrowed(label), score.value, tuple(box), polygon))
        return detections

    def close(self):
        self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
