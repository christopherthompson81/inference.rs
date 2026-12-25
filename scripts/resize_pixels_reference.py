#!/usr/bin/env python3
"""Prints the pixels the published image processors make of one picture, for the unit tests of the models whose fixtures
hold no resized image: the size, then the colors at eight points down the diagonal.

usage: resize_pixels_reference.py --deepseek-v4 <its inference/image_processor.py> --minicpm-o <its code>

The code comes from the repositories of DeepSeek-V4-Flash-Vision-Exp and MiniCPM-o-2_6; GLM's and MiniMax's processors
are Transformers' (MiniMax has Torchvision's alone, which rounds up to two levels away from Pillow's).
"""

import argparse
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from transformers.image_utils import SizeDict
from transformers.models.glm4v.image_processing_pil_glm4v import Glm4vImageProcessorPil
from transformers.models.glm5_next.image_processing_pil_glm5_next import (
    Glm5NextImageProcessorPil,
)
from transformers.models.minimax_m3_vl.image_processing_minimax_m3_vl import (
    MiniMaxM3VLImageProcessor,
)

BICUBIC = Image.Resampling.BICUBIC


def picture(width, height):
    """`picture` of the tests."""
    y, x = np.mgrid[0:height, 0:width]
    planes = [
        (7 * x + 3 * y) % 256,
        np.where((x // 5 + y // 7) % 2 == 0, 230, (x * y) % 200),
        (x * x + 5 * y) % 256,
    ]
    return np.stack(planes, axis=-1).astype(np.uint8)


def show(name, pixels):
    pixels = np.asarray(pixels)
    height, width, _ = pixels.shape
    points = [
        pixels[i * (height - 1) // 7, i * (width - 1) // 7].tolist() for i in range(8)
    ]
    print(f"{name}: {height} x {width}\n  {points}")


def module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def show_pillow_hashes():
    """FNV-1a of what Pillow makes of an 8 x 6 image under each filter, for the test of `inference_vision::pil`."""
    y, x = np.mgrid[0:6, 0:8]
    planes = [37 * x + 11 * y, 90 * y + 5 * x, 9 * x * y, 60 * x + 40 * y]
    r, g, b, a = (Image.fromarray((plane % 256).astype(np.uint8)) for plane in planes)
    images = [
        r,
        Image.merge("LA", [r, a]),
        Image.merge("RGB", [r, g, b]),
        Image.merge("RGBA", [r, g, b, a]),
    ]
    for resample in Image.Resampling:
        for size in [(3, 2), (11, 9)]:
            hashes = []
            for image in images:
                value = 0xCBF29CE484222325
                for byte in np.asarray(image.resize(size, resample)).tobytes():
                    value = (value ^ byte) * 0x100000001B3 % 2**64
                hashes.append(f"0x{value:016x}")
            print(f"{resample.name} to {size}: {', '.join(hashes)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deepseek-v4", required=True)
    parser.add_argument("--minicpm-o", required=True, type=Path)
    args = parser.parse_args()

    show_pillow_hashes()
    chw = picture(150, 90).transpose(2, 0, 1)
    glm4v = Glm4vImageProcessorPil().resize(
        chw,
        SizeDict(shortest_edge=112 * 112, longest_edge=2 * 56 * 84),
        BICUBIC,
        factor=28,
        temporal_factor=2,
    )
    show("glm4v", glm4v.transpose(1, 2, 0))
    glm5 = Glm5NextImageProcessorPil().resize(
        chw,
        BICUBIC,
        factor=28,
        temporal_factor=2,
        min_image_tokens=2,
        max_image_tokens=6,
    )
    show("glm5_next", glm5.transpose(1, 2, 0))
    minimax = MiniMaxM3VLImageProcessor()
    show(
        "minimax_m3_vl",
        super(type(minimax), minimax)
        .resize(
            torch.from_numpy(chw.copy())[None], SizeDict(height=56, width=84), BICUBIC
        )[0]
        .permute(1, 2, 0),
    )

    code = module(args.deepseek_v4)
    vision = SimpleNamespace(
        vision_patch_size=14,
        vision_downsample_ratio=3,
        vision_max_n_token=1024,
        vision_min_pixels=0,
        vision_max_wh_ratio=20,
    )
    for width in (150, 100):
        png = io.BytesIO()
        Image.fromarray(picture(width, 90)).save(png, "PNG")
        code.load_image_bytes = lambda _, png=png: png.getvalue()
        patches, rows, columns, *_ = code.load_image({}, vision)
        patches = (
            patches.float()
            .reshape(rows, columns, 3, 14, 14)
            .permute(0, 3, 1, 4, 2)
            .flatten(2, 3)
            .flatten(0, 1)
        )
        show("deepseek_v4_vl", ((patches * 0.5 + 0.5) * 255).round().int())

    code = module(args.minicpm_o / "image_processing_minicpmv.py")
    config = json.loads((args.minicpm_o / "preprocessor_config.json").read_text())
    processor = code.MiniCPMVImageProcessor(**config)
    for i, image in enumerate(
        processor.get_sliced_images(Image.fromarray(picture(700, 420)))
    ):
        show(f"minicpmo {i}", image)


if __name__ == "__main__":
    main()
