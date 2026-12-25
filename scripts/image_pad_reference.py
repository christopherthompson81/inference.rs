#!/usr/bin/env python3
"""Where DeepSeek-V4-Flash-Vision-Exp's own processor puts pictures of a grid of sizes, for the test of
`deepseek_v4_vl::preprocess`: rows of the picture's width and height, the padded image's, then the pasted picture's left
and top and its width and height in it.

usage: image_pad_reference.py <its inference/image_processor.py> <its config.json> > <image_pad_tests.json>
"""

import argparse
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

SIDES = [40, 97, 170, 333, 420, 511, 640, 795, 1000, 1237, 1920]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("code", type=Path)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("image_processor", args.code)
    code = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = code
    spec.loader.exec_module(code)
    config = json.loads(args.config.read_text())
    vision = {key: value for key, value in config.items() if key.startswith("vision_")}
    patch = vision["vision_patch_size"]

    rows = []
    for width in SIDES:
        for height in SIDES:
            png = io.BytesIO()
            Image.new("RGB", (width, height), (255, 255, 255)).save(png, "PNG")
            patches, down, across, *_ = code.load_image(
                {"data": png.getvalue()}, SimpleNamespace(**vision)
            )
            pixels = patches.float().reshape(down, across, 3, patch, patch)
            pixels = pixels.permute(0, 3, 1, 4, 2).flatten(2, 3).flatten(0, 1)
            # the padding is gray, the picture white
            ys, xs = np.nonzero((pixels[..., 0] > 0.5).numpy())
            left, top = int(xs.min()), int(ys.min())
            size = [int(xs.max()) + 1 - left, int(ys.max()) + 1 - top]
            rows.append([width, height, across * patch, down * patch, left, top, *size])
    lines = ",\n".join(f"    {json.dumps(row)}" for row in rows)
    vision = json.dumps(vision)
    print(f'{{\n  "config": {vision},\n  "rows": [\n{lines}\n  ]\n}}')


if __name__ == "__main__":
    main()
