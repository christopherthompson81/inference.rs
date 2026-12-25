#!/usr/bin/env python3
"""Writes what the published image processors make of a few pictures, for inference-core's `image_processor_tests`: each
processor's config, and of its pixel values the shape and SAMPLES of them, evenly spread.

usage: image_processors_reference.py --phi3-v <processing_phi3_v.py> --phi4-mm <processing_phi4mm.py> --out <json>

The two Phi files come from the repositories of Phi-3.5-vision-instruct and Phi-4-multimodal-instruct; the other
processors are Transformers'. Where it has one over Pillow that one is taken, else Torchvision's, which resizes to
within two levels of Pillow.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from resize_pixels_reference import module, picture
from transformers.models.gemma3.image_processing_pil_gemma3 import (
    Gemma3ImageProcessorPil,
)
from transformers.models.gemma4.image_processing_pil_gemma4 import (
    Gemma4ImageProcessorPil,
)
from transformers.models.idefics2.image_processing_pil_idefics2 import (
    Idefics2ImageProcessorPil,
)
from transformers.models.idefics3.image_processing_pil_idefics3 import (
    Idefics3ImageProcessorPil,
)
from transformers.models.lfm2_vl.image_processing_lfm2_vl import Lfm2VlImageProcessor
from transformers.models.llama4.image_processing_llama4 import Llama4ImageProcessor
from transformers.models.llava.image_processing_pil_llava import LlavaImageProcessorPil
from transformers.models.llava_next.image_processing_pil_llava_next import (
    LlavaNextImageProcessorPil,
)
from transformers.models.mllama.image_processing_pil_mllama import (
    MllamaImageProcessorPil,
)
from transformers.models.paddleocr_vl.image_processing_pil_paddleocr_vl import (
    PaddleOCRVLImageProcessorPil,
)
from transformers.models.pixtral.image_processing_pil_pixtral import (
    PixtralImageProcessorPil,
)
from transformers.models.siglip.image_processing_pil_siglip import (
    SiglipImageProcessorPil,
)

SAMPLES = 40
# one that is mostly shrunk, one that is enlarged, one that two of LLaVA-NeXT's tilings fit as well, one that takes all of
# Llama 4's tiles; none fits any model's grid
PICTURES = [(1250, 730), (301, 347), (101, 167), (1380, 1400)]
# seen through, by the processors that set it over white, and by one that drops the alpha
SHEER = (640, 410)
SHEER_FOR = ["idefics2", "llava", "llava_next", "mllama"]
CLIP = {
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
}


def processors(args):
    """The processor of each model, with what its published config sets beside the defaults."""
    square = {"height": 336, "width": 336}
    clip_336 = {"size": {"shortest_edge": 336}, "crop_size": square}
    return {
        "gemma3": Gemma3ImageProcessorPil(),
        "gemma3n": SiglipImageProcessorPil(
            size={"height": 768, "width": 768}, do_normalize=False
        ),
        "gemma4": Gemma4ImageProcessorPil(),
        "idefics2": Idefics2ImageProcessorPil(do_image_splitting=True),
        "idefics3": Idefics3ImageProcessorPil(),
        "lfm2_vl": Lfm2VlImageProcessor(),
        "llama4": Llama4ImageProcessor(),
        "llava": LlavaImageProcessorPil(**clip_336),
        "llava_padded": LlavaImageProcessorPil(do_pad=True, **clip_336),
        "llava_next": LlavaNextImageProcessorPil(**clip_336),
        "mistral3": PixtralImageProcessorPil(
            size={"longest_edge": 1540},
            patch_size={"height": 28, "width": 28},
            default_to_square=True,
        ),
        "mllama": MllamaImageProcessorPil(size=square),
        "paddleocr_vl": PaddleOCRVLImageProcessorPil(
            size={"shortest_edge": 144 * 28 * 28, "longest_edge": 1280 * 28 * 28},
            image_mean=[0.5] * 3,
            image_std=[0.5] * 3,
        ),
        "phi3_vision": module(args.phi3_v).Phi3VImageProcessor(num_crops=4, **CLIP),
        "phi4": module(args.phi4_mm).Phi4MMImageProcessor(dynamic_hd=36),
    }


def sheer(width, height):
    y, x = np.mgrid[0:height, 0:width]
    alpha = ((x + 2 * y) % 256).astype(np.uint8)
    return np.dstack([picture(width, height), alpha])


def whole(patches, positions, size=16):
    """The picture of Gemma 4's patches, which our model cuts after the processor."""
    columns, rows = (positions.amax(0) + 1).tolist()
    patches = patches[: rows * columns].reshape(rows, columns, size, size, 3)
    return patches.permute(4, 0, 2, 1, 3).reshape(3, rows * size, columns * size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phi3-v", required=True)
    parser.add_argument("--phi4-mm", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    images = [Image.fromarray(picture(*size)) for size in PICTURES]
    reference = {}
    for name, processor in processors(args).items():
        outputs = []
        for image in images + (
            [Image.fromarray(sheer(*SHEER))] if name in SHEER_FOR else []
        ):
            features = processor(image, return_tensors="pt")
            pixels = features.get("pixel_values", features.get("input_image_embeds"))
            if name == "gemma4":
                pixels = whole(pixels[0], features["image_position_ids"][0])
            flat = pixels.float().flatten().numpy()
            at = np.arange(SAMPLES) * (len(flat) - 1) // (SAMPLES - 1)
            outputs.append(
                {
                    "shape": list(pixels.shape),
                    "values": [round(float(v), 4) for v in flat[at]],
                }
            )
        config = {
            key: value
            for key, value in processor.to_dict().items()
            if value is not None and not key.startswith("_")
        }
        reference[name] = {"config": config, "outputs": outputs}
        print(name, [output["shape"] for output in outputs], config)
    lines = [f'"{name}": {json.dumps(case)}' for name, case in reference.items()]
    args.out.write_text("{\n" + ",\n".join(lines) + "\n}\n")


if __name__ == "__main__":
    main()
