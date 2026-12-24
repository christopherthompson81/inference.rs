#!/usr/bin/env python3
"""Regenerates tests/fixtures/glm_video.json of inference-models-deepseek: the frames the published processors of GLM and
Kimi-K2.5 take from
videos of several lengths and rates, and the patch grids they cut them into, beside the settings those come from.

usage: glm_video_reference.py CONFIGS --glm-5v DIR --kimi DIR

CONFIGS holds a directory with the processor config files per model, as published. The other two hold the *.py and
preprocessor_config.json of baseten/GLM-5.2-Vision-FP8 and moonshotai/Kimi-K2.5, whose processors are code of their own.
"""

import argparse
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True

from transformers.models.glm4v import video_processing_glm4v as glm4v
from transformers.models.glm5_next import video_processing_glm5_next as glm5_next
from transformers.models.glm46v import video_processing_glm46v as glm46v
from transformers.video_utils import VideoMetadata

OUT = Path(__file__).parent.parent / "crates/inference-models-deepseek/tests/fixtures/glm_video.json"
PROCESSORS = {"Glm4vVideoProcessor": glm4v.Glm4vVideoProcessor, "Glm46VVideoProcessor": glm46v.Glm46VVideoProcessor,
              "Glm5NextVideoProcessor": glm5_next.Glm5NextVideoProcessor}
MODELS = ["GLM-4.1V-9B-Thinking", "GLM-4.5V", "GLM-4.6V", "GLM-4.6V-Flash", "GLM-OCR", "GLM-5.3-Flash"]
FILES = ["preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json"]
# frames and rate: under a second, one frame, slower than the target rate, past each length at which a rate changes
VIDEOS = [(1, 24.0), (7, 24.0), (30, 10.0), (50, 1.0), (100, 29.97), (240, 24.0), (899, 29.97), (900, 30.0),
          (931, 30.0), (3000, 25.0), (9100, 30.0), (20000, 25.0), (80000, 30.0)]
SIZES = [(2, 240, 320), (6, 480, 640), (16, 1080, 1920), (64, 720, 1280), (600, 1080, 1920), (4, 20, 300)]


def remote_module(directory, name):
    """A module of the published code, which imports its neighbours by relative name."""
    package = "remote_" + re.sub(r"\W", "_", directory.name)
    if package not in sys.modules:
        sys.modules[package] = types.ModuleType(package)
        sys.modules[package].__path__ = [str(directory)]
    spec = importlib.util.spec_from_file_location(f"{package}.{name}", directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def moonvit(directory):
    media = remote_module(directory, "media_utils")
    vision = remote_module(directory, "kimi_k25_vision_processing")
    settings = json.loads((directory / "preprocessor_config.json").read_text())["media_proc_cfg"]
    processor = vision.KimiK25VisionProcessor(settings)
    taken = []
    vision.resampling = lambda _url, indices: taken.extend(indices) or list(indices)
    samples, grids = [], []
    for total, fps in VIDEOS:
        vision.get_video_meta = lambda _url: types.SimpleNamespace(num_frames=total, fps=fps)
        taken.clear()
        processor.split_video_chunks("")
        samples.append({"total": total, "fps": fps, "indices": list(taken)})
    for frames, height, width in SIZES:
        size = media.navit_resize_image(width, height, settings["patch_size"], settings["merge_kernel_size"],
                                        settings["in_patch_limit_each_frame"], settings["patch_limit_on_one_side"], None)
        side = lambda edge: (size[f"new_{edge}"] + size[f"pad_{edge}"]) // settings["patch_size"]
        grids.append({"frames": frames, "height": height, "width": width, "grid": [side("height"), side("width")]})
    return {"samples": samples, "grids": grids}


def reference(directory):
    files = {name: json.loads((directory / name).read_text()) for name in FILES if (directory / name).exists()}
    nested = files.get("processor_config.json", {}).get("video_processor")
    settings = nested or files.get("video_preprocessor_config.json") or files["preprocessor_config.json"]
    processor = PROCESSORS[settings["video_processor_type"]](**settings)
    samples = []
    for total, fps in VIDEOS:
        metadata = VideoMetadata(total_num_frames=total, fps=fps, duration=total / fps)
        try:
            samples.append({"total": total, "fps": fps, "indices": processor.sample_frames(metadata).tolist()})
        except (IndexError, ValueError) as error:
            print(f"{directory.name} takes no frames of {total} at {fps}: {error}")
    grids = []
    for frames, height, width in SIZES:
        factor = processor.patch_size * processor.merge_size
        limits = {"temporal_factor": processor.temporal_patch_size, "factor": factor}
        if isinstance(processor, glm5_next.Glm5NextVideoProcessor):
            size = glm5_next.smart_resize(frames, height, width, min_pixels=processor.min_image_tokens,
                                          max_pixels=processor.max_image_tokens, **limits)
        else:
            module = glm46v if isinstance(processor, glm46v.Glm46VVideoProcessor) else glm4v
            size = module.smart_resize(frames, height, width, min_pixels=processor.size["shortest_edge"],
                                       max_pixels=processor.size["longest_edge"], **limits)
        grids.append({"frames": frames, "height": height, "width": width,
                      "grid": [edge // processor.patch_size for edge in size]})
    return {"files": files, "samples": samples, "grids": grids}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", type=Path)
    parser.add_argument("--glm-5v", type=Path, required=True)
    parser.add_argument("--kimi", type=Path, required=True)
    parser.add_argument("--remote-only", action="store_true", help="keep the other models' answers")
    args = parser.parse_args()
    golden = json.loads(OUT.read_text()) if args.remote_only else {m: reference(args.configs / m) for m in MODELS}
    golden |= {"GLM-5V": moonvit(args.glm_5v), "Kimi-K2.5": moonvit(args.kimi)}
    for model, answers in golden.items():
        print(model, [len(sample["indices"]) for sample in answers["samples"]], [g["grid"] for g in answers["grids"]])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(golden, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
